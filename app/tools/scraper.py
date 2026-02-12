"""Structured Web Crawling — Scrapy integration with user confirmation.

All crawl tasks require explicit user confirmation before execution.
Crawls are limited in scope to prevent runaway scraping.
"""

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


def _is_scrapy_available() -> bool:
    """Check if scrapy is importable."""
    try:
        import scrapy  # noqa: F401
        return True
    except ImportError:
        return False


SCRAPY_AVAILABLE = _is_scrapy_available()


@dataclass
class CrawlTask:
    task_id: str
    url: str
    description: str
    status: str = "pending_confirmation"
    max_pages: int = 20
    result: Optional[str] = None
    items_collected: int = 0
    error: Optional[str] = None


class CrawlManager:
    """Manages web crawl tasks with user confirmation."""

    def __init__(self):
        self._tasks: dict[str, CrawlTask] = {}
        self._task_times: dict[str, float] = {}

    def _cleanup_old_tasks(self, max_age: float = 3600):
        """Remove tasks older than max_age seconds."""
        now = time.monotonic()
        expired = [tid for tid, t in self._task_times.items() if now - t > max_age]
        for tid in expired:
            self._tasks.pop(tid, None)
            self._task_times.pop(tid, None)

    def create_task(self, url: str, description: str, max_pages: int = 20) -> CrawlTask:
        """Create a crawl task pending user confirmation."""
        self._cleanup_old_tasks()
        url = self._validate_url(url)
        task_id = f"crawl-{uuid.uuid4().hex[:8]}"
        task = CrawlTask(
            task_id=task_id,
            url=url,
            description=description,
            max_pages=min(max_pages, 50),
        )
        self._tasks[task_id] = task
        self._task_times[task_id] = time.monotonic()

        if not SCRAPY_AVAILABLE:
            task.error = "Scrapy is not installed in this deployment."

        logger.info(f"Crawl task created: {task_id} → {url} (max {task.max_pages} pages)")
        return task

    async def confirm_and_run(self, task_id: str) -> CrawlTask:
        """Confirm and execute a crawl task."""
        task = self._tasks.get(task_id)
        if not task:
            raise ValueError(f"Task {task_id} not found")
        if task.status != "pending_confirmation":
            raise ValueError(f"Task {task_id} is not pending confirmation (status={task.status})")

        if not SCRAPY_AVAILABLE:
            task.status = "failed"
            task.error = "Scrapy is not installed in this deployment."
            return task

        task.status = "running"

        try:
            result = await asyncio.create_subprocess_exec(
                "python", "-c", self._build_spider_script(task),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(result.communicate(), timeout=120)

            if result.returncode == 0:
                output = stdout.decode()
                task.result = output[:10000]
                task.items_collected = output.count("[ITEM]")
                task.status = "completed"
                logger.info(f"Crawl {task_id} completed: {task.items_collected} items")
            else:
                task.error = stderr.decode()[:2000]
                task.status = "failed"
                logger.warning(f"Crawl {task_id} failed: {task.error[:200]}")

        except asyncio.TimeoutError:
            task.error = "Crawl timed out after 120 seconds"
            task.status = "failed"
            logger.warning(f"Crawl {task_id} timed out")
            try:
                result.kill()
            except Exception:
                pass
        except Exception as e:
            task.error = str(e)[:2000]
            task.status = "failed"
            logger.error(f"Crawl {task_id} error: {e}")

        return task

    def cancel_task(self, task_id: str) -> CrawlTask:
        """Cancel a pending crawl task."""
        task = self._tasks.get(task_id)
        if not task:
            raise ValueError(f"Task {task_id} not found")
        task.status = "cancelled"
        return task

    def get_task(self, task_id: str) -> Optional[CrawlTask]:
        """Get a crawl task by ID."""
        self._cleanup_old_tasks()  # M7: cleanup on status checks too
        return self._tasks.get(task_id)

    @staticmethod
    def _validate_url(url: str) -> str:
        """Validate and sanitize a URL for safe use."""
        from urllib.parse import urlparse
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https"):
            raise ValueError(f"Only http/https URLs are allowed, got: {parsed.scheme!r}")
        host = parsed.hostname or ""
        # Block private/internal networks (SSRF protection)
        import ipaddress
        try:
            ip = ipaddress.ip_address(host)
            if ip.is_private or ip.is_loopback or ip.is_reserved:
                raise ValueError(f"URLs targeting private/internal networks are not allowed: {host}")
        except ValueError:
            pass  # hostname is not an IP — that's fine
        if not host or host in ("localhost", "0.0.0.0"):
            raise ValueError(f"Invalid or blocked hostname: {host!r}")
        return url

    def _build_spider_script(self, task: CrawlTask) -> str:
        """Generate a self-contained Scrapy spider script."""
        import json as _json
        # H2: Use json.dumps for URL (safe string escaping) and int() for max_pages
        safe_url = _json.dumps(task.url)
        safe_max_pages = int(task.max_pages)
        return f'''
import scrapy
import json
from scrapy.crawler import CrawlerProcess
from urllib.parse import urlparse

class DASHSpider(scrapy.Spider):
    name = "dash_crawler"
    start_urls = [{safe_url}]
    allowed_domains = [urlparse({safe_url}).netloc]
    custom_settings = {{
        "ROBOTSTXT_OBEY": True,
        "DOWNLOAD_DELAY": 1,
        "CLOSESPIDER_PAGECOUNT": {safe_max_pages},
        "LOG_LEVEL": "WARNING",
        "USER_AGENT": "DASH-Bot/1.0 (+https://github.com/marsv123/dash)",
        "REQUEST_FINGERPRINTER_IMPLEMENTATION": "2.7",
        "REDIRECT_MAX_TIMES": 3,
    }}
    page_count = 0

    def _check_redirect(self, response):
        \"\"\"Q43: Block redirects that leave the allowed domain.\"\"\"
        from urllib.parse import urlparse
        if hasattr(response, 'meta') and response.meta.get('redirect_urls'):
            for url in response.meta['redirect_urls']:
                if urlparse(url).netloc not in self.allowed_domains:
                    return False
        return True

    def parse(self, response):
        if not self._check_redirect(response):
            return
        self.page_count += 1
        title = response.css("title::text").get("").strip()
        headings = response.css("h1::text, h2::text, h3::text").getall()
        paragraphs = response.css("p::text").getall()[:5]
        links = response.css("a::attr(href)").getall()[:10]

        item = {{
            "url": response.url,
            "title": title,
            "headings": [h.strip() for h in headings],
            "text": [p.strip() for p in paragraphs if p.strip()],
        }}
        print("[ITEM] " + json.dumps(item))

        if self.page_count < {task.max_pages}:
            for link in links:
                if link and not link.startswith(("#", "mailto:", "javascript:")):
                    yield response.follow(link, self.parse)

process = CrawlerProcess()
process.crawl(DASHSpider)
process.start()
'''


# Singleton
crawl_manager = CrawlManager()
