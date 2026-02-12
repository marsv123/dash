"""Browser Control - Web automation with user confirmation.

Uses browser-use for LLM-driven browser automation.
All browser tasks require explicit user confirmation before execution.
"""

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass
from typing import Optional
from enum import Enum

logger = logging.getLogger(__name__)


def _is_browser_use_available() -> bool:
    """Check if browser-use is installed."""
    try:
        import browser_use  # noqa: F401
        return True
    except ImportError:
        return False


BROWSER_USE_AVAILABLE = _is_browser_use_available()


class TaskStatus(str, Enum):
    PENDING_CONFIRMATION = "pending_confirmation"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class BrowserTask:
    """A browser task awaiting confirmation or in progress."""
    task_id: str
    description: str
    status: TaskStatus = TaskStatus.PENDING_CONFIRMATION
    result: Optional[str] = None
    error: Optional[str] = None


class BrowserManager:
    """Manages browser automation tasks with confirmation flow."""

    def __init__(self):
        self._tasks: dict[str, BrowserTask] = {}
        self._task_times: dict[str, float] = {}

    def _cleanup_old_tasks(self, max_age: float = 3600):
        """Remove tasks older than max_age seconds."""
        now = time.monotonic()
        expired = [tid for tid, t in self._task_times.items() if now - t > max_age]
        for tid in expired:
            self._tasks.pop(tid, None)
            self._task_times.pop(tid, None)

    def create_task(self, description: str) -> BrowserTask:
        """Create a new browser task pending confirmation."""
        self._cleanup_old_tasks()
        task_id = f"browser-{uuid.uuid4().hex[:8]}"

        if not BROWSER_USE_AVAILABLE:
            task = BrowserTask(
                task_id=task_id,
                description=description,
                status=TaskStatus.FAILED,
                error="Browser automation is not available. "
                      "The 'browser-use' package is not installed.",
            )
            self._tasks[task_id] = task
            self._task_times[task_id] = time.monotonic()
            return task

        task = BrowserTask(task_id=task_id, description=description)
        self._tasks[task_id] = task
        self._task_times[task_id] = time.monotonic()
        logger.info(f"Browser task created: {task_id} - {description[:50]}...")
        return task

    def get_task(self, task_id: str) -> Optional[BrowserTask]:
        self._cleanup_old_tasks()  # M7: cleanup on status checks too
        return self._tasks.get(task_id)

    async def confirm_and_run(self, task_id: str) -> BrowserTask:
        """Confirm and execute a browser task."""
        task = self._tasks.get(task_id)
        if not task:
            raise ValueError(f"Task {task_id} not found")

        if task.status != TaskStatus.PENDING_CONFIRMATION:
            raise ValueError(f"Task {task_id} is not pending confirmation (status: {task.status})")

        task.status = TaskStatus.RUNNING
        logger.info(f"Browser task confirmed: {task_id}")

        try:
            result = await self._execute_browser_task(task.description)
            task.status = TaskStatus.COMPLETED
            task.result = result
        except Exception as e:
            task.status = TaskStatus.FAILED
            task.error = str(e)
            logger.error(f"Browser task {task_id} failed: {e}")

        return task

    def cancel_task(self, task_id: str) -> BrowserTask:
        """Cancel a pending browser task."""
        task = self._tasks.get(task_id)
        if not task:
            raise ValueError(f"Task {task_id} not found")

        task.status = TaskStatus.CANCELLED
        logger.info(f"Browser task cancelled: {task_id}")
        return task

    async def _execute_browser_task(self, description: str) -> str:
        """Execute a browser task using browser-use."""
        from browser_use import Agent
        from app.config import settings

        # browser-use 0.11.x exports its own ChatOpenAI
        try:
            from browser_use import ChatOpenAI
        except ImportError:
            from langchain_openai import ChatOpenAI

        # Configure browser for Docker (headless, no sandbox)
        import os
        browser = None
        try:
            from browser_use.browser.browser import Browser, BrowserConfig
            config_kwargs = {"headless": True, "disable_security": True}
            # In Docker, use system-installed chromium
            if os.environ.get("IN_DOCKER"):
                chrome_path = "/usr/bin/chromium"
                if os.path.exists(chrome_path):
                    config_kwargs["chrome_instance_path"] = chrome_path
            browser = Browser(config=BrowserConfig(**config_kwargs))
        except (ImportError, TypeError) as e:
            logger.warning(f"Could not configure Browser: {e}")

        # Use Kimi as the browser agent LLM (OpenAI-compatible, cost-effective)
        # kimi-k2.5 constraints: temperature=1, frequency_penalty=0,
        # and its JSON schema validator rejects 'default' with anyOf + 'minItems'
        llm = ChatOpenAI(
            model="kimi-k2.5",
            api_key=settings.KIMI_API_KEY,
            base_url="https://api.moonshot.ai/v1",
            temperature=1,
            frequency_penalty=None,
            remove_min_items_from_schema=True,
            remove_defaults_from_schema=True,
        )

        agent_kwargs = {"task": description, "llm": llm}
        if browser is not None:
            agent_kwargs["browser"] = browser

        agent = Agent(**agent_kwargs)

        try:
            result = await agent.run(max_steps=30)
            return str(result)
        finally:
            if browser is not None:
                try:
                    await asyncio.wait_for(browser.close(), timeout=10)
                except Exception:
                    pass


# Singleton instance
browser_manager = BrowserManager()
