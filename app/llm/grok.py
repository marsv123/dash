"""Grok (xAI) LLM client with live X/Twitter search via Responses API."""

import asyncio
import logging
import httpx
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from app.config import settings
from app.llm.base import BaseLLMClient, LLMRequest, LLMResponse

logger = logging.getLogger(__name__)

GROK_BASE_URL = "https://api.x.ai/v1"
GROK_MODEL = "grok-4"


def fix_encoding(text: str) -> str:
    """Fix UTF-8 mojibake (UTF-8 bytes misinterpreted as CP1252/Latin-1).

    M2: Only applies fix when mojibake signatures are detected to avoid
    corrupting correctly-encoded text.
    """
    # Common mojibake signatures: Ã¢, Ã©, Ã¼, â€™, â€", etc.
    mojibake_signatures = ('Ã', 'â€', '\xc3', '\xc2')
    if not any(sig in text for sig in mojibake_signatures):
        return text
    try:
        return text.encode('cp1252').decode('utf-8')
    except (UnicodeDecodeError, UnicodeEncodeError):
        return text


def extract_response_text(data: dict) -> str:
    """Extract text content from xAI Responses API output."""
    texts = []
    for item in data.get("output", []):
        if item.get("type") == "message" and item.get("role") == "assistant":
            for block in item.get("content", []):
                if block.get("type") in ("output_text", "text"):
                    texts.append(block.get("text", ""))
        elif item.get("type") == "output_text":
            texts.append(item.get("text", ""))
    return "\n".join(texts) if texts else data.get("text", "No response generated.")


_shared_http_client: httpx.AsyncClient | None = None
_http_client_lock = asyncio.Lock()


async def _get_http_client() -> httpx.AsyncClient:
    """Get or create a shared httpx.AsyncClient for connection pooling."""
    global _shared_http_client
    if _shared_http_client is not None and not _shared_http_client.is_closed:
        return _shared_http_client
    async with _http_client_lock:
        # Double-check after acquiring lock
        if _shared_http_client is not None and not _shared_http_client.is_closed:
            return _shared_http_client
        _shared_http_client = httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=10.0))
        return _shared_http_client


async def close_http_client():
    """L9: Gracefully close the shared HTTP client (called from main.py lifespan)."""
    global _shared_http_client
    async with _http_client_lock:
        if _shared_http_client is not None and not _shared_http_client.is_closed:
            await _shared_http_client.aclose()
            _shared_http_client = None
            logger.info("Grok shared HTTP client closed")


class GrokClient(BaseLLMClient):
    """Grok client with live X/Twitter search via xAI Responses API."""

    def __init__(self):
        self.model = GROK_MODEL
        self._api_key = settings.GROK_API_KEY

    def is_configured(self) -> bool:
        return bool(settings.GROK_API_KEY)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type((httpx.ConnectError, httpx.TimeoutException)),
        reraise=True,
    )
    async def generate(self, request: LLMRequest) -> LLMResponse:
        """Generate response with live X/Twitter search."""
        # Build input: conversation history + current message
        input_items = []
        for msg in request.conversation_history:
            input_items.append(msg)
        input_items.append({"role": "user", "content": request.message})

        logger.info("Grok generating response with X search...")

        client = await _get_http_client()
        resp = await client.post(
            f"{GROK_BASE_URL}/responses",
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "instructions": request.system_prompt,
                "input": input_items,
                "tools": [{"type": "x_search"}],
            },
        )
        resp.raise_for_status()
        data = resp.json()

        text = fix_encoding(extract_response_text(data))
        usage = data.get("usage", {})

        return LLMResponse(
            content=text,
            model=self.model,
            mode="grok-regular",
            input_tokens=usage.get("input_tokens", 0),
            output_tokens=usage.get("output_tokens", 0),
        )
