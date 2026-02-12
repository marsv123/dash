"""Anthropic Claude LLM client."""

import logging
from typing import AsyncGenerator
import anthropic
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from app.config import settings
from app.llm.base import BaseLLMClient, LLMRequest, LLMResponse

logger = logging.getLogger(__name__)

CLAUDE_MODEL = "claude-opus-4-5-20250514"


class ClaudeClient(BaseLLMClient):
    """Claude client for code-related tasks via Anthropic API."""

    def __init__(self):
        self.model = CLAUDE_MODEL
        self.client = anthropic.AsyncAnthropic(
            api_key=settings.ANTHROPIC_API_KEY,
            max_retries=0,  # We handle retries ourselves
        )

    def is_configured(self) -> bool:
        return bool(settings.ANTHROPIC_API_KEY)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type((anthropic.APIConnectionError, anthropic.RateLimitError)),
        reraise=True,
    )
    async def generate(self, request: LLMRequest) -> LLMResponse:
        messages = []

        for msg in request.conversation_history:
            messages.append({
                "role": msg["role"],
                "content": msg["content"],
            })

        # Handle image if present
        if request.image:
            messages.append({
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": request.image,
                        },
                    },
                    {"type": "text", "text": request.message},
                ],
            })
        else:
            messages.append({"role": "user", "content": request.message})

        logger.info("Claude generating response...")

        response = await self.client.messages.create(
            model=self.model,
            max_tokens=16384,
            system=request.system_prompt,
            messages=messages,
            timeout=90.0,
        )

        if not response.content:
            raise RuntimeError("Claude returned empty content")
        content = response.content[0].text or ""

        return LLMResponse(
            content=content,
            model=self.model,
            mode="claude-code",
            input_tokens=response.usage.input_tokens or 0,
            output_tokens=response.usage.output_tokens or 0,
        )

    async def generate_stream(self, request: LLMRequest) -> AsyncGenerator[str, None]:
        messages = []
        for msg in request.conversation_history:
            messages.append({"role": msg["role"], "content": msg["content"]})
        if request.image:
            messages.append({
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": request.image}},
                    {"type": "text", "text": request.message},
                ],
            })
        else:
            messages.append({"role": "user", "content": request.message})

        logger.info("Claude streaming response...")
        async with self.client.messages.stream(
            model=self.model, max_tokens=16384,
            system=request.system_prompt, messages=messages,
            timeout=90.0,
        ) as stream:
            async for text in stream.text_stream:
                yield text
