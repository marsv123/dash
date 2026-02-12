"""Kimi K2.5 LLM client - OpenAI-compatible API via Moonshot."""

import json
import logging
from typing import AsyncGenerator
from openai import AsyncOpenAI, APIConnectionError, RateLimitError
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from app.config import settings
from app.llm.base import BaseLLMClient, LLMRequest, LLMResponse

logger = logging.getLogger(__name__)

KIMI_BASE_URL = "https://api.moonshot.ai/v1"

# Model IDs for each mode (mapped to actual available Moonshot models)
KIMI_MODELS = {
    "instant": "kimi-k2-turbo-preview",
    "thinking": "kimi-k2-thinking-turbo",
    "vision": "kimi-k2.5",
    "swarm": "kimi-k2.5",
}


class KimiClient(BaseLLMClient):
    """Kimi K2.5 client supporting Instant, Thinking, Vision, and Swarm modes."""

    def __init__(self, mode: str = "instant"):
        if mode not in KIMI_MODELS:
            raise ValueError(f"Unknown Kimi mode: {mode}. Choose from: {list(KIMI_MODELS.keys())}")
        self.mode = mode
        self.model = KIMI_MODELS[mode]
        self.client = AsyncOpenAI(
            api_key=settings.KIMI_API_KEY,
            base_url=KIMI_BASE_URL,
            max_retries=0,
        )

    def is_configured(self) -> bool:
        return bool(settings.KIMI_API_KEY)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type((APIConnectionError, RateLimitError)),
        reraise=True,
    )
    async def generate(self, request: LLMRequest) -> LLMResponse:
        messages = [{"role": "system", "content": request.system_prompt}]

        for msg in request.conversation_history:
            messages.append(msg)

        # Handle vision mode with image
        if self.mode == "vision" and request.image:
            messages.append({
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{request.image}"}},
                    {"type": "text", "text": request.message},
                ],
            })
        else:
            messages.append({"role": "user", "content": request.message})

        logger.info(f"Kimi [{self.mode}] generating response...")

        response = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            timeout=90,
        )

        if not response.choices:
            raise RuntimeError("Kimi returned empty choices")
        choice = response.choices[0]
        usage = response.usage

        return LLMResponse(
            content=choice.message.content or "",
            model=self.model,
            mode=f"kimi-{self.mode}",
            input_tokens=(usage.prompt_tokens or 0) if usage else 0,
            output_tokens=(usage.completion_tokens or 0) if usage else 0,
        )

    async def generate_stream(self, request: LLMRequest) -> AsyncGenerator[str, None]:
        messages = [{"role": "system", "content": request.system_prompt}]
        for msg in request.conversation_history:
            messages.append(msg)
        if self.mode == "vision" and request.image:
            messages.append({
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{request.image}"}},
                    {"type": "text", "text": request.message},
                ],
            })
        else:
            messages.append({"role": "user", "content": request.message})

        logger.info(f"Kimi [{self.mode}] streaming response...")
        response = await self.client.chat.completions.create(
            model=self.model, messages=messages, stream=True, timeout=90,
            stream_options={"include_usage": True},
        )
        async for chunk in response:
            # Q37: Capture usage from final chunk
            if hasattr(chunk, 'usage') and chunk.usage:
                usage_in = getattr(chunk.usage, 'prompt_tokens', 0) or 0
                usage_out = getattr(chunk.usage, 'completion_tokens', 0) or 0
                if usage_in or usage_out:
                    yield f"\n__USAGE__:{json.dumps({'in': usage_in, 'out': usage_out})}"
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
