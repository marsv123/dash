"""Google Gemini LLM client."""

import asyncio
import logging
from typing import AsyncGenerator
from google import genai
from google.genai import types
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from app.config import settings
from app.llm.base import BaseLLMClient, LLMRequest, LLMResponse

logger = logging.getLogger(__name__)

# Model IDs for each mode
GEMINI_MODELS = {
    "flash": "gemini-2.5-flash",
    "pro": "gemini-2.5-pro",
    "deep_research": "gemini-2.5-pro",
}


class GeminiClient(BaseLLMClient):
    """Google Gemini client supporting Flash, Pro, and Deep Research modes."""

    def __init__(self, mode: str = "flash"):
        if mode not in GEMINI_MODELS:
            raise ValueError(f"Unknown Gemini mode: {mode}. Choose from: {list(GEMINI_MODELS.keys())}")
        self.mode = mode
        self.model_name = GEMINI_MODELS[mode]
        self.client = genai.Client(api_key=settings.GOOGLE_API_KEY) if settings.GOOGLE_API_KEY else None
        self._thinking_config = None
        if mode == "deep_research":
            try:
                self._thinking_config = types.ThinkingConfig(thinking_budget=8192)
            except (AttributeError, TypeError):
                logger.info("ThinkingConfig not available in this google-genai version")

    def is_configured(self) -> bool:
        return bool(settings.GOOGLE_API_KEY)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type((OSError, TimeoutError)),
        reraise=True,
    )
    async def generate(self, request: LLMRequest) -> LLMResponse:
        logger.info(f"Gemini [{self.mode}] generating response...")

        contents = []

        # Add conversation history
        for msg in request.conversation_history:
            role = "user" if msg["role"] == "user" else "model"
            contents.append(types.Content(role=role, parts=[types.Part.from_text(text=msg["content"])]))

        # Add current message
        parts = [types.Part.from_text(text=request.message)]
        if request.image:
            import base64
            image_bytes = base64.b64decode(request.image)
            parts.insert(0, types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"))
        contents.append(types.Content(role="user", parts=parts))

        # Enable Google Search grounding for all modes
        config = types.GenerateContentConfig(
            system_instruction=request.system_prompt,
            tools=[types.Tool(google_search=types.GoogleSearch())],
        )

        # Use async API to avoid blocking the event loop
        gen_kwargs = {
            "model": self.model_name,
            "contents": contents,
            "config": config,
        }
        response = await asyncio.wait_for(
            self.client.aio.models.generate_content(**gen_kwargs),
            timeout=90,
        )

        input_tokens = 0
        output_tokens = 0
        if response.usage_metadata:
            input_tokens = response.usage_metadata.prompt_token_count or 0
            output_tokens = response.usage_metadata.candidates_token_count or 0

        # Extract grounding metadata (search sources) if available
        response_text = response.text or ""
        # Q19: Extract structured sources (appended to content for backward compat)
        grounding_sources_list = self._extract_grounding_sources_structured(response)
        grounding_sources = self._extract_grounding_sources(response)
        if grounding_sources:
            response_text += f"\n\n---\n**Sources:**\n{grounding_sources}"

        return LLMResponse(
            content=response_text,
            model=self.model_name,
            mode=f"gemini-{self.mode}",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            sources=grounding_sources_list,
        )

    async def generate_stream(self, request: LLMRequest) -> AsyncGenerator[str, None]:
        contents = []
        for msg in request.conversation_history:
            role = "user" if msg["role"] == "user" else "model"
            contents.append(types.Content(role=role, parts=[types.Part.from_text(text=msg["content"])]))
        parts = [types.Part.from_text(text=request.message)]
        if request.image:
            import base64
            image_bytes = base64.b64decode(request.image)
            parts.insert(0, types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"))
        contents.append(types.Content(role="user", parts=parts))

        config = types.GenerateContentConfig(
            system_instruction=request.system_prompt,
            tools=[types.Tool(google_search=types.GoogleSearch())],
        )

        logger.info(f"Gemini [{self.mode}] streaming response...")
        async for chunk in await self.client.aio.models.generate_content_stream(
            model=self.model_name, contents=contents, config=config,
        ):
            if chunk.text:
                yield chunk.text

    @staticmethod
    def _extract_grounding_sources(response) -> str:
        """Extract grounding search sources from the response metadata."""
        sources = []
        try:
            candidate = response.candidates[0] if response.candidates else None
            if not candidate or not candidate.grounding_metadata:
                return ""
            metadata = candidate.grounding_metadata
            if hasattr(metadata, 'grounding_chunks') and metadata.grounding_chunks:
                for chunk in metadata.grounding_chunks:
                    if hasattr(chunk, 'web') and chunk.web:
                        title = getattr(chunk.web, 'title', 'Source')
                        uri = getattr(chunk.web, 'uri', '')
                        if uri:
                            sources.append(f"- [{title}]({uri})")
        except Exception:
            pass  # Grounding metadata extraction is best-effort
        return "\n".join(sources)

    @staticmethod
    def _extract_grounding_sources_structured(response) -> list[dict]:
        """Q19: Extract grounding sources as structured data."""
        sources = []
        try:
            candidate = response.candidates[0] if response.candidates else None
            if not candidate or not candidate.grounding_metadata:
                return []
            metadata = candidate.grounding_metadata
            if hasattr(metadata, 'grounding_chunks') and metadata.grounding_chunks:
                for chunk in metadata.grounding_chunks:
                    if hasattr(chunk, 'web') and chunk.web:
                        title = getattr(chunk.web, 'title', 'Source')
                        uri = getattr(chunk.web, 'uri', '')
                        if uri:
                            sources.append({"title": title, "url": uri})
        except Exception:
            pass
        return sources
