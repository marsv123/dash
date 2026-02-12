"""Abstract base class for all LLM clients."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import AsyncGenerator, Optional


@dataclass
class LLMResponse:
    """Standardized response from any LLM."""
    content: str
    model: str
    mode: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float = 0.0
    sources: list = field(default_factory=list)  # [{"title": "...", "url": "..."}]


@dataclass
class LLMRequest:
    """Standardized request to any LLM."""
    message: str
    image: Optional[str] = None  # Base64 encoded image
    conversation_history: list = field(default_factory=list)
    system_prompt: str = "You are DASH, a helpful personal AI assistant."
    timeout: float = 120.0  # H12: Per-request timeout in seconds


class BaseLLMClient(ABC):
    """Abstract base class for LLM clients."""

    @abstractmethod
    async def generate(self, request: LLMRequest) -> LLMResponse:
        """Generate a response from the LLM."""
        ...

    @abstractmethod
    def is_configured(self) -> bool:
        """Check if the client has valid API credentials."""
        ...

    async def generate_stream(self, request: LLMRequest) -> AsyncGenerator[str, None]:
        """Stream response tokens. Default: falls back to non-streaming."""
        response = await self.generate(request)
        yield response.content
