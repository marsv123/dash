"""Simple circuit breaker for LLM providers."""

import asyncio
import logging
import time

logger = logging.getLogger(__name__)


class CircuitBreaker:
    """Track provider health. Trip after N consecutive failures, auto-reset after cooldown."""

    def __init__(self, failure_threshold: int = 3, cooldown_seconds: float = 300.0):
        self._failures: dict[str, int] = {}
        self._tripped_at: dict[str, float] = {}
        self._threshold = failure_threshold
        self._cooldown = cooldown_seconds
        self._lock = asyncio.Lock()

    async def is_available(self, provider: str) -> bool:
        """Check if a provider is available (not tripped or cooldown expired)."""
        async with self._lock:
            if provider not in self._tripped_at:
                return True
            elapsed = time.monotonic() - self._tripped_at[provider]
            if elapsed >= self._cooldown:
                del self._tripped_at[provider]
                self._failures[provider] = 0
                logger.info(f"Circuit breaker reset for {provider} after {elapsed:.0f}s cooldown")
                return True
            return False

    async def record_success(self, provider: str):
        async with self._lock:
            self._failures[provider] = 0
            if provider in self._tripped_at:
                del self._tripped_at[provider]

    async def record_failure(self, provider: str):
        async with self._lock:
            self._failures[provider] = self._failures.get(provider, 0) + 1
            if self._failures[provider] >= self._threshold:
                self._tripped_at[provider] = time.monotonic()
                logger.warning(
                    f"Circuit breaker TRIPPED for {provider} after {self._failures[provider]} failures. "
                    f"Cooldown: {self._cooldown}s"
                )

    def get_status(self) -> dict:
        """Get current status of all tracked providers."""
        now = time.monotonic()
        return {
            provider: {
                "failures": self._failures.get(provider, 0),
                "tripped": provider in self._tripped_at,
                "cooldown_remaining": round(max(0, self._cooldown - (now - self._tripped_at.get(provider, now))), 1),
            }
            for provider in set(list(self._failures.keys()) + list(self._tripped_at.keys()))
        }


provider_circuit_breaker = CircuitBreaker()
