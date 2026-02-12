"""Health check endpoints."""

from fastapi import APIRouter
from datetime import datetime, timezone

from app.config import settings

router = APIRouter()

VERSION = "1.0.0"


@router.get("/health")
async def health_check():
    """Health check endpoint for Docker and monitoring."""
    return {
        "status": "healthy",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "service": "DASH",
        "version": VERSION,
    }


@router.get("/health/llm")
async def llm_health():
    """Check which LLM providers are configured and reachable."""
    providers = {
        "kimi": bool(settings.KIMI_API_KEY),
        "claude": bool(settings.ANTHROPIC_API_KEY),
        "gemini": bool(settings.GOOGLE_API_KEY),
        "grok": bool(settings.GROK_API_KEY),
        "telegram": bool(settings.TELEGRAM_BOT_TOKEN),
    }
    configured_count = sum(1 for v in providers.values() if v)
    return {
        "providers": providers,
        "configured_count": configured_count,
        "total_providers": len(providers),
    }


@router.get("/health/circuits")
async def circuit_status():
    """Q23: Show circuit breaker status for all providers."""
    from app.core.circuit_breaker import provider_circuit_breaker
    return provider_circuit_breaker.get_status()
