"""DASH Configuration - Environment-based settings."""

import secrets
import logging
from pydantic_settings import BaseSettings
from functools import lru_cache

logger = logging.getLogger(__name__)

class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # LLM API Keys
    KIMI_API_KEY: str = ""
    ANTHROPIC_API_KEY: str = ""
    GOOGLE_API_KEY: str = ""
    GROK_API_KEY: str = ""
    TAVILY_API_KEY: str = ""

    # Telegram
    TELEGRAM_BOT_TOKEN: str = ""
    TELEGRAM_ALLOWED_USER_IDS: str = ""
    TELEGRAM_WEBHOOK_SECRET: str = ""

    # Security
    DASH_API_TOKEN: str = ""
    CORS_ORIGINS: str = "http://localhost:8080,http://127.0.0.1:8080"

    # Storage
    QDRANT_PATH: str = "/data/qdrant"

    # Memory
    MEM0_LLM_MODEL: str = "claude-sonnet-4-20250514"

    # Development
    DASH_DEV_MODE: bool = False

    # Logging
    LOG_LEVEL: str = "INFO"

    # Limits
    MAX_MESSAGE_LENGTH: int = 51200       # 50KB
    MAX_IMAGE_SIZE: int = 10_485_760      # 10MB base64

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance (use reload_settings() to clear cache)."""
    s = Settings()
    if s.TELEGRAM_BOT_TOKEN and not s.TELEGRAM_WEBHOOK_SECRET:
        generated = secrets.token_urlsafe(32)
        object.__setattr__(s, "TELEGRAM_WEBHOOK_SECRET", generated)
        logger.warning("TELEGRAM_WEBHOOK_SECRET not set, auto-generated one for this session.")
    return s


def reload_settings():
    """Clear the settings cache and propagate to dependent modules."""
    get_settings.cache_clear()
    # Q52: Also clear dependent caches
    try:
        from app.orchestration.llm_node import clear_base_prompt_cache, reload_clients
        clear_base_prompt_cache()
        reload_clients()
    except ImportError:
        pass


# L5: Centralized port config
PORT: int = 8080

settings = get_settings()
