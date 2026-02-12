"""Security utilities - token verification, secret redaction, rate limiting."""

import asyncio
import hmac
import re
import time
import logging
from cachetools import TTLCache
from fastapi import HTTPException, Header

from app.config import settings

logger = logging.getLogger(__name__)

# Rate limiter: max requests per window
RATE_LIMIT_MAX = 30         # requests
RATE_LIMIT_WINDOW = 60      # seconds
# H3: TTLCache auto-evicts stale entries, preventing unbounded memory growth
_rate_buckets: TTLCache = TTLCache(maxsize=10000, ttl=RATE_LIMIT_WINDOW)
_rate_lock = asyncio.Lock()

# Patterns that look like API keys or secrets
SECRET_PATTERNS = [
    re.compile(r"sk-[a-zA-Z0-9\-_]{20,}"),       # OpenAI/Anthropic-style keys
    re.compile(r"xai-[a-zA-Z0-9\-_]{20,}"),       # xAI keys
    re.compile(r"AIza[a-zA-Z0-9\-_]{30,}"),        # Google API keys
    re.compile(r"ghp_[a-zA-Z0-9]{36}"),            # GitHub tokens
    re.compile(r"\b[0-9]{8,}:[A-Za-z0-9_-]{35}\b"),  # Telegram bot tokens
]


async def verify_api_token(authorization: str = Header(None)) -> str:
    """Verify API token. Skipped only if DASH_API_TOKEN is unset or default."""
    expected = settings.DASH_API_TOKEN
    if not expected or expected == "change-me":
        return "local"  # No token configured — personal local deployment
    if not authorization:
        raise HTTPException(status_code=401, detail="Authorization header required")
    # Case-insensitive Bearer prefix (RFC 7235)
    token = authorization
    if token.lower().startswith("bearer "):
        token = token[7:]
    if not hmac.compare_digest(token, expected):
        raise HTTPException(status_code=401, detail="Invalid API token")
    return token[:8]


def verify_telegram_webhook_secret(secret_token: str | None) -> bool:
    """Verify the Telegram webhook secret token (timing-safe)."""
    expected = settings.TELEGRAM_WEBHOOK_SECRET
    if not expected:
        return True  # No secret configured, skip validation
    if not secret_token:
        return False
    return hmac.compare_digest(secret_token, expected)


def redact_secrets(text: str) -> str:
    """Redact any secret-looking strings from output text."""
    for pattern in SECRET_PATTERNS:
        text = pattern.sub("[REDACTED]", text)
    return text


def sanitize_error(e: Exception) -> str:
    """Return a safe error message without internal details."""
    redacted = redact_secrets(str(e))
    return f"{type(e).__name__}: {redacted}"


def is_allowed_telegram_user(user_id: int) -> bool:
    """Check if a Telegram user ID is in the allowlist."""
    if not settings.TELEGRAM_ALLOWED_USER_IDS:
        return False
    allowed = []
    for uid in settings.TELEGRAM_ALLOWED_USER_IDS.split(","):
        uid = uid.strip()
        if uid:
            try:
                allowed.append(int(uid))
            except ValueError:
                logger.warning(f"Invalid Telegram user ID in allowlist: {uid!r}")
    return user_id in allowed


async def check_rate_limit(key: str) -> None:
    """Check rate limit for a given key. Raises 429 if exceeded."""
    async with _rate_lock:
        now = time.monotonic()
        # TTLCache auto-expires old entries; we store a list of timestamps
        bucket = _rate_buckets.get(key, [])
        cutoff = now - RATE_LIMIT_WINDOW
        bucket = [t for t in bucket if t > cutoff]

        if len(bucket) >= RATE_LIMIT_MAX:
            _rate_buckets[key] = bucket  # update even on rejection
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded. Max {RATE_LIMIT_MAX} requests per {RATE_LIMIT_WINDOW}s.",
            )
        bucket.append(now)
        _rate_buckets[key] = bucket
