"""Telegram webhook endpoint."""

import logging
from fastapi import APIRouter, Request, HTTPException, Header
from typing import Optional
from telegram import Update

from app.core.security import verify_telegram_webhook_secret

logger = logging.getLogger(__name__)
router = APIRouter()

# Will be set during app startup
_telegram_app = None


def set_telegram_app(app):
    global _telegram_app
    _telegram_app = app


@router.post("/telegram/webhook")
async def telegram_webhook(
    request: Request,
    x_telegram_bot_api_secret_token: Optional[str] = Header(None),
):
    """Handle incoming Telegram webhook updates."""
    if not verify_telegram_webhook_secret(x_telegram_bot_api_secret_token):
        raise HTTPException(status_code=403, detail="Forbidden")

    if _telegram_app is None:
        raise HTTPException(status_code=503, detail="Telegram bot not configured")

    data = await request.json()
    update = Update.de_json(data, _telegram_app.bot)
    await _telegram_app.process_update(update)
    return {"ok": True}
