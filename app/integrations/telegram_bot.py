"""Telegram Bot integration - Webhook-based bot with user allowlisting."""

import logging
import uuid
from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes
from cachetools import TTLCache
import asyncio as _asyncio

from app.config import settings
from app.core.security import is_allowed_telegram_user, redact_secrets
from app.core.cost_tracker import cost_tracker
from app.orchestration.graph import dash_graph, make_initial_state

logger = logging.getLogger(__name__)

# Q17: Per-user conversation history (last 10 exchanges, 2-hour TTL)
_tg_history: TTLCache = TTLCache(maxsize=500, ttl=7200)
_tg_history_lock = _asyncio.Lock()

async def _get_history(user_id: str) -> list[dict]:
    async with _tg_history_lock:
        return list(_tg_history.get(user_id, []))

async def _append_history(user_id: str, user_msg: str, assistant_msg: str):
    async with _tg_history_lock:
        history = list(_tg_history.get(user_id, []))
        history.append({"role": "user", "content": user_msg[:2000]})
        history.append({"role": "assistant", "content": assistant_msg[:2000]})
        if len(history) > 20:
            history = history[-20:]
        _tg_history[user_id] = history


def _memory_user_id(update: Update) -> str:
    """Get a memory user ID scoped to this Telegram user."""
    return f"tg_{update.effective_user.id}"


async def _check_user(update: Update) -> bool:
    """Check if user is allowlisted. Silently ignores unauthorized users."""
    user_id = update.effective_user.id
    if not is_allowed_telegram_user(user_id):
        logger.warning(f"Unauthorized Telegram user: {user_id}")
        return False
    return True


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle /start command."""
    if not await _check_user(update):
        return
    await update.message.reply_text(
        "DASH is ready.\n\n"
        "Send any message and I'll route it to the best AI model.\n\n"
        "Commands:\n"
        "/cost - Show usage costs\n"
        "/models - Show routing rules"
    )


async def cost_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle /cost command."""
    if not await _check_user(update):
        return
    summary = cost_tracker.get_summary()
    lines = [f"Total: ${summary['total_cost']:.4f}", f"Requests: {summary['request_count']}"]
    for model, cost in summary.get("by_model", {}).items():
        lines.append(f"  {model}: ${cost:.4f}")
    await update.message.reply_text("\n".join(lines))


async def models_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle /models command."""
    if not await _check_user(update):
        return
    await update.message.reply_text(
        "Routing Rules:\n"
        "- Default: Kimi K2.5 Instant\n"
        "- 'think/analyze/reason': Kimi Thinking\n"
        "- Image: Kimi Vision\n"
        "- 'search/look up/find': Gemini\n"
        "- 'deep research': Gemini Deep\n"
        "- 'search X/Twitter': Grok\n"
        "- 'deep research on X': Grok Deep\n"
        "- 'code/implement/fix bug': Claude\n"
        "- YouTube URL: Gemini"
    )


def _split_telegram_message(text: str, max_len: int = 4096) -> list[str]:
    """Q53: Split message at paragraph boundaries, respecting markdown."""
    if len(text) <= max_len:
        return [text]
    chunks = []
    while text:
        if len(text) <= max_len:
            chunks.append(text)
            break
        split_at = max_len
        para_break = text.rfind("\n\n", 0, max_len)
        if para_break > max_len // 2:
            split_at = para_break + 2
        else:
            line_break = text.rfind("\n", 0, max_len)
            if line_break > max_len // 2:
                split_at = line_break + 1
        chunks.append(text[:split_at])
        text = text[split_at:]
    return chunks


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle incoming text messages."""
    if not await _check_user(update):
        return

    message = update.message.text
    user_id = _memory_user_id(update)
    logger.info(f"Telegram message from {update.effective_user.id} ({len(message)} chars)")

    # Send typing indicator
    await update.message.chat.send_action("typing")

    try:
        # Q38: Per-user rate limiting
        from app.core.security import check_rate_limit
        await check_rate_limit(f"tg:{user_id}")

        # Q17: Retrieve conversation history
        history = await _get_history(str(user_id))
        result = await dash_graph.ainvoke(
            make_initial_state(
                message=message,
                user_id=user_id,
                conversation_history=history,
            ),
            config={"configurable": {"thread_id": str(uuid.uuid4())}},
        )

        model = result.get("response_model", "unknown")
        mode = result.get("response_mode", "unknown")
        cost = await cost_tracker.track(
            model,
            result.get("input_tokens", 0),
            result.get("output_tokens", 0),
        )

        reply = redact_secrets(result.get("response_content", ""))
        reply += f"\n\n[{mode} | ${cost:.4f}]"

        # Q53: Split at paragraph boundaries
        for chunk in _split_telegram_message(reply):
            await update.message.reply_text(chunk)

        # Q17: Append to conversation history
        reply_content = result.get("response_content", "")
        await _append_history(str(user_id), message, reply_content)

    except Exception as e:
        logger.error(f"Telegram handler error: {e}", exc_info=True)
        await update.message.reply_text("Sorry, something went wrong. Please try again.")


async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle incoming photos - routes to vision model."""
    if not await _check_user(update):
        return

    import base64

    photo = update.message.photo[-1]  # Highest resolution
    file = await photo.get_file()

    if file.file_size and file.file_size > 5_000_000:
        await update.message.reply_text("Image too large (max 5MB). Please send a smaller image.")
        return

    photo_bytes = await file.download_as_bytearray()

    # Q44: Validate image magic bytes
    if not (photo_bytes[:3] == b'\xff\xd8\xff'  # JPEG
            or photo_bytes[:8] == b'\x89PNG\r\n\x1a\n'  # PNG
            or photo_bytes[:4] == b'RIFF'):  # WEBP
        await update.message.reply_text("Unsupported image format. Please send JPEG, PNG, or WEBP.")
        return

    image_b64 = base64.b64encode(photo_bytes).decode()

    caption = update.message.caption or "Describe this image."
    user_id = _memory_user_id(update)

    await update.message.chat.send_action("typing")

    try:
        # Q17: Retrieve conversation history
        history = await _get_history(str(user_id))
        result = await dash_graph.ainvoke(
            make_initial_state(
                message=caption,
                image=image_b64,
                user_id=user_id,
                conversation_history=history,
            ),
            config={"configurable": {"thread_id": str(uuid.uuid4())}},
        )

        model = result.get("response_model", "unknown")
        mode = result.get("response_mode", "unknown")
        cost = await cost_tracker.track(
            model,
            result.get("input_tokens", 0),
            result.get("output_tokens", 0),
        )

        reply = redact_secrets(result.get("response_content", ""))
        reply += f"\n\n[{mode} | ${cost:.4f}]"

        # Q53: Split at paragraph boundaries
        for chunk in _split_telegram_message(reply):
            await update.message.reply_text(chunk)

        # Q17: Append to conversation history
        reply_content = result.get("response_content", "")
        await _append_history(str(user_id), caption, reply_content)

    except Exception as e:
        logger.error(f"Telegram photo handler error: {e}", exc_info=True)
        await update.message.reply_text("Sorry, something went wrong processing your image.")


def create_telegram_app() -> Application:
    """Create and configure the Telegram bot application."""
    if not settings.TELEGRAM_BOT_TOKEN:
        logger.warning("Telegram bot token not configured")
        return None

    app = Application.builder().token(settings.TELEGRAM_BOT_TOKEN).build()

    app.add_handler(CommandHandler("start", start_command))
    app.add_handler(CommandHandler("cost", cost_command))
    app.add_handler(CommandHandler("models", models_command))
    app.add_handler(MessageHandler(filters.PHOTO, handle_photo))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    logger.info("Telegram bot configured")
    return app
