"""DASH - Distributed Autonomous System Hub

Main FastAPI application entry point.
"""

from fastapi import FastAPI
from contextlib import asynccontextmanager
import json
import logging

from app.config import settings

# Configure logging
logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Telegram bot app reference (initialized in lifespan)
_telegram_app = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    global _telegram_app

    logger.info("DASH starting up...")
    logger.info(f"Log level: {settings.LOG_LEVEL}")

    # Initialize async SQLite checkpointer for LangGraph
    try:
        from app.orchestration.graph import init_checkpointer
        await init_checkpointer()
    except Exception as e:
        logger.error(f"Failed to initialize checkpointer: {e}")

    # Log which API keys are configured
    keys_status = {
        "Kimi": bool(settings.KIMI_API_KEY),
        "Claude": bool(settings.ANTHROPIC_API_KEY),
        "Gemini": bool(settings.GOOGLE_API_KEY),
        "Grok": bool(settings.GROK_API_KEY),
        "Telegram": bool(settings.TELEGRAM_BOT_TOKEN),
    }
    for name, configured in keys_status.items():
        status = "configured" if configured else "not configured"
        logger.info(f"  {name}: {status}")

    # Initialize Telegram bot
    if settings.TELEGRAM_BOT_TOKEN:
        try:
            from app.integrations.telegram_bot import create_telegram_app
            from app.routers.telegram import set_telegram_app

            _telegram_app = create_telegram_app()
            if _telegram_app:
                await _telegram_app.initialize()
                set_telegram_app(_telegram_app)
                logger.info("Telegram bot initialized")
        except Exception as e:
            logger.error(f"Failed to initialize Telegram bot: {e}")

    # Initialize Scheduler
    try:
        from app.scheduling.scheduler import dash_scheduler
        await dash_scheduler.start()
        logger.info("Task scheduler started")
    except Exception as e:
        logger.error(f"Failed to start scheduler: {e}")

    yield

    # Graceful shutdown
    logger.info("DASH shutting down...")

    # Close checkpointer connection
    try:
        from app.orchestration.graph import shutdown_checkpointer
        await shutdown_checkpointer()
    except Exception as e:
        logger.warning(f"Checkpointer shutdown error: {e}")

    # Shutdown Scheduler
    try:
        from app.scheduling.scheduler import dash_scheduler
        await dash_scheduler.shutdown()
        logger.info("Task scheduler shut down")
    except Exception as e:
        logger.warning(f"Scheduler shutdown error: {e}")

    # Shutdown Telegram bot
    if _telegram_app:
        try:
            await _telegram_app.shutdown()
            logger.info("Telegram bot shut down")
        except Exception as e:
            logger.warning(f"Telegram shutdown error: {e}")

    # Close Grok HTTP client
    try:
        from app.llm.grok import close_http_client
        await close_http_client()
    except Exception as e:
        logger.warning(f"Grok client shutdown error: {e}")

    # Save cost tracker state
    try:
        from app.core.cost_tracker import cost_tracker
        cost_tracker._save()
        logger.info("Cost data saved")
    except Exception as e:
        logger.warning(f"Cost save error: {e}")

    logger.info("DASH shutdown complete")


# Create FastAPI app
from app.routers.health import VERSION

app = FastAPI(
    title="DASH",
    description="Distributed Autonomous System Hub - Your Personal AI Assistant",
    version=VERSION,
    lifespan=lifespan,
)

# Q45: Configurable CORS origins
from fastapi.middleware.cors import CORSMiddleware
_cors_origins = [o.strip() for o in settings.CORS_ORIGINS.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Import and include routers
from app.routers import health, chat, telegram, schedule

app.include_router(health.router, tags=["Health"])
app.include_router(chat.router, prefix="/api", tags=["Chat"])
app.include_router(telegram.router, prefix="/api", tags=["Telegram"])
app.include_router(schedule.router, prefix="/api", tags=["Schedule"])


@app.get("/")
async def root():
    """Redirect to web UI."""
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/ui")


@app.get("/ui")
async def web_ui():
    """Serve the web UI."""
    from fastapi.responses import HTMLResponse
    import os
    template_path = os.path.join(os.path.dirname(__file__), "templates", "index.html")
    with open(template_path) as f:
        html = f.read()
    # Inject API token so the UI can authenticate against protected endpoints
    token = settings.DASH_API_TOKEN if settings.DASH_API_TOKEN and settings.DASH_API_TOKEN not in ("", "change-me") else "local"
    safe_token = json.dumps(token)
    html = html.replace("const TOKEN='local'", f"const TOKEN={safe_token}", 1)
    return HTMLResponse(content=html)
