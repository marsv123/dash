"""Tool Confirmation Node — creates pending tasks for user approval.

When a tool is detected, this node pre-creates the task so the UI
can show a confirmation card.  The actual execution happens only when
the user confirms via the existing REST endpoints.
"""

import logging
from app.orchestration.state import DASHState

logger = logging.getLogger(__name__)


async def tool_confirmation_node(state: DASHState) -> dict:
    """Create a pending tool task that requires user confirmation."""
    tool = state.get("pending_tool")

    if tool == "browser-use":
        from app.tools.browser import browser_manager, BROWSER_USE_AVAILABLE
        if not BROWSER_USE_AVAILABLE:
            logger.info("browser-use detected but not available — skipping suggestion")
            return {"requires_confirmation": False, "pending_tool": None}
        task = browser_manager.create_task(state["message"])
        return {
            "tool_task_id": task.task_id,
            "requires_confirmation": True,
        }

    if tool == "aider":
        from app.tools.aider import AIDER_AVAILABLE, GIT_REPO_EXISTS
        if not AIDER_AVAILABLE or not GIT_REPO_EXISTS:
            logger.info("aider detected but not available — skipping suggestion")
            return {"requires_confirmation": False, "pending_tool": None}
        # Aider is expensive; don't run until user confirms.
        # task_id is None — created when user hits /api/code/change.
        return {
            "tool_task_id": None,
            "requires_confirmation": True,
        }

    if tool == "scrapy":
        from app.tools.scraper import crawl_manager, SCRAPY_AVAILABLE
        if not SCRAPY_AVAILABLE:
            logger.info("scrapy detected but not available — skipping suggestion")
            return {"requires_confirmation": False, "pending_tool": None}
        import re
        url_match = re.search(r'https?://\S+|www\.\S+', state["message"])
        url = url_match.group(0) if url_match else state["message"]
        task = crawl_manager.create_task(url=url, description=state["message"])
        return {
            "tool_task_id": task.task_id,
            "requires_confirmation": True,
        }

    # Unknown tool — skip
    return {"requires_confirmation": False}
