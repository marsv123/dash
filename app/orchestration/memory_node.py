"""Memory Storage Node — stores the conversation exchange after response generation."""

import logging
from app.orchestration.state import DASHState

logger = logging.getLogger(__name__)


async def memory_node(state: DASHState) -> dict:
    """Store the conversation exchange in memory."""
    from app.memory.mem0_manager import memory_manager

    try:
        await memory_manager.add(
            state["message"],
            state.get("response_content", ""),
            user_id=state.get("user_id", "dash_user"),
        )
    except Exception as e:
        logger.warning(f"Failed to store memory: {e}")

    return {}  # no state changes
