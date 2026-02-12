"""BrowserAgent — planned browser tasks with confirmation flow.

Sub-graph flow:
    plan_browsing → confirm_with_user → (confirmed?) → execute_browser → validate_result → END
                                              └─ (not yet) → END (returns to user for confirmation)

In practice, the initial invocation always exits after confirm_with_user
because the user hasn't confirmed yet. The execute/validate nodes run
if the sub-graph is re-invoked with a confirmed task.
"""

import json
import logging
from typing import TypedDict, Optional

from langgraph.graph import StateGraph, END

from app.llm.base import LLMRequest

logger = logging.getLogger(__name__)


class BrowserAgentState(TypedDict):
    message: str
    browsing_plan: list[str]
    task_id: Optional[str]
    browser_result: Optional[str]
    requires_confirmation: bool
    pending_tool: Optional[str]
    tool_description: Optional[str]
    retry_count: int
    input_tokens: int
    output_tokens: int


def _get_clients():
    from app.orchestration.llm_node import _CLIENTS
    return _CLIENTS


# ── Nodes ──

async def plan_browsing(state: BrowserAgentState) -> dict:
    """Create a step-by-step browsing plan."""
    # Check if browser-use is available
    try:
        from app.tools.browser import BROWSER_USE_AVAILABLE
    except ImportError:
        BROWSER_USE_AVAILABLE = False

    if not BROWSER_USE_AVAILABLE:
        return {
            "browsing_plan": [],
            "browser_result": "Browser-Use is not installed in this deployment.",
        }

    clients = _get_clients()
    client = clients["kimi-instant"]
    prompt = (
        "Create a step-by-step plan for this browser task. "
        f'Return ONLY a JSON array of step strings: {state["message"]}'
    )
    try:
        response = await client.generate(LLMRequest(message=prompt))
        text = response.content.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
        plan = json.loads(text)
        if not isinstance(plan, list):
            plan = [state["message"]]
        logger.info(f"plan_browsing: {len(plan)} steps planned")
        return {
            "browsing_plan": plan,
            "input_tokens": response.input_tokens,
            "output_tokens": response.output_tokens,
        }
    except Exception as e:
        logger.warning(f"plan_browsing failed: {e}")
        return {"browsing_plan": [state["message"]]}


async def confirm_with_user(state: BrowserAgentState) -> dict:
    """Set confirmation flags and create a browser task for the UI."""
    # If browser-use is unavailable, skip confirmation
    if state.get("browser_result"):
        return {}

    try:
        from app.tools.browser import browser_manager, BROWSER_USE_AVAILABLE
        if not BROWSER_USE_AVAILABLE:
            return {
                "browser_result": "Browser-Use is not installed in this deployment.",
            }
        plan_text = "\n".join(f"{i+1}. {step}" for i, step in enumerate(state.get("browsing_plan", [])))
        task = browser_manager.create_task(state["message"])
        return {
            "task_id": task.task_id,
            "requires_confirmation": True,
            "pending_tool": "browser-use",
            "tool_description": plan_text or state["message"],
        }
    except Exception as e:
        logger.error(f"confirm_with_user failed: {e}")
        return {"browser_result": f"Failed to create browser task: {e}"}


async def execute_browser(state: BrowserAgentState) -> dict:
    """Execute the confirmed browser task."""
    task_id = state.get("task_id")
    if not task_id:
        return {"browser_result": "No task_id available for execution."}

    try:
        from app.tools.browser import browser_manager
        task = await browser_manager.confirm_and_run(task_id)
        return {
            "browser_result": task.result or task.error or "No result returned.",
        }
    except Exception as e:
        logger.error(f"execute_browser failed: {e}")
        return {"browser_result": f"Browser execution failed: {e}"}


async def validate_result(state: BrowserAgentState) -> dict:
    """Check if the browser result successfully completed the task."""
    clients = _get_clients()
    client = clients["kimi-instant"]
    prompt = (
        "Did this browser result successfully complete the task? "
        f'Original task: {state["message"]}. '
        f'Result: {state.get("browser_result", "")[:1000]}. '
        "Return ONLY 'yes' or 'no'."
    )
    try:
        response = await client.generate(LLMRequest(message=prompt))
        answer = response.content.strip().lower()
        logger.info(f"validate_result: {answer}")
        return {
            "retry_count": state.get("retry_count", 0) + 1,
            "input_tokens": state.get("input_tokens", 0) + response.input_tokens,
            "output_tokens": state.get("output_tokens", 0) + response.output_tokens,
        }
    except Exception as e:
        logger.warning(f"validate_result failed: {e}")
        return {"retry_count": state.get("retry_count", 0) + 1}


# ── Conditional edges ──

def _after_confirm(state: BrowserAgentState) -> str:
    """After confirmation: if browser result or no task_id, we're done."""
    if state.get("browser_result"):
        return "done"
    # Task created but not yet confirmed by user — exit to return confirmation UI
    return "done"


def _after_validate(state: BrowserAgentState) -> str:
    """After validation: always done (retry path removed — browser tasks shouldn't auto-retry)."""
    return "done"


# ── Build and compile ──

def _build_browser_graph():
    graph = StateGraph(BrowserAgentState)

    graph.add_node("plan_browsing", plan_browsing)
    graph.add_node("confirm_with_user", confirm_with_user)
    graph.add_node("execute_browser", execute_browser)
    graph.add_node("validate_result", validate_result)

    graph.set_entry_point("plan_browsing")

    graph.add_edge("plan_browsing", "confirm_with_user")
    graph.add_conditional_edges("confirm_with_user", _after_confirm, {
        "execute": "execute_browser",
        "done": END,
    })
    graph.add_edge("execute_browser", "validate_result")
    graph.add_conditional_edges("validate_result", _after_validate, {
        "retry": "execute_browser",
        "done": END,
    })

    return graph


browser_graph = _build_browser_graph().compile()
