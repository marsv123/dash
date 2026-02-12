"""CoderAgent — multi-step coding with optional Aider integration.

Sub-graph flow:
    analyze_request → plan_implementation → confirm_with_user → execute_code → evaluate_result
                                                                                     ↓ (eval failed AND retry < 1)
                                                                               execute_code (retry)
                                                                                     ↓ (eval OK OR retried)
                                                                                    END
"""

import json
import logging
from typing import Optional

from langgraph.graph import StateGraph, END

from app.orchestration.agents.coder_state import CoderState
from app.llm.base import LLMRequest

logger = logging.getLogger(__name__)


def _get_clients():
    from app.orchestration.llm_node import _CLIENTS
    return _CLIENTS


# ── Nodes ──

async def analyze_request(state: CoderState) -> dict:
    """Analyze the coding request to understand what needs to be done."""
    clients = _get_clients()
    client = clients.get("claude-code")
    if not client or not client.is_configured():
        client = clients["kimi-thinking"]

    prompt = (
        "Analyze this coding request. Identify: 1) What needs to be built/changed "
        "2) Key technical decisions 3) Potential risks. Be concise:\n\n"
        f"{state['message']}"
    )
    try:
        response = await client.generate(LLMRequest(message=prompt))
        logger.info("analyze_request: complete")
        return {
            "analysis": response.content,
            "input_tokens": response.input_tokens,
            "output_tokens": response.output_tokens,
        }
    except Exception as e:
        logger.warning(f"analyze_request failed: {e}")
        return {"analysis": f"Analysis unavailable: {e}. Proceeding with original request."}


async def plan_implementation(state: CoderState) -> dict:
    """Create a step-by-step implementation plan."""
    clients = _get_clients()
    client = clients["kimi-instant"]
    prompt = (
        "Based on this analysis, create a numbered implementation plan (max 5 steps). "
        "Return ONLY a JSON array of step strings:\n\n"
        f"{state.get('analysis', state['message'])}"
    )
    try:
        response = await client.generate(LLMRequest(message=prompt))
        text = response.content.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
        plan = json.loads(text)
        if not isinstance(plan, list):
            plan = [state["message"]]
        plan = plan[:5]
        logger.info(f"plan_implementation: {len(plan)} steps planned")
        return {
            "implementation_plan": plan,
            "input_tokens": state.get("input_tokens", 0) + response.input_tokens,
            "output_tokens": state.get("output_tokens", 0) + response.output_tokens,
        }
    except Exception as e:
        logger.warning(f"plan_implementation failed: {e}")
        return {"implementation_plan": [state["message"]]}


async def confirm_with_user(state: CoderState) -> dict:
    """Check if Aider is available and set confirmation flags."""
    try:
        from app.tools.aider import AIDER_AVAILABLE, GIT_REPO_EXISTS
    except ImportError:
        AIDER_AVAILABLE = False
        GIT_REPO_EXISTS = False

    if AIDER_AVAILABLE and GIT_REPO_EXISTS:
        plan_text = "\n".join(
            f"{i+1}. {step}" for i, step in enumerate(state.get("implementation_plan", []))
        )
        logger.info("confirm_with_user: Aider available, requesting confirmation")
        return {
            "requires_confirmation": True,
            "pending_tool": "aider",
            "tool_description": plan_text or state["message"],
        }

    # Aider not available — proceed directly to execute_code via direct LLM
    logger.info("confirm_with_user: Aider not available, will use direct LLM")
    return {"requires_confirmation": False, "used_aider": False}


async def execute_code(state: CoderState) -> dict:
    """Generate code via direct LLM. Aider is offered as a tool suggestion separately."""
    message = state["message"]

    # Append feedback from previous evaluation if retrying
    if state.get("retry_count", 0) > 0 and state.get("evaluation"):
        message = f"{message}\n\nPrevious attempt feedback: {state['evaluation']}"

    clients = _get_clients()
    client = clients.get("claude-code")
    if not client or not client.is_configured():
        client = clients["kimi-thinking"]

    plan_text = "\n".join(
        f"{i+1}. {step}" for i, step in enumerate(state.get("implementation_plan", []))
    )
    prompt = (
        "Implement the following based on this plan:\n\n"
        f"Request: {message}\n"
        f"Plan:\n{plan_text}\n\n"
        "Write clean, well-structured code with comments."
    )
    try:
        response = await client.generate(LLMRequest(message=prompt))
        logger.info("execute_code: direct LLM complete")
        return {
            "code_result": response.content,
            "used_aider": False,
            "input_tokens": state.get("input_tokens", 0) + response.input_tokens,
            "output_tokens": state.get("output_tokens", 0) + response.output_tokens,
            "retry_count": state.get("retry_count", 0),
        }
    except Exception as e:
        logger.error(f"execute_code: LLM failed: {e}")
        return {
            "code_result": f"Code generation failed: {e}",
            "used_aider": False,
            "retry_count": state.get("retry_count", 0),
        }


async def evaluate_result(state: CoderState) -> dict:
    """Evaluate the code result quality."""
    clients = _get_clients()
    client = clients.get("kimi-thinking") or clients["kimi-instant"]
    code_preview = (state.get("code_result") or "")[:2000]
    prompt = (
        "Evaluate this code result. Is it complete and correct? "
        f"Original request: {state['message']}. "
        f"Result: {code_preview}. "
        'Return a JSON object: {"passed": true/false, "feedback": "..."}'
    )
    try:
        response = await client.generate(LLMRequest(message=prompt))
        text = response.content.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
        result = json.loads(text)
        passed = result.get("passed", False)
        feedback = result.get("feedback", "")
        logger.info(f"evaluate_result: passed={passed}, retry_count={state.get('retry_count', 0)}")
        return {
            "evaluation": feedback,
            "evaluation_passed": passed,
            "retry_count": state.get("retry_count", 0) + 1,
            "input_tokens": state.get("input_tokens", 0) + response.input_tokens,
            "output_tokens": state.get("output_tokens", 0) + response.output_tokens,
        }
    except Exception as e:
        logger.warning(f"evaluate_result failed: {e}, defaulting to not passed (safe)")
        return {
            "evaluation": str(e),
            "evaluation_passed": False,
            "retry_count": state.get("retry_count", 0) + 1,
        }


# ── Conditional edges ──

def _after_confirm(state: CoderState) -> str:
    # Always proceed to execute_code to generate code via LLM.
    # Aider availability is recorded as tool_suggestions metadata but
    # doesn't block code generation.
    if state.get("code_result"):
        return "done"
    return "execute"


def _after_evaluate(state: CoderState) -> str:
    if state.get("evaluation_passed", False):
        return "done"
    if state.get("retry_count", 0) <= 1:
        return "retry"
    return "done"


# ── Build and compile ──

def _build_coder_graph():
    graph = StateGraph(CoderState)

    graph.add_node("analyze_request", analyze_request)
    graph.add_node("plan_implementation", plan_implementation)
    graph.add_node("confirm_with_user", confirm_with_user)
    graph.add_node("execute_code", execute_code)
    graph.add_node("evaluate_result", evaluate_result)

    graph.set_entry_point("analyze_request")

    graph.add_edge("analyze_request", "plan_implementation")
    graph.add_edge("plan_implementation", "confirm_with_user")
    graph.add_conditional_edges("confirm_with_user", _after_confirm, {
        "execute": "execute_code",
        "done": END,
    })
    graph.add_edge("execute_code", "evaluate_result")
    graph.add_conditional_edges("evaluate_result", _after_evaluate, {
        "retry": "execute_code",
        "done": END,
    })

    return graph


coder_graph = _build_coder_graph().compile()
