"""ResearchAgent — multi-step research with parallel fan-out searches.

Sub-graph flow:
    plan_research → fan_out_searches → collect → synthesize → evaluate_quality
                                                                    ↓ (quality < 0.6)
                                                              synthesize (retry once)
                                                                    ↓ (quality >= 0.6 OR retried)
                                                                   END
"""

import json
import logging
import re

from langgraph.graph import StateGraph, END

from app.orchestration.agents.research_state import ResearchState
from app.llm.base import LLMRequest

# Import Send with fallback
try:
    from langgraph.types import Send
except ImportError:
    try:
        from langgraph.constants import Send
    except ImportError:
        Send = None

logger = logging.getLogger(__name__)


def _get_clients():
    """Lazy import to avoid circular dependencies."""
    from app.orchestration.llm_node import _CLIENTS
    return _CLIENTS


# ── Nodes ──

async def plan_research(state: ResearchState) -> dict:
    """Break the research question into 2-4 search angles."""
    clients = _get_clients()
    client = clients["kimi-instant"]
    prompt = (
        "Break this research question into 2-4 specific search angles. "
        f'Return ONLY a JSON array of strings, nothing else: {state["message"]}'
    )
    try:
        response = await client.generate(LLMRequest(message=prompt))
        # Strip markdown fences if present
        text = response.content.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
        angles = json.loads(text)
        if not isinstance(angles, list) or not angles:
            angles = [state["message"]]
        # Cap at 4 angles
        angles = angles[:4]
        logger.info(f"plan_research: {len(angles)} search angles generated")
        return {
            "search_angles": angles,
            "input_tokens": response.input_tokens,
            "output_tokens": response.output_tokens,
        }
    except Exception as e:
        logger.warning(f"plan_research failed: {e}, using original message as single angle")
        return {"search_angles": [state["message"]]}


async def search_single_angle(state: ResearchState) -> dict:
    """Execute a single search angle via Gemini Flash (Google Search grounding)."""
    clients = _get_clients()
    client = clients["gemini-flash"]
    angle = state.get("current_angle", state["message"])
    try:
        if not client.is_configured():
            raise RuntimeError("gemini-flash not configured")
        response = await client.generate(LLMRequest(message=angle))
        logger.info(f"search_single_angle: completed for '{angle[:60]}'")
        return {
            "search_results": [f"[Search: {angle}]\n{response.content}"],
            "input_tokens": response.input_tokens,
            "output_tokens": response.output_tokens,
        }
    except Exception as e:
        logger.warning(f"search_single_angle failed for '{angle[:50]}': {e}")
        return {"search_results": [f"[Search: {angle}]\nSearch failed: {e}"]}


async def sequential_search(state: ResearchState) -> dict:
    """Fallback: run searches sequentially if Send() is not available."""
    results = []
    total_in = 0
    total_out = 0
    for angle in state.get("search_angles", []):
        sub_state = {**state, "current_angle": angle, "search_results": []}
        r = await search_single_angle(sub_state)
        results.extend(r.get("search_results", []))
        total_in += r.get("input_tokens", 0)
        total_out += r.get("output_tokens", 0)
    return {
        "search_results": results,
        "input_tokens": total_in,
        "output_tokens": total_out,
    }


async def synthesize(state: ResearchState) -> dict:
    """Synthesize all search results into a comprehensive report."""
    clients = _get_clients()
    # Q21: Use kimi-thinking for synthesis (cheaper, no wasted search call)
    search_text = "\n\n---\n\n".join(state.get("search_results", []))
    if "```" in search_text:
        client = clients.get("claude-code") or clients.get("kimi-thinking") or clients["kimi-instant"]
    else:
        client = clients.get("kimi-thinking") or clients["kimi-instant"]
    prompt = (
        "Synthesize these research findings into a clear, comprehensive report "
        "with key findings, sources cited, and conclusions. "
        "Include source URLs from search results in the final report.\n\n"
        f"{search_text}"
    )
    try:
        response = await client.generate(LLMRequest(message=prompt))
        logger.info("synthesize: report generated")
        return {
            "report": response.content,
            "input_tokens": response.input_tokens,
            "output_tokens": response.output_tokens,
        }
    except Exception as e:
        logger.warning(f"synthesize failed: {e}, returning raw results")
        return {"report": f"Research Results (synthesis unavailable):\n\n{search_text}"}


async def evaluate_quality(state: ResearchState) -> dict:
    """Score the report quality 0.0-1.0. Retry synthesize if below threshold."""
    clients = _get_clients()
    client = clients["kimi-instant"]
    report_preview = state.get("report", "")[:2000]
    prompt = (
        "Rate this research report quality from 0.0 to 1.0. Consider completeness, "
        f"accuracy, and clarity. Return ONLY a decimal number: {report_preview}"
    )
    try:
        response = await client.generate(LLMRequest(message=prompt))
        raw = re.sub(r'[^0-9.]', '', response.content.strip()[:20])
        score = float(raw) if raw else 0.7
        score = max(0.0, min(1.0, score))
        logger.info(f"evaluate_quality: score={score}, retry_count={state.get('retry_count', 0)}")
        return {
            "quality_score": score,
            "retry_count": state.get("retry_count", 0) + 1,
            "input_tokens": response.input_tokens,
            "output_tokens": response.output_tokens,
        }
    except Exception as e:
        logger.warning(f"evaluate_quality failed: {e}, defaulting to 0.7")
        return {
            "quality_score": 0.7,
            "retry_count": state.get("retry_count", 0) + 1,
        }


# ── Conditional edges ──

def _fan_out_searches(state: ResearchState):
    """Fan out to parallel searches via Send(), or fall back to sequential."""
    angles = state.get("search_angles", [])
    if not angles or Send is None:
        return "sequential_search"
    return [
        Send("search_single_angle", {
            "message": state["message"],
            "search_angles": state["search_angles"],
            "current_angle": angle,
            "search_results": [],
            "report": "",
            "quality_score": 0.0,
            "retry_count": state.get("retry_count", 0),
            "input_tokens": 0,
            "output_tokens": 0,
        })
        for angle in angles
    ]


def _check_quality(state: ResearchState) -> str:
    """Loop back to synthesize if quality is below threshold (max 1 retry)."""
    if state.get("quality_score", 0) < 0.6 and state.get("retry_count", 0) <= 1:
        logger.info("evaluate_quality: below threshold, retrying synthesize")
        return "retry"
    return "done"


# ── Build and compile ──

def _build_research_graph():
    graph = StateGraph(ResearchState)

    graph.add_node("plan_research", plan_research)
    graph.add_node("search_single_angle", search_single_angle)
    graph.add_node("sequential_search", sequential_search)
    graph.add_node("synthesize", synthesize)
    graph.add_node("evaluate_quality", evaluate_quality)

    graph.set_entry_point("plan_research")

    graph.add_conditional_edges("plan_research", _fan_out_searches, {
        "sequential_search": "sequential_search",
    })
    graph.add_edge("search_single_angle", "synthesize")
    graph.add_edge("sequential_search", "synthesize")
    graph.add_edge("synthesize", "evaluate_quality")
    graph.add_conditional_edges("evaluate_quality", _check_quality, {
        "retry": "synthesize",
        "done": END,
    })

    return graph


research_graph = _build_research_graph().compile()
