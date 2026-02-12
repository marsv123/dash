"""AnalystAgent — multi-perspective analysis with self-critique.

Sub-graph flow:
    gather_perspectives → analyze_perspectives → draft_report → self_critique → finalize
                                                                       ↓ (critique has issues AND retry < 1)
                                                                 draft_report (retry with feedback)
                                                                       ↓ (critique OK OR retried)
                                                                      END
"""

import json
import logging

from langgraph.graph import StateGraph, END

from app.orchestration.agents.analyst_state import AnalystState
from app.llm.base import LLMRequest

logger = logging.getLogger(__name__)


def _get_clients():
    from app.orchestration.llm_node import _CLIENTS
    return _CLIENTS


# ── Nodes ──

async def gather_perspectives(state: AnalystState) -> dict:
    """Identify 3-4 distinct perspectives on the topic."""
    clients = _get_clients()
    client = clients["kimi-thinking"]
    prompt = (
        "Identify 3-4 distinct perspectives or angles for analyzing this question. "
        "Return ONLY a JSON array of strings, each being a perspective to explore:\n\n"
        f"{state['message']}"
    )
    try:
        response = await client.generate(LLMRequest(message=prompt))
        text = response.content.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
        perspectives = json.loads(text)
        if not isinstance(perspectives, list) or not perspectives:
            perspectives = [state["message"]]
        perspectives = perspectives[:4]
        logger.info(f"gather_perspectives: {len(perspectives)} perspectives identified")
        return {
            "perspectives": perspectives,
            "input_tokens": response.input_tokens,
            "output_tokens": response.output_tokens,
        }
    except Exception as e:
        logger.warning(f"gather_perspectives failed: {e}")
        return {"perspectives": [state["message"]]}


async def search_perspectives(state) -> dict:
    """Q8: Enrich perspectives with current web data via Gemini."""
    clients = _get_clients()
    client = clients.get("gemini-flash")
    if not client or not client.is_configured():
        logger.info("search_perspectives: gemini-flash not configured, skipping")
        return {}

    perspectives = state.get("perspectives", [])
    if not perspectives:
        return {}

    import asyncio
    total_in = 0
    total_out = 0

    async def _search_one(perspective: str) -> str:
        nonlocal total_in, total_out
        try:
            response = await asyncio.wait_for(
                client.generate(LLMRequest(
                    message=f"Search for current, factual information about: {perspective}",
                    system_prompt="Provide factual data with sources. Be concise and cite URLs.",
                )),
                timeout=30.0,
            )
            total_in += response.input_tokens
            total_out += response.output_tokens
            return f"[{perspective}]\n{response.content}"
        except Exception as e:
            logger.warning(f"search_perspectives: failed for '{perspective[:50]}': {e}")
            return ""

    tasks = [_search_one(p) for p in perspectives[:4]]
    results = await asyncio.gather(*tasks)
    search_results = [r for r in results if r]

    if search_results:
        search_context = "\n\n---\n\n".join(search_results)
        return {
            "analysis": f"**Web Research Context:**\n{search_context}",
            "input_tokens": total_in,
            "output_tokens": total_out,
        }
    return {}


async def analyze_perspectives(state: AnalystState) -> dict:
    """Analyze each perspective in depth."""
    clients = _get_clients()
    client = clients["kimi-thinking"]
    formatted = "\n".join(
        f"{i+1}. {p}" for i, p in enumerate(state.get("perspectives", []))
    )
    existing_context = state.get("analysis", "")
    context_section = f"\n\nResearch context:\n{existing_context}" if existing_context else ""
    prompt = (
        "For each perspective below, provide a detailed analysis with evidence "
        "and reasoning:\n\n"
        f"Question: {state['message']}\n"
        f"Perspectives:\n{formatted}{context_section}\n\n"
        "Provide a structured analysis."
    )
    try:
        response = await client.generate(LLMRequest(message=prompt))
        logger.info("analyze_perspectives: complete")
        return {
            "analysis": response.content,
            "input_tokens": state.get("input_tokens", 0) + response.input_tokens,
            "output_tokens": state.get("output_tokens", 0) + response.output_tokens,
        }
    except Exception as e:
        logger.warning(f"analyze_perspectives failed: {e}")
        return {"analysis": f"Analysis unavailable: {e}"}


async def draft_report(state: AnalystState) -> dict:
    """Write a comprehensive analytical report."""
    clients = _get_clients()
    client = clients.get("claude-code")
    if not client or not client.is_configured():
        client = clients["kimi-thinking"]

    prompt = (
        "Write a clear, well-structured analytical report based on this "
        "multi-perspective analysis:\n\n"
        f"Original question: {state['message']}\n"
        f"Analysis: {state.get('analysis', '')}\n\n"
        "Include: Executive summary, key findings per perspective, "
        "comparative assessment, and conclusion with recommendation."
    )
    # If retrying, append critique feedback
    if state.get("retry_count", 0) > 0 and state.get("critique"):
        prompt += f"\n\nPrevious draft was critiqued: {state['critique']}. Address these issues."

    try:
        response = await client.generate(LLMRequest(message=prompt))
        logger.info(f"draft_report: complete (retry={state.get('retry_count', 0)})")
        return {
            "report": response.content,
            "input_tokens": state.get("input_tokens", 0) + response.input_tokens,
            "output_tokens": state.get("output_tokens", 0) + response.output_tokens,
        }
    except Exception as e:
        logger.warning(f"draft_report failed: {e}")
        return {"report": f"Report generation failed: {e}\n\nRaw analysis:\n{state.get('analysis', '')}"}


async def self_critique(state: AnalystState) -> dict:
    """Critique the draft report — the debate node."""
    clients = _get_clients()
    client = clients.get("kimi-thinking") or clients["kimi-instant"]
    report_preview = state.get("report", "")[:2000]
    prompt = (
        "Critique this analytical report. Identify: 1) Missing perspectives "
        "2) Weak arguments 3) Unsupported claims 4) Logical gaps. "
        'Return a JSON object: {"passed": true/false, "issues": "..."}. '
        "Set passed=true ONLY if the report is comprehensive and well-reasoned.\n\n"
        f"{report_preview}"
    )
    try:
        response = await client.generate(LLMRequest(message=prompt))
        text = response.content.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
        result = json.loads(text)
        passed = result.get("passed", False)
        issues = result.get("issues", "")
        logger.info(f"self_critique: passed={passed}, retry_count={state.get('retry_count', 0)}")
        return {
            "critique": issues,
            "critique_passed": passed,
            "retry_count": state.get("retry_count", 0) + 1,
            "input_tokens": state.get("input_tokens", 0) + response.input_tokens,
            "output_tokens": state.get("output_tokens", 0) + response.output_tokens,
        }
    except Exception as e:
        logger.warning(f"self_critique failed: {e}, defaulting to not passed (safe)")
        return {
            "critique": str(e),
            "critique_passed": False,
            "retry_count": state.get("retry_count", 0) + 1,
        }


async def finalize(state: AnalystState) -> dict:
    """Finalize the report."""
    report = state.get("report", "")
    if not state.get("critique_passed", False) and report:
        report = "Note: This analysis may have limitations.\n\n" + report
    logger.info("finalize: report ready")
    return {"report": report}


# ── Conditional edges ──

def _after_critique(state: AnalystState) -> str:
    if state.get("critique_passed", False):
        return "finalize"
    if state.get("retry_count", 0) <= 1:
        return "retry"
    return "finalize"


# ── Build and compile ──

def _build_analyst_graph():
    graph = StateGraph(AnalystState)

    graph.add_node("gather_perspectives", gather_perspectives)
    graph.add_node("analyze_perspectives", analyze_perspectives)
    graph.add_node("draft_report", draft_report)
    graph.add_node("self_critique", self_critique)
    graph.add_node("finalize", finalize)

    graph.set_entry_point("gather_perspectives")

    graph.add_node("search_perspectives", search_perspectives)
    graph.add_edge("gather_perspectives", "search_perspectives")
    graph.add_edge("search_perspectives", "analyze_perspectives")
    graph.add_edge("analyze_perspectives", "draft_report")
    graph.add_edge("draft_report", "self_critique")
    graph.add_conditional_edges("self_critique", _after_critique, {
        "retry": "draft_report",
        "finalize": "finalize",
    })
    graph.add_edge("finalize", END)

    return graph


analyst_graph = _build_analyst_graph().compile()
