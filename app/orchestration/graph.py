"""DASH LangGraph Orchestration — the main execution graph.

Supervisor architecture:
    route → [agent_delegate?]
               ├── "swarm"    → swarm_node     → verify → store_memory → END
               ├── "research" → research_agent → verify → store_memory → END
               ├── "browser"  → browser_agent  → verify → store_memory → END
               ├── "coder"    → coder_agent    → verify → store_memory → END
               ├── "analyst"  → analyst_agent  → verify → store_memory → END
               ├── "tool"     → confirm_tool   → generate → verify → store_memory → END
               └── "plan"     → plan_and_execute → verify → store_memory → END
"""

import logging
from pathlib import Path
from typing import Optional

from langgraph.graph import StateGraph, END

from app.orchestration.state import DASHState
from app.orchestration.router import route_node
from app.orchestration.llm_node import llm_node
from app.orchestration.tool_node import tool_confirmation_node
from app.orchestration.memory_node import memory_node

logger = logging.getLogger(__name__)

CHECKPOINT_DB = "/data/langgraph_checkpoints.db"


# ── Shared context enrichment helper ──

def _enrich_with_context(message: str, state: DASHState) -> str:
    """Build context-enriched message from conversation history and file context.

    Used by agent wrapper nodes and swarm to provide follow-up context
    when the current message is short (likely a follow-up question).
    """
    query = message
    if state.get("file_context"):
        query = f"{state['file_context']}\n\n{query}"
    history = state.get("conversation_history", [])
    if history and len(message) < 200:
        recent = history[-6:]  # last 3 exchanges
        context_parts = [
            f"{m.get('role', '')}: {m.get('content', '')[:500]}"
            for m in recent
            if m.get('role') in ('user', 'assistant')
        ]
        if context_parts:
            query = (
                "Conversation context:\n"
                + "\n".join(context_parts)
                + f"\n\nCurrent question: {message}"
            )
    return query


# ── Agent wrapper nodes ──

async def research_agent_node(state: DASHState) -> dict:
    """Wrapper: invoke the ResearchAgent sub-graph and map results back to DASHState."""
    from app.orchestration.agents.research_agent import research_graph

    message = _enrich_with_context(state["message"], state)

    logger.info("research_agent: starting sub-graph")
    result = await research_graph.ainvoke({
        "message": message,
        "search_angles": [],
        "current_angle": "",
        "search_results": [],
        "report": "",
        "quality_score": 0.0,
        "retry_count": 0,
        "input_tokens": 0,
        "output_tokens": 0,
    })
    logger.info(
        f"research_agent: complete, quality={result.get('quality_score', 0):.2f}, "
        f"tokens={result.get('input_tokens', 0)}+{result.get('output_tokens', 0)}"
    )
    return {
        "response_content": result.get("report", ""),
        "response_model": "research-agent",
        "response_mode": "research",
        "input_tokens": result.get("input_tokens", 0),
        "output_tokens": result.get("output_tokens", 0),
    }


async def browser_agent_node(state: DASHState) -> dict:
    """Wrapper: invoke the BrowserAgent sub-graph and map results back to DASHState."""
    from app.orchestration.agents.browser_agent import browser_graph

    logger.info("browser_agent: starting sub-graph")
    result = await browser_graph.ainvoke({
        "message": state["message"],
        "browsing_plan": [],
        "task_id": None,
        "browser_result": None,
        "requires_confirmation": False,
        "pending_tool": None,
        "tool_description": None,
        "retry_count": 0,
        "input_tokens": 0,
        "output_tokens": 0,
    })
    logger.info("browser_agent: complete")

    # If the browser agent set confirmation flags, pass them through
    if result.get("requires_confirmation"):
        return {
            "response_content": result.get("browser_result") or "",
            "response_model": "browser-agent",
            "response_mode": "browser",
            "input_tokens": result.get("input_tokens", 0),
            "output_tokens": result.get("output_tokens", 0),
            "requires_confirmation": True,
            "pending_tool": result.get("pending_tool"),
            "tool_task_id": result.get("task_id"),
            "tool_description": result.get("tool_description"),
        }

    return {
        "response_content": result.get("browser_result") or "",
        "response_model": "browser-agent",
        "response_mode": "browser",
        "input_tokens": result.get("input_tokens", 0),
        "output_tokens": result.get("output_tokens", 0),
    }


async def coder_agent_node(state: DASHState) -> dict:
    """Wrapper: invoke the CoderAgent sub-graph and map results back to DASHState."""
    from app.orchestration.agents.coder_agent import coder_graph

    message = _enrich_with_context(state["message"], state)

    logger.info("coder_agent: starting sub-graph")
    result = await coder_graph.ainvoke({
        "message": message,
        "analysis": "",
        "implementation_plan": [],
        "requires_confirmation": False,
        "pending_tool": None,
        "tool_description": None,
        "code_result": None,
        "evaluation": "",
        "evaluation_passed": False,
        "retry_count": 0,
        "used_aider": False,
        "input_tokens": 0,
        "output_tokens": 0,
    })
    logger.info(f"coder_agent: complete, eval_passed={result.get('evaluation_passed')}")

    # If coder agent needs confirmation (Aider available), pass flags through
    if result.get("requires_confirmation"):
        return {
            "response_content": result.get("code_result") or "",
            "response_model": "coder-agent",
            "response_mode": "coding",
            "input_tokens": result.get("input_tokens", 0),
            "output_tokens": result.get("output_tokens", 0),
            "requires_confirmation": True,
            "pending_tool": result.get("pending_tool"),
            "tool_description": result.get("tool_description"),
        }

    return {
        "response_content": result.get("code_result") or "",
        "response_model": "coder-agent",
        "response_mode": "coding",
        "input_tokens": result.get("input_tokens", 0),
        "output_tokens": result.get("output_tokens", 0),
    }


async def analyst_agent_node(state: DASHState) -> dict:
    """Wrapper: invoke the AnalystAgent sub-graph and map results back to DASHState."""
    from app.orchestration.agents.analyst_agent import analyst_graph

    message = _enrich_with_context(state["message"], state)

    logger.info("analyst_agent: starting sub-graph")
    result = await analyst_graph.ainvoke({
        "message": message,
        "perspectives": [],
        "analysis": "",
        "report": "",
        "critique": "",
        "critique_passed": False,
        "retry_count": 0,
        "input_tokens": 0,
        "output_tokens": 0,
    })
    logger.info(f"analyst_agent: complete, critique_passed={result.get('critique_passed')}")
    return {
        "response_content": result.get("report", ""),
        "response_model": "analyst-agent",
        "response_mode": "analysis",
        "input_tokens": result.get("input_tokens", 0),
        "output_tokens": result.get("output_tokens", 0),
    }


async def swarm_node(state: DASHState) -> dict:
    """Execute the agent swarm for complex multi-perspective research."""
    from app.orchestration.swarm.executor import execute_swarm

    task_analysis = state.get("task_analysis") or {}
    complexity_str = task_analysis.get("complexity", "moderate")
    complexity_int = {"simple": 3, "moderate": 5, "complex": 8}.get(complexity_str, 5)

    needs_search = task_analysis.get("needs_current_info", False)
    needs_x = task_analysis.get("needs_x_twitter", False)
    needs_code = task_analysis.get("needs_code", False)

    query = _enrich_with_context(state["message"], state)

    logger.info(f"swarm_node: starting swarm, complexity={complexity_int}, search={needs_search}, x={needs_x}, code={needs_code}")

    result = await execute_swarm(
        query=query,
        complexity=complexity_int,
        needs_search=needs_search,
        needs_x=needs_x,
        needs_code=needs_code,
    )

    logger.info(
        f"swarm_node: complete, agents={result.agent_count}, "
        f"conflicts={result.conflicts_found}, consensus={result.consensus_score:.2f}, "
        f"cost=${result.swarm_cost:.4f}, time={result.execution_time:.1f}s"
    )

    return {
        "response_content": result.content,
        "response_model": result.model,
        "response_mode": result.mode,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "swarm_agent_count": result.agent_count,
        "swarm_conflicts": result.conflicts_found,
        "swarm_consensus": result.consensus_score,
        "swarm_agents_detail": result.agents_detail,
        "swarm_cost": result.swarm_cost,
    }


async def self_improve_node(state: DASHState) -> dict:
    """Execute self-improvement pipeline."""
    from app.tools.self_improve import self_improve, get_improvement_status, rollback_last
    from app.orchestration.llm_node import _CLIENTS

    message = state["message"]
    msg_lower = message.lower().strip()

    if msg_lower == "status":
        status = await get_improvement_status()
        return {
            "response_content": status,
            "response_model": "system",
            "response_mode": "self-improve",
            "input_tokens": 0,
            "output_tokens": 0,
        }

    if msg_lower == "rollback":
        result = await rollback_last()
        return {
            "response_content": result,
            "response_model": "system",
            "response_mode": "self-improve",
            "input_tokens": 0,
            "output_tokens": 0,
        }

    # Use Claude for planning (best at code), fall back to kimi-thinking
    client = _CLIENTS.get("claude-code")
    if not client or not client.is_configured():
        client = _CLIENTS.get("kimi-thinking")
    if not client or not client.is_configured():
        return {
            "response_content": "Self-improvement requires Claude or Kimi to be configured.",
            "response_model": "system",
            "response_mode": "self-improve",
            "input_tokens": 0,
            "output_tokens": 0,
        }

    result = await self_improve(instruction=message, llm_client=client)

    if result.success:
        content = (
            f"\u2705 **Self-improvement applied!**\n\n"
            f"**Change:** {result.description}\n"
            f"**Files:** {', '.join(result.files_changed)}\n"
            f"**Commit:** `{result.git_commit}`\n\n"
            f"DASH has reloaded with the new code. The change is live.\n\n"
            f"To undo: `/improve rollback`"
        )
    else:
        content = (
            f"\u274c **Self-improvement failed**\n\n"
            f"**Attempted:** {result.description}\n"
            f"**Error:** {result.error}\n\n"
            f"No changes were applied (auto-rolled back)."
        )

    return {
        "response_content": content,
        "response_model": "self-improve",
        "response_mode": "self-improve",
        "input_tokens": 0,
        "output_tokens": 0,
    }


async def verify_node(state: DASHState) -> dict:
    """Post-response verification with task-specific criteria.

    Replaces the old self_evaluate_node (which just asked for a 0-1 score).
    Now uses strategy-specific prompts (source_check, code_check,
    completeness_check) and can auto-retry once if verification fails.
    """
    response = state.get("response_content", "")
    if not response or len(response) < 50:
        return {}

    # Get verification strategy from task analysis
    task_analysis = state.get("task_analysis") or {}
    strategy = task_analysis.get("verification_strategy", "none")

    # Skip verification for casual/none (no point verifying "Hey how are you")
    if strategy == "none":
        return {}

    from app.orchestration.verifier import verify_response, build_fix_instruction

    # Skip verification retries for swarm results — swarm already has internal
    # fact-checking, source evaluation, and conflict resolution
    if state.get("swarm_agent_count") is not None:
        logger.info("verify: skipping retries for swarm result (has internal verification)")
        v = await verify_response(strategy=strategy, question=state["message"], response=response)
        logger.info(f"verify [swarm/{strategy}]: passed={v.passed}, tokens={v.input_tokens}+{v.output_tokens}")
        if v.input_tokens or v.output_tokens:
            return {
                "input_tokens": state.get("input_tokens", 0) + v.input_tokens,
                "output_tokens": state.get("output_tokens", 0) + v.output_tokens,
            }
        return {}

    verification = await verify_response(
        strategy=strategy,
        question=state["message"],
        response=response,
    )
    
    # Q35: Pass original response to build_fix_instruction
    fix_instruction = build_fix_instruction(verification, state["message"], response)

    # Track verification tokens
    extra_input = verification.input_tokens
    extra_output = verification.output_tokens

    # M16: Skip retry if verification already consumed too many tokens
    MAX_VERIFICATION_TOKENS = 4000
    if (extra_input + extra_output) > MAX_VERIFICATION_TOKENS:
        logger.info(f"verify: token budget exceeded ({extra_input + extra_output} > {MAX_VERIFICATION_TOKENS}), skipping retry")
        return_dict = {}
        if extra_input or extra_output:
            return_dict["input_tokens"] = state.get("input_tokens", 0) + extra_input
            return_dict["output_tokens"] = state.get("output_tokens", 0) + extra_output
        return return_dict

    # If verification FAILED and we have retries left, do a targeted fix
    retry_count = state.get("verification_retry_count", 0)
    if not verification.passed and retry_count < 2:
        # Q35: fix_instruction already built above with original response context
        if fix_instruction:
            from app.orchestration.llm_node import _CLIENTS
            from app.llm.base import LLMRequest

            if retry_count == 0:
                # First retry: same model with fix instructions
                route = task_analysis.get("recommended_route", state.get("route_name", "kimi-thinking"))
                client = _CLIENTS.get(route) or _CLIENTS.get("kimi-instant")
                logger.info(f"Verification failed ({strategy}), retry 1 with {route}: {verification.issues}")
            else:
                # Second retry: escalate to stronger model
                current_route = state.get("route_name", "")
                if current_route != "claude-code":
                    client = _CLIENTS.get("claude-code") or _CLIENTS.get("kimi-thinking")
                    logger.info(f"Verification failed twice, escalating from {current_route} to claude-code")
                else:
                    # Already using Claude, give up gracefully
                    client = None

            if client:
                try:
                    fix_response = await client.generate(LLMRequest(
                        message=fix_instruction,
                        conversation_history=state.get("conversation_history", []),
                    ))

                    return {
                        "response_content": fix_response.content,
                        "input_tokens": state.get("input_tokens", 0) + extra_input + fix_response.input_tokens,
                        "output_tokens": state.get("output_tokens", 0) + extra_output + fix_response.output_tokens,
                        "verification_retried": True,
                        "verification_retry_count": retry_count + 1,
                    }
                except Exception as e:
                    logger.warning(f"Verification fix attempt {retry_count + 1} failed: {e}")
                    # Fall through — return the original response with verification tokens added

    # Record verification result for preference learning (best-effort)
    try:
        from app.memory.preference_tracker import preference_tracker
        intent = task_analysis.get("intent", "")
        model = state.get("response_model", "")
        if intent and model:
            await preference_tracker.record_verification(intent, model, verification.passed)
    except Exception:
        pass

    # Passed (or fix failed) — just add verification token overhead
    logger.info(
        f"verify [{strategy}]: passed={verification.passed}, "
        f"model={state.get('response_model')}, tokens={extra_input}+{extra_output}"
    )

    return_dict = {}
    if extra_input or extra_output:
        return_dict["input_tokens"] = state.get("input_tokens", 0) + extra_input
        return_dict["output_tokens"] = state.get("output_tokens", 0) + extra_output

    # ── A3: Citation check for source_check / citation_check strategies ──
    if strategy in ("source_check", "citation_check"):
        from app.orchestration.verifier import check_citations
        citation_result = await check_citations(state["message"], response)
        if citation_result:
            ct_in = citation_result.get("_input_tokens", 0)
            ct_out = citation_result.get("_output_tokens", 0)
            return_dict["input_tokens"] = return_dict.get("input_tokens", state.get("input_tokens", 0)) + ct_in
            return_dict["output_tokens"] = return_dict.get("output_tokens", state.get("output_tokens", 0)) + ct_out

            verdict = citation_result.get("verdict", "pass")
            if verdict == "needs_citations":
                uncited = citation_result.get("uncited_claims", [])
                if uncited:
                    warning_items = "\n".join(f"- {c}" for c in uncited[:5])
                    warning = (
                        f"\n\n\u26a0\ufe0f **Citation Notice:** Some claims in this response lack sources:\n"
                        f"{warning_items}\n"
                        f"*Please verify these claims independently.*"
                    )
                    current = return_dict.get("response_content", state.get("response_content", ""))
                    return_dict["response_content"] = current + warning

            # ── A6: Smart fallback for very low citation scores from ungrounded models ──
            citation_score = float(citation_result.get("citation_score", 1.0))
            response_model = state.get("response_model", "")
            if (citation_score < 0.3
                    and response_model
                    and any(response_model.startswith(p) for p in ("kimi", "claude"))):
                from app.orchestration.llm_node import _CLIENTS
                from app.llm.base import LLMRequest as _LLMReq
                gemini = _CLIENTS.get("gemini-flash")
                if gemini and gemini.is_configured():
                    logger.info("verify: low citations from ungrounded model, re-querying with Gemini")
                    try:
                        grounded = await gemini.generate(_LLMReq(
                            message=state["message"],
                            system_prompt="Answer using Google Search results. Cite sources for every claim.",
                        ))
                        return {
                            "response_content": grounded.content,
                            "response_model": "gemini-flash",
                            "response_mode": "search-grounded-fallback",
                            "input_tokens": return_dict.get("input_tokens", state.get("input_tokens", 0)) + grounded.input_tokens,
                            "output_tokens": return_dict.get("output_tokens", state.get("output_tokens", 0)) + grounded.output_tokens,
                        }
                    except Exception as e:
                        logger.warning(f"Gemini grounding fallback failed: {e}")

    return return_dict


# ── Plan-and-execute node ──

async def plan_and_execute_node(state: DASHState) -> dict:
    """Plan and execute: turns task analysis into a multi-step execution plan."""
    from app.orchestration.planner import build_plan
    from app.orchestration.plan_executor import execute_plan
    from app.orchestration.task_analyzer import TaskAnalysis
    from app.orchestration.llm_node import (
        _get_base_system_prompt, _ROUTE_PROMPTS, _truncate_history, _get_history_limit,
    )

    # Build base system prompt (same as llm_node)
    system_prompt = _get_base_system_prompt()
    route_name = state.get("route_name", "")
    route_prompt = _ROUTE_PROMPTS.get(route_name)
    if route_prompt:
        system_prompt += f"\n\n{route_prompt}"
    if state.get("file_context"):
        system_prompt += f"\n\n{state['file_context']}"

    # Memory context (best-effort)
    memory_context = None
    try:
        from app.memory.mem0_manager import memory_manager
        memory_context = await memory_manager.get_relevant_context(
            state["message"], user_id=state.get("user_id", "dash_user")
        )
        if memory_context:
            system_prompt += f"\n\n{memory_context}"
    except Exception as e:
        logger.warning(f"plan_and_execute: memory context failed: {e}")

    # Reconstruct TaskAnalysis from state (set by route_node)
    analysis_dict = state.get("task_analysis")
    if analysis_dict:
        analysis = TaskAnalysis(
            intent=analysis_dict.get("intent", "casual"),
            needs_current_info=analysis_dict.get("needs_current_info", False),
            needs_x_twitter=analysis_dict.get("needs_x_twitter", False),
            needs_code=analysis_dict.get("needs_code", False),
            needs_deep_reasoning=analysis_dict.get("needs_deep_reasoning", False),
            needs_creative=analysis_dict.get("needs_creative", False),
            needs_visual=analysis_dict.get("needs_visual", False),
            complexity=analysis_dict.get("complexity", "simple"),
            capabilities_needed=analysis_dict.get("capabilities_needed", []),
            verification_strategy=analysis_dict.get("verification_strategy", "none"),
            recommended_route=analysis_dict.get("recommended_route", "kimi-instant"),
            synthesis_route=analysis_dict.get("synthesis_route"),
        )
    else:
        # No task analysis (fast path) — create a trivial one from route_name
        analysis = TaskAnalysis(
            intent="casual", needs_current_info=False, needs_x_twitter=False,
            needs_code=False, needs_deep_reasoning=False, needs_creative=False,
            needs_visual=False, complexity="simple", capabilities_needed=[],
            verification_strategy="none",
            recommended_route=state.get("route_name", "kimi-instant"),
        )

    plan = build_plan(analysis, state["message"], memory_context=memory_context)
    logger.info(
        f"plan_and_execute: tier={plan.tier}, "
        f"parallel={len(plan.parallel_steps)}, "
        f"synth={plan.synthesis_step.provider if plan.synthesis_step else 'none'}"
    )

    # Safety: if planner returns agent tier (should already be routed at the
    # conditional edge), fall back to direct LLM via the existing llm_node
    if plan.tier == "agent":
        logger.warning("plan_and_execute: unexpected agent tier, falling back to llm_node")
        return await llm_node(state)

    # Truncate history before execution (model-aware)
    truncated_history = _truncate_history(state.get("conversation_history", []), max_tokens=_get_history_limit(route_name))
    exec_state = {**state, "conversation_history": truncated_history}

    result = await execute_plan(plan, exec_state, system_prompt)
    result["execution_plan_tier"] = plan.tier
    return result


# ── Conditional edge (supervisor) ──

def _route_after_classification(state: DASHState) -> str:
    """After routing, decide: agent sub-graph, tool confirmation, or plan-and-execute."""
    delegate = state.get("agent_delegate")
    if delegate == "self_improve":
        return "self_improve"
    if delegate == "swarm":
        return "swarm"
    if delegate == "research":
        return "research_agent"
    if delegate == "browser":
        return "browser_agent"
    if delegate == "coder":
        return "coder_agent"
    if delegate == "analyst":
        return "analyst_agent"
    if state.get("pending_tool"):
        return "confirm_tool"
    return "plan_and_execute"


# ── Graph builder (reusable) ──

def _build_graph() -> StateGraph:
    """Build the DASH orchestration graph (not yet compiled)."""
    graph = StateGraph(DASHState)

    # Nodes
    graph.add_node("route", route_node)
    graph.add_node("confirm_tool", tool_confirmation_node)
    graph.add_node("generate", llm_node)
    graph.add_node("plan_and_execute", plan_and_execute_node)
    graph.add_node("store_memory", memory_node)
    graph.add_node("verify", verify_node)
    graph.add_node("research_agent", research_agent_node)
    graph.add_node("browser_agent", browser_agent_node)
    graph.add_node("coder_agent", coder_agent_node)
    graph.add_node("analyst_agent", analyst_agent_node)
    graph.add_node("swarm", swarm_node)
    graph.add_node("self_improve", self_improve_node)

    # Edges
    graph.set_entry_point("route")

    graph.add_conditional_edges(
        "route",
        _route_after_classification,
        {
            "self_improve": "self_improve",
            "swarm": "swarm",
            "research_agent": "research_agent",
            "browser_agent": "browser_agent",
            "coder_agent": "coder_agent",
            "analyst_agent": "analyst_agent",
            "confirm_tool": "confirm_tool",
            "plan_and_execute": "plan_and_execute",
        },
    )

    # Tool confirmation flows to generate → verify (LLM acknowledges tool, then verify)
    graph.add_edge("confirm_tool", "generate")
    graph.add_edge("generate", "verify")

    # Self-improve → store_memory (skip verify)
    graph.add_edge("self_improve", "store_memory")

    # Plan-and-execute + agents → verify → store_memory
    graph.add_edge("plan_and_execute", "verify")
    graph.add_edge("swarm", "verify")
    graph.add_edge("research_agent", "verify")
    graph.add_edge("browser_agent", "verify")
    graph.add_edge("coder_agent", "verify")
    graph.add_edge("analyst_agent", "verify")
    graph.add_edge("verify", "store_memory")

    graph.add_edge("store_memory", END)

    return graph


# ── Singleton graph (compiled without checkpointer initially) ──

_graph_builder = _build_graph()
dash_graph = _graph_builder.compile()

# Keep a reference to the async checkpointer connection for cleanup
_checkpointer_conn = None


async def init_checkpointer():
    """Initialize the async SQLite checkpointer.

    Called from main.py lifespan — must run in an async context.
    """
    global _checkpointer_conn

    AsyncSqliteSaver = None
    # Try import with fallback paths
    for import_path, aio_subpath in [
        ("langgraph.checkpoint.sqlite.aio", None),
        ("langgraph_checkpoint_sqlite.aio", None),
    ]:
        try:
            module = __import__(import_path, fromlist=["AsyncSqliteSaver"])
            AsyncSqliteSaver = getattr(module, "AsyncSqliteSaver")
            break
        except (ImportError, AttributeError):
            continue

    if AsyncSqliteSaver is None:
        logger.warning("langgraph-checkpoint-sqlite not installed, running without checkpointing")
        return

    try:
        import aiosqlite
        Path(CHECKPOINT_DB).parent.mkdir(parents=True, exist_ok=True)
        conn = await aiosqlite.connect(CHECKPOINT_DB)
        _checkpointer_conn = conn
        checkpointer = AsyncSqliteSaver(conn=conn)
        await checkpointer.setup()
        # Mutate in-place so all importers see the updated checkpointer
        dash_graph.checkpointer = checkpointer
        logger.info(f"Async SQLite checkpointer initialized: {CHECKPOINT_DB}")
    except Exception as e:
        logger.warning(f"Failed to initialize async checkpointer: {e}")


async def shutdown_checkpointer():
    """Close the async checkpointer connection."""
    global _checkpointer_conn
    if _checkpointer_conn:
        try:
            await _checkpointer_conn.close()
            logger.info("Checkpointer connection closed")
        except Exception as e:
            logger.warning(f"Checkpointer shutdown error: {e}")
        _checkpointer_conn = None


# ── Helper to build initial state ──

def make_initial_state(
    message: str,
    image: Optional[str] = None,
    conversation_history: Optional[list] = None,
    user_id: str = "dash_user",
    model_override: Optional[str] = None,
    file_context: Optional[str] = None,
) -> DASHState:
    """Build a fully-initialised DASHState dict ready for ``dash_graph.ainvoke()``."""
    return {
        # Input
        "message": message,
        "image": image,
        "conversation_history": conversation_history or [],
        "user_id": user_id,
        "model_override": model_override,
        "file_context": file_context,
        # Routing (filled by route node)
        "route_name": "",
        "route_reason": "",
        "detected_tools": [],
        # Agent delegation
        "agent_delegate": None,
        # Task analysis
        "task_analysis": None,
        # Execution plan
        "execution_plan_tier": None,
        # Swarm metadata
        "swarm_agent_count": None,
        "swarm_conflicts": None,
        "swarm_consensus": None,
        "swarm_agents_detail": None,
        "swarm_cost": None,
        # Verification
        "verification_retried": False,
        "verification_retry_count": 0,
        # Tool confirmation (filled by tool node)
        "pending_tool": None,
        "tool_task_id": None,
        "tool_description": None,
        # Output (filled by LLM node)
        "response_content": "",
        "response_model": "",
        "response_mode": "",
        "input_tokens": 0,
        "output_tokens": 0,
        "requires_confirmation": False,
    }
