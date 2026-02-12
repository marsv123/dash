"""Chat endpoints - Main API for DASH interactions."""

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from typing import Optional
import asyncio
import json
import logging
import time
import uuid

from app.config import settings
from app.core.security import verify_api_token, redact_secrets, sanitize_error, check_rate_limit
from app.core.cost_tracker import cost_tracker
from app.orchestration.graph import dash_graph, make_initial_state

logger = logging.getLogger(__name__)
router = APIRouter()

ALLOWED_ROLES = {"user", "assistant"}

# L1: Shared help text constants
_HELP_TEXT = (
    "**DASH \u2014 Your Personal AI Assistant**\n\n"
    "**Available commands:**\n\n"
    "| Command | What It Does | Speed | Cost |\n"
    "|---------|-------------|-------|------|\n"
    "| *(just type)* | Smart auto-routing to best model | 1-5s | ~$0.0003 |\n"
    "| `/swarm [query]` | Multi-agent swarm with consensus | ~30s | ~$0.005 |\n"
    "| `/research [query]` | Gemini web research | ~15s | ~$0.002 |\n"
    "| `/deep [query]` | Deep research: swarm + X + web | ~60-120s | ~$0.02 |\n"
    "| `/improve [instruction]` | Self-modify code (edit \u2192 test \u2192 commit) | ~30s | ~$0.003 |\n"
    "| `/improve status` | Show recent self-modifications | instant | free |\n"
    "| `/improve rollback` | Revert last self-modification | instant | free |\n"
    "| `/help` | Show this help | instant | free |\n\n"
    "**Auto-routing:** Complex queries trigger swarm automatically. Prefixes force a mode.\n\n"
    "**Confidence:** \U0001f7e2 Search-grounded \U0001f7e1 Ungrounded \U0001f534 Low confidence\n\n"
    "**Tips:**\n"
    "- Use the model selector dropdown to override routing\n"
    "- Attach files via drag & drop or the clip icon\n"
    "- Thumbs up/down helps DASH learn your preferences"
)

_IMPROVE_HELP_TEXT = (
    "## \U0001f527 Self-Improvement Commands\n\n"
    "| Command | What It Does |\n"
    "|---------|-------------|\n"
    "| `/improve [instruction]` | DASH modifies its own code |\n"
    "| `/improve status` | Show recent self-modifications |\n"
    "| `/improve rollback` | Revert the last self-modification |\n\n"
    "**Examples:**\n"
    "- `/improve add a /stats command that shows queries per model`\n"
    "- `/improve make the debug console show token costs per message`\n"
    "- `/improve add a dark/light theme toggle`\n\n"
    "DASH will: plan \u2192 edit \u2192 auto-reload \u2192 self-test \u2192 commit if healthy."
)


def _safe_log_str(s: str, max_len: int = 100) -> str:
    """Sanitize a string for safe logging."""
    return ''.join(c for c in s if c.isprintable() and c not in '\n\r')[:max_len]


class FileAttachment(BaseModel):
    """A file attachment sent from the UI."""
    name: str
    type: str
    data: str  # base64-encoded


class ConversationMessage(BaseModel):
    """A single message in conversation history."""
    role: str  # "user" or "assistant"
    content: str


class ChatRequest(BaseModel):
    """Chat request model."""
    message: str = Field(..., min_length=1, max_length=settings.MAX_MESSAGE_LENGTH)
    image: Optional[str] = Field(None, max_length=settings.MAX_IMAGE_SIZE)
    files: Optional[list[FileAttachment]] = Field(None, max_length=10)
    model_override: Optional[str] = None
    conversation_history: Optional[list[ConversationMessage]] = Field(None, max_length=50)


class ActivityInfo(BaseModel):
    """Activity details for a response."""
    route_reason: str
    tokens_in: int
    tokens_out: int
    cost: float
    time_seconds: float


class ToolSuggestion(BaseModel):
    """A tool that can be activated for this request."""
    tool: str                        # "browser-use" | "aider"
    description: str                 # What the tool will do
    task_id: Optional[str] = None    # Pre-created task ID (for browser-use)


class SwarmInfo(BaseModel):
    """Swarm execution metadata."""
    agent_count: int
    conflicts_found: int
    consensus_score: float
    agents: list = []
    cost: float = 0.0


class ChatResponse(BaseModel):
    """Chat response model."""
    content: str
    model: str
    mode: str
    model_used: str
    intent: str = ""
    cost: float
    total_cost: float
    requires_confirmation: bool = False
    tool_suggestions: list[ToolSuggestion] = []
    activity: ActivityInfo
    swarm: Optional[SwarmInfo] = None


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest, token: str = Depends(verify_api_token)):
    """Send a message and get a response from the appropriate AI model."""
    rate_key = f"chat:{token[:8]}" if token and token != "local" else "chat:local"
    await check_rate_limit(rate_key)
    logger.info(f"Chat request ({len(request.message)} chars)")

    # /improve (no args) — show self-improvement help
    if request.message.strip().lower() in ("/improve", "/improve "):
        return ChatResponse(
            content=_IMPROVE_HELP_TEXT, model="dash-help", mode="help", model_used="dash-help",
            intent="help", cost=0.0, total_cost=cost_tracker.total_cost,
            activity=ActivityInfo(route_reason="/improve help", tokens_in=0, tokens_out=0, cost=0.0, time_seconds=0.0),
        )

    # E5: /help command — return capabilities without LLM call
    if request.message.strip().lower() in ("/help", "help", "/help "):
        return ChatResponse(
            content=_HELP_TEXT, model="dash-help", mode="help", model_used="dash-help",
            intent="help", cost=0.0, total_cost=cost_tracker.total_cost,
            activity=ActivityInfo(route_reason="/help command", tokens_in=0, tokens_out=0, cost=0.0, time_seconds=0.0),
        )

    # Validate file sizes
    if request.files:
        for f in request.files:
            if len(f.data) > 10_000_000:  # ~7.5MB decoded
                raise HTTPException(status_code=413, detail="File too large (max 7.5MB)")

    # Build file context string if files are attached
    file_context = None
    if request.files:
        file_descs = []
        for f in request.files:
            size_kb = len(f.data) * 3 // 4 // 1024  # approximate decoded size
            file_descs.append(f"- {f.name} ({f.type}, ~{size_kb}KB)")
            logger.info(f"File attached: {_safe_log_str(f.name)} ({f.type}, ~{size_kb}KB)")
        file_context = "The user has attached the following files:\n" + "\n".join(file_descs)

    start_time = time.monotonic()

    try:
        # Convert validated history to plain dicts, filtering invalid roles
        history = [
            {"role": m.role, "content": m.content[:50000]}
            for m in (request.conversation_history or [])
            if m.role in ALLOWED_ROLES
        ]

        result = await asyncio.wait_for(
            dash_graph.ainvoke(
                make_initial_state(
                    message=request.message,
                    image=request.image,
                    model_override=request.model_override,
                    file_context=file_context,
                    conversation_history=history,
                ),
                config={"configurable": {"thread_id": str(uuid.uuid4())}},
            ),
            timeout=180,  # 3 minute hard limit (normalized)
        )
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="Request timed out (3 min limit)")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Graph execution error: {e}", exc_info=True)
        raise HTTPException(status_code=502, detail=f"LLM request failed: {sanitize_error(e)}")

    elapsed = time.monotonic() - start_time
    # Q5: Skip global tracking for swarm results — swarm executor already reported costs
    if result.get("swarm_agent_count") is not None:
        cost = cost_tracker.calculate_cost(
            result.get("response_model", "unknown"),
            result.get("input_tokens", 0),
            result.get("output_tokens", 0),
        )
    else:
        cost = await cost_tracker.track(
            result.get("response_model", "unknown"),
            result.get("input_tokens", 0),
            result.get("output_tokens", 0),
        )

    content = redact_secrets(result.get("response_content", ""))
    task_analysis = result.get("task_analysis") or {}
    intent = task_analysis.get("intent", "")

    # Record model overrides for preference learning (best-effort)
    if request.model_override:
        try:
            from app.memory.preference_tracker import preference_tracker, infer_intent
            from app.orchestration.router import OVERRIDE_MAP
            override_intent = intent or infer_intent(request.message)
            override_route = OVERRIDE_MAP.get(request.model_override, "")
            if override_intent and override_route:
                await preference_tracker.record_override(override_intent, override_route)
        except Exception as e:
            logger.debug(f"Override recording failed: {e}")

    # Build tool suggestions for the UI
    tool_suggestions: list[ToolSuggestion] = []
    if result.get("requires_confirmation"):
        tool = result.get("pending_tool")
        if tool == "browser-use":
            tool_suggestions.append(ToolSuggestion(
                tool="browser-use",
                description=result.get("tool_description", "Browse a website"),
                task_id=result.get("tool_task_id"),
            ))
        elif tool == "aider":
            tool_suggestions.append(ToolSuggestion(
                tool="aider",
                description=result.get("tool_description", "Modify code"),
                task_id=None,  # created when user confirms
            ))
        elif tool == "scrapy":
            tool_suggestions.append(ToolSuggestion(
                tool="scrapy",
                description=result.get("tool_description", "Crawl a website"),
                task_id=result.get("tool_task_id"),
            ))

    # Build swarm metadata if present
    swarm_info = None
    if result.get("swarm_agent_count") is not None:
        swarm_info = SwarmInfo(
            agent_count=result["swarm_agent_count"],
            conflicts_found=result.get("swarm_conflicts", 0),
            consensus_score=result.get("swarm_consensus", 0.0),
            agents=result.get("swarm_agents_detail") or [],
            cost=result.get("swarm_cost", 0.0),
        )

    return ChatResponse(
        content=content,
        model=result.get("response_model", "unknown"),
        mode=result.get("response_mode", "unknown"),
        model_used=result.get("response_model", "unknown"),
        intent=intent,
        cost=cost,
        total_cost=cost_tracker.total_cost,
        requires_confirmation=result.get("requires_confirmation", False),
        tool_suggestions=tool_suggestions,
        activity=ActivityInfo(
            route_reason=result.get("route_reason", ""),
            tokens_in=result.get("input_tokens", 0),
            tokens_out=result.get("output_tokens", 0),
            cost=cost,
            time_seconds=round(elapsed, 2),
        ),
        swarm=swarm_info,
    )


@router.post("/chat/stream")
async def chat_stream(http_request: Request, request: ChatRequest, token: str = Depends(verify_api_token)):
    """Stream a chat response via Server-Sent Events."""
    rate_key = f"chat:{token[:8]}" if token and token != "local" else "chat:local"
    await check_rate_limit(rate_key)
    logger.info(f"Chat stream request ({len(request.message)} chars)")

    # /improve (no args) — return help for streaming too
    if request.message.strip().lower() in ("/improve", "/improve "):
        async def improve_help_generator():
            yield f"event: token\ndata: {json.dumps({'text': _IMPROVE_HELP_TEXT})}\n\n"
            yield f"event: done\ndata: {json.dumps({'content': _IMPROVE_HELP_TEXT, 'model': 'dash-help', 'mode': 'help', 'model_used': 'dash-help', 'intent': 'help', 'cost': 0.0, 'total_cost': cost_tracker.total_cost, 'requires_confirmation': False, 'tool_suggestions': [], 'activity': {'route_reason': '/improve help', 'tokens_in': 0, 'tokens_out': 0, 'cost': 0.0, 'time_seconds': 0.0}})}\n\n"

        return StreamingResponse(
            improve_help_generator(), media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # E5: /help command — return instantly without LLM call (same as non-streaming)
    if request.message.strip().lower() in ("/help", "help", "/help "):
        async def help_generator():
            yield f"event: token\ndata: {json.dumps({'text': _HELP_TEXT})}\n\n"
            yield f"event: done\ndata: {json.dumps({'content': _HELP_TEXT, 'model': 'dash-help', 'mode': 'help', 'model_used': 'dash-help', 'intent': 'help', 'cost': 0.0, 'total_cost': cost_tracker.total_cost, 'requires_confirmation': False, 'tool_suggestions': [], 'activity': {'route_reason': '/help command', 'tokens_in': 0, 'tokens_out': 0, 'cost': 0.0, 'time_seconds': 0.0}})}\n\n"

        return StreamingResponse(
            help_generator(), media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # Validate file sizes
    if request.files:
        for f in request.files:
            if len(f.data) > 10_000_000:
                raise HTTPException(status_code=413, detail="File too large (max 7.5MB)")

    file_context = None
    if request.files:
        file_descs = []
        for f in request.files:
            size_kb = len(f.data) * 3 // 4 // 1024
            file_descs.append(f"- {f.name} ({f.type}, ~{size_kb}KB)")
        file_context = "The user has attached the following files:\n" + "\n".join(file_descs)

    history = [
        {"role": m.role, "content": m.content[:50000]}
        for m in (request.conversation_history or [])
        if m.role in ALLOWED_ROLES
    ]

    async def event_generator():
        start_time = time.monotonic()
        try:
            # Build state and run routing
            state = make_initial_state(
                message=request.message, image=request.image,
                model_override=request.model_override, file_context=file_context,
                conversation_history=history,
            )
            from app.orchestration.router import route_node
            route_updates = await route_node(state)
            state.update(route_updates)

            route_name = state["route_name"]
            logger.info(f"Stream routing: {route_name} ({state['route_reason']})")

            # Multi-source plans need the full graph (parallel enrichment + synthesis)
            task_analysis = state.get("task_analysis")
            is_multi_source = task_analysis and len(task_analysis.get("capabilities_needed", [])) >= 2

            # Q3: Swarm gets special streaming treatment with progress updates
            if state.get("agent_delegate") == "swarm":
                yield f"event: status\ndata: {json.dumps({'status': 'Deploying agent swarm...'})}\n\n"

                from app.orchestration.swarm.executor import execute_swarm

                task_analysis = state.get("task_analysis") or {}
                complexity_str = task_analysis.get("complexity", "moderate")
                complexity_int = {"simple": 3, "moderate": 5, "complex": 8}.get(complexity_str, 5)

                _progress_queue = asyncio.Queue()

                async def _send_progress(msg: str):
                    _progress_queue.put_nowait(msg)

                async def _run_swarm():
                    from app.orchestration.graph import _enrich_with_context
                    query = _enrich_with_context(state["message"], state)
                    return await execute_swarm(
                        query=query,
                        complexity=complexity_int,
                        needs_search=task_analysis.get("needs_current_info", False),
                        needs_x=task_analysis.get("needs_x_twitter", False),
                        needs_code=task_analysis.get("needs_code", False),
                        progress_callback=_send_progress,
                    )

                swarm_task = asyncio.create_task(_run_swarm())

                while not swarm_task.done():
                    try:
                        msg = await asyncio.wait_for(_progress_queue.get(), timeout=1.0)
                        yield f"event: status\ndata: {json.dumps({'status': msg})}\n\n"
                    except asyncio.TimeoutError:
                        if await http_request.is_disconnected():
                            swarm_task.cancel()
                            return

                # Drain remaining progress messages
                while not _progress_queue.empty():
                    msg = _progress_queue.get_nowait()
                    yield f"event: status\ndata: {json.dumps({'status': msg})}\n\n"

                swarm_result = await swarm_task

                result = {
                    "response_content": swarm_result.content,
                    "response_model": swarm_result.model,
                    "response_mode": swarm_result.mode,
                    "input_tokens": swarm_result.input_tokens,
                    "output_tokens": swarm_result.output_tokens,
                    "route_reason": state.get("route_reason", ""),
                    "task_analysis": task_analysis,
                    "swarm_agent_count": swarm_result.agent_count,
                    "swarm_conflicts": swarm_result.conflicts_found,
                    "swarm_consensus": swarm_result.consensus_score,
                    "swarm_agents_detail": swarm_result.agents_detail,
                    "swarm_cost": swarm_result.swarm_cost,
                    "requires_confirmation": False,
                }

                try:
                    from app.memory.mem0_manager import memory_manager
                    await memory_manager.add(state["message"], swarm_result.content, user_id=state.get("user_id", "dash_user"))
                except Exception as e:
                    logger.warning(f"Stream swarm: memory store failed: {e}")

                content = redact_secrets(swarm_result.content)
                yield f"event: token\ndata: {json.dumps({'text': content})}\n\n"

                elapsed = time.monotonic() - start_time
                cost = await cost_tracker.track(
                    swarm_result.model, swarm_result.input_tokens, swarm_result.output_tokens,
                )
                tool_suggestions = _build_tool_suggestions(result)
                yield f"event: done\ndata: {json.dumps(_done_payload(result, content, cost, elapsed, tool_suggestions))}\n\n"
                return

            # Other agents / multi-source / tools → non-streaming fallback
            if state.get("agent_delegate") or state.get("pending_tool") or is_multi_source:
                fallback_reason = (
                    f"agent={state.get('agent_delegate')}" if state.get("agent_delegate")
                    else f"tool={state.get('pending_tool')}" if state.get("pending_tool")
                    else "multi-source plan"
                )
                logger.info(f"Stream: non-streaming fallback ({fallback_reason})")

                if is_multi_source:
                    yield f"event: status\ndata: {json.dumps({'status': 'Running multi-source research...'})}\n\n"
                elif state.get("agent_delegate"):
                    agent_name = state.get("agent_delegate", "")
                    yield f"event: status\ndata: {json.dumps({'status': f'Running {agent_name} agent...'})}\n\n"

                # Q31: Reuse already-computed routing
                result = await dash_graph.ainvoke(
                    state,
                    config={"configurable": {"thread_id": str(uuid.uuid4())}},
                )
                content = redact_secrets(result.get("response_content", ""))
                yield f"event: token\ndata: {json.dumps({'text': content})}\n\n"

                elapsed = time.monotonic() - start_time
                cost = await cost_tracker.track(
                    result.get("response_model", "unknown"),
                    result.get("input_tokens", 0),
                    result.get("output_tokens", 0),
                )
                tool_suggestions = _build_tool_suggestions(result)
                yield f"event: done\ndata: {json.dumps(_done_payload(result, content, cost, elapsed, tool_suggestions))}\n\n"
                return

            # Direct route → stream from LLM client
            from app.orchestration.llm_node import _CLIENTS, _get_base_system_prompt, _ROUTE_PROMPTS, _truncate_history, _get_history_limit
            from app.llm.base import LLMRequest as LLMReq

            client = _CLIENTS.get(route_name)
            if not client or not client.is_configured():
                fallback = _CLIENTS.get("kimi-instant")
                if fallback and fallback.is_configured():
                    client = fallback
                    route_name = "kimi-instant"
                    logger.info(f"Stream: {state['route_name']} not configured, falling back to kimi-instant")
                else:
                    yield f"event: error\ndata: {json.dumps({'message': 'No LLM client configured'})}\n\n"
                    return

            # Build system prompt (same logic as llm_node)
            system_prompt = _get_base_system_prompt()
            route_prompt = _ROUTE_PROMPTS.get(route_name)
            if route_prompt:
                system_prompt += f"\n\n{route_prompt}"
            if state.get("file_context"):
                system_prompt += f"\n\n{state['file_context']}"

            from app.memory.mem0_manager import memory_manager
            try:
                memory_context = await memory_manager.get_relevant_context(
                    state["message"], user_id=state.get("user_id", "dash_user")
                )
                if memory_context:
                    system_prompt += f"\n\n{memory_context}"
            except Exception as e:
                logger.warning(f"Stream: memory context failed: {e}")

            truncated_history = _truncate_history(state.get("conversation_history", []), max_tokens=_get_history_limit(route_name))
            llm_request = LLMReq(
                message=state["message"], image=state.get("image"),
                conversation_history=truncated_history, system_prompt=system_prompt,
            )

            # Stream tokens (with fallback on failure before first chunk)
            full_text = ""
            try:
                async for chunk in client.generate_stream(llm_request):
                    # H16: Stop if client disconnected
                    if await http_request.is_disconnected():
                        logger.info("Stream: client disconnected, stopping")
                        return
                    full_text += chunk
                    yield f"event: token\ndata: {json.dumps({'text': chunk})}\n\n"
            except Exception as stream_err:
                logger.warning(f"Stream failed for {route_name}: {stream_err}")
                if full_text:
                    yield f"event: error\ndata: {json.dumps({'message': f'Stream interrupted: {sanitize_error(stream_err)}'})}\n\n"
                    return
                # No content yet — try kimi-instant fallback
                fallback = _CLIENTS.get("kimi-instant")
                if fallback and fallback.is_configured() and fallback is not client:
                    logger.info("Stream: falling back to kimi-instant")
                    route_name = "kimi-instant"
                    async for chunk in fallback.generate_stream(llm_request):
                        full_text += chunk
                        yield f"event: token\ndata: {json.dumps({'text': chunk})}\n\n"
                else:
                    yield f"event: error\ndata: {json.dumps({'message': f'LLM failed: {sanitize_error(stream_err)}'})}\n\n"
                    return

            full_text = redact_secrets(full_text)

            # Q10: Run verification on streamed response
            stream_ta = state.get("task_analysis") or {}
            v_strategy = stream_ta.get("verification_strategy", "none")
            if v_strategy != "none" and len(full_text) >= 50:
                try:
                    from app.orchestration.verifier import verify_response
                    verification = await verify_response(
                        strategy=v_strategy,
                        question=state["message"],
                        response=full_text,
                    )
                    if not verification.passed and verification.issues:
                        issues_text = "; ".join(verification.issues[:3])
                        warning = f"\n\n---\n\u26a0\ufe0f **Quality check:** {issues_text}"
                        yield f"event: token\ndata: {json.dumps({'text': warning})}\n\n"
                        full_text += warning
                        logger.info(f"Stream verify [{v_strategy}]: issues found: {verification.issues}")
                except Exception as e:
                    logger.warning(f"Stream verification failed: {e}")

            # Q28: Better token estimation per model family
            model_id = getattr(client, 'model', None) or getattr(client, 'model_name', 'unknown')
            _CHARS_PER_TOKEN = {"kimi": 3.5, "gemini": 4.0, "claude": 3.8, "grok": 4.0}
            model_family = route_name.split("-")[0] if "-" in route_name else route_name
            chars_per_tok = _CHARS_PER_TOKEN.get(model_family, 4.0)
            total_input_chars = len(state["message"]) + sum(len(m.get("content", "")) for m in truncated_history) + len(system_prompt)
            input_tokens = int(total_input_chars / chars_per_tok)
            output_tokens = int(len(full_text) / chars_per_tok)

            cost = await cost_tracker.track(model_id, input_tokens, output_tokens)

            # Store memory (best-effort)
            try:
                await memory_manager.add(state["message"], full_text, user_id=state.get("user_id", "dash_user"))
            except Exception as e:
                logger.warning(f"Stream: memory store failed: {e}")

            elapsed = time.monotonic() - start_time
            stream_ta = state.get("task_analysis") or {}
            done_data = {
                "content": full_text,
                "model": model_id, "mode": route_name, "model_used": model_id,
                "intent": stream_ta.get("intent", ""),
                "cost": cost, "total_cost": cost_tracker.total_cost,
                "requires_confirmation": False, "tool_suggestions": [],
                "activity": {
                    "route_reason": state.get("route_reason", ""),
                    "tokens_in": input_tokens, "tokens_out": output_tokens,
                    "cost": cost, "time_seconds": round(elapsed, 2),
                },
            }
            yield f"event: done\ndata: {json.dumps(done_data)}\n\n"

        except Exception as e:
            logger.error(f"Stream generator error: {e}", exc_info=True)
            yield f"event: error\ndata: {json.dumps({'message': sanitize_error(e)})}\n\n"

    return StreamingResponse(
        event_generator(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _build_tool_suggestions(result: dict) -> list[dict]:
    """Extract tool suggestions from a graph result."""
    suggestions = []
    if result.get("requires_confirmation"):
        tool = result.get("pending_tool")
        if tool == "browser-use":
            suggestions.append({"tool": "browser-use", "description": result.get("tool_description", "Browse a website"), "task_id": result.get("tool_task_id")})
        elif tool == "aider":
            suggestions.append({"tool": "aider", "description": result.get("tool_description", "Modify code"), "task_id": None})
        elif tool == "scrapy":
            suggestions.append({"tool": "scrapy", "description": result.get("tool_description", "Crawl a website"), "task_id": result.get("tool_task_id")})
    return suggestions


def _done_payload(result: dict, content: str, cost: float, elapsed: float, tool_suggestions: list[dict]) -> dict:
    """Build the done event payload from a graph result."""
    ta = result.get("task_analysis") or {}
    payload = {
        "content": content,
        "model": result.get("response_model", "unknown"),
        "mode": result.get("response_mode", "unknown"),
        "model_used": result.get("response_model", "unknown"),
        "intent": ta.get("intent", ""),
        "cost": cost, "total_cost": cost_tracker.total_cost,
        "requires_confirmation": result.get("requires_confirmation", False),
        "tool_suggestions": tool_suggestions,
        "activity": {
            "route_reason": result.get("route_reason", ""),
            "tokens_in": result.get("input_tokens", 0),
            "tokens_out": result.get("output_tokens", 0),
            "cost": cost, "time_seconds": round(elapsed, 2),
        },
    }
    if result.get("swarm_agent_count") is not None:
        payload["swarm"] = {
            "agent_count": result["swarm_agent_count"],
            "conflicts_found": result.get("swarm_conflicts", 0),
            "consensus_score": result.get("swarm_consensus", 0.0),
            "agents": result.get("swarm_agents_detail") or [],
            "cost": result.get("swarm_cost", 0.0),
        }
    return payload


class FeedbackRequest(BaseModel):
    """Feedback on a chat response."""
    message_id: str
    thumbs_up: bool
    model_used: str = ""
    intent: str = ""


@router.post("/chat/feedback")
async def chat_feedback(request: FeedbackRequest, token: str = Depends(verify_api_token)):
    """Record user feedback (thumbs up/down) on a response."""
    try:
        from app.memory.preference_tracker import preference_tracker
        if request.intent and request.model_used:
            await preference_tracker.record_feedback(
                request.intent, request.model_used, request.thumbs_up,
            )
            logger.info(
                f"Feedback: {'thumbs_up' if request.thumbs_up else 'thumbs_down'} "
                f"for {request.model_used}/{request.intent}"
            )
    except Exception as e:
        logger.warning(f"Feedback recording failed: {e}")
    return {"status": "ok"}


@router.get("/cost")
async def get_cost(token: str = Depends(verify_api_token)):
    """Get cost breakdown."""
    return cost_tracker.get_summary()


@router.get("/memory")
async def get_memories(token: str = Depends(verify_api_token)):
    """Get all stored memories."""
    from app.memory.mem0_manager import memory_manager
    memories = await memory_manager.get_all()
    return {"memories": memories}


@router.post("/memory/search")
async def search_memories(query: str, token: str = Depends(verify_api_token)):
    """Search memories by semantic similarity."""
    from app.memory.mem0_manager import memory_manager
    results = await memory_manager.search(query)
    return {"results": results, "query": query}


# --- Browser Control Endpoints ---


class BrowserRequest(BaseModel):
    description: str


@router.post("/browser/task")
async def create_browser_task(request: BrowserRequest, token: str = Depends(verify_api_token)):
    """Create a browser task that requires confirmation."""
    from app.tools.browser import browser_manager, BROWSER_USE_AVAILABLE
    task = browser_manager.create_task(request.description)
    if not BROWSER_USE_AVAILABLE:
        return {
            "task_id": task.task_id,
            "description": task.description,
            "status": task.status,
            "error": task.error,
            "message": "Browser automation is not available in this deployment. "
                       "The 'browser-use' package is not installed.",
        }
    return {
        "task_id": task.task_id,
        "description": task.description,
        "status": task.status,
        "message": "Task created. POST /api/browser/confirm/{task_id} to execute.",
    }


@router.post("/browser/confirm/{task_id}")
async def confirm_browser_task(task_id: str, token: str = Depends(verify_api_token)):
    """Confirm and execute a browser task."""
    from app.tools.browser import browser_manager
    try:
        task = await browser_manager.confirm_and_run(task_id)
        return {
            "task_id": task.task_id,
            "status": task.status,
            "result": task.result,
            "error": task.error,
        }
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.post("/browser/cancel/{task_id}")
async def cancel_browser_task(task_id: str, token: str = Depends(verify_api_token)):
    """Cancel a pending browser task."""
    from app.tools.browser import browser_manager
    try:
        task = browser_manager.cancel_task(task_id)
        return {"task_id": task.task_id, "status": task.status}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


# --- Web Crawl Endpoints ---


class CrawlRequest(BaseModel):
    url: str
    description: str = ""
    max_pages: int = Field(default=20, le=50, ge=1)


@router.post("/crawl/task")
async def create_crawl_task(request: CrawlRequest, token: str = Depends(verify_api_token)):
    """Create a crawl task that requires confirmation."""
    from app.tools.scraper import crawl_manager, SCRAPY_AVAILABLE
    task = crawl_manager.create_task(request.url, request.description, request.max_pages)
    if not SCRAPY_AVAILABLE:
        return {
            "task_id": task.task_id,
            "url": task.url,
            "status": task.status,
            "error": "Scrapy is not installed in this deployment.",
        }
    return {
        "task_id": task.task_id,
        "url": task.url,
        "status": task.status,
        "message": "Task created. POST /api/crawl/confirm/{task_id} to execute.",
    }


@router.post("/crawl/confirm/{task_id}")
async def confirm_crawl_task(task_id: str, token: str = Depends(verify_api_token)):
    """Confirm and execute a crawl task."""
    from app.tools.scraper import crawl_manager
    try:
        task = await crawl_manager.confirm_and_run(task_id)
        return {
            "task_id": task.task_id,
            "status": task.status,
            "items_collected": task.items_collected,
            "result": task.result[:2000] if task.result else None,
            "error": task.error,
        }
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.post("/crawl/cancel/{task_id}")
async def cancel_crawl_task(task_id: str, token: str = Depends(verify_api_token)):
    """Cancel a pending crawl task."""
    from app.tools.scraper import crawl_manager
    try:
        task = crawl_manager.cancel_task(task_id)
        return {"task_id": task.task_id, "status": task.status}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


# --- Self-Coding Endpoints ---


class CodeChangeRequest(BaseModel):
    description: str


@router.post("/code/change")
async def create_code_change(request: CodeChangeRequest, token: str = Depends(verify_api_token)):
    """Create a code change on a staging branch. Returns diff for review."""
    from app.tools.aider import aider_manager, AIDER_AVAILABLE, GIT_REPO_EXISTS
    if not AIDER_AVAILABLE:
        return {
            "error": "Self-coding is not available in this deployment. "
                     "The 'aider' package is not installed.",
            "status": "unavailable",
        }
    if not GIT_REPO_EXISTS:
        return {
            "error": "Self-coding is not available: no git repository found. "
                     "A git repo is required for the staging workflow.",
            "status": "unavailable",
        }
    change = await aider_manager.create_change(request.description)
    return {
        "change_id": change.change_id,
        "status": change.status,
        "diff": change.diff,
        "error": change.error,
        "message": "Review the diff. POST /api/code/approve/{change_id} or /api/code/reject/{change_id}",
    }


@router.post("/code/approve/{change_id}")
async def approve_code_change(change_id: str, token: str = Depends(verify_api_token)):
    """Approve and merge a staged code change."""
    from app.tools.aider import aider_manager
    try:
        change = aider_manager.approve_change(change_id)
        return {"change_id": change.change_id, "status": change.status}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.post("/code/reject/{change_id}")
async def reject_code_change(change_id: str, token: str = Depends(verify_api_token)):
    """Reject a staged code change."""
    from app.tools.aider import aider_manager
    try:
        change = aider_manager.reject_change(change_id)
        return {"change_id": change.change_id, "status": change.status}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.post("/code/rollback/{change_id}")
async def rollback_code_change(change_id: str, token: str = Depends(verify_api_token)):
    """Rollback a previously approved code change."""
    from app.tools.aider import aider_manager
    try:
        change = aider_manager.rollback(change_id)
        return {"change_id": change.change_id, "status": change.status}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
