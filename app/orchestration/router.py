"""LLM Router Node — intelligent task analysis with fast-path overrides.

Uses kimi-instant to classify user intent and pick the optimal provider.
Falls back to legacy keyword matching if the analyzer fails.
"""

import logging
import re
from app.orchestration.state import DASHState
from app.orchestration.skill_detector import detect_skills

logger = logging.getLogger(__name__)

# ── Constants (unchanged) ──

YOUTUBE_RE = re.compile(
    r"(youtube\.com/watch|youtu\.be/|youtube\.com/shorts/)", re.IGNORECASE
)

# E1: Simple query fast path — skip LLM classification for short, simple messages
_SIMPLE_SKIP_RE = re.compile(
    r'(search|code|debug|implement|refactor|analyze|compare|research|investigate|twitter|tweet|swarm|deep|latest|news|current|recent|find|look up)',
    re.IGNORECASE,
)

# A7: Factual indicators — questions with these words NEVER fast-path (need search)
# Uses a compiled regex with word boundaries to prevent substring false positives
# (e.g. "did" matching "middle", "was" matching "washington")
_FACTUAL_INDICATORS_RE = re.compile(
    r'\b(?:'
    r'what|who|when|where|which|how much|how many'
    r'|is it true|did|does|was|were|are there'
    r'|price|cost|population|capital|president|ceo'
    r'|temperature|weather|score|result|winner'
    r')\b',
    re.IGNORECASE,
)

# Map model_override strings from the UI to internal route names
OVERRIDE_MAP: dict[str, str] = {
    "kimi-k2.5": "kimi-instant",
    "kimi-k2.5-thinking": "kimi-thinking",
    "gemini-3-flash": "gemini-flash",
    "gemini-3-pro": "gemini-pro",
    "claude-opus-4-6": "claude-code",
    "grok-4.1": "grok-regular",
    "gpt-5.2": "kimi-instant",  # Fallback: no GPT API key
}


async def route_node(state: DASHState) -> dict:
    """Routing node: LLM-based analysis with fast-path overrides."""
    # Q31: Skip re-routing if already routed (from streaming pre-route)
    if state.get("route_name"):
        logger.info(f"route_node: already routed to {state['route_name']}, skipping")
        return {}

    message = state["message"]
    msg_lower = message.lower()
    has_image = state.get("image") is not None
    model_override = state.get("model_override")
    user_id = state.get("user_id", "dash_user")

    # ── Skill detection (always runs first) ──
    skill_matches = detect_skills(message)
    detected_tools = [m.skill for m in skill_matches]

    # ── Pending tool from skill detection ──
    pending_tool = None
    tool_description = None
    requires_confirmation = False
    if skill_matches:
        best = max(skill_matches, key=lambda m: m.confidence)
        pending_tool = best.skill
        tool_description = best.description
        requires_confirmation = True

    def _result(route_name, route_reason, agent_delegate=None, task_analysis=None, stripped_message=None):
        """Build the return dict with all required fields."""
        if agent_delegate:
            logger.info(f"Delegating to {agent_delegate} agent: {message[:80]}")
        result = {
            "route_name": route_name,
            "route_reason": route_reason,
            "detected_tools": detected_tools,
            "pending_tool": pending_tool,
            "tool_description": tool_description,
            "requires_confirmation": requires_confirmation,
            "agent_delegate": agent_delegate,
            "task_analysis": task_analysis,
        }
        # Strip command prefixes so downstream nodes get clean queries
        if stripped_message is not None:
            result["message"] = stripped_message
        return result

    # ═══ FAST PATHS — no LLM call needed ═══

    # E2: Command prefix routing
    if msg_lower.startswith("/swarm "):
        stripped = message[7:]  # len("/swarm ") == 7
        logger.info("Fast path: swarm (command prefix /swarm)")
        return _result("kimi-thinking", "Command prefix /swarm → agent swarm",
                        agent_delegate="swarm",
                        stripped_message=stripped,
                        task_analysis={"intent": "research", "complexity": "complex",
                                       "capabilities_needed": ["web_search", "chain_of_thought"],
                                       "needs_current_info": True, "needs_code": False,
                                       "needs_x_twitter": False, "needs_deep_reasoning": True,
                                       "verification_strategy": "source_check",
                                       "recommended_route": "kimi-thinking", "synthesis_route": None})
    if msg_lower.startswith("/research "):
        stripped = message[10:]  # len("/research ") == 10
        logger.info("Fast path: research agent (command prefix /research)")
        return _result("gemini-flash", "Command prefix /research → research agent",
                        agent_delegate="research",
                        stripped_message=stripped,
                        task_analysis={"intent": "research", "complexity": "complex",
                                       "capabilities_needed": ["web_search"],
                                       "needs_current_info": True, "needs_code": False,
                                       "needs_x_twitter": False, "needs_deep_reasoning": False,
                                       "verification_strategy": "source_check",
                                       "recommended_route": "gemini-flash", "synthesis_route": None})
    # /improve — self-improvement mode
    if msg_lower.startswith("/improve "):
        remainder = message[9:].strip()  # len("/improve ") == 9
        if remainder:
            logger.info("Fast path: self-improve (command prefix /improve)")
            return _result("claude-code", "Command prefix /improve \u2192 self-improvement",
                            agent_delegate="self_improve",
                            stripped_message=remainder)

    if msg_lower.startswith("/deep "):
        stripped = message[6:]  # len("/deep ") == 6
        logger.info("Fast path: deep research (command prefix /deep)")
        return _result("kimi-thinking", "Command prefix /deep → deep research mode",
                        agent_delegate="swarm",
                        stripped_message=stripped,
                        task_analysis={"intent": "research", "complexity": "complex",
                                       "capabilities_needed": ["web_search", "x_search", "chain_of_thought"],
                                       "needs_current_info": True, "needs_code": False,
                                       "needs_x_twitter": True, "needs_deep_reasoning": True,
                                       "verification_strategy": "source_check",
                                       "recommended_route": "kimi-thinking", "synthesis_route": None})

    if model_override:
        route_name = OVERRIDE_MAP.get(model_override)
        if not route_name:
            route_reason = f"Unknown override '{model_override}', falling back to Kimi Instant"
            route_name = "kimi-instant"
        elif model_override == "gpt-5.2":
            route_reason = "Fallback to Kimi Instant: GPT-5.2 API key not configured"
        else:
            route_reason = f"Manual override: {model_override}"
        logger.info(f"Fast path: {route_name} ({route_reason})")
        return _result(route_name, route_reason)

    if has_image:
        logger.info("Fast path: kimi-vision (image attached)")
        return _result("kimi-vision", "Image attached → Kimi Vision")

    if YOUTUBE_RE.search(message) or "youtube" in msg_lower:
        logger.info("Fast path: gemini-pro (YouTube)")
        return _result("gemini-pro", "YouTube video → Gemini Pro")

    # E1: Simple query fast path — skip LLM classification for short, simple messages
    # A7: factual questions NEVER fast-path — they need search grounding
    has_factual = bool(_FACTUAL_INDICATORS_RE.search(msg_lower))
    if len(message) < 50 and not _SIMPLE_SKIP_RE.search(message) and not has_image and not has_factual:
        logger.info(f"Fast path: kimi-instant (simple query, {len(message)} chars)")
        return _result("kimi-instant", f"Simple query fast path ({len(message)} chars)")

    # ═══ INTELLIGENT PATH — LLM-based task analysis ═══

    from app.orchestration.task_analyzer import analyze_task

    # Get memory context for the analyzer (best-effort)
    memory_context = None
    try:
        from app.memory.mem0_manager import memory_manager
        memory_context = await memory_manager.get_relevant_context(message, user_id=user_id)
    except Exception as e:
        logger.warning(f"Memory context for analysis failed: {e}")

    analysis = await analyze_task(message, memory_context=memory_context, has_image=has_image)

    route_name = analysis.recommended_route
    route_reason = (
        f"Task analysis: {analysis.intent}, complexity={analysis.complexity}, "
        f"caps={analysis.capabilities_needed}"
    )

    # ── Check learned preferences ──
    try:
        from app.memory.preference_tracker import preference_tracker
        preferred = await preference_tracker.get_preferred_model(analysis.intent)
        if preferred and preferred != route_name:
            logger.info(
                f"Learned preference: overriding {route_name} → {preferred} "
                f"for {analysis.intent} tasks"
            )
            route_reason += f" [preference: {preferred}]"
            route_name = preferred
            analysis.recommended_route = preferred
    except Exception as e:
        logger.debug(f"Preference check failed: {e}")

    # E4: Conversation continuity — boost complexity for multi-turn conversations
    conversation_history = state.get("conversation_history", [])
    if len(conversation_history) >= 5 and analysis.complexity == "simple":
        analysis.complexity = "moderate"
        route_reason += " [boosted: 5+ turn conversation]"

    logger.info(f"Intelligent routing: {route_name} ({route_reason})")

    # ── Agent delegation based on analysis complexity ──
    agent_delegate = None
    if not pending_tool and len(message) >= 30:
        if analysis.needs_code and analysis.complexity in ("complex", "moderate"):
            agent_delegate = "coder"
        elif analysis.complexity == "complex":
            if analysis.intent == "research" or (analysis.needs_current_info and analysis.needs_deep_reasoning):
                agent_delegate = "swarm"
            elif analysis.intent == "analysis":
                agent_delegate = "swarm"

    # Moderate complexity with multiple capabilities → swarm (better than single-agent multi-source)
    if not agent_delegate and not pending_tool and analysis.complexity == "moderate":
        caps = analysis.capabilities_needed
        if len(caps) >= 2 and len(message) >= 30:
            agent_delegate = "swarm"

    # Browser delegation from skill detection (unchanged)
    if not agent_delegate and skill_matches and not model_override:
        if any(m.skill == "browser-use" for m in skill_matches):
            agent_delegate = "browser"

    # Serialize analysis for downstream nodes
    task_analysis_dict = {
        "intent": analysis.intent,
        "complexity": analysis.complexity,
        "capabilities_needed": analysis.capabilities_needed,
        "needs_current_info": analysis.needs_current_info,
        "needs_code": analysis.needs_code,
        "needs_x_twitter": analysis.needs_x_twitter,
        "needs_deep_reasoning": analysis.needs_deep_reasoning,
        "verification_strategy": analysis.verification_strategy,
        "synthesis_route": analysis.synthesis_route,
        "recommended_route": analysis.recommended_route,
    }

    return _result(route_name, route_reason, agent_delegate=agent_delegate, task_analysis=task_analysis_dict)
