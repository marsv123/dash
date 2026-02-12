"""LLM Execution Node — calls the selected model and returns the response.

Replaces the second half of BrainRouter.process().
"""

import asyncio
import logging
import threading
from app.orchestration.state import DASHState
from app.llm.kimi import KimiClient
from app.llm.gemini import GeminiClient
from app.llm.grok import GrokClient
from app.llm.grok_deep import GrokDeepClient
from app.llm.claude import ClaudeClient
from app.llm.base import LLMRequest

logger = logging.getLogger(__name__)

# ── Client registry (instantiated once at import time) ──
_CLIENTS = {
    "kimi-instant": KimiClient("instant"),
    "kimi-thinking": KimiClient("thinking"),
    "kimi-vision": KimiClient("vision"),
    "gemini-flash": GeminiClient("flash"),
    "gemini-pro": GeminiClient("pro"),
    "gemini-deep": GeminiClient("deep_research"),
    "grok-regular": GrokClient(),
    "grok-deep": GrokDeepClient(),
    "claude-code": ClaudeClient(),
}


def reload_clients():
    """Rebuild all clients with fresh settings (call after reload_settings)."""
    global _CLIENTS
    _CLIENTS = {
        "kimi-instant": KimiClient("instant"),
        "kimi-thinking": KimiClient("thinking"),
        "kimi-vision": KimiClient("vision"),
        "gemini-flash": GeminiClient("flash"),
        "gemini-pro": GeminiClient("pro"),
        "gemini-deep": GeminiClient("deep_research"),
        "grok-regular": GrokClient(),
        "grok-deep": GrokDeepClient(),
        "claude-code": ClaudeClient(),
    }

# ── Route-specific system prompt additions ──
_ROUTE_PROMPTS: dict[str, str] = {
    "gemini-flash": (
        "You have access to Google Search and can retrieve current, real-time information. "
        "Use search grounding to provide up-to-date answers with sources."
    ),
    "gemini-pro": (
        "You have access to Google Search and can retrieve current, real-time information. "
        "Use search grounding for thorough answers with sources. You excel at multimodal tasks."
    ),
    "gemini-deep": (
        "You have access to Google Search and can retrieve current, real-time information. "
        "Use search grounding to conduct thorough, comprehensive research with sources."
    ),
    "grok-regular": (
        "You have live access to X/Twitter via x_search. Use it to find real posts, "
        "threads, and current discussions. Provide specific posts and sources in your response."
    ),
    "grok-deep": (
        "You have live access to X/Twitter via x_search. Use it to find real posts, "
        "threads, and current discussions. Provide specific posts and sources in your response."
    ),
    "claude-code": (
        "You are an expert senior software engineer. Provide clean, well-structured code "
        "with clear explanations. Follow best practices and consider edge cases."
    ),
}

# ── Base system prompt (built once, cached) ──
_base_prompt_lock = threading.Lock()
_base_prompt_cache: str | None = None


def _get_base_system_prompt() -> str:
    """Build the base system prompt, advertising only actually-available capabilities."""
    global _base_prompt_cache
    if _base_prompt_cache is not None:
        return _base_prompt_cache
    with _base_prompt_lock:
        if _base_prompt_cache is not None:
            return _base_prompt_cache

        lines = [
            "You are DASH, a powerful personal AI assistant with access to the following capabilities:",
            "",
            "- **Memory** — You remember past conversations and user preferences via persistent memory.",
            "- **Web Search** — You can search the web for current information via Google Search (Gemini).",
            "- **X/Twitter Search** — You can search X/Twitter for real-time posts and discussions via Grok.",
        ]

        browser_ok = False
        try:
            from app.tools.browser import BROWSER_USE_AVAILABLE
            browser_ok = BROWSER_USE_AVAILABLE
        except ImportError:
            pass
        if browser_ok:
            lines.append(
                "- **Web Browsing** — You can browse websites, fill forms, extract data, "
                "and interact with web pages using Browser-Use."
            )

        aider_ok = False
        try:
            from app.tools.aider import AIDER_AVAILABLE, GIT_REPO_EXISTS
            aider_ok = AIDER_AVAILABLE and GIT_REPO_EXISTS
        except ImportError:
            pass
        if aider_ok:
            lines.append(
                "- **Code Modification** — You can create, refactor, and fix code "
                "in the DASH repository using Aider."
            )

        scrapy_ok = False
        try:
            from app.tools.scraper import SCRAPY_AVAILABLE
            scrapy_ok = SCRAPY_AVAILABLE
        except ImportError:
            pass
        if scrapy_ok:
            lines.append(
                "- **Web Crawling** — You can crawl websites systematically, following links "
                "and extracting structured data from multiple pages using Scrapy."
            )

        lines.append("")
        lines.append(
            "When a user asks you to do something that requires one of these tools, "
            "confidently describe what you'll do and let them know the tool will be activated. "
            "NEVER say \"I can't browse the web\" or \"I can't modify files\" if those "
            "capabilities are listed above — you DO have them."
        )

        from app.core.prompts import CITATION_CLAUSE, ANTI_HALLUCINATION_CLAUSE
        _base_prompt_cache = "\n".join(lines) + CITATION_CLAUSE + ANTI_HALLUCINATION_CLAUSE
        return _base_prompt_cache


def clear_base_prompt_cache():
    """Clear the base system prompt cache (call after reload_settings)."""
    global _base_prompt_cache
    with _base_prompt_lock:
        _base_prompt_cache = None


# Model-specific context budgets for conversation history
# (conservative — leaves room for system prompt + response)
_MODEL_HISTORY_LIMITS = {
    "kimi-instant": 8000,
    "kimi-thinking": 16000,
    "kimi-vision": 8000,
    "gemini-flash": 32000,
    "gemini-pro": 64000,
    "gemini-deep": 64000,
    "claude-code": 16000,
    "grok-regular": 8000,
    "grok-deep": 16000,
}


def _get_history_limit(route: str) -> int:
    """Get the context history token budget for a given route."""
    return _MODEL_HISTORY_LIMITS.get(route, 8000)


_ALLOWED_HISTORY_ROLES = {"user", "assistant"}


def _sanitize_history(history: list[dict]) -> list[dict]:
    """H4: Strip control chars, validate roles, enforce alternation in conversation history."""
    sanitized = []
    last_role = None
    for m in history:
        role = m.get("role", "")
        if role not in _ALLOWED_HISTORY_ROLES:
            continue
        content = str(m.get("content", ""))[:16000]
        content = ''.join(c for c in content if ord(c) >= 32 or c in '\n\t')

        # Q40: Enforce role alternation — merge consecutive same-role messages
        if role == last_role:
            if sanitized:
                sanitized[-1]["content"] += f"\n\n{content}"
            continue

        sanitized.append({"role": role, "content": content})
        last_role = role

    # Ensure history starts with "user" (required by Claude)
    while sanitized and sanitized[0]["role"] != "user":
        sanitized.pop(0)

    return sanitized


def _truncate_history(history: list[dict], max_tokens: int = 8000) -> list[dict]:
    """Trim oldest messages so total estimated tokens stays under budget."""
    if not history:
        return []
    # Estimate: ~4 chars per token
    total = sum(len(m.get("content", "")) for m in history) // 4
    trimmed = list(history)
    while total > max_tokens and len(trimmed) > 1:
        removed = trimmed.pop(0)
        total -= len(removed.get("content", "")) // 4
    if total > max_tokens and trimmed:
        # Single message still over budget — keep it but truncate content
        trimmed[0] = {**trimmed[0], "content": trimmed[0].get("content", "")[:max_tokens * 4]}
    logger.debug(f"History truncation: {len(history)} msgs → {len(trimmed)} msgs, ~{total} tokens")
    return trimmed


async def llm_node(state: DASHState) -> dict:
    """Execute the LLM call and return the response."""
    from app.memory.mem0_manager import memory_manager

    route_name = state["route_name"]
    client = _CLIENTS.get(route_name)

    if not client:
        # Q20: Handle virtual routes that should have been handled by the planner
        if route_name == "multi_source":
            logger.warning("multi_source route reached llm_node directly, falling back to gemini-flash")
            client = _CLIENTS.get("gemini-flash") or _CLIENTS.get("kimi-instant")
        if not client:
            return {
                "response_content": f"Error: Unknown route '{route_name}'",
                "response_model": "none",
                "response_mode": "error",
                "input_tokens": 0,
                "output_tokens": 0,
            }

    # ── Build system prompt ──
    system_prompt = _get_base_system_prompt()

    route_prompt = _ROUTE_PROMPTS.get(route_name)
    if route_prompt:
        system_prompt += f"\n\n{route_prompt}"

    if state.get("file_context"):
        system_prompt += f"\n\n{state['file_context']}"

    # Memory context
    memory_context = await memory_manager.get_relevant_context(
        state["message"], user_id=state.get("user_id", "dash_user")
    )
    if memory_context:
        system_prompt += f"\n\n{memory_context}"

    # If a tool was detected, instruct the LLM to acknowledge it
    pending = state.get("pending_tool")
    if pending:
        tool_desc = state.get("tool_description", "")
        if pending == "browser-use":
            system_prompt += (
                f"\n\nThe user's request involves web browsing. Browser-Use will be "
                f"activated to: {tool_desc}. Acknowledge this — tell the user what "
                "the browser will do, and that they'll need to confirm before it runs."
            )
        elif pending == "aider":
            system_prompt += (
                f"\n\nThe user's request involves code modification. Aider will be "
                f"activated to: {tool_desc}. Acknowledge this — tell the user what "
                "changes will be made on a staging branch, and that they'll review "
                "the diff before approving."
            )

    # Sanitize then truncate conversation history to fit within a model-specific token budget
    history_limit = _get_history_limit(route_name)
    history = _sanitize_history(state.get("conversation_history", []))
    history = _truncate_history(history, max_tokens=history_limit)

    request = LLMRequest(
        message=state["message"],
        image=state.get("image"),
        conversation_history=history,
        system_prompt=system_prompt,
    )

    # ── Try primary (with one retry), then fallback to kimi-instant ──
    try:
        if not client.is_configured():
            raise RuntimeError(f"{route_name} not configured (missing API key)")
        response = await client.generate(request)
    except Exception as first_error:
        # Retry once if client is configured (missing API key won't fix itself)
        if client.is_configured():
            logger.warning(f"{route_name} failed (attempt 1), retrying in 2s...")
            await asyncio.sleep(2)
            try:
                response = await client.generate(request)
                return {
                    "response_content": response.content,
                    "response_model": response.model,
                    "response_mode": response.mode,
                    "input_tokens": response.input_tokens,
                    "output_tokens": response.output_tokens,
                }
            except Exception as retry_error:
                logger.warning(f"{route_name} retry also failed ({retry_error}), falling back to kimi-instant")
                first_error = retry_error

        # Fall back to kimi-instant
        fallback = _CLIENTS["kimi-instant"]
        if client is fallback or not fallback.is_configured():
            return {
                "response_content": f"All LLM providers failed: {first_error}",
                "response_model": "none",
                "response_mode": "error",
                "input_tokens": 0,
                "output_tokens": 0,
            }
        logger.warning(f"{route_name} failed ({first_error}), falling back to kimi-instant")
        response = await fallback.generate(request)
        return {
            "response_content": response.content,
            "response_model": response.model,
            "response_mode": response.mode,
            "input_tokens": response.input_tokens,
            "output_tokens": response.output_tokens,
            "route_reason": state.get("route_reason", "") + f" [FALLBACK: {route_name} failed]",
        }

    return {
        "response_content": response.content,
        "response_model": response.model,
        "response_mode": response.mode,
        "input_tokens": response.input_tokens,
        "output_tokens": response.output_tokens,
    }
