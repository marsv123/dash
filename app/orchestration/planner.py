"""Execution Planner — turns task analysis into multi-step execution plans."""

import logging
import re
from dataclasses import dataclass, field
from app.orchestration.task_analyzer import TaskAnalysis

logger = logging.getLogger(__name__)

# Tech keywords that signal the answer would benefit from current web search.
# Used as a heuristic when the analyzer doesn't flag needs_current_info.
_TECH_RE = re.compile(
    r'\b(react|vue|angular|svelte|next\.?js|nuxt|remix|gatsby|astro|'
    r'tailwind|bootstrap|shadcn|'
    r'typescript|deno|bun|vite|webpack|esbuild|turbopack|'
    r'kubernetes|k8s|docker|terraform|pulumi|aws|gcp|azure|'
    r'postgres|mongodb|redis|kafka|drizzle|prisma|'
    r'fastapi|django|flask\s*(app|api|server|route)|express\.?js|nest\.?js|hono|'
    r'rust\s*(lang|programming|compiler|crate|cargo)|golang|go\s*lang|swift\s*(ui|lang|programming)|kotlin|zig\s*(lang|build)|'
    r'graphql|grpc|trpc|websocket|'
    r'nextauth|auth\.?js|supabase|firebase|clerk|'
    r'vercel|netlify|railway|fly\.io|cloudflare|'
    r'openai|anthropic|langchain|llamaindex|ollama|'
    r'playwright|cypress|vitest|jest)\b',
    re.IGNORECASE,
)

# Safety: these providers must NEVER be auto-triggered as enrichment steps.
# Only skill detection + user confirmation can activate them.
_NEVER_AUTO_PROVIDERS = {"browser-use", "aider", "scrapy"}


@dataclass
class PlanStep:
    capability: str          # "web_search", "x_search", "code_generation", "memory", "synthesize"
    provider: str            # route name: "gemini-flash", "claude-code", etc.
    query: str               # what to ask this provider
    is_enrichment: bool      # True = feeds into synthesis, False = is the final answer
    system_prompt_override: str | None = None  # Override system prompt for this step


@dataclass
class ExecutionPlan:
    tier: str                # "instant" | "enhanced" | "multi_source" | "agent"
    parallel_steps: list[PlanStep] = field(default_factory=list)   # run simultaneously
    synthesis_step: PlanStep | None = None                          # runs after parallel steps
    agent_delegate: str | None = None                               # if tier == "agent"
    verification_strategy: str = "none"


def build_plan(analysis: TaskAnalysis, message: str, memory_context: str | None = None) -> ExecutionPlan:
    """Build an execution plan from a task analysis."""

    # === Proactive enrichment: auto-add web_search for tech topics ===
    caps = list(analysis.capabilities_needed)  # mutable copy
    # Don't add web_search for code intent — "Write fibonacci in Rust" doesn't need search.
    # Only add for analysis/factual_current where tech context matters.
    if (
        analysis.intent in ("analysis", "factual_current")
        and "web_search" not in caps
        and _TECH_RE.search(message)
    ):
        caps.append("web_search")
        analysis = TaskAnalysis(
            intent=analysis.intent,
            needs_current_info=True,
            needs_x_twitter=analysis.needs_x_twitter,
            needs_code=analysis.needs_code,
            needs_deep_reasoning=analysis.needs_deep_reasoning,
            needs_creative=analysis.needs_creative,
            needs_visual=analysis.needs_visual,
            complexity=analysis.complexity,
            capabilities_needed=caps,
            verification_strategy=analysis.verification_strategy,
            recommended_route=analysis.recommended_route,
            synthesis_route=analysis.synthesis_route,
        )
        logger.info(f"Proactive enrichment: auto-added web_search (tech topic detected in message)")

    # === AGENT TIER: delegate to existing sub-graphs ===
    if analysis.complexity == "complex":
        agent = None
        if analysis.needs_code and analysis.intent == "code":
            agent = "coder"
        elif analysis.intent == "research":
            agent = "research"
        elif analysis.intent == "analysis":
            agent = "analyst"
        elif analysis.intent == "x_twitter":
            # Deep X research
            return ExecutionPlan(
                tier="enhanced",
                parallel_steps=[],
                synthesis_step=PlanStep(
                    capability="x_search", provider="grok-deep",
                    query=message, is_enrichment=False,
                ),
                verification_strategy=analysis.verification_strategy,
            )

        if agent:
            return ExecutionPlan(
                tier="agent", agent_delegate=agent,
                verification_strategy=analysis.verification_strategy,
            )

    # === INSTANT TIER: simple single call ===
    caps = analysis.capabilities_needed
    if analysis.complexity == "simple" and len(caps) <= 1:
        return ExecutionPlan(
            tier="instant",
            parallel_steps=[],
            synthesis_step=PlanStep(
                capability=caps[0] if caps else "general",
                provider=analysis.recommended_route,
                query=message,
                is_enrichment=False,
            ),
            verification_strategy=analysis.verification_strategy,
        )

    # === ENHANCED TIER: single call but with the RIGHT provider ===
    if analysis.complexity == "moderate" and len(caps) == 1:
        return ExecutionPlan(
            tier="enhanced",
            parallel_steps=[],
            synthesis_step=PlanStep(
                capability=caps[0],
                provider=analysis.recommended_route,
                query=message,
                is_enrichment=False,
            ),
            verification_strategy=analysis.verification_strategy,
        )

    # === MULTI-SOURCE TIER: parallel enrichment + synthesis ===
    # Safety: only auto-trigger read-only enrichment (search, memory).
    # Never auto-trigger browser-use, aider, or scrapy.
    parallel = []

    # Add web search if needed
    if analysis.needs_current_info and not analysis.needs_x_twitter:
        parallel.append(PlanStep(
            capability="web_search",
            provider="gemini-flash",
            query=message,  # Gemini will use Google Search grounding
            is_enrichment=True,
            system_prompt_override="Search for current, factual information about this topic. Cite sources.",
        ))

    # Add X search if needed
    if analysis.needs_x_twitter:
        parallel.append(PlanStep(
            capability="x_search",
            provider="grok-regular",
            query=message,
            is_enrichment=True,
            system_prompt_override="Search X/Twitter for real posts and discussions about this topic. Cite specific posts.",
        ))

    # Add memory context as a "step" (it's already retrieved, just needs to be included)
    if memory_context and "memory" in caps:
        parallel.append(PlanStep(
            capability="memory",
            provider="memory",  # special: not an LLM call, just pass through
            query=memory_context,
            is_enrichment=True,
        ))

    # Cost-aware synthesis provider selection
    if analysis.needs_code or analysis.needs_deep_reasoning:
        synth_provider = "claude-code"  # Best quality for code/reasoning ($$)
    elif analysis.complexity == "complex":
        synth_provider = "kimi-thinking"  # Good reasoning, much cheaper than Claude
    else:
        synth_provider = analysis.synthesis_route or "kimi-instant"  # Simple synthesis, cheapest

    # If we have parallel steps, add a synthesis step
    if parallel:
        synthesis = PlanStep(
            capability="synthesize",
            provider=synth_provider,
            query=message,
            is_enrichment=False,
            system_prompt_override=(
                "You are synthesizing information from multiple sources to give the best possible answer. "
                "The user's original question and enrichment data from web search, social media, and/or "
                "user memory are provided below. Synthesize these into a comprehensive, accurate response. "
                "Cite sources where relevant. Address the user's specific context if memory is provided. "
                "The final response MUST cite sources from all enrichment tracks. "
                "Mark any claim that lacks a source as \u26a0\ufe0f UNVERIFIED."
            ),
        )
        return ExecutionPlan(
            tier="multi_source",
            parallel_steps=parallel,
            synthesis_step=synthesis,
            verification_strategy=analysis.verification_strategy,
        )

    # Fallback: enhanced single call
    return ExecutionPlan(
        tier="enhanced",
        parallel_steps=[],
        synthesis_step=PlanStep(
            capability=caps[0] if caps else "general",
            provider=analysis.recommended_route,
            query=message,
            is_enrichment=False,
        ),
        verification_strategy=analysis.verification_strategy,
    )
