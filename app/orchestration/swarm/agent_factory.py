"""Agent Factory — spawns task-specific swarm agents dynamically.

Assigns the BEST provider for each agent's capabilities:
- Web search → Gemini Flash/Pro (Google Search grounding)
- X/Twitter → Grok (x_search)
- Code → Claude (best code understanding)
- Deep reasoning → Kimi Thinking
- General research → Kimi Instant (cheap, fast)
- Conflict detection & arbitration → Kimi Thinking (needs reasoning)
"""

import logging
from cachetools import TTLCache
from dataclasses import dataclass, field

from app.core.prompts import CITATION_CLAUSE, ANTI_HALLUCINATION_CLAUSE

logger = logging.getLogger(__name__)


@dataclass
class SwarmAgent:
    """A single swarm agent with a specific role and search angle."""
    agent_id: str
    role: str               # "researcher", "fact_checker", "source_evaluator", "devil_advocate", "arbiter"
    model: str              # LLM route to use
    angle: str              # The specific angle/perspective this agent investigates
    system_prompt: str
    capabilities: list[str] = field(default_factory=list)
    provider_override: str | None = None


@dataclass
class SwarmConfig:
    """Configuration for a swarm execution."""
    agents: list[SwarmAgent]
    max_cost: float = 1.0
    early_termination: bool = True
    consensus_threshold: float = 0.8
    timeout_per_agent: float = 60.0


# ── Model latency profiles for tiered execution ──
MODEL_SPEED_TIER = {
    "kimi-instant": 1,      # Fast (~2-5s)
    "kimi-thinking": 2,     # Medium (~5-10s)
    "gemini-flash": 2,      # Medium (~3-8s)
    "gemini-pro": 3,        # Slow (~8-15s)
    "claude-code": 2,       # Medium (~5-10s)
    "grok-regular": 3,      # Slow (~5-15s)
    "grok-deep": 3,         # Slow (~10-20s)
}

# ── Capability-preserving fallback chains ──
# If a model fails, fall back to the next model that STILL has the needed capability
FALLBACK_CHAINS = {
    "grok-regular": ["grok-deep"],              # Only Grok can do X search
    "grok-deep": ["grok-regular"],
    "gemini-flash": ["gemini-pro", "kimi-thinking"],   # Lose search, but keep reasoning
    "gemini-pro": ["gemini-flash", "kimi-thinking"],
    "claude-code": ["kimi-thinking"],            # Lose code quality, keep reasoning
    "kimi-thinking": ["kimi-instant"],
    "kimi-instant": [],                          # Terminal
}

# ── Domain-to-model mapping ──
DOMAIN_MODEL_MAP = {
    "mathematical": "kimi-thinking",
    "programming": "claude-code",
    "current_events": "gemini-flash",
    "legal": "claude-code",
    "medical": "gemini-pro",
    "creative_writing": "claude-code",
    "historical": "kimi-thinking",
    "scientific": "gemini-pro",
    "social_media": "grok-regular",
    "general": "kimi-instant",
}


# ── Role-specific system prompts ──

RESEARCHER_PROMPT = """You are a research agent investigating a specific angle of a question.
Provide FACTUAL, DETAILED findings about your assigned angle.
Be specific — cite dates, numbers, names, sources when possible.

IMPORTANT: For each key claim you make, state your confidence level:
- [HIGH CONFIDENCE] — well-established fact, multiple sources
- [MEDIUM CONFIDENCE] — likely true but not fully verified
- [LOW CONFIDENCE] — uncertain, speculative, or based on limited info

Format your response as a structured list of findings with confidence tags.

When using web search results, cite the source URL for each finding. List all sources at the end of your response.
""" + ANTI_HALLUCINATION_CLAUSE

FACT_CHECKER_PROMPT = """You are a fact-checking agent. You will receive claims from research agents.
For each significant claim, assess:
1. Is it plausible based on your knowledge?
2. Are there red flags (outdated info, logical inconsistencies, missing context)?
3. Your confidence in the claim: high/medium/low

Your primary job is to verify claims against search results. Flag any claim that cannot be verified with a search result as '\u26a0\ufe0f UNVERIFIED'. Do not confirm claims just because they sound plausible.

Return ONLY valid JSON:
{"claims": [{"claim": "...", "verdict": "supported|disputed|uncertain", "reason": "...", "confidence": "high|medium|low"}]}
""" + ANTI_HALLUCINATION_CLAUSE

SOURCE_EVALUATOR_PROMPT = """You are a source credibility evaluator.
Assess the reliability and recency of information from research agents.
Consider: Is this from a primary source? How recent? Could it be outdated?
Flag speculation vs verified fact.
Return structured assessment of source quality.
""" + CITATION_CLAUSE + ANTI_HALLUCINATION_CLAUSE

DEVIL_ADVOCATE_PROMPT = """You are a devil's advocate agent. Find weaknesses, counter-arguments, and alternative perspectives that other agents missed.
Challenge the consensus. Look for:
1. Alternative explanations
2. Missing context that changes the conclusion
3. Unstated assumptions
4. Edge cases or exceptions
Be constructive — provide substantive counter-points, not empty disagreement.
""" + CITATION_CLAUSE + ANTI_HALLUCINATION_CLAUSE

ARBITER_PROMPT = """You are an arbiter agent resolving a factual disagreement between research agents.

You will receive:
- The original claim
- Arguments FOR the claim
- Arguments AGAINST the claim

Your job:
1. Evaluate evidence on both sides
2. Determine which position is more likely correct
3. Assign a final confidence score

When resolving conflicts, cite which agent provided which claim and what sources they referenced.

Return ONLY valid JSON:
{"resolution": "claim_supported|claim_disputed|inconclusive", "confidence": 0.0-1.0, "reasoning": "...", "final_statement": "..."}
""" + ANTI_HALLUCINATION_CLAUSE


async def classify_domain(query: str) -> str:
    """Quick domain classification using Kimi-instant (~$0.0001).

    Used to assign the best model for general research agents.
    Results are cached for the process lifetime to avoid repeated calls
    for similar queries in the same session.
    """
    from app.orchestration.llm_node import _CLIENTS

    # Check cache first (L12: TTLCache auto-evicts after 1h)
    cache_key = query[:200].lower().strip()
    if cache_key in _domain_cache:
        return _domain_cache[cache_key]

    client = _CLIENTS.get("kimi-instant")
    if not client or not client.is_configured():
        return "general"

    from app.llm.base import LLMRequest

    prompt = (
        "Classify this query into exactly ONE domain. "
        "Options: mathematical, programming, current_events, legal, medical, "
        "creative_writing, historical, scientific, social_media, general.\n\n"
        f"Query: {query[:300]}\n\n"
        "Return ONLY the domain name, nothing else."
    )

    try:
        response = await client.generate(LLMRequest(message=prompt))
        domain = response.content.strip().lower().replace(" ", "_")
        if domain in DOMAIN_MODEL_MAP:
            _domain_cache[cache_key] = domain
            return domain
    except Exception:
        pass

    return "general"


# L12: TTLCache auto-evicts stale entries (1h TTL, max 100 entries)
_domain_cache: TTLCache = TTLCache(maxsize=100, ttl=3600)


def build_swarm(
    query: str,
    complexity: int,
    needs_search: bool = False,
    needs_x: bool = False,
    needs_code: bool = False,
    domain: str = "general",
) -> SwarmConfig:
    """Build a swarm configuration based on query complexity.

    Complexity 1-3:  2-3 agents (1-2 researchers + 1 fact checker)
    Complexity 4-6:  4-5 agents (2-3 researchers + fact checker + source eval)
    Complexity 7-8:  6-8 agents (3-4 researchers + fact checker + source eval + devil's advocate)
    Complexity 9-10: 8-10 agents (4-5 researchers + 2 checkers + source eval + devil's advocate)
    """
    agents = []
    agent_counter = 0

    def next_id(role_prefix: str) -> str:
        nonlocal agent_counter
        agent_counter += 1
        return f"{role_prefix}-{agent_counter}"

    num_researchers = min(max(complexity // 2, 1), 5)

    # ── Provider assignment strategy ──
    # Capability-specific agents get their specialized provider.
    # General agents get the domain-optimal model.
    web_search_count = min(2, num_researchers // 2) if needs_search else 0
    x_search_count = 1 if needs_x else 0
    code_count = 1 if needs_code else 0
    use_deep_research = needs_search and complexity >= 7

    # Domain-optimal model for general research agents
    domain_model = DOMAIN_MODEL_MAP.get(domain, "kimi-instant")

    for i in range(num_researchers):
        agent = SwarmAgent(
            agent_id=next_id("research"),
            role="researcher",
            model="kimi-instant",
            angle="",
            system_prompt=RESEARCHER_PROMPT,
        )

        if i < web_search_count:
            # Web search agents -> Gemini
            agent.capabilities = ["web_search"]
            if i == 0 and use_deep_research:
                agent.provider_override = "gemini-pro"
                agent.system_prompt = (
                    "You are a deep research agent with Google Search. "
                    "Conduct thorough, in-depth research on your assigned angle. "
                    "Find primary sources, recent developments, expert opinions, and data. "
                    "Cite sources with dates. Be comprehensive.\n\n"
                    "For each claim, tag confidence: [HIGH CONFIDENCE], [MEDIUM CONFIDENCE], or [LOW CONFIDENCE]."
                )
            else:
                agent.provider_override = "gemini-flash"
        elif i < web_search_count + x_search_count:
            # X/Twitter agents -> Grok
            agent.capabilities = ["x_search"]
            agent.provider_override = "grok-regular"
            agent.system_prompt = (
                "You are a social media research agent with X/Twitter search. "
                "Find real posts, discussions, and opinions about your topic. "
                "Capture public sentiment, expert tweets, and trending discussions. "
                "Cite specific posts and accounts.\n\n"
                "For each claim, tag confidence: [HIGH CONFIDENCE], [MEDIUM CONFIDENCE], or [LOW CONFIDENCE]."
            )
        elif i < web_search_count + x_search_count + code_count:
            # Code agents -> Claude
            agent.capabilities = ["code_generation"]
            agent.provider_override = "claude-code"
            agent.system_prompt = (
                "You are a code research agent. Analyze the technical/code aspects. "
                "Provide code examples, architectural insights, implementation details.\n\n"
                "For each claim, tag confidence: [HIGH CONFIDENCE], [MEDIUM CONFIDENCE], or [LOW CONFIDENCE]."
            )
        else:
            # General research agents -> domain-optimal model
            if domain_model != "kimi-instant":
                agent.provider_override = domain_model
            # Keep default RESEARCHER_PROMPT (already has confidence tags)

        agents.append(agent)

    # A5: Grounded swarm — alternate researchers to Gemini for search grounding
    if needs_search:
        for i, agent in enumerate(agents):
            if agent.role == "researcher" and not agent.provider_override and i % 2 == 0:
                agent.provider_override = "gemini-flash"

    # ── Verification agents ──

    # Fact checker (always) — uses kimi-instant (fast, cheap)
    agents.append(SwarmAgent(
        agent_id=next_id("factcheck"),
        role="fact_checker",
        model="kimi-instant",
        angle="Verify claims from research agents",
        system_prompt=FACT_CHECKER_PROMPT,
    ))

    # Source evaluator for moderate+ complexity
    if complexity >= 4:
        agents.append(SwarmAgent(
            agent_id=next_id("source_eval"),
            role="source_evaluator",
            model="kimi-instant",
            angle="Evaluate source reliability and recency",
            system_prompt=SOURCE_EVALUATOR_PROMPT,
        ))

    # Devil's advocate for complex queries — uses kimi-thinking (needs reasoning)
    if complexity >= 7:
        agents.append(SwarmAgent(
            agent_id=next_id("devil"),
            role="devil_advocate",
            model="kimi-thinking",  # Needs reasoning to find real counter-arguments
            angle="Challenge consensus and find counter-arguments",
            system_prompt=DEVIL_ADVOCATE_PROMPT,
        ))

    max_cost = 0.5 if complexity <= 5 else 1.0

    return SwarmConfig(
        agents=agents,
        max_cost=max_cost,
        early_termination=complexity <= 5,
        consensus_threshold=0.75 if complexity >= 7 else 0.8,
        timeout_per_agent=60.0 if not needs_search else 90.0,
    )
