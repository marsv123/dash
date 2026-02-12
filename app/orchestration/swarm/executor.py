"""Swarm Executor — runs the full agent swarm lifecycle.

Enhanced features:
- Tiered execution: fast agents first, slow agents second
- Early termination: stop if fast agents reach consensus
- Runtime cost tracking with kill switch
- Capability-preserving fallback chains
- Content-aware synthesis model selection
- Dynamic confidence extraction from agent responses
"""

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Callable, Awaitable

from app.llm.base import LLMRequest
from app.orchestration.swarm.agent_factory import (
    SwarmConfig, SwarmAgent, build_swarm, classify_domain,
    MODEL_SPEED_TIER, FALLBACK_CHAINS,
)
from app.orchestration.swarm.angle_generator import generate_angles
from app.orchestration.swarm.consensus import (
    Finding, extract_confidence, detect_conflicts, resolve_conflict,
    calculate_consensus_score, ConsensusResult,
)

logger = logging.getLogger(__name__)


@dataclass
class SwarmResult:
    """Final result from swarm execution."""
    content: str
    model: str
    mode: str
    input_tokens: int
    output_tokens: int
    agent_count: int
    conflicts_found: int
    conflicts_resolved: int
    consensus_score: float
    execution_time: float
    swarm_cost: float
    agents_detail: list  # Per-agent breakdown for UI visualization
    partial_result: bool = False  # True if >30% of agents failed


class SwarmCostTracker:
    """Runtime cost tracker with kill switch."""

    # Approximate costs per 1M tokens by provider
    COST_TABLE = {
        "kimi-instant": {"in": 0.10, "out": 0.30},
        "kimi-thinking": {"in": 0.20, "out": 0.60},
        "gemini-flash": {"in": 0.15, "out": 0.60},
        "gemini-pro": {"in": 1.25, "out": 5.00},
        "claude-code": {"in": 15.00, "out": 75.00},  # Q1: Opus 4.5 pricing
        "grok-regular": {"in": 3.00, "out": 15.00},
        "grok-deep": {"in": 3.00, "out": 15.00},
    }

    def __init__(self, max_cost: float):
        self.max_cost = max_cost
        self.total_cost = 0.0
        self.total_in = 0
        self.total_out = 0
        self._lock = asyncio.Lock()
        self._cancel_event = asyncio.Event()

    async def record(self, model: str, tokens_in: int, tokens_out: int):
        async with self._lock:
            costs = self.COST_TABLE.get(model, {"in": 0.10, "out": 0.30})
            cost = (tokens_in * costs["in"] / 1_000_000) + (tokens_out * costs["out"] / 1_000_000)
            self.total_cost += cost
            self.total_in += tokens_in
            self.total_out += tokens_out

    def cancel(self):
        """Signal all running agents to stop."""
        self._cancel_event.set()

    @property
    def cancelled(self) -> bool:
        return self._cancel_event.is_set()

    @property
    def budget_exceeded(self) -> bool:
        return self.total_cost >= self.max_cost

    @property
    def budget_remaining(self) -> float:
        return max(0, self.max_cost - self.total_cost)


async def _run_single_agent(agent: SwarmAgent, query: str, cost_tracker: SwarmCostTracker) -> Finding:
    """Execute a single swarm agent with capability-preserving fallbacks."""
    from app.orchestration.llm_node import _CLIENTS

    # Determine provider and fallback chain
    primary_model = agent.provider_override or agent.model
    fallback_chain = [primary_model] + FALLBACK_CHAINS.get(primary_model, [])

    # Build query based on role
    if agent.role == "researcher":
        agent_query = f"Research this specific angle: {agent.angle}\n\nOriginal question: {query}"
    elif agent.role == "devil_advocate":
        agent_query = f"Find counter-arguments and weaknesses in the consensus view on: {query}"
    else:
        agent_query = query

    # Try each model in the fallback chain
    attempts = len(fallback_chain)
    per_attempt_timeout = 36.0  # 60% of typical 60s budget for primary
    fallback_timeout = 12.0     # Split remaining 40% among fallbacks

    for i, model in enumerate(fallback_chain):
        if cost_tracker.budget_exceeded:
            logger.warning(f"Agent {agent.agent_id}: budget exceeded, skipping")
            return Finding(agent_id=agent.agent_id, agent_role=agent.role,
                           content="Budget exceeded", confidence=0.0)

        client = _CLIENTS.get(model)
        if not client or not client.is_configured():
            continue

        attempt_timeout = per_attempt_timeout if i == 0 else fallback_timeout

        try:
            response = await asyncio.wait_for(
                client.generate(LLMRequest(
                    message=agent_query,
                    system_prompt=agent.system_prompt,
                )),
                timeout=attempt_timeout,
            )

            await cost_tracker.record(model, response.input_tokens, response.output_tokens)
            confidence = extract_confidence(response.content)

            return Finding(
                agent_id=agent.agent_id,
                agent_role=agent.role,
                content=response.content,
                confidence=confidence,
                tokens_in=response.input_tokens,
                tokens_out=response.output_tokens,
            )
        except asyncio.TimeoutError:
            logger.warning(f"Agent {agent.agent_id}: {model} timed out after {attempt_timeout:.0f}s, trying fallback")
            continue
        except Exception as e:
            logger.warning(f"Agent {agent.agent_id} failed with {model}: {e}")
            continue

    # All models failed
    return Finding(agent_id=agent.agent_id, agent_role=agent.role,
                   content="All models in fallback chain failed", confidence=0.0)


async def _run_verification_agents(
    agents: list[SwarmAgent],
    research_findings: list[Finding],
    query: str,
    timeout: float,
    cost_tracker: SwarmCostTracker,
) -> list[Finding]:
    """Run verification agents in parallel for speed."""
    from app.orchestration.llm_node import _CLIENTS

    findings_summary = "\n\n".join(
        f"[{f.agent_id}]: {f.content[:600]}"
        for f in research_findings
        if f.confidence > 0
    )

    async def _run_one(agent: SwarmAgent) -> Finding | None:
        if cost_tracker.budget_exceeded:
            return None
        model = agent.provider_override or agent.model
        client = _CLIENTS.get(model) or _CLIENTS.get("kimi-instant")
        if not client:
            return None
        verify_query = f"Review these research findings about: {query}\n\n{findings_summary}"
        try:
            response = await asyncio.wait_for(
                client.generate(LLMRequest(message=verify_query, system_prompt=agent.system_prompt)),
                timeout=timeout,
            )
            await cost_tracker.record(model, response.input_tokens, response.output_tokens)
            return Finding(
                agent_id=agent.agent_id, agent_role=agent.role,
                content=response.content, confidence=extract_confidence(response.content),
                tokens_in=response.input_tokens, tokens_out=response.output_tokens,
            )
        except Exception as e:
            logger.warning(f"Verification agent {agent.agent_id} failed: {e}")
            return None

    tasks = [_run_one(agent) for agent in agents]
    results = await asyncio.gather(*tasks)
    return [r for r in results if r is not None]


def _select_synthesis_model(findings: list[Finding], needs_code: bool, complexity: int) -> str:
    """Content-aware synthesis model selection.

    Analyzes the actual findings content to pick the best synthesis model,
    rather than guessing from the original query.
    
    Q1: Prefer kimi-thinking over claude-code unless findings contain code.
    Opus is 75x more expensive for output - only use when code understanding matters.
    """
    has_code = any("```" in f.content for f in findings if f.agent_role == "researcher")

    # Code in findings -> Claude (only model worth the cost for code synthesis)
    if has_code or needs_code:
        return "claude-code"

    # Everything else -> kimi-thinking (good quality, 75x cheaper than Claude for output)
    return "kimi-thinking"


async def _synthesize_swarm(
    query: str,
    consensus: ConsensusResult,
    synth_model: str,
    cost_tracker: SwarmCostTracker,
) -> tuple[str, int, int]:
    """Synthesize all swarm findings into a final response.
    
    Q6: Try synthesis with fallback chain if primary model fails.
    """
    from app.orchestration.llm_node import _CLIENTS

    # Q6: Build synthesis fallback chain
    synth_fallback_chain = [synth_model]
    if synth_model != "kimi-thinking":
        synth_fallback_chain.append("kimi-thinking")
    if synth_model != "kimi-instant":
        synth_fallback_chain.append("kimi-instant")

    sections = []

    # Research findings with confidence — sorted by confidence desc, capped at ~80K tokens
    research = sorted(
        [f for f in consensus.findings if f.agent_role == "researcher" and f.confidence > 0],
        key=lambda f: f.confidence,
        reverse=True,
    )
    if research:
        research_parts = []
        total_chars = 0
        max_chars = 80_000 * 4  # ~80K tokens ≈ 320K chars
        for f in research:
            snippet = f.content[:1500]
            if total_chars + len(snippet) > max_chars:
                break
            research_parts.append(f"### {f.agent_id} (confidence: {f.confidence:.0%})\n{snippet}")
            total_chars += len(snippet)
        research_text = "\n\n".join(research_parts)
        sections.append(f"## Research Findings ({len(research_parts)}/{len(research)} agents)\n{research_text}")

    # Fact-checker results
    fc = [f for f in consensus.findings if f.agent_role == "fact_checker"]
    if fc:
        fc_text = "\n\n".join(f.content[:500] for f in fc)
        sections.append(f"## Fact-Check Results\n{fc_text}")

    # Conflict resolutions
    if consensus.resolutions:
        res_text = "\n".join(
            f"- **{r.conflict_topic}**: {r.final_statement} (confidence: {r.confidence:.0%})"
            for r in consensus.resolutions
        )
        sections.append(f"## Resolved Disagreements\n{res_text}")

    # Devil's advocate
    devil = [f for f in consensus.findings if f.agent_role == "devil_advocate"]
    if devil:
        devil_text = "\n\n".join(f.content[:500] for f in devil)
        sections.append(f"## Counter-Arguments & Alternative Perspectives\n{devil_text}")

    all_sections = "\n\n---\n\n".join(sections)

    synth_prompt = (
        f"**Original Question:** {query}\n\n"
        f"**Swarm Research Results** (consensus score: {consensus.consensus_score:.0%}):\n\n"
        f"{all_sections}\n\n"
        f"**Synthesis Instructions:**\n"
        f"- Produce a comprehensive, well-structured answer to the original question\n"
        f"- Incorporate findings from all research agents\n"
        f"- Where agents agree, present the information with high confidence\n"
        f"- Where conflicts were resolved, present the resolution clearly\n"
        f"- Include counter-arguments from the devil's advocate where relevant\n"
        f"- Cite which agents/sources support each major claim\n"
        f"- Note any remaining uncertainties or areas needing more research\n"
        f"- Make the response actionable and useful for the user\n"
        f"- Preserve source citations from agent findings. The final report MUST include sources.\n"
        f"- Mark any claim that lacks a source as \u26a0\ufe0f UNVERIFIED."
    )

    for model in synth_fallback_chain:
        client = _CLIENTS.get(model)
        if not client or not client.is_configured():
            continue
        try:
            response = await client.generate(LLMRequest(message=synth_prompt))
            await cost_tracker.record(model, response.input_tokens, response.output_tokens)
            if model != synth_model:
                logger.warning(f"Synthesis succeeded with fallback {model} (primary {synth_model} failed)")
            return response.content, response.input_tokens, response.output_tokens
        except Exception as e:
            logger.warning(f"Synthesis failed with {model}: {e}")
            continue

    # All synthesis models failed — return structured raw findings
    logger.error("All synthesis models failed, returning raw findings")
    return f"**Swarm research complete but synthesis failed.** Raw findings:\n\n{all_sections}", 0, 0


async def execute_swarm(
    query: str,
    complexity: int,
    needs_search: bool = False,
    needs_x: bool = False,
    needs_code: bool = False,
    progress_callback: "Callable[[str], Awaitable[None]] | None" = None,
    synth_model: str | None = None,
) -> SwarmResult:
    """Execute a full agent swarm for a query.

    Enhanced flow:
    1. Classify domain -> pick domain-optimal models
    2. Build swarm config
    3. Generate search angles
    4. Tiered execution: fast agents first, then slow agents
    5. Early termination check after fast agents
    6. Verification agents (fact-checker, source eval, devil's advocate)
    7. Conflict detection (kimi-thinking) and arbitration
    8. Content-aware synthesis model selection
    9. Synthesize final response
    """
    start_time = time.time()

    async def _progress(msg: str):
        if progress_callback:
            try:
                await progress_callback(msg)
            except Exception:
                pass

    # Step 1: Domain classification
    domain = await classify_domain(query)
    logger.info(f"Swarm: domain={domain}")

    # Step 2: Build swarm
    config = build_swarm(query, complexity, needs_search, needs_x, needs_code, domain)
    cost_tracker = SwarmCostTracker(max_cost=config.max_cost)
    logger.info(f"Swarm: spawning {len(config.agents)} agents for complexity={complexity}, budget=${config.max_cost}")
    await _progress(f"Domain: {domain} — spawning {len(config.agents)} agents")

    # Step 3: Generate angles
    researchers = [a for a in config.agents if a.role == "researcher"]
    angles = await generate_angles(query, len(researchers))
    await _progress(f"Research angles: {len(angles)} perspectives generated")
    for agent, angle in zip(researchers, angles):
        agent.angle = angle

    # Q13: Ensure every researcher has an angle — fill gaps with fallback perspectives
    unassigned = [a for a in researchers if not a.angle]
    if unassigned:
        from app.orchestration.swarm.angle_generator import _fallback_angles
        fallback = _fallback_angles(query, len(unassigned))
        for agent, angle in zip(unassigned, fallback):
            agent.angle = angle
        logger.info(f"Swarm: assigned {len(unassigned)} fallback angles")

    # Step 4: Tiered execution — fast agents first, then slow
    fast_researchers = [a for a in researchers if MODEL_SPEED_TIER.get(a.provider_override or a.model, 2) <= 1]
    slow_researchers = [a for a in researchers if MODEL_SPEED_TIER.get(a.provider_override or a.model, 2) > 1]

    research_findings = []

    # Run fast agents first
    if fast_researchers:
        await _progress(f"Running {len(fast_researchers)} fast agents...")
        fast_tasks = [
            asyncio.wait_for(
                _run_single_agent(agent, query, cost_tracker),
                timeout=config.timeout_per_agent,
            )
            for agent in fast_researchers
        ]
        fast_results = await asyncio.gather(*fast_tasks, return_exceptions=True)

        for result in fast_results:
            if isinstance(result, Exception):
                logger.warning(f"Fast researcher failed: {result}")
                continue
            research_findings.append(result)

        # Step 5: Early termination check (H13: require ≥60% coverage + confidence)
        if config.early_termination and len(research_findings) >= 2:
            coverage_ratio = len(research_findings) / max(len(fast_researchers), 1)
            avg_confidence = sum(f.confidence for f in research_findings) / len(research_findings)
            if avg_confidence >= config.consensus_threshold and coverage_ratio >= 0.6:
                logger.info(
                    f"Swarm: early termination — {len(research_findings)} fast agents "
                    f"reached {avg_confidence:.0%} confidence (threshold: {config.consensus_threshold:.0%}). "
                    f"Skipping {len(slow_researchers)} slow agents."
                )
                slow_researchers = []  # Skip slow agents

    # Run slow agents (if not early-terminated)
    if slow_researchers and not cost_tracker.budget_exceeded:
        await _progress(f"Fast tier done ({len(research_findings)} findings). Running {len(slow_researchers)} deep agents...")
        slow_tasks = [
            asyncio.wait_for(
                _run_single_agent(agent, query, cost_tracker),
                timeout=config.timeout_per_agent,
            )
            for agent in slow_researchers
        ]
        slow_results = await asyncio.gather(*slow_tasks, return_exceptions=True)

        for result in slow_results:
            if isinstance(result, Exception):
                logger.warning(f"Slow researcher failed: {result}")
                continue
            research_findings.append(result)

    if not research_findings:
        return SwarmResult(
            content="Swarm failed: all research agents returned errors.",
            model="swarm-failed", mode="swarm",
            input_tokens=cost_tracker.total_in, output_tokens=cost_tracker.total_out,
            agent_count=len(config.agents), conflicts_found=0,
            conflicts_resolved=0, consensus_score=0.0,
            execution_time=time.time() - start_time, swarm_cost=cost_tracker.total_cost,
            agents_detail=[], partial_result=True,
        )

    # A3: Agent failure transparency — warn if >30% failed
    total_researchers = len(fast_researchers) + len(slow_researchers)
    failure_rate = 1.0 - (len(research_findings) / max(total_researchers, 1))
    is_partial = failure_rate > 0.3
    if is_partial:
        logger.warning(
            f"Swarm: {int(failure_rate * 100)}% of researchers failed "
            f"({total_researchers - len(research_findings)}/{total_researchers})"
        )

    # Step 6: Verification agents
    await _progress(f"Research complete. Verifying {len(research_findings)} findings...")
    verification_agents = [
        a for a in config.agents
        if a.role in ("fact_checker", "source_evaluator", "devil_advocate")
    ]
    verification_findings = await _run_verification_agents(
        verification_agents, research_findings, query,
        config.timeout_per_agent, cost_tracker,
    )

    all_findings = research_findings + verification_findings

    # Step 7: Conflict detection + resolution
    conflicts = []
    resolutions = []
    if not cost_tracker.budget_exceeded:
        await _progress("Checking for conflicting claims...")
        conflicts = await detect_conflicts(research_findings)

        if conflicts and not cost_tracker.budget_exceeded:
            arbiter_tasks = [resolve_conflict(c) for c in conflicts]
            arbiter_results = await asyncio.gather(*arbiter_tasks, return_exceptions=True)
            for result in arbiter_results:
                if isinstance(result, Exception):
                    logger.warning(f"Arbiter failed: {result}")
                    continue
                resolutions.append(result)
                await cost_tracker.record("kimi-thinking", result.tokens_in, result.tokens_out)

    # Step 8: Build consensus
    consensus_score = calculate_consensus_score(all_findings, conflicts, resolutions)
    consensus = ConsensusResult(
        findings=all_findings, conflicts=conflicts, resolutions=resolutions,
        consensus_score=consensus_score,
        total_tokens_in=cost_tracker.total_in, total_tokens_out=cost_tracker.total_out,
    )

    logger.info(
        f"Swarm consensus: score={consensus_score:.2f}, "
        f"findings={len(all_findings)}, conflicts={len(conflicts)}, "
        f"resolved={len(resolutions)}, cost=${cost_tracker.total_cost:.4f}"
    )

    # Step 9: Content-aware synthesis model selection
    actual_synth_model = synth_model or _select_synthesis_model(
        all_findings, needs_code, complexity
    )

    await _progress(f"Synthesizing {len(all_findings)} findings (consensus: {consensus_score:.0%})...")
    synth_content, synth_in, synth_out = await _synthesize_swarm(
        query, consensus, actual_synth_model, cost_tracker,
    )

    execution_time = time.time() - start_time

    logger.info(
        f"Swarm complete: {len(config.agents)} agents, {len(conflicts)} conflicts, "
        f"consensus={consensus_score:.2f}, cost=${cost_tracker.total_cost:.4f}, "
        f"time={execution_time:.1f}s"
    )

    # Q5: Report swarm costs to global persistent tracker
    try:
        from app.core.cost_tracker import cost_tracker as global_tracker
        await global_tracker.track(
            actual_synth_model,
            cost_tracker.total_in,
            cost_tracker.total_out,
        )
    except Exception as e:
        logger.warning(f"Failed to report swarm costs to global tracker: {e}")

    # Build per-agent detail for UI visualization
    agents_detail = []
    for f in all_findings:
        agents_detail.append({
            "id": f.agent_id,
            "role": f.agent_role,
            "confidence": round(f.confidence, 2),
            "tokens": (f.tokens_in or 0) + (f.tokens_out or 0),
        })

    # Add partial result warning to synthesis if needed
    if is_partial:
        synth_content = (
            f"**Note:** This result is based on partial data — "
            f"{total_researchers - len(research_findings)}/{total_researchers} "
            f"research agents failed.\n\n{synth_content}"
        )

    return SwarmResult(
        content=synth_content,
        model=f"swarm-{len(config.agents)}agents->{actual_synth_model}",
        mode="swarm",
        input_tokens=cost_tracker.total_in,
        output_tokens=cost_tracker.total_out,
        agent_count=len(config.agents),
        conflicts_found=len(conflicts),
        conflicts_resolved=len(resolutions),
        consensus_score=consensus_score,
        execution_time=execution_time,
        swarm_cost=cost_tracker.total_cost,
        agents_detail=agents_detail,
        partial_result=is_partial,
    )
