"""Consensus Manager — detects conflicts, resolves disagreements, extracts confidence."""

import json
import logging
import re
from dataclasses import dataclass, field
from app.llm.base import LLMRequest

logger = logging.getLogger(__name__)


def smart_truncate(text: str, max_len: int = 800) -> str:
    """Truncate preserving beginning (60%) and end (40%) of content."""
    if len(text) <= max_len:
        return text
    head = int(max_len * 0.6)
    tail = max_len - head - 5  # 5 chars for separator
    return text[:head] + "\n...\n" + text[-tail:]


@dataclass
class Finding:
    """A single finding from a swarm agent."""
    agent_id: str
    agent_role: str
    content: str
    confidence: float  # 0.0-1.0, dynamically extracted
    tokens_in: int = 0
    tokens_out: int = 0


@dataclass
class Conflict:
    """A detected conflict between agent findings."""
    topic: str
    supporting_agents: list[str]
    opposing_agents: list[str]
    supporting_evidence: str
    opposing_evidence: str


@dataclass
class Resolution:
    """Resolution of a conflict by an arbiter agent."""
    conflict_topic: str
    verdict: str          # "claim_supported", "claim_disputed", "inconclusive"
    confidence: float
    reasoning: str
    final_statement: str
    tokens_in: int = 0
    tokens_out: int = 0


@dataclass
class ConsensusResult:
    """Final consensus from the swarm."""
    findings: list[Finding]
    conflicts: list[Conflict]
    resolutions: list[Resolution]
    consensus_score: float
    total_tokens_in: int = 0
    total_tokens_out: int = 0


def extract_confidence(content: str) -> float:
    """Extract dynamic confidence from agent response content.

    Parses [HIGH CONFIDENCE], [MEDIUM CONFIDENCE], [LOW CONFIDENCE] tags.
    Returns weighted average. Falls back to 0.7 if no tags found.
    """
    high_count = len(re.findall(r'\[HIGH CONFIDENCE\]', content, re.IGNORECASE))
    med_count = len(re.findall(r'\[MEDIUM CONFIDENCE\]', content, re.IGNORECASE))
    low_count = len(re.findall(r'\[LOW CONFIDENCE\]', content, re.IGNORECASE))

    total = high_count + med_count + low_count
    if total == 0:
        # No explicit tags — estimate from language cues
        uncertainty_words = len(re.findall(
            r'\b(might|maybe|possibly|unclear|uncertain|reportedly|allegedly|could be|not sure|appears|seems|suggests|likely|probable)\b',
            content, re.IGNORECASE
        ))
        certainty_words = len(re.findall(
            r'\b(confirmed|verified|established|proven|definitely|certainly|according to|documented|demonstrated|evidence shows)\b',
            content, re.IGNORECASE
        ))
        if certainty_words + uncertainty_words == 0:
            return 0.6  # Default (conservative)
        return min(0.95, max(0.3, 0.6 + (certainty_words - uncertainty_words) * 0.05))

    weighted = (high_count * 0.95 + med_count * 0.7 + low_count * 0.4) / total
    return round(weighted, 2)


async def detect_conflicts(findings: list[Finding]) -> list[Conflict]:
    """Use kimi-thinking to detect contradictions between agent findings.

    Uses kimi-thinking instead of kimi-instant because detecting subtle
    semantic contradictions requires stronger reasoning.
    Cost: ~$0.001 per call (still very cheap).
    """
    if len(findings) < 2:
        return []

    from app.orchestration.llm_node import _CLIENTS

    # Use kimi-thinking for better contradiction detection
    client = _CLIENTS.get("kimi-thinking") or _CLIENTS.get("kimi-instant")
    if not client or not client.is_configured():
        return []

    findings_text = "\n\n".join(
        f"[Agent {f.agent_id} ({f.agent_role})]:\n{smart_truncate(f.content, 800)}"
        for f in findings
        if f.agent_role == "researcher"
    )

    prompt = (
        "Analyze these research findings from different agents and identify FACTUAL CONTRADICTIONS.\n\n"
        "Types of contradictions to detect:\n"
        "- Direct contradictions: Agent A says X, Agent B says not X\n"
        "- Semantic contradictions: 'X is safe' vs 'X has significant risks'\n"
        "- Numerical disagreements: different numbers/dates for the same fact\n"
        "- Implied contradictions: conclusions that can't both be true\n\n"
        "Minor differences in wording or emphasis are NOT contradictions.\n\n"
        f"{findings_text}\n\n"
        "Return ONLY valid JSON:\n"
        '{"conflicts": [{"topic": "what the disagreement is about", '
        '"supporting_agents": ["agent-ids that say X"], '
        '"opposing_agents": ["agent-ids that say not-X"], '
        '"supporting_evidence": "summary of pro argument", '
        '"opposing_evidence": "summary of con argument"}]}\n'
        'If no contradictions found, return: {"conflicts": []}'
    )

    try:
        response = await client.generate(LLMRequest(message=prompt))
        text = response.content.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
        data = json.loads(text)

        conflicts = []
        for c in data.get("conflicts", []):
            conflicts.append(Conflict(
                topic=c.get("topic", ""),
                supporting_agents=c.get("supporting_agents", []),
                opposing_agents=c.get("opposing_agents", []),
                supporting_evidence=c.get("supporting_evidence", ""),
                opposing_evidence=c.get("opposing_evidence", ""),
            ))

        if conflicts:
            logger.info(f"Detected {len(conflicts)} conflict(s) between agents")

        return conflicts
    except Exception as e:
        logger.warning(f"Conflict detection failed: {e}")
        return []


async def resolve_conflict(conflict: Conflict) -> Resolution:
    """Spawn an arbiter agent (kimi-thinking) to resolve a specific conflict.

    Uses kimi-thinking for better reasoning on disputes.
    Cost: ~$0.001 per arbitration.
    """
    from app.orchestration.llm_node import _CLIENTS
    from app.orchestration.swarm.agent_factory import ARBITER_PROMPT

    # Use kimi-thinking for arbitration (needs reasoning)
    client = _CLIENTS.get("kimi-thinking") or _CLIENTS.get("kimi-instant")
    if not client or not client.is_configured():
        return Resolution(
            conflict_topic=conflict.topic,
            verdict="inconclusive",
            confidence=0.5,
            reasoning="Arbiter unavailable",
            final_statement=f"Conflicting views on: {conflict.topic}",
        )

    prompt = (
        f"CONFLICT TOPIC: {conflict.topic}\n\n"
        f"ARGUMENTS FOR:\n{conflict.supporting_evidence}\n"
        f"(Supported by agents: {', '.join(conflict.supporting_agents)})\n\n"
        f"ARGUMENTS AGAINST:\n{conflict.opposing_evidence}\n"
        f"(Supported by agents: {', '.join(conflict.opposing_agents)})\n\n"
        "Resolve this disagreement. Consider:\n"
        "- Which side has stronger evidence?\n"
        "- Which sources are more recent/authoritative?\n"
        "- Could both be partially correct in different contexts?\n"
        "- Cite which agent provided which claim and what sources they referenced.\n\n"
        "Return ONLY valid JSON:\n"
        '{"resolution": "claim_supported|claim_disputed|inconclusive", '
        '"confidence": 0.0-1.0, "reasoning": "...", "final_statement": "..."}'
    )

    try:
        response = await client.generate(LLMRequest(
            message=prompt,
            system_prompt=ARBITER_PROMPT,
        ))
        text = response.content.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
        data = json.loads(text)

        resolution = Resolution(
            conflict_topic=conflict.topic,
            verdict=data.get("resolution", "inconclusive"),
            confidence=float(data.get("confidence", 0.5)),
            reasoning=data.get("reasoning", ""),
            final_statement=data.get("final_statement", ""),
            tokens_in=response.input_tokens,
            tokens_out=response.output_tokens,
        )

        logger.info(f"Conflict resolved: '{conflict.topic}' -> {resolution.verdict} (conf={resolution.confidence})")
        return resolution
    except Exception as e:
        logger.warning(f"Arbitration failed: {e}")
        return Resolution(
            conflict_topic=conflict.topic,
            verdict="inconclusive",
            confidence=0.5,
            reasoning=f"Arbitration error: {e}",
            final_statement=f"Unresolved: {conflict.topic}",
        )


def calculate_consensus_score(
    findings: list[Finding],
    conflicts: list[Conflict],
    resolutions: list[Resolution],
) -> float:
    """Calculate overall consensus score (0.0-1.0).
    
    Q48: Match resolutions to conflicts by topic, factor in fact-checker verdicts.
    """
    if not findings:
        return 0.0

    researcher_findings = [f for f in findings if f.agent_role == "researcher"]
    if not researcher_findings:
        return 0.0

    score = 1.0

    # Q48: Match resolutions to conflicts by topic
    resolution_map = {r.conflict_topic: r for r in resolutions}
    for conflict in conflicts:
        resolution = resolution_map.get(conflict.topic)
        if resolution:
            if resolution.verdict == "inconclusive":
                score -= 0.15
            elif resolution.confidence < 0.7:
                score -= 0.05
            elif resolution.confidence >= 0.9:
                score += 0.02  # High-confidence resolution bonus
        else:
            score -= 0.2  # Unresolved

    # Q48: Factor in fact-checker verdicts
    fc_findings = [f for f in findings if f.agent_role == "fact_checker"]
    for fc in fc_findings:
        try:
            # Try parsing structured fact-checker output
            fc_text = fc.content.strip()
            if fc_text.startswith("```"):
                fc_text = fc_text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
            if fc_text.startswith("##"):
                # Already formatted by Q22, count disputed markers
                disputed = fc_text.count("\u274c")
                score -= disputed * 0.05
            else:
                data = json.loads(fc_text)
                claims = data.get("claims", [])
                disputed = sum(1 for c in claims if c.get("verdict") == "disputed")
                if disputed > 0:
                    score -= disputed * 0.05
        except (json.JSONDecodeError, AttributeError):
            pass

    avg_confidence = sum(f.confidence for f in researcher_findings) / len(researcher_findings)
    score = score * 0.6 + avg_confidence * 0.4

    return max(0.0, min(1.0, round(score, 2)))
