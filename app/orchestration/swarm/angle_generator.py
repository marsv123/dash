"""Angle Generator — creates diverse research perspectives for swarm agents."""

import json
import logging
from app.llm.base import LLMRequest

logger = logging.getLogger(__name__)


async def generate_angles(query: str, num_angles: int) -> list[str]:
    """Use Kimi-instant to generate diverse research angles.

    Cost: ~$0.0003 per call.
    """
    from app.orchestration.llm_node import _CLIENTS

    client = _CLIENTS.get("kimi-instant")
    if not client or not client.is_configured():
        return _fallback_angles(query, num_angles)

    prompt = (
        f"Break this research question into exactly {num_angles} diverse search angles. "
        f"Each angle should investigate a DIFFERENT aspect or perspective.\n\n"
        f"Requirements:\n"
        f"- Each angle should be a specific, searchable question\n"
        f"- Angles should NOT overlap — maximize coverage\n"
        f"- Include at least one angle that challenges the premise\n"
        f"- Include at least one angle about practical implications\n\n"
        f"Question: {query}\n\n"
        f"Return ONLY a JSON array of {num_angles} strings, nothing else."
    )

    try:
        response = await client.generate(LLMRequest(message=prompt))
        text = response.content.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
        angles = json.loads(text)
        if isinstance(angles, list) and len(angles) >= 1:
            return angles[:num_angles]
    except Exception as e:
        logger.warning(f"Angle generation failed: {e}")

    return _fallback_angles(query, num_angles)


def _fallback_angles(query: str, num_angles: int) -> list[str]:
    """Simple fallback angle generation without LLM."""
    base_angles = [
        query,
        f"What are the main arguments for and against: {query}",
        f"What are the latest developments regarding: {query}",
        f"What are the practical implications of: {query}",
        f"What do experts and critics say about: {query}",
    ]
    return base_angles[:num_angles]
