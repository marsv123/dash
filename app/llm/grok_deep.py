"""Grok Deep Research - Multi-step research with live X/Twitter search.

Orchestrates multiple Grok API calls with x_search for thorough research:
1. Generate search angles from the user's query
2. Run parallel X searches for each angle (with live x_search)
3. Extract key profiles/entities
4. Synthesize all findings into a comprehensive report
"""

import asyncio
import json
import logging
import httpx
from dataclasses import dataclass, field
from typing import AsyncGenerator
from openai import AsyncOpenAI

from app.config import settings
from app.llm.base import BaseLLMClient, LLMRequest, LLMResponse
from app.llm.grok import extract_response_text, _get_http_client

logger = logging.getLogger(__name__)

GROK_BASE_URL = "https://api.x.ai/v1"
GROK_MODEL = "grok-4"


@dataclass
class _TokenAccumulator:
    """Per-request token accumulator (avoids shared mutable state)."""
    input_tokens: int = 0
    output_tokens: int = 0
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def add(self, input_t: int, output_t: int):
        async with self._lock:
            self.input_tokens += input_t
            self.output_tokens += output_t


class GrokDeepClient(BaseLLMClient):
    """Deep research using Grok with live X/Twitter search."""

    def __init__(self):
        self.model = GROK_MODEL
        self._api_key = settings.GROK_API_KEY
        self.client = AsyncOpenAI(
            api_key=settings.GROK_API_KEY,
            base_url=GROK_BASE_URL,
            max_retries=0,  # We handle retries ourselves
        )

    def is_configured(self) -> bool:
        return bool(settings.GROK_API_KEY)

    async def _call_grok(self, system: str, prompt: str, tokens: _TokenAccumulator) -> str:
        """Make a single Grok chat completions call (for analysis/synthesis steps)."""
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        )
        if response.usage:
            await tokens.add(response.usage.prompt_tokens or 0, response.usage.completion_tokens or 0)
        if not response.choices:
            raise RuntimeError("Grok returned empty choices")
        return response.choices[0].message.content or ""

    async def _call_grok_x_search(self, system: str, prompt: str, tokens: _TokenAccumulator) -> str:
        """Make a Grok Responses API call with live x_search."""
        http_client = await _get_http_client()
        resp = await http_client.post(
            f"{GROK_BASE_URL}/responses",
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "instructions": system,
                "input": [
                    {"role": "user", "content": prompt},
                ],
                "tools": [{"type": "x_search"}],
            },
        )
        resp.raise_for_status()
        data = resp.json()

        usage = data.get("usage", {})
        await tokens.add(usage.get("input_tokens", 0), usage.get("output_tokens", 0))
        return extract_response_text(data)

    async def _generate_search_angles(self, query: str, tokens: _TokenAccumulator) -> list[str]:
        """Step 1: Generate diverse search angles."""
        # Q30: Use cheap model for planning (no search needed)
        try:
            from app.orchestration.llm_node import _CLIENTS
            kimi = _CLIENTS.get("kimi-instant")
            if kimi and kimi.is_configured():
                from app.llm.base import LLMRequest as _LReq
                response = await kimi.generate(_LReq(
                    message=f"Break this into 3-5 X/Twitter search angles. Return ONLY a JSON array of strings:\n{query}",
                ))
                await tokens.add(response.input_tokens, response.output_tokens)
                text = response.content.strip()
                if text.startswith("```"):
                    text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
                angles = json.loads(text)
                if isinstance(angles, list):
                    return angles[:5]
        except Exception as e:
            logger.warning(f"Kimi angle generation failed, falling back to grok: {e}")

        system = (
            "You are a research planner. Given a research topic, generate 3-5 specific search angles "
            "to investigate on X/Twitter. Return ONLY a JSON array of strings, no other text."
        )
        prompt = f"Research topic: {query}\n\nGenerate search angles as a JSON array:"

        result = await self._call_grok(system, prompt, tokens)
        try:
            result = result.strip()
            if result.startswith("```"):
                result = result.split("\n", 1)[1].rsplit("```", 1)[0].strip()
            angles = json.loads(result)
            if isinstance(angles, list):
                return angles[:5]
        except (json.JSONDecodeError, IndexError):
            logger.warning("Failed to parse search angles, using fallback")
        return [query]

    async def _search_angle(self, angle: str, tokens: _TokenAccumulator) -> str:
        """Step 2: Research a single angle using live X search."""
        system = (
            "You are a research analyst with live access to X/Twitter via search. "
            "Search X for real posts, threads, and discussions about the topic. "
            "Provide detailed findings including specific posts, key accounts, and data points. "
            "Cite specific X posts with usernames and approximate dates when referencing social media findings."
        )
        return await self._call_grok_x_search(
            system, f"Search X/Twitter thoroughly for: {angle}", tokens
        )

    async def _extract_key_entities(self, findings: list[str], tokens: _TokenAccumulator) -> str:
        """Step 3: Extract key profiles and entities from all findings."""
        # Q30: Use cheap model for entity extraction
        try:
            from app.orchestration.llm_node import _CLIENTS
            kimi = _CLIENTS.get("kimi-instant")
            if kimi and kimi.is_configured():
                from app.llm.base import LLMRequest as _LReq
                combined = "\n\n---\n\n".join(findings)
                response = await kimi.generate(_LReq(
                    message=f"Extract key people, organizations, and entities from these findings:\n\n{combined}",
                ))
                await tokens.add(response.input_tokens, response.output_tokens)
                return response.content
        except Exception as e:
            logger.warning(f"Kimi entity extraction failed, falling back to grok: {e}")

        system = (
            "You are a data analyst. Extract key people, organizations, and entities from these "
            "X/Twitter research findings. List them with brief descriptions of their relevance."
        )
        combined = "\n\n---\n\n".join(findings)
        return await self._call_grok(system, f"Extract key entities from:\n\n{combined}", tokens)

    async def _synthesize(self, query: str, findings: list[str], entities: str, tokens: _TokenAccumulator) -> str:
        """Step 4: Synthesize everything into a final report."""
        system = (
            "You are a senior research analyst. Synthesize multiple X/Twitter research findings into "
            "a comprehensive, well-structured report. Use headers, bullet points, and cite specific "
            "posts where relevant. Be thorough but concise."
        )
        combined = "\n\n---\n\n".join(findings)
        prompt = (
            f"Original query: {query}\n\n"
            f"Key entities identified:\n{entities}\n\n"
            f"Research findings from X/Twitter:\n{combined}\n\n"
            f"Synthesize a comprehensive research report:"
        )
        return await self._call_grok(system, prompt, tokens)

    async def generate_stream(self, request: LLMRequest) -> AsyncGenerator[str, None]:
        """Stream progress messages between pipeline steps, then the final report."""
        tokens = _TokenAccumulator()
        logger.info(f"Grok Deep Research streaming: '{request.message[:50]}...'")

        yield "[Generating search angles...]\n\n"
        angles = await self._generate_search_angles(request.message, tokens)

        yield f"[Searching {len(angles)} angles on X/Twitter...]\n\n"
        sem = asyncio.Semaphore(3)
        async def _limited_search(angle):
            async with sem:
                return await self._search_angle(angle, tokens)
        tasks = [_limited_search(angle) for angle in angles]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        findings = [r for r in results if isinstance(r, str)]
        if not findings:
            yield "**Error:** All search angles failed."
            return

        yield "[Extracting key entities...]\n\n"
        entities = await self._extract_key_entities(findings, tokens)

        yield "[Synthesizing final report...]\n\n"
        report = await self._synthesize(request.message, findings, entities, tokens)
        yield report

    async def generate(self, request: LLMRequest) -> LLMResponse:
        tokens = _TokenAccumulator()

        logger.info(f"Grok Deep Research: starting for '{request.message[:50]}...'")

        try:
            # Step 1: Generate search angles
            logger.info("Step 1/4: Generating search angles...")
            angles = await self._generate_search_angles(request.message, tokens)
            logger.info(f"  Generated {len(angles)} angles")

            # Step 2: Research each angle in parallel with live X search (max 3 concurrent)
            logger.info("Step 2/4: Searching X for each angle...")
            sem = asyncio.Semaphore(3)
            async def _limited_search(angle):
                async with sem:
                    return await self._search_angle(angle, tokens)
            tasks = [_limited_search(angle) for angle in angles]
            results = await asyncio.gather(*tasks, return_exceptions=True)
            # Filter out failed searches, keep successful ones
            findings = [r for r in results if isinstance(r, str)]
            for r in results:
                if isinstance(r, Exception):
                    logger.warning(f"Search angle failed: {r}")

            if not findings:
                raise RuntimeError("All search angles failed")

            # Step 3: Extract key entities
            logger.info("Step 3/4: Extracting key entities...")
            entities = await self._extract_key_entities(findings, tokens)

            # Step 4: Synthesize final report
            logger.info("Step 4/4: Synthesizing report...")
            report = await self._synthesize(request.message, findings, entities, tokens)

        except Exception as e:
            logger.error(f"Grok Deep Research failed: {e}")
            raise

        return LLMResponse(
            content=report,
            model=self.model,
            mode="grok-deep-research",
            input_tokens=tokens.input_tokens,
            output_tokens=tokens.output_tokens,
        )
