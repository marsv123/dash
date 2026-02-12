"""Plan Executor — runs an ExecutionPlan by calling the right providers."""

import asyncio
import logging
from app.orchestration.planner import ExecutionPlan, PlanStep
from app.orchestration.state import DASHState
from app.llm.base import LLMRequest

logger = logging.getLogger(__name__)


def _deduplicate_enrichment(sections: list[str]) -> list[str]:
    """Q16: Remove near-duplicate paragraphs across enrichment sources."""
    if len(sections) <= 1:
        return sections

    import re

    def _extract_sentences(text: str) -> set[str]:
        sentences = re.split(r'[.!?]\s+', text.lower())
        return {s.strip() for s in sentences if len(s.split()) >= 6}

    section_fps = [_extract_sentences(s) for s in sections]
    deduped = [sections[0]]

    for i in range(1, len(sections)):
        current_fp = section_fps[i]
        if not current_fp:
            deduped.append(sections[i])
            continue
        max_overlap = 0.0
        for j in range(len(deduped)):
            prev_fp = section_fps[j] if j < len(section_fps) else set()
            if prev_fp and current_fp:
                intersection = len(current_fp & prev_fp)
                union = len(current_fp | prev_fp)
                jaccard = intersection / union if union > 0 else 0.0
                max_overlap = max(max_overlap, jaccard)
        if max_overlap < 0.4:
            deduped.append(sections[i])
        else:
            logger.info(f"Dedup: dropped source {i} ({max_overlap:.0%} overlap)")

    return deduped


async def _execute_step(step: PlanStep, base_system_prompt: str) -> tuple[str, int, int]:
    """Execute a single plan step. Returns (content, input_tokens, output_tokens)."""
    if step.provider == "memory":
        # Memory is not an LLM call — just pass through the query (which is memory context)
        return step.query, 0, 0

    from app.orchestration.llm_node import _CLIENTS
    client = _CLIENTS.get(step.provider)
    if not client or not client.is_configured():
        # Fallback to kimi-instant
        logger.warning(f"Provider {step.provider} not available, falling back to kimi-instant")
        client = _CLIENTS["kimi-instant"]

    system_prompt = step.system_prompt_override or base_system_prompt
    request = LLMRequest(message=step.query, system_prompt=system_prompt)

    response = await client.generate(request)
    return response.content, response.input_tokens, response.output_tokens


async def execute_plan(plan: ExecutionPlan, state: DASHState, base_system_prompt: str) -> dict:
    """Execute a full plan and return state updates."""

    # INSTANT or ENHANCED: just run the synthesis step directly
    if plan.tier in ("instant", "enhanced") and plan.synthesis_step and not plan.parallel_steps:
        step = plan.synthesis_step
        from app.orchestration.llm_node import _CLIENTS
        client = _CLIENTS.get(step.provider)
        if not client or not client.is_configured():
            logger.warning(f"Provider {step.provider} not available, falling back to kimi-instant")
            client = _CLIENTS.get("kimi-instant")
            if not client or not client.is_configured():
                return {
                    "response_content": "Error: no LLM client available",
                    "response_model": "none",
                    "response_mode": "error",
                    "input_tokens": 0,
                    "output_tokens": 0,
                }

        system_prompt = step.system_prompt_override or base_system_prompt
        request = LLMRequest(
            message=state["message"],
            image=state.get("image"),
            conversation_history=state.get("conversation_history", []),
            system_prompt=system_prompt,
        )

        try:
            response = await client.generate(request)
        except Exception as e:
            # Fallback to kimi-instant
            fallback = _CLIENTS.get("kimi-instant")
            if fallback and fallback.is_configured() and fallback is not client:
                logger.warning(f"Plan step {step.provider} failed: {e}, falling back to kimi-instant")
                response = await fallback.generate(request)
            else:
                return {
                    "response_content": f"LLM call failed: {e}",
                    "response_model": "none",
                    "response_mode": "error",
                    "input_tokens": 0,
                    "output_tokens": 0,
                }

        return {
            "response_content": response.content,
            "response_model": response.model,
            "response_mode": response.mode,
            "input_tokens": response.input_tokens,
            "output_tokens": response.output_tokens,
        }

    # MULTI-SOURCE: run parallel steps, then synthesize
    if plan.parallel_steps:
        logger.info(f"Executing {len(plan.parallel_steps)} parallel enrichment steps")
        total_input = 0
        total_output = 0

        tasks = [
            asyncio.wait_for(_execute_step(step, base_system_prompt), timeout=90.0)
            for step in plan.parallel_steps
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Collect successful results
        enrichment_parts = []
        enrichment_structured = []
        for i, result in enumerate(results):
            step = plan.parallel_steps[i]
            if isinstance(result, Exception):
                if isinstance(result, (asyncio.TimeoutError, TimeoutError)):
                    logger.warning(f"Enrichment step {step.capability}/{step.provider} timed out after 90s")
                else:
                    logger.warning(f"Enrichment step {step.capability}/{step.provider} failed: {result}")
                continue
            content, in_tok, out_tok = result
            total_input += in_tok
            total_output += out_tok

            label = {
                "web_search": "Web Search Results",
                "x_search": "X/Twitter Search Results",
                "memory": "User Context from Memory",
            }.get(step.capability, f"{step.capability} Results")

            enrichment_parts.append(f"=== {label} ===\n{content}")
            source_label = step.capability.replace("_", " ").title()
            enrichment_structured.append(f"### Source: {source_label} ({step.provider})\n{content}")

        # Q16: Deduplicate enrichment before synthesis
        if len(enrichment_structured) > 1:
            enrichment_structured = _deduplicate_enrichment(enrichment_structured)

        if not enrichment_parts:
            logger.warning("All enrichment steps failed, falling back to direct call")
            from app.orchestration.llm_node import _CLIENTS
            provider = plan.synthesis_step.provider if plan.synthesis_step else "kimi-instant"
            client = _CLIENTS.get(provider) or _CLIENTS.get("kimi-instant")
            request = LLMRequest(
                message=state["message"],
                conversation_history=state.get("conversation_history", []),
                system_prompt=base_system_prompt,
            )
            response = await client.generate(request)
            return {
                "response_content": response.content,
                "response_model": response.model,
                "response_mode": response.mode,
                "input_tokens": response.input_tokens,
                "output_tokens": response.output_tokens,
            }

        # Synthesize with structured prompt
        if plan.synthesis_step:
            enrichment_text = "\n\n".join(enrichment_structured or enrichment_parts)

            synth_message = (
                f"**User Question:** {state['message']}\n\n"
                f"**Research Results from Multiple Sources:**\n\n{enrichment_text}\n\n"
                f"**Instructions:** Synthesize these sources into a comprehensive answer.\n"
                f"- If sources agree, present the consensus with confidence.\n"
                f"- If sources contradict, note the disagreement and present both views.\n"
                f"- Remove duplicate information across sources.\n"
                f"- Cite which source supports each claim when relevant.\n"
                f"- If any source seems unreliable or outdated, note that.\n"
                f"- Structure your response clearly with the most important information first.\n"
                f"- Preserve source citations from enrichment results. Mark uncited claims as \u26a0\ufe0f UNVERIFIED."
            )

            from app.orchestration.llm_node import _CLIENTS
            client = _CLIENTS.get(plan.synthesis_step.provider)
            if not client or not client.is_configured():
                client = _CLIENTS.get("claude-code")
            if not client or not client.is_configured():
                client = _CLIENTS.get("kimi-instant")
            request = LLMRequest(
                message=synth_message,
                conversation_history=[],  # Q57: Enrichment already contains all needed context
                system_prompt=plan.synthesis_step.system_prompt_override or base_system_prompt,
            )

            try:
                response = await client.generate(request)
            except Exception as e:
                # Fallback: return enrichment data as-is
                logger.warning(f"Synthesis failed: {e}, returning raw enrichment")
                return {
                    "response_content": enrichment_text,
                    "response_model": "multi-source-raw",
                    "response_mode": "multi_source",
                    "input_tokens": total_input,
                    "output_tokens": total_output,
                }

            total_input += response.input_tokens
            total_output += response.output_tokens

            return {
                "response_content": response.content,
                "response_model": f"multi-source\u2192{response.model}",
                "response_mode": "multi_source",
                "input_tokens": total_input,
                "output_tokens": total_output,
            }

    # Shouldn't reach here, but fallback
    return {
        "response_content": "Error: execution plan had no executable steps",
        "response_model": "none",
        "response_mode": "error",
        "input_tokens": 0,
        "output_tokens": 0,
    }
