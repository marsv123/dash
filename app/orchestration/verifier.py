"""Verifier — task-specific quality verification for DASH responses."""

import json
import logging
from dataclasses import dataclass, field
from app.llm.base import LLMRequest

logger = logging.getLogger(__name__)


@dataclass
class VerificationResult:
    passed: bool
    strategy: str
    issues: list[str]
    details: dict
    input_tokens: int = 0
    output_tokens: int = 0
    citation_warning: str | None = None


VERIFY_FACTUAL_PROMPT = """You are a fact-checker. Check this AI response against these criteria.
Return ONLY valid JSON, no explanation.

Original question: {question}
Response to verify: {response}

Check:
1. claims_supported: Do the main claims seem factually plausible? Are sources cited? (true/false)
2. addresses_question: Does it directly answer what was asked, not a tangential topic? (true/false)
3. is_current: If the question asks about recent events, does the response use current information? (true/false)
4. issues: List any specific problems (empty array if none). (string[])
5. passed: true if all checks pass, false if any critical issue. (true/false)

Also check: Are factual claims cited? Flag any specific numbers, dates, or statistics that lack sources.

{{"claims_supported": true, "addresses_question": true, "is_current": true, "issues": [], "passed": true}}"""

VERIFY_CODE_PROMPT = """You are a code reviewer. Check this AI response that contains code.
Return ONLY valid JSON, no explanation.

Original request: {question}
Response to verify: {response}

Check:
1. has_code: Does the response actually contain code? (true/false)
2. syntax_plausible: Does the code look syntactically valid? (true/false)
3. matches_request: Does the code appear to do what was asked? (true/false)
4. has_explanation: Is the code accompanied by explanation? (true/false)
5. issues: List specific problems (empty array if none). (string[])
6. passed: true if code is present, plausible, and matches request. (true/false)

Also check: Are factual claims cited? Flag any specific numbers, dates, or statistics that lack sources.

{{"has_code": true, "syntax_plausible": true, "matches_request": true, "has_explanation": true, "issues": [], "passed": true}}"""

VERIFY_COMPLETENESS_PROMPT = """You are an analysis reviewer. Check this AI response for completeness.
Return ONLY valid JSON, no explanation.

Original question: {question}
Response to verify: {response}

Check:
1. addresses_question: Does it answer the specific question asked? (true/false)
2. multiple_perspectives: Does it consider different viewpoints/options? (true/false)
3. has_reasoning: Does it explain WHY, not just WHAT? (true/false)
4. actionable: Does it give the user something they can act on? (true/false)
5. issues: List gaps or missing perspectives. (string[])
6. passed: true if comprehensive and actionable. (true/false)

Also check: Are factual claims cited? Flag any specific numbers, dates, or statistics that lack sources.

{{"addresses_question": true, "multiple_perspectives": true, "has_reasoning": true, "actionable": true, "issues": [], "passed": true}}"""


_STRATEGY_PROMPTS = {
    "source_check": VERIFY_FACTUAL_PROMPT,
    "code_check": VERIFY_CODE_PROMPT,
    "completeness_check": VERIFY_COMPLETENESS_PROMPT,
}


async def verify_response(
    strategy: str,
    question: str,
    response: str,
) -> VerificationResult:
    """Verify a response using the appropriate strategy."""

    if strategy == "none" or not response or len(response) < 50:
        return VerificationResult(passed=True, strategy=strategy, issues=[], details={})

    prompt_template = _STRATEGY_PROMPTS.get(strategy)
    if not prompt_template:
        return VerificationResult(passed=True, strategy=strategy, issues=[], details={})

    from app.orchestration.llm_node import _CLIENTS
    # Q2: Use kimi-thinking for better verification reasoning (still cheap: ~$0.0005/call)
    client = _CLIENTS.get("kimi-thinking")
    if not client or not client.is_configured():
        client = _CLIENTS.get("kimi-instant")
    if not client or not client.is_configured():
        return VerificationResult(passed=True, strategy=strategy, issues=[], details={"error": "no client"})

    # Truncate for verification — give verifier more context for accurate checking
    question_preview = question[:1000]
    response_preview = response[:6000]

    try:
        # Use manual replacement instead of .format() to avoid KeyError/ValueError
        # when user content contains { or } (common in code)
        prompt = prompt_template.replace("{question}", question_preview).replace("{response}", response_preview)
        result = await client.generate(LLMRequest(
            message=prompt,
        ))

        text = result.content.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()

        data = json.loads(text)
        passed = data.get("passed", True)
        issues = data.get("issues", [])

        logger.info(f"verify [{strategy}]: passed={passed}, issues={issues}")

        return VerificationResult(
            passed=passed,
            strategy=strategy,
            issues=issues if isinstance(issues, list) else [str(issues)],
            details=data,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
        )

    except Exception as e:
        logger.warning(f"Verification failed: {e}, defaulting to passed")
        return VerificationResult(passed=True, strategy=strategy, issues=[], details={"error": str(e)})


def build_fix_instruction(verification: VerificationResult, original_question: str, original_response: str = "") -> str | None:
    """If verification failed, build a specific instruction to fix the issues.
    
    Q35: Include original response for context so the model knows what to fix.
    """
    if verification.passed or not verification.issues:
        return None

    issues_text = "\n".join(f"- {issue}" for issue in verification.issues)
    response_preview = original_response[:3000] if original_response else ""

    if verification.strategy == "source_check":
        return (
            f"Your previous response had factual issues:\n{issues_text}\n\n"
            f"Previous response (for reference):\n{response_preview}\n\n"
            f"Please answer the original question again, this time:\n"
            f"- Ground your claims in specific sources\n"
            f"- If you're unsure about something, say so\n"
            f"- Make sure you're answering THIS question: {original_question}"
        )
    elif verification.strategy == "code_check":
        return (
            f"Your previous code response had issues:\n{issues_text}\n\n"
            f"Previous response (for reference):\n{response_preview}\n\n"
            f"Please provide the code again, fixing these specific problems.\n"
            f"Original request: {original_question}"
        )
    elif verification.strategy == "completeness_check":
        return (
            f"Your previous analysis was incomplete:\n{issues_text}\n\n"
            f"Previous response (for reference):\n{response_preview}\n\n"
            f"Please provide a more comprehensive answer that addresses these gaps.\n"
            f"Original question: {original_question}"
        )

    return None


# ── Citation check (A3) ──

CITATION_CHECK_PROMPT = """Review this response for citation quality.

QUESTION: {question}

RESPONSE: {response}

Check each factual claim in the response:
1. Does it have a source (URL, "established knowledge", or similar)?
2. Are there specific numbers, dates, percentages, or statistics without sources?
3. Are there claims that sound authoritative but could be fabricated?

Output JSON:
{{"citation_score": 0.0, "uncited_claims": ["list of specific claims that lack sources"], "suspicious_claims": ["claims that sound specific but might be fabricated"], "verdict": "pass"}}

Use citation_score 0.0-1.0, verdict "pass" or "needs_citations"."""


async def check_citations(question: str, response: str) -> dict | None:
    """Run citation analysis on a response. Returns parsed dict or None on failure."""
    if not response or len(response) < 100:
        return None

    from app.orchestration.llm_node import _CLIENTS
    # Q2: Use kimi-thinking for better citation checking reasoning
    client = _CLIENTS.get("kimi-thinking")
    if not client or not client.is_configured():
        client = _CLIENTS.get("kimi-instant")
    if not client or not client.is_configured():
        return None

    question_preview = question[:800]
    response_preview = response[:4000]

    try:
        prompt = CITATION_CHECK_PROMPT.replace("{question}", question_preview).replace("{response}", response_preview)
        result = await client.generate(LLMRequest(message=prompt))

        text = result.content.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()

        data = json.loads(text)
        data["_input_tokens"] = result.input_tokens
        data["_output_tokens"] = result.output_tokens
        logger.info(
            f"citation_check: score={data.get('citation_score', '?')}, "
            f"verdict={data.get('verdict', '?')}, "
            f"uncited={len(data.get('uncited_claims', []))}"
        )
        return data
    except Exception as e:
        logger.warning(f"Citation check failed: {e}")
        return None
