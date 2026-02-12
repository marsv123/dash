"""Shared prompt clauses used across all LLM interactions."""

CITATION_CLAUSE = """
CITATION RULES (MANDATORY):
1. Every factual claim MUST include a source. Use format: [claim] (Source: URL or "established knowledge")
2. If you cannot cite a source, prefix the claim with "\u26a0\ufe0f UNVERIFIED: "
3. Distinguish clearly between:
   - \u2705 VERIFIED: Claims backed by search results, documents, or well-established facts
   - \u26a0\ufe0f UNVERIFIED: Claims from your training data without external verification
   - \u274c UNCERTAIN: Claims where sources conflict or evidence is weak
4. Never invent URLs, paper titles, author names, dates, or statistics
5. If asked something you don't know, say "I don't have reliable information on this" \u2014 do NOT guess
6. For numerical claims (prices, dates, percentages, statistics): ALWAYS cite a source or mark as unverified
"""

ANTI_HALLUCINATION_CLAUSE = """
ACCURACY RULES (MANDATORY):
- If uncertain about ANY claim, say so explicitly. Never present uncertain information as fact.
- Distinguish between "I know this" vs "I think this" vs "I'm guessing"
- When multiple interpretations exist, present all of them
- Prefer saying "I don't know" over providing a plausible-sounding but unverified answer
"""
