"""Skill Detector — fast regex/keyword detection of when tools should be suggested.

This is NOT an LLM call.  Pure pattern matching for speed.
"""

import re
from dataclasses import dataclass


@dataclass
class SkillMatch:
    skill: str            # "browser-use" | "aider"
    confidence: float     # 0.0 – 1.0
    description: str      # What the tool would do
    trigger: str          # Which pattern matched


# ── Browser-Use patterns ──
BROWSER_PATTERNS: list[tuple[str, float, str]] = [
    (r"(go to|visit|open|navigate)\s+(https?://|www\.|[a-z]+\.(com|org|net|io))", 0.95, "Navigate to URL"),
    (r"brows(e|ing)\s", 0.9, "Browse a website"),
    (r"(scrape|extract from|check|monitor)\s+\S*\.(com|org|net|io)", 0.85, "Extract data from website"),
    (r"(fill|submit|click|interact with)\s+(form|button|page|website)", 0.85, "Interact with web page"),
    (r"(download|screenshot|capture)\s+(from\s+)?(https?://|www\.|the\s+site)", 0.8, "Capture from website"),
    (r"(book|reserve|schedule)\s+(on|at|through|via)\s+\S+", 0.75, "Book/reserve on website"),
    (r"(amazon|ebay|walmart|airbnb|booking|linkedin|github\.com)", 0.75, "Interact with known website"),
    (r"(price|compare|shop|buy|order)\s+(on|from|at)\s+\S+", 0.7, "Shop/compare on website"),
]

# ── Aider patterns ──
AIDER_PATTERNS: list[tuple[str, float, str]] = [
    (r"(refactor|rewrite|modify|change|update|edit)\s+(the|this|my|our)\s+(\w+\s+)*(code|file|function|class|module|endpoint|route|component|service|api|handler)", 0.85, "Modify code files"),
    (r"(fix|patch|resolve|repair)\s+(the|this|a)?\s*(bug|issue|error|crash)", 0.85, "Fix code bug"),
    (r"(add|create|implement|build)\s+(a\s+)?(new\s+)?(feature|endpoint|route|function|class|test)", 0.8, "Create new code"),
    (r"make\s+(the|this|a)\s+change\s+to\s+(the\s+)?(code|source|repo)", 0.8, "Modify source code"),
    (r"(upgrade|migrate|update)\s+(the|this)?\s*(dependency|package|version|library)", 0.75, "Update dependencies"),
]

# ── Scrapy patterns ──
SCRAPY_PATTERNS: list[tuple[str, float, str]] = [
    (r"(crawl|spider|scrape)\s+(all|every|the)\s+.*?(pages?|posts?|listings?|articles?|products?)", 0.9, "Crawl multiple pages"),
    (r"(crawl|spider)\s+\S*\s*(https?://|www\.|[a-z]+\.(com|org|net|io))", 0.85, "Crawl a website"),
    (r"(collect|gather|extract)\s+(all|every)\s+.+\s+from\s+\S+\.(com|org|net|io)", 0.85, "Collect data from website"),
    (r"(scrape|extract)\s+.+\s+(across|from all|from every)\s+\S*\s*pages?", 0.8, "Scrape across pages"),
]

CONFIDENCE_THRESHOLD = 0.6


def detect_skills(message: str) -> list[SkillMatch]:
    """Detect which installed skills are relevant to the message.

    Returns a list of SkillMatch objects (at most one per skill).
    """
    matches: list[SkillMatch] = []
    msg_lower = message.lower()

    # Scrapy checked first — "crawl all pages" should match scrapy, not browser-use
    for pattern, confidence, desc in SCRAPY_PATTERNS:
        if re.search(pattern, msg_lower):
            matches.append(SkillMatch("scrapy", confidence, desc, pattern))
            break

    for pattern, confidence, desc in BROWSER_PATTERNS:
        if re.search(pattern, msg_lower):
            matches.append(SkillMatch("browser-use", confidence, desc, pattern))
            break  # one match per skill

    for pattern, confidence, desc in AIDER_PATTERNS:
        if re.search(pattern, msg_lower):
            matches.append(SkillMatch("aider", confidence, desc, pattern))
            break

    return [m for m in matches if m.confidence >= CONFIDENCE_THRESHOLD]
