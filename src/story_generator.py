import logging, re
from typing import List, Tuple
from .models import RequirementChunk, GeneratedUserStory, BacklogItem

logger = logging.getLogger("backlog_assistant.story_generator")

PRIORITY_KEYWORDS = {
    "High": ["urgent", "asap", "critical", "security", "compliance", "must",
             "blocker", "breach", "spike in", "brute-force", "brute force"],
    "Low":  ["nice to have", "later", "eventually", "exploration", "open question"],
}
CATEGORY_KEYWORDS = {
    "Security":    ["security", "authentic", "encrypt", "compliance", "vulnerab",
                    "2fa", "sso", "saml", "rate limit", "lockout", "brute"],
    "Performance": ["slow", "latency", "performance", "timeout", "scalab", "load time"],
    "Data":        ["export", "csv", "analytics", "currency", "exchange rate", "reporting"],
    "Frontend":    ["frontend", "front-end", "screen", "button", "widget",
                    "dashboard", "user interface"],
    "Backend":     ["backend", "back-end", "database", "server", "endpoint",
                    "integration", "microservice", "payment", "webhook", "checkout"],
    "DevOps":      ["deploy", "pipeline", "ci/cd", "infrastructure", "monitoring"],
}

def _has_keyword(text_lower: str, keyword: str) -> bool:
    return re.search(r"\b" + re.escape(keyword), text_lower) is not None

def _truncate_title(text: str, max_len: int = 80) -> str:
    first = text.strip().split(".")[0].strip()
    if len(first) <= max_len:
        return first
    return first[:max_len].rsplit(" ", 1)[0] + "..."

def _fallback_story(chunk: RequirementChunk,
                    related: List[Tuple[BacklogItem, float]]) -> GeneratedUserStory:
    text_lower = chunk.text.lower()
    title = _truncate_title(chunk.text)
    priority = "Medium"
    for level in ("High", "Low"):
        if any(_has_keyword(text_lower, kw) for kw in PRIORITY_KEYWORDS[level]):
            priority = level
            break
    category = "General"
    for cat, kws in CATEGORY_KEYWORDS.items():
        if any(_has_keyword(text_lower, kw) for kw in kws):
            category = cat
            break
    return GeneratedUserStory(
        title=title,
        user_story=(f"As a stakeholder, I want '{title}' addressed, "
                    f"so that the need identified in the source notes is resolved."),
        description=chunk.text,
        acceptance_criteria=[
            "Given the requirement described, the solution meets the stated need.",
            "The change is reviewed and approved by the relevant stakeholder before release.",
        ],
        priority=priority, category=category,
        tags=[category.lower()],
        related_backlog_items=[item.id for item, _ in related],
        source_excerpt=chunk.text[:200],
        rationale="Generated via rule-based fallback (AI unavailable).",
        generation_mode="fallback",
    )
