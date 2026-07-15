"""
Agent 5 — ReviewerAgent ("Quality Reviewer")
Quality-gates every drafted story: scoring, duplicate detection, AC validation.
Tools: score_story_quality, detect_duplicate_coverage, validate_acceptance_criteria
"""
from __future__ import annotations
from typing import Dict, List, Tuple
from .base import BaseAgent
from .schemas import ToolCallRecord

PASS_THRESHOLD = 55
TESTABILITY_MARKERS = ["given", "when", "then", "must", "should", "expect",
                       "verify", "assert", "check", "ensure", "result"]


class ReviewerAgent(BaseAgent):
    name = "ReviewerAgent"
    role = "Quality Reviewer"
    system_prompt = (
        "You are a quality assurance reviewer for Agile user stories. For each story "
        "call score_story_quality, detect_duplicate_coverage, and "
        "validate_acceptance_criteria."
    )
    tool_definitions = [
        {"name": "score_story_quality",
         "description": "Score a user story's overall quality (0-100).",
         "input_schema": {"type": "object",
                          "required": ["story_title", "user_story", "description"],
                          "properties": {"story_title": {"type": "string"},
                                         "user_story": {"type": "string"},
                                         "description": {"type": "string"},
                                         "priority": {"type": "string"},
                                         "category": {"type": "string"}}}},
        {"name": "detect_duplicate_coverage",
         "description": "Check if this story is already covered by a done backlog item.",
         "input_schema": {"type": "object",
                          "required": ["story_title", "related_backlog_items", "backlog_snapshot"],
                          "properties": {"story_title": {"type": "string"},
                                         "related_backlog_items": {"type": "array", "items": {"type": "string"}},
                                         "backlog_snapshot": {"type": "array", "items": {"type": "object"}}}}},
        {"name": "validate_acceptance_criteria",
         "description": "Check AC completeness: count, testability markers.",
         "input_schema": {"type": "object",
                          "required": ["story_title", "acceptance_criteria"],
                          "properties": {"story_title": {"type": "string"},
                                         "acceptance_criteria": {"type": "array", "items": {"type": "string"}}}}},
    ]

    def _register_tools(self):
        return {"score_story_quality": self._tool_score,
                "detect_duplicate_coverage": self._tool_dup,
                "validate_acceptance_criteria": self._tool_validate_ac}

    def _tool_score(self, story_title: str, user_story: str, description: str,
                    priority: str = "", category: str = "") -> dict:
        score, issues = 50, []
        if all(kw in user_story.lower() for kw in ["as a", "i want", "so that"]):
            score += 20
        else:
            issues.append("user_story missing 'As a / I want / so that' structure")
        if len(description) >= 40:
            score += 10
        else:
            issues.append("description is very short")
        wc = len(story_title.split())
        if 4 <= wc <= 10:
            score += 10
        else:
            issues.append(f"title word count ({wc}) outside 4-10 ideal range")
        if priority in ("High", "Medium", "Low"):
            score += 5
        if category and category != "General":
            score += 5
        score = min(score, 100)
        return {"score": score, "issues": issues, "passed": score >= PASS_THRESHOLD,
                "_summary": f"Quality {score}/100 — {'PASS' if score >= PASS_THRESHOLD else 'NEEDS REVIEW'}"}

    def _tool_dup(self, story_title: str, related_backlog_items: List[str],
                  backlog_snapshot: List[dict]) -> dict:
        done_ids = {item["id"] for item in backlog_snapshot if item.get("status") == "done"}
        overlap = [i for i in related_backlog_items if i in done_ids]
        is_dup = bool(overlap) and len(overlap) == len(related_backlog_items)
        return {
            "is_likely_duplicate": is_dup,
            "covered_by_done_items": overlap,
            "recommendation": (f"Already covered by {overlap}" if is_dup else "No duplicate detected"),
            "_summary": (f"Duplicate: covered by {overlap}" if is_dup else "No duplicate found"),
        }

    def _tool_validate_ac(self, story_title: str, acceptance_criteria: List[str]) -> dict:
        issues = []
        if len(acceptance_criteria) < 2:
            issues.append("fewer than 2 acceptance criteria")
        if len(acceptance_criteria) > 5:
            issues.append("more than 5 acceptance criteria (consider splitting the story)")
        testable = [ac for ac in acceptance_criteria
                    if any(m in ac.lower() for m in TESTABILITY_MARKERS)]
        non_testable = [ac for ac in acceptance_criteria if ac not in testable]
        if non_testable:
            issues.append(f"{len(non_testable)} AC(s) lack testability markers")
        return {"total_ac": len(acceptance_criteria), "testable_ac": len(testable),
                "issues": issues, "passed": not issues,
                "_summary": (f"{len(testable)}/{len(acceptance_criteria)} ACs testable"
                             + (f" — issues: {issues}" if issues else " — all good"))}

    def _get_user_message(self, payload: dict) -> str:
        return (f"Review {len(payload.get('stories', []))} user stories. "
                f"For each: score_story_quality → detect_duplicate_coverage → validate_acceptance_criteria.")

    def _extract_output(self, tool_calls: List[ToolCallRecord], _t: str, incoming: dict) -> dict:
        scores = [tc.output for tc in tool_calls if tc.tool_name == "score_story_quality"]
        dups   = [tc.output for tc in tool_calls if tc.tool_name == "detect_duplicate_coverage"]
        acs    = [tc.output for tc in tool_calls if tc.tool_name == "validate_acceptance_criteria"]
        reviewed = []
        for i, story in enumerate(incoming.get("stories", [])):
            review = {
                "quality_score":       scores[i]["score"]              if i < len(scores) else None,
                "quality_issues":      scores[i].get("issues", [])     if i < len(scores) else [],
                "needs_review":        not scores[i].get("passed", True) if i < len(scores) else False,
                "is_likely_duplicate": dups[i].get("is_likely_duplicate", False) if i < len(dups) else False,
                "duplicate_note":      dups[i].get("recommendation", "") if i < len(dups) else "",
                "ac_issues":           acs[i].get("issues", [])        if i < len(acs) else [],
            }
            reviewed.append({**story, "review": review})
        needs_attention = sum(1 for s in reviewed if s["review"]["needs_review"])
        return {
            "reviewed_stories": reviewed,
            "source_name": incoming.get("source_name", ""),
            "full_text": incoming.get("full_text", ""),
            "review_summary": {"total": len(reviewed), "passed": len(reviewed) - needs_attention,
                               "needs_review": needs_attention},
        }

ReviewerAgent._tool_duplicate = ReviewerAgent._tool_dup
