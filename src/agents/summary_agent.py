"""
Agent 6 — SummaryAgent ("Executive Briefer")
Tally tools + Claude completion for the executive summary.
Tools: tally_by_priority, tally_by_category, extract_top_themes, claude_completion_summary
"""
from __future__ import annotations
import logging, time
from collections import Counter
from typing import List, Tuple

from ..ai_client import AIClientUnavailable
from .base import BaseAgent
from .schemas import AgentMessage, AgentTrace, ToolCallRecord

logger = logging.getLogger("backlog_assistant.agents.summary")


class SummaryAgent(BaseAgent):
    name = "SummaryAgent"
    role = "Executive Briefer"
    system_prompt = (
        "You are an expert at writing concise executive summaries for engineering leads. "
        "Produce 4-7 tight bullet points covering key themes, priorities, and risks. No preamble."
    )
    tool_definitions = [
        {"name": "tally_by_priority",
         "description": "Count stories by priority level.",
         "input_schema": {"type": "object", "required": ["stories"],
                          "properties": {"stories": {"type": "array", "items": {"type": "object"}}}}},
        {"name": "tally_by_category",
         "description": "Count stories by engineering category.",
         "input_schema": {"type": "object", "required": ["stories"],
                          "properties": {"stories": {"type": "array", "items": {"type": "object"}}}}},
        {"name": "extract_top_themes",
         "description": "Identify the 3-5 dominant themes from story tags and categories.",
         "input_schema": {"type": "object", "required": ["stories"],
                          "properties": {"stories": {"type": "array", "items": {"type": "object"}}}}},
    ]

    def _register_tools(self):
        return {"tally_by_priority": self._tool_prio,
                "tally_by_category": self._tool_cat,
                "extract_top_themes": self._tool_themes}

    def _tool_prio(self, stories: List[dict]) -> dict:
        c = Counter(s.get("priority", "Medium") for s in stories)
        return {"High": c.get("High", 0), "Medium": c.get("Medium", 0), "Low": c.get("Low", 0),
                "total": len(stories),
                "_summary": f"High={c.get('High',0)} Medium={c.get('Medium',0)} Low={c.get('Low',0)}"}

    def _tool_cat(self, stories: List[dict]) -> dict:
        c = Counter(s.get("category", "General") for s in stories)
        return {"breakdown": dict(c.most_common()), "dominant": c.most_common(1)[0][0] if c else "General",
                "_summary": " | ".join(f"{k}:{v}" for k, v in c.most_common())}

    def _tool_themes(self, stories: List[dict]) -> dict:
        tags = []
        for s in stories:
            tags.extend(s.get("tags", []))
            if s.get("category"):
                tags.append(s["category"].lower())
        top = [t for t, _ in Counter(tags).most_common(5)]
        return {"top_themes": top, "_summary": f"Top themes: {', '.join(top)}"}

    # SummaryAgent overrides run() — it always calls the tally tools
    # (even in live mode) and only invokes Claude for the prose summary.
    def run(self, message: AgentMessage) -> AgentMessage:
        t0 = time.time()
        payload = message.payload
        stories = payload.get("reviewed_stories", payload.get("stories", []))

        calls = []
        p, tc_p = self._call_tool("tally_by_priority", stories=stories)
        c, tc_c = self._call_tool("tally_by_category", stories=stories)
        t, tc_t = self._call_tool("extract_top_themes", stories=stories)
        calls.extend([tc_p, tc_c, tc_t])
        summary = ""
        ai_call_made = False
        if self.ai_client.live and self.ai_client._client and payload.get("full_text"):
            summary, ai_call_made, ai_tc = self._live_summary(
                payload["full_text"], payload.get("source_name", ""), p, c, t)
            if ai_tc:
                calls.append(ai_tc)

        duration_ms = int((time.time() - t0) * 1000)
        output_payload = {
            "summary": summary,
            "priority_breakdown": {"High": p["High"], "Medium": p["Medium"], "Low": p["Low"]},
            "category_breakdown": c["breakdown"],
            "top_themes": t["top_themes"],
            "reviewed_stories": stories,
            "source_name": payload.get("source_name", ""),
        }
        trace = AgentTrace(
            agent_name=self.name, role=self.role, status="completed",
            input_summary=f"{len(stories)} reviewed stories",
            output_summary=f"Summary | themes: {t['top_themes'][:3]}",
            tool_calls=calls, duration_ms=duration_ms,
            ai_call_made=ai_call_made, mode="live",
        )
        logger.info("[%s] summary done | mode=%s | %dms", self.name, trace.mode, duration_ms)
        return AgentMessage(sender=self.name, recipient="orchestrator",
                            payload=output_payload, trace=trace)

    def _live_summary(self, full_text, source_name, p, c, t):
        t0 = time.time()
        prompt = (
            f"Write a 4-7 bullet executive summary of key requirements in '{source_name}'.\n"
            f"Story breakdown: {p['High']} High, {p['Medium']} Medium, {p['Low']} Low. "
            f"Areas: {c['breakdown']}. Themes: {t['top_themes']}.\n\n"
            f"Source (for reference):\n{full_text[:3000]}\n\nReturn bullet points only."
        )
        try:
            summary = self.ai_client.complete(self.system_prompt, prompt).strip()
            t_ms = int((time.time() - t0) * 1000)
            tc = ToolCallRecord(
                tool_name="claude_completion_summary",
                inputs={"source_name": source_name, "story_count": p["total"]},
                output={"summary_length": len(summary)},
                duration_ms=t_ms,
                output_summary=f"Claude wrote {len(summary)}-char summary",
            )
            return summary, True, tc
        except AIClientUnavailable as exc:
            logger.warning("[SummaryAgent] live summary failed (%s); falling back", exc)

    # Unused abstract methods (run() is fully overridden)
    def _get_user_message(self, p): return ""
    def _extract_output(self, tc, t, p): return {}

SummaryAgent._tool_tally_priority = SummaryAgent._tool_prio
SummaryAgent._tool_tally_category = SummaryAgent._tool_cat
SummaryAgent._tool_extract_themes  = SummaryAgent._tool_themes
