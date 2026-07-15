"""
Agent 4 — StoryDrafterAgent ("Story Writer")
Completion agent: one batched Claude call drafts all stories.
"""
from __future__ import annotations
import json, logging, time
from typing import List, Tuple

from ..ai_client import AIClient, AIClientUnavailable, extract_json, MODEL_NAME
from ..models import RequirementChunk
from ..story_generator import _fallback_story
from .base import BaseAgent
from .schemas import AgentMessage, AgentTrace, ToolCallRecord

logger = logging.getLogger("backlog_assistant.agents.story_drafter")
_TOOL_NAME = "claude_completion_draft_stories"

SYSTEM_PROMPT = (
    "You are an experienced Agile Business Analyst and Product Owner assistant. "
    "You turn requirements into clear, well-structured backlog items. You are precise, "
    "never invent requirements not grounded in the source text, and always follow "
    "the requested output format exactly."
)


class StoryDrafterAgent(BaseAgent):
    name = "StoryDrafterAgent"
    role = "Story Writer"
    system_prompt = SYSTEM_PROMPT
    tool_definitions = []   # completion agent — no tool-use loop

    def _register_tools(self): return {}
    def _get_user_message(self, payload): return ""
    def _extract_output(self, tc, t, p): return {}

    def run(self, message: AgentMessage) -> AgentMessage:
        t0 = time.time()
        payload = message.payload
        chunks = payload.get("enriched_chunks", [])
        tool_calls: List[ToolCallRecord] = []
        ai_call_made = False
        stories = []

        if self.ai_client.live and self.ai_client._client and chunks:
            stories, tool_calls, ai_call_made = self._live_generate(chunks)

        duration_ms = int((time.time() - t0) * 1000)
        output_payload = {"stories": stories, "source_name": payload.get("source_name", ""),
                          "doc_type": payload.get("doc_type", ""),
                          "full_text": payload.get("full_text", "")}
        trace = AgentTrace(
            agent_name=self.name, role=self.role, status="completed",
            input_summary=f"{len(chunks)} enriched chunks",
            output_summary=f"Drafted {len(stories)} user stories",
            tool_calls=tool_calls, duration_ms=duration_ms,
            ai_call_made=ai_call_made, mode="live",
        )
        logger.info("[%s] drafted %d stories | mode=%s | %dms",
                    self.name, len(stories), trace.mode, duration_ms)
        return AgentMessage(sender=self.name, recipient=message.recipient,
                            payload=output_payload, trace=trace)

    def _live_generate(self, chunks: List[dict]):
        t_start = time.time()
        contexts = [(RequirementChunk(chunk_id=ec["id"], text=ec["text"],
                                      source_document=ec.get("source", "")),
                     ec.get("rag_context", "")) for ec in chunks]
        prompt = self._build_prompt(contexts)
        try:
            raw = self.ai_client.complete(self.system_prompt, prompt)
            parsed = extract_json(raw)
        except (AIClientUnavailable, ValueError) as exc:
            logger.warning("[StoryDrafterAgent] live call failed (%s), falling back", exc)
            return None

        stories = []
        for entry, ec in zip(parsed if isinstance(parsed, list) else [], chunks):
            try:
                stories.append({
                    "title": entry["title"], "user_story": entry["user_story"],
                    "description": entry.get("description", ""),
                    "acceptance_criteria": entry.get("acceptance_criteria", []),
                    "priority": entry.get("priority", "Medium"),
                    "category": entry.get("category", "General"),
                    "tags": entry.get("tags", []),
                    "related_backlog_items": ec.get("related_item_ids", []),
                    "source_excerpt": ec["text"][:200],
                    "rationale": entry.get("rationale", ""),
                    "generation_mode": "ai",
                })
            except KeyError:
                stories.append(self._fallback_one(ec))

        for ec in chunks[len(parsed if isinstance(parsed, list) else []):]:
            stories.append(self._fallback_one(ec))

        tc = ToolCallRecord(
            tool_name=_TOOL_NAME,
            inputs={"chunk_count": len(chunks), "model": MODEL_NAME},
            output={"story_count": len(stories)},
            duration_ms=int((time.time() - t_start) * 1000),
            output_summary=f"Claude generated {len(stories)} stories in one batched call",
        )
        return stories, [tc], True

    def _build_prompt(self, contexts: List[Tuple]) -> str:
        blocks = []
        for i, (chunk, rag_context) in enumerate(contexts, 1):
            blocks.append(f"REQUIREMENT {i} (id={chunk.chunk_id}):\n\"{chunk.text}\"\n"
                          f"Related existing backlog items:\n{rag_context}")
        n = len(contexts)
        return (
            f"For EACH of the {n} requirement(s) below, draft one backlog user story.\n\n"
            f"Rules:\n"
            f"- Base each story ONLY on the text of its requirement.\n"
            f"- If related existing backlog items are listed, flag overlap in 'rationale'.\n"
            f"- 'priority' must be exactly one of: High, Medium, Low.\n"
            f"- 'category': Frontend|Backend|DevOps|Security|Performance|Data|General.\n"
            f"- 'acceptance_criteria': 2-4 concrete, testable bullets.\n"
            f"- Return EXACTLY {n} objects as a JSON array. No markdown fences.\n\n"
            f"Schema: {{\"title\":\"<=10 words\",\"user_story\":\"As a <role>...\","
            f"\"description\":\"1-3 sentences\",\"acceptance_criteria\":[\"...\"],"
            f"\"priority\":\"High|Medium|Low\",\"category\":\"...\",\"tags\":[\"...\"],"
            f"\"rationale\":\"1 sentence\"}}\n\n"
            f"--- REQUIREMENTS ---\n" + "\n\n".join(blocks) + "\n--- END ---\n\nReturn only the JSON array."
        )

    def _fallback_one(self, ec: dict) -> dict:
        chunk = RequirementChunk(chunk_id=ec["id"], text=ec["text"], source_document=ec.get("source", ""))
        s = _fallback_story(chunk, []).to_dict()
        s["related_backlog_items"] = ec.get("related_item_ids", [])
        s["generation_mode"] = "fallback"
        return s
