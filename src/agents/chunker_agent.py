"""
Agent 2 — ChunkerAgent ("Requirement Extractor")
Segments the validated document into discrete requirement chunks.
Tools: segment_text, filter_noise_chunks, count_requirements
"""
from __future__ import annotations
from typing import List, Tuple
from ..text_chunker import chunk_text
from .base import BaseAgent
from .schemas import ToolCallRecord

MIN_CHUNK_LEN = 30


class ChunkerAgent(BaseAgent):
    name = "ChunkerAgent"
    role = "Requirement Extractor"
    system_prompt = (
        "You are a requirements extraction specialist. Split the document into "
        "discrete requirement chunks. Call segment_text, then filter_noise_chunks, "
        "then count_requirements."
    )
    tool_definitions = [
        {"name": "segment_text",
         "description": "Split document text into discrete requirement chunks.",
         "input_schema": {"type": "object", "required": ["text", "source_name"],
                          "properties": {"text": {"type": "string"}, "source_name": {"type": "string"}}}},
        {"name": "filter_noise_chunks",
         "description": "Remove chunks that are too short or contain only metadata.",
         "input_schema": {"type": "object", "required": ["chunks"],
                          "properties": {"chunks": {"type": "array", "items": {"type": "object"}}}}},
        {"name": "count_requirements",
         "description": "Return statistics about the cleaned chunks.",
         "input_schema": {"type": "object", "required": ["chunks"],
                          "properties": {"chunks": {"type": "array", "items": {"type": "object"}}}}},
    ]

    def _register_tools(self):
        return {"segment_text": self._tool_segment,
                "filter_noise_chunks": self._tool_filter,
                "count_requirements": self._tool_count}

    def _tool_segment(self, text: str, source_name: str) -> dict:
        raw = chunk_text(text, source_name)
        chunks = [{"id": c.chunk_id, "text": c.text, "source": c.source_document} for c in raw]
        return {"chunks": chunks, "raw_count": len(chunks),
                "_summary": f"Segmented into {len(chunks)} raw chunks"}

    def _tool_filter(self, chunks: List[dict]) -> dict:
        kept = [c for c in chunks if len(c.get("text", "")) >= MIN_CHUNK_LEN]
        dropped = len(chunks) - len(kept)
        return {"chunks": kept, "kept_count": len(kept), "dropped_count": dropped,
                "_summary": f"Kept {len(kept)} chunks, dropped {dropped} noise fragments"}

    def _tool_count(self, chunks: List[dict]) -> dict:
        lengths = [len(c.get("text", "")) for c in chunks]
        avg = int(sum(lengths) / len(lengths)) if lengths else 0
        return {"total": len(chunks), "avg_chunk_length": avg,
                "min_length": min(lengths) if lengths else 0,
                "max_length": max(lengths) if lengths else 0,
                "_summary": f"{len(chunks)} requirements | avg {avg} chars"}

    def _get_user_message(self, payload: dict) -> str:
        return (f"Segment document '{payload['source_name']}' into requirement chunks. "
                f"Call segment_text → filter_noise_chunks → count_requirements.\n\n"
                f"Text:\n{payload['text']}")

    def _extract_output(self, tool_calls: List[ToolCallRecord], _t: str, incoming: dict) -> dict:
        f = next((tc.output for tc in tool_calls if tc.tool_name == "filter_noise_chunks"), {})
        c = next((tc.output for tc in tool_calls if tc.tool_name == "count_requirements"), {})
        return {
            "chunks": f.get("chunks", []),
            "source_name": incoming["source_name"],
            "doc_type": incoming.get("doc_type", "generic"),
            "full_text": incoming["text"],
            "stats": {"total": c.get("total", 0), "avg_chunk_length": c.get("avg_chunk_length", 0),
                      "dropped_noise": f.get("dropped_count", 0)},
        }
