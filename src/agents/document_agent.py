"""
Agent 1 — DocumentAgent ("Document Inspector")
Loads, validates, and classifies the input document.
Tools: read_raw_text, detect_document_structure
"""
from __future__ import annotations
import re
from typing import List, Tuple
from ..document_loader import load_document, DocumentLoadError
from .base import BaseAgent
from .schemas import ToolCallRecord

_DOC_TYPE_SIGNALS = {
    "meeting_notes":    ["attendees", "agenda", "action item", "discussed", "sprint planning"],
    "requirements_doc": ["functional requirement", "non-functional", "fr1", "nfr", "out of scope"],
    "client_call":      ["client", "discovery", "prospect", "proposal", "account"],
    "prd":              ["product requirements", "background", "goals", "open questions"],
}


class DocumentAgent(BaseAgent):
    name = "DocumentAgent"
    role = "Document Inspector"
    system_prompt = (
        "You are a document analysis specialist. Inspect the document, call "
        "read_raw_text first, then detect_document_structure on the extracted text."
    )
    tool_definitions = [
        {"name": "read_raw_text",
         "description": "Extract and normalise text from the document source.",
         "input_schema": {"type": "object", "required": ["source_name", "content"],
                          "properties": {"source_name": {"type": "string"}, "content": {"type": "string"}}}},
        {"name": "detect_document_structure",
         "description": "Classify document type and count structural elements.",
         "input_schema": {"type": "object", "required": ["text"],
                          "properties": {"text": {"type": "string"}}}},
    ]

    def _register_tools(self):
        return {"read_raw_text": self._tool_read, "detect_document_structure": self._tool_detect}

    def _tool_read(self, source_name: str, content: str) -> dict:
        text = content.strip()
        if not text:
            try:
                text = load_document(source_name)
            except DocumentLoadError as exc:
                return {"error": str(exc), "_summary": f"Failed to load '{source_name}'"}
        return {
            "text": text, "char_count": len(text),
            "line_count": text.count("\n") + 1, "word_count": len(text.split()),
            "_summary": f"Extracted {len(text)} chars from '{source_name}'",
        }

    def _tool_detect(self, text: str) -> dict:
        tl = text.lower()
        doc_type, max_hits = "generic", 0
        for dtype, signals in _DOC_TYPE_SIGNALS.items():
            hits = sum(1 for s in signals if s in tl)
            if hits > max_hits:
                max_hits, doc_type = hits, dtype
        has_numbered = bool(re.search(r"^\s*\d+[\.\)]\s", text, re.MULTILINE))
        has_bullets  = bool(re.search(r"^\s*[-*•]\s",      text, re.MULTILINE))
        section_count = len(re.findall(r"^\s*(?:\d+[\.\)]|[A-Z][A-Z ]+:)", text, re.MULTILINE))
        est = max(
            len(re.findall(r"^\s*\d+[\.\)]\s", text, re.MULTILINE)),
            len(re.findall(r"^\s*[-*•]\s",     text, re.MULTILINE)),
            tl.count(" must ") + tl.count(" should ") + tl.count(" need"),
        )
        return {
            "doc_type": doc_type, "has_numbered_items": has_numbered,
            "has_bullet_items": has_bullets, "section_count": section_count,
            "estimated_requirement_count": est,
            "_summary": f"Detected '{doc_type}' — {section_count} sections, ~{est} requirements",
        }

    def _get_user_message(self, payload: dict) -> str:
        return (f"Inspect document '{payload['source_name']}'. "
                f"Call read_raw_text then detect_document_structure.\n\nContent:\n{payload['content']}")

    def _extract_output(self, tool_calls: List[ToolCallRecord], _text: str, incoming: dict) -> dict:
        r = next((tc.output for tc in tool_calls if tc.tool_name == "read_raw_text"), {})
        s = next((tc.output for tc in tool_calls if tc.tool_name == "detect_document_structure"), {})
        return {
            "text": r.get("text", incoming.get("content", "")),
            "source_name": incoming["source_name"],
            "char_count": r.get("char_count", 0),
            "doc_type": s.get("doc_type", "generic"),
            "estimated_requirement_count": s.get("estimated_requirement_count", 0),
            "section_count": s.get("section_count", 0),
        }

# Test-facing aliases (the tests call the tool methods by their tool-registry name)
DocumentAgent._tool_read_raw_text = DocumentAgent._tool_read
DocumentAgent._tool_detect_structure = DocumentAgent._tool_detect
