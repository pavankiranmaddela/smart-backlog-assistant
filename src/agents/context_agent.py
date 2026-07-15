"""
Agent 3 — ContextAgent  ("Backlog Analyst")
============================================
Responsibility: for every requirement chunk, query the RAG service to
find similar existing backlog items and attach them as context.

RAG Architecture:
  The BacklogRetriever index is built ONCE at application startup and stored
  in the `rag_service` singleton (src/rag_service.py). ContextAgent queries
  it directly — backlog_items do NOT flow through the pipeline payload.

  If the API caller provides custom backlog_items for a specific request,
  the api layer builds a per-request BacklogRetriever and passes it here
  via `override_retriever`. The global singleton is never modified.

Tools: search_backlog_for, format_context_block
"""
from __future__ import annotations
import logging
from typing import Dict, List, Optional, Tuple

from ..rag_service import rag_service
from ..rag_retriever import BacklogRetriever
from .base import BaseAgent
from .schemas import ToolCallRecord

logger = logging.getLogger("backlog_assistant.agents.context")
TOP_K = 3


class ContextAgent(BaseAgent):
    name = "ContextAgent"
    role = "Backlog Analyst"
    system_prompt = (
        "You are a context retrieval specialist. For each requirement chunk, "
        "you must call search_backlog_for to find related existing backlog items, then "
        "you must call call format_context_block to format the results for downstream use."
    )
    tool_definitions = [
        {
            "name": "search_backlog_for",
            "description": (
                "Search the pre-built backlog index for the most similar existing "
                "items to a given requirement chunk. Returns ranked results with "
                "similarity scores."
            ),
            "input_schema": {
                "type": "object",
                "required": ["chunk_id", "requirement_text"],
                "properties": {
                    "chunk_id":          {"type": "string"},
                    "requirement_text":  {"type": "string"},
                    "top_k":             {"type": "integer", "default": 3},
                },
            },
        },
        {
            "name": "format_context_block",
            "description": (
                "Format a list of retrieved backlog items into a human-readable "
                "context string that can be injected into story-generation prompts."
            ),
            "input_schema": {
                "type": "object",
                "required": ["chunk_id", "retrieved"],
                "properties": {
                    "chunk_id":  {"type": "string"},
                    "retrieved": {"type": "array", "items": {"type": "object"}},
                },
            },
        },
    ]

    def __init__(self, ai_client, override_retriever: Optional[BacklogRetriever] = None):
        """
        Parameters
        ----------
        ai_client          : shared AIClient for the pipeline run.
        override_retriever : optional per-request BacklogRetriever built from
                             custom backlog_items passed in the API request.
                             When None, the global rag_service singleton is used.
        """
        super().__init__(ai_client)
        self._override = override_retriever

    # ── active retriever: override first, singleton fallback ──────────────

    def _retriever(self) -> Optional[BacklogRetriever]:
        if self._override is not None:
            return self._override
        return rag_service._retriever   # startup singleton

    # ── tool implementations ───────────────────────────────────────────────

    def _register_tools(self):
        return {
            "search_backlog_for":  self._tool_search,
            "format_context_block": self._tool_format,
        }

    def _tool_search(self, chunk_id: str, requirement_text: str,
                     top_k: int = TOP_K) -> dict:
        retriever = self._retriever()
        if retriever is None:
            return {
                "chunk_id": chunk_id, "retrieved": [], "count": 0,
                "_summary": "RAG index not ready — call /api/rag/reload or pass backlog_items",
            }
        results = retriever.retrieve(requirement_text, top_k=top_k)
        retrieved = [
            {
                "id": item.id, "title": item.title,
                "status": item.status, "priority": item.priority,
                "tags": item.tags, "similarity": round(score, 3),
            }
            for item, score in results
        ]
        logger.info("retrieved count: %s", len(retrieved))
        return {
            "chunk_id": chunk_id,
            "retrieved": retrieved,
            "count": len(retrieved),
            "_summary": f"Found {len(retrieved)} related item(s) for chunk '{chunk_id}'",
        }

    def _tool_format(self, chunk_id: str, retrieved: List[dict]) -> dict:
        if not retrieved:
            context = "No closely related existing backlog items found."
        else:
            lines = [
                f"  [{r['id']}] \"{r['title']}\" "
                f"(status={r['status']}, priority={r['priority']}, "
                f"tags={r['tags']}, similarity={r['similarity']})"
                for r in retrieved
            ]
            context = "\n".join(lines)
        return {
            "chunk_id": chunk_id,
            "context_block": context,
            "_summary": f"Context formatted for '{chunk_id}' ({len(retrieved)} item(s))",
        }

    # ── agent protocol ────────────────────────────────────────────────────

    def _get_user_message(self, payload: dict) -> str:
        source = (
            f"per-request override ({len(self._override.items)} items)"
            if self._override
            else f"startup RAG index"
        )
        return (
            f"Retrieve backlog context for {payload['chunks']} requirement chunk(s) "
            f"using the {source}.\n"
            f"For each chunk: call search_backlog_for then format_context_block."
        )

    def _extract_output(self, tool_calls: List[ToolCallRecord],
                        _text: str, incoming: dict) -> dict:
        context_map: Dict[str, str] = {}
        related_map: Dict[str, List[str]] = {}

        for tc in tool_calls:
            if tc.tool_name == "search_backlog_for":
                cid = tc.output.get("chunk_id", "")
                related_map[cid] = [r["id"] for r in tc.output.get("retrieved", [])]
            if tc.tool_name == "format_context_block":
                cid = tc.output.get("chunk_id", "")
                context_map[cid] = tc.output.get("context_block", "")

        enriched = [
            {
                **chunk,
                "related_item_ids": related_map.get(chunk["id"], []),
                "rag_context":      context_map.get(chunk["id"],
                                                     "No related items found."),
            }
            for chunk in incoming["chunks"]
        ]
        return {
            "enriched_chunks": enriched,
            "source_name": incoming["source_name"],
            "doc_type":    incoming.get("doc_type", "generic"),
            "full_text":   incoming.get("full_text", ""),
        }
