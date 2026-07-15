"""
RAG Service — singleton retriever built at startup.

This is the key architectural fix: instead of passing the entire backlog
list through every agent's payload and rebuilding BacklogRetriever on every
request, we:

  1. Build ONE retriever at application startup from the default backlog file.
  2. Store it as a module-level singleton.
  3. ContextAgent queries it directly — no backlog_items in the pipeline payload.
  4. Per-request custom backlog items (from the API call) create a temporary
     override retriever scoped to that request only.

This mirrors how a real production system works: the RAG index lives in a
vector database (Pinecone, Chroma, FAISS) that's queried at runtime — not
rebuilt from a list the client sends on every call.

Usage:
    from src.rag_service import rag_service

    # Query the default index (built at startup)
    results = rag_service.retrieve("Apple Pay checkout", top_k=3)

    # Query with a per-request override
    with rag_service.override(custom_items) as retriever:
        results = retriever.retrieve("Apple Pay checkout", top_k=3)
"""
from __future__ import annotations

import logging
import threading
from contextlib import contextmanager
from typing import List, Optional, Tuple

from .models import BacklogItem
from .rag_retriever import BacklogRetriever

logger = logging.getLogger("backlog_assistant.rag_service")


class RAGService:
    """
    Singleton RAG service.

    Thread-safe: multiple concurrent requests can query the default index
    simultaneously; override() creates a request-scoped retriever that
    doesn't touch the shared index.
    """

    def __init__(self):
        self._retriever: Optional[BacklogRetriever] = None
        self._lock = threading.Lock()
        self._backlog_path: Optional[str] = None
        self._item_count: int = 0

    # ── startup ────────────────────────────────────────────────────────────

    def build(self, backlog_items: List[BacklogItem], source: str = "default") -> None:
        """
        Build (or rebuild) the default RAG index from a list of BacklogItems.
        Called once at application startup; safe to call again if the backlog
        is updated (e.g. a /admin/refresh endpoint).
        """
        with self._lock:
            self._retriever = BacklogRetriever(backlog_items)
            self._item_count = len(backlog_items)
            self._backlog_path = source
        logger.info(
            "RAGService: index built from '%s' — %d item(s) indexed.",
            source, len(backlog_items),
        )

    # ── query ──────────────────────────────────────────────────────────────

    def retrieve(
        self,
        query_text: str,
        top_k: int = 3,
        min_score: float = 0.08,
    ) -> List[Tuple[BacklogItem, float]]:
        """
        Query the default (startup-built) index.
        Returns [] if the index hasn't been built yet.
        """
        if self._retriever is None:
            logger.warning(
                "RAGService.retrieve() called before build() — returning empty results. "
                "Call rag_service.build() at application startup."
            )
            return []
        return self._retriever.retrieve(query_text, top_k=top_k, min_score=min_score)

    # ── per-request override ───────────────────────────────────────────────

    @contextmanager
    def override(self, custom_items: List[BacklogItem]):
        """
        Context manager that yields a temporary BacklogRetriever built from
        custom_items for the duration of a single request.

        The shared default index is NOT modified.

        Usage:
            with rag_service.override(custom_items) as retriever:
                results = retriever.retrieve("Apple Pay", top_k=3)
        """
        temp_retriever = BacklogRetriever(custom_items)
        logger.info(
            "RAGService: per-request override active — %d custom item(s).",
            len(custom_items),
        )
        try:
            yield temp_retriever
        finally:
            logger.info("RAGService: per-request override released.")

    # ── introspection ──────────────────────────────────────────────────────

    @property
    def is_ready(self) -> bool:
        return self._retriever is not None

    @property
    def item_count(self) -> int:
        return self._item_count

    @property
    def source(self) -> Optional[str]:
        return self._backlog_path

    def status(self) -> dict:
        return {
            "ready": self.is_ready,
            "item_count": self._item_count,
            "source": self._backlog_path,
        }


# ── module-level singleton ─────────────────────────────────────────────────
# Import this everywhere: `from src.rag_service import rag_service`

rag_service = RAGService()
