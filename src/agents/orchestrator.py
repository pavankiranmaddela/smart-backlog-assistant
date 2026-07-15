"""
Orchestrator
============
Runs all 6 agents sequentially and assembles the final PipelineResult.

Payload flow — what travels between agents:
  DocumentAgent   → validated_text, source_name, doc_type
  ChunkerAgent    → chunks, full_text
  ContextAgent    → enriched_chunks (chunks + rag_context per chunk)
  StoryDrafter    → stories
  ReviewerAgent   → reviewed_stories   [also receives backlog_snapshot — see below]
  SummaryAgent    → summary, breakdowns

backlog_items are NOT in the general payload chain.
  - ContextAgent queries rag_service (or its override_retriever) directly.
  - ReviewerAgent receives a one-time backlog_snapshot only for duplicate
    detection — injected just before its turn, not propagated further.
"""
from __future__ import annotations
import logging, time
from dataclasses import dataclass
from typing import Dict, List, Optional

from ..ai_client import AIClient
from ..rag_retriever import BacklogRetriever
from ..rag_service import rag_service
from .schemas import AgentMessage, AgentTrace
from .document_agent import DocumentAgent
from .chunker_agent import ChunkerAgent
from .context_agent import ContextAgent
from .story_agent import StoryDrafterAgent
from .reviewer_agent import ReviewerAgent
from .summary_agent import SummaryAgent

logger = logging.getLogger("backlog_assistant.orchestrator")


@dataclass
class PipelineResult:
    source_name: str
    summary: str
    stories: List[dict]
    priority_breakdown: Dict[str, int]
    category_breakdown: Dict[str, int]
    top_themes: List[str]
    pipeline: dict
    error: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "source_name":        self.source_name,
            "summary":            self.summary,
            "stories":            self.stories,
            "priority_breakdown": self.priority_breakdown,
            "category_breakdown": self.category_breakdown,
            "top_themes":         self.top_themes,
            "pipeline":           self.pipeline,
            **({"error": self.error} if self.error else {}),
        }


class Orchestrator:
    def __init__(
        self,
        ai_client: AIClient,
        override_retriever: Optional[BacklogRetriever] = None,
    ):
        """
        ai_client          — shared AI client used by all agents.
        override_retriever — optional per-request BacklogRetriever (built from
                             custom backlog_items the API caller passed).
                             When None, ContextAgent queries rag_service directly.
        """
        self.ai_client = ai_client
        self._override_retriever = override_retriever

        # Snapshot of whichever backlog is active — used by ReviewerAgent
        # for duplicate detection only.
        if override_retriever and override_retriever.items:
            self._backlog_snapshot = [i.to_dict() for i in override_retriever.items]
        elif rag_service._retriever and rag_service._retriever.items:
            self._backlog_snapshot = [i.to_dict() for i in rag_service._retriever.items]
        else:
            self._backlog_snapshot = []

        self._agents = [
            DocumentAgent(ai_client),
            ChunkerAgent(ai_client),
            ContextAgent(ai_client, override_retriever=override_retriever),
            StoryDrafterAgent(ai_client),
            ReviewerAgent(ai_client),
            SummaryAgent(ai_client),
        ]

    def run(self, source_name: str, text: str) -> PipelineResult:
        t0 = time.time()
        traces: List[AgentTrace] = []
        agent_names = [a.name for a in self._agents]

        rag_info = (
            f"override ({len(self._override_retriever.items)} items)"
            if self._override_retriever
            else f"singleton ({rag_service.item_count} items from '{rag_service.source}')"
        )
        logger.info(
            "=== Orchestrator start | source='%s' | rag=%s ===",
            source_name, rag_info,
        )

        # Initial payload — only document content, no backlog list
        current = AgentMessage(
            sender="orchestrator",
            recipient=agent_names[0],
            payload={"source_name": source_name, "content": text},
        )

        for i, agent in enumerate(self._agents):
            logger.info(
                "[Orchestrator] → %s (%d/%d)", agent.name, i + 1, len(self._agents)
            )

            # ReviewerAgent needs the snapshot only for duplicate detection.
            # We inject it here so it doesn't travel through every other agent.
            if agent.name == "ReviewerAgent":
                current.payload["backlog_items"] = self._backlog_snapshot

            result = agent.run(current)
            if result.trace:
                traces.append(result.trace)

            next_recipient = (
                agent_names[i + 1] if i + 1 < len(agent_names) else "orchestrator"
            )
            current = AgentMessage(
                sender=result.sender,
                recipient=next_recipient,
                payload=result.payload,
            )

        final = current.payload
        total_ms   = int((time.time() - t0) * 1000)
        total_tools = sum(len(t.tool_calls) for t in traces)
        ai_agents   = sum(1 for t in traces if t.ai_call_made)

        logger.info(
            "=== Orchestrator done | stories=%d | tools=%d | %dms ===",
            len(final.get("reviewed_stories", [])), total_tools, total_ms,
        )

        return PipelineResult(
            source_name=source_name,
            summary=final.get("summary", ""),
            stories=final.get("reviewed_stories", []),
            priority_breakdown=final.get("priority_breakdown", {}),
            category_breakdown=final.get("category_breakdown", {}),
            top_themes=final.get("top_themes", []),
            pipeline={
                "framework":         "custom",
                "total_duration_ms": total_ms,
                "agents_executed":   len(traces),
                "total_tool_calls":  total_tools,
                "ai_calls_made":     ai_agents,
                "ai_mode":           "live",
                "agent_sequence":    [t.agent_name for t in traces],
                "rag_source":        rag_info,
                "trace":             [t.to_dict() for t in traces],
            },
        )
