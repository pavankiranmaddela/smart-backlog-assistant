# Architecture

## System overview

```
┌─────────────────────────────────────────────────────────────────┐
│  agents_api.py  (FastAPI)                                        │
│                                                                  │
│  Startup: load backlog → rag_service.build()                     │
│                                                                  │
│  POST /api/pipeline/text                                         │
│  POST /api/pipeline/file                                         │
│       │                                                          │
│       └─► Orchestrator.run(source_name, text)                    │
│                                                                  │
│  GET  /api/rag/status                                            │
│  POST /api/rag/reload                                            │
└─────────────────────────────────────────────────────────────────┘
                │
                ▼
┌───────────────────────────────────────────────────────────────────────────────┐
│  Orchestrator  (src/agents/orchestrator.py)                                   │
│                                                                               │
│  Sequences 6 agents. Passes typed AgentMessage envelopes between them.        │
│  Injects backlog_snapshot into ReviewerAgent only, at call-time.              │
│  Assembles PipelineResult from all AgentTraces.                               │
└──────────────────────┬────────────────────────────────────────────────────────┘
                       │
         ┌─────────────▼─────────────────────────────────┐
         │           Agent Pipeline                       │
         │                                               │
         │  [1] DocumentAgent    — load & classify        │
         │       ↓                                       │
         │  [2] ChunkerAgent     — segment into chunks    │
         │       ↓                                       │
         │  [3] ContextAgent     — RAG retrieval          │◄─── rag_service
         │       ↓                                       │     (singleton)
         │  [4] StoryDrafterAgent— draft stories          │◄─── Anthropic API
         │       ↓                                       │
         │  [5] ReviewerAgent    — quality gate           │
         │       ↓                                       │
         │  [6] SummaryAgent     — executive summary      │◄─── Anthropic API
         └───────────────────────────────────────────────┘
```

## Components

| File | Responsibility                                                                                                                                                 |
|---|----------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `agents_api.py` | FastAPI entry point. Builds the RAG index at startup. Routes requests to the Orchestrator.                                                                     |
| `src/rag_service.py` | Module-level `RAGService` singleton. Built once at startup. Queried by ContextAgent directly. Supports per-request overrides without modifying the shared index. |
| `src/rag_retriever.py` | `BacklogRetriever` — wraps scikit-learn `TfidfVectorizer` + `cosine_similarity`. Used by `rag_service` and per-request override instances.                     |
| `src/agents/schemas.py` | `AgentMessage`, `AgentTrace`, `ToolCallRecord` — the typed inter-agent communication layer.                                                                    |
| `src/agents/base.py` | `BaseAgent` — handles the Claude tool-use loop and produce `AgentTrace` records.                                                                      |
| `src/agents/document_agent.py` | Reads, validates, and classifies the input document.                                                                                                           |
| `src/agents/chunker_agent.py` | Segments the document into discrete requirement chunks.                                                                                                        |
| `src/agents/context_agent.py` | Retrieves similar existing backlog items per chunk via `rag_service`.                                                                                          |
| `src/agents/story_agent.py` | Drafts user stories — one batched Claude completion call covers all chunks.                                                                                    |
| `src/agents/reviewer_agent.py` | Scores quality, detects duplicate coverage, validates acceptance criteria.                                                                                     |
| `src/agents/summary_agent.py` | Tallies priority/category breakdowns and generates the executive summary.                                                                                      |
| `src/agents/orchestrator.py` | Sequences agents, wires their `AgentMessage` payloads, assembles `PipelineResult`.                                                                             |
| `src/story_generator.py` | Rule-based fallback story generator — used by `StoryDrafterAgent` when no API key is configured.                                                               |
| `src/text_chunker.py` | Heuristic text segmentation (blank-line and list-marker splitting, header-line filtering, noise pruning).                                                      |
| `src/document_loader.py` | Loads `.txt`, `.md`, `.pdf` into plain text.                                                                                                                   |
| `src/backlog_store.py` | Loads the backlog JSON into `BacklogItem` objects.                                                                                                             |
| `src/models.py` | `BacklogItem`, `RequirementChunk`, `GeneratedUserStory` dataclasses.                                                                                           |
| `src/ai_client.py` | Thin Anthropic SDK wrapper. Defensive JSON extraction.                                                                                  |

## Data flow — what travels between agents

Only the data a downstream agent actually needs flows forward in the
`AgentMessage.payload`. Nothing else.

```
Orchestrator → DocumentAgent
  payload: { source_name, content }

DocumentAgent → ChunkerAgent
  payload: { source_name, validated_text, doc_type,
             estimated_requirement_count, section_count }

ChunkerAgent → ContextAgent
  payload: { source_name, doc_type, full_text,
             chunks: [{id, text, source}],
             stats: {total, avg_chunk_length, dropped_noise} }

ContextAgent → StoryDrafterAgent
  payload: { source_name, doc_type, full_text,
             enriched_chunks: [{id, text, source,
                                rag_context, related_item_ids}] }

StoryDrafterAgent → ReviewerAgent
  payload: { source_name, full_text,
             stories: [{title, user_story, description, AC,
                        priority, category, tags, related_backlog_items,
                        source_excerpt, rationale, generation_mode}] }
  ↑ Orchestrator injects backlog_items here for duplicate detection only

ReviewerAgent → SummaryAgent
  payload: { source_name, full_text,
             reviewed_stories: [{…story, review: {quality_score,
                                 quality_issues, needs_review,
                                 is_likely_duplicate, duplicate_note,
                                 ac_issues}}],
             review_summary: {total, passed, needs_review} }

SummaryAgent → Orchestrator
  payload: { source_name,
             summary (str),
             reviewed_stories,
             priority_breakdown, category_breakdown, top_themes }
```

## RAG design

`ContextAgent` is the only agent that queries the backlog. It does so via
`rag_service._retriever.retrieve(text, top_k)` — a direct call to the
in-memory singleton, with no network round-trip and no rebuilding cost per
request.

**Startup path:**
```python
# agents_api.py  (runs once at boot)
backlog = load_backlog("data/existing_backlog.json")
rag_service.build(backlog, source="data/existing_backlog.json")
```

**Per-request default (no backlog_items in the request body):**
```python
Orchestrator(ai_client=client)
# ContextAgent picks up rag_service._retriever automatically
```

**Per-request override (custom backlog_items in the request body):**
```python
override = BacklogRetriever(custom_items)
Orchestrator(ai_client=client, override_retriever=override)
# ContextAgent uses the override; global singleton is untouched
```

**Hot-reload (backlog file updated, no restart needed):**
```bash
curl -X POST http://localhost:8001/api/rag/reload
```

## Agent execution

**LIVE** (API key configured)
Claude's tool-use loop: send system + user message with tool definitions →
Claude responds with `tool_use` blocks → execute each tool → feed results
back as `tool_result` blocks → repeat until Claude emits a text-only
response. Every tool call is recorded in `AgentTrace.tool_calls`.

`StoryDrafterAgent` and `SummaryAgent` are **completion agents** — they
call Claude for a prose completion rather than a tool-use loop. Their
tally summaries respectively.

## Prompt engineering

All prompts live in `src/agents/` within each agent's `system_prompt`
class attribute and `_get_user_message()` method.

Key techniques:
- **Role priming** — each system prompt establishes a specific domain persona.
- **Batched generation** — `StoryDrafterAgent` sends all chunks in one prompt rather than one call per chunk.
- **RAG context injection** — retrieved backlog items are formatted into the prompt as readable context blocks.
- **Strict JSON schema + negative instructions** — `StoryDrafterAgent`'s prompt specifies the exact output schema and includes "do not invent scope not implied by the text" to reduce hallucination.
- **One worked example** — anchors the expected level of detail without being reused verbatim.

See `docs/PROMPT_ENGINEERING.md` for the full iteration history.
