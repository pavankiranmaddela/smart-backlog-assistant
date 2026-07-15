# Smart Backlog Assistant

An AI-powered multi-agent tool that turns raw meeting notes and requirement
documents into structured, backlog-ready user stories — grounded via a
lightweight Retrieval-Augmented Generation (RAG) step against your existing
backlog, so the pipeline avoids duplicating already-tracked work.

---

## How it works — 6 agents, one API call

A single POST triggers six specialised agents that execute in sequence.
Each agent has a defined role and a set of tools it can call. The result —
stories, summary, pipeline trace — comes back in one response.

```
Input document (.txt / .md / .pdf)
           │
    ┌──────▼───────────────────┐
    │  1. DocumentAgent        │  Tools: read_raw_text
    │     Document Inspector   │         detect_document_structure
    │  Loads, validates, and   │
    │  classifies the document │
    └──────┬───────────────────┘
           │ validated text + doc_type
    ┌──────▼───────────────────┐
    │  2. ChunkerAgent         │  Tools: segment_text
    │     Requirement Extractor│         filter_noise_chunks
    │  Splits into discrete,   │         count_requirements
    │  actionable chunks       │
    └──────┬───────────────────┘
           │ [{chunk_id, text}]
    ┌──────▼───────────────────┐
    │  3. ContextAgent         │  Tools: search_backlog_for
    │     Backlog Analyst      │         format_context_block
    │  Queries RAG index to    │
    │  find related backlog    │  ← queries rag_service singleton directly
    │  items per chunk         │    (no backlog list in the payload)
    └──────┬───────────────────┘
           │ [{chunk + rag_context + related_item_ids}]
    ┌──────▼───────────────────┐
    │  4. StoryDrafterAgent    │  Tool: claude_completion_draft_stories
    │     Story Writer         │
    │  One batched Claude call │  ← completion agent, no tool-use loop
    │  drafts all user stories │
    └──────┬───────────────────┘
           │ [{title, user_story, AC, priority, category, tags…}]
    ┌──────▼───────────────────┐
    │  5. ReviewerAgent        │  Tools: score_story_quality
    │     Quality Reviewer     │         detect_duplicate_coverage
    │  Scores quality, detects │         validate_acceptance_criteria
    │  duplicates, validates AC│
    └──────┬───────────────────┘
           │ [{story + review: {score, issues, duplicate_flag}}]
    ┌──────▼───────────────────┐
    │  6. SummaryAgent         │  Tools: tally_by_priority
    │     Executive Briefer    │         tally_by_category
    │  Priority/category tally │         extract_top_themes
    │  + executive summary     │         claude_completion_summary
    └──────┬───────────────────┘
           │
    ┌──────▼───────────────────────────────────────────────────┐
    │  OUTPUT                                                  │
    │  { summary, stories[], priority_breakdown,               │
    │    category_breakdown, top_themes,                       │
    │    pipeline: { trace[], tool_calls[], rag_source, … } }  │
    └──────────────────────────────────────────────────────────┘
```

**Total tools across all agents: 13**

---

## RAG architecture

The backlog index is built **once at application startup** and stored in
`rag_service` — a module-level singleton. `ContextAgent` queries it
directly; the backlog list never travels through the pipeline payload.

```
Application startup
  └─ load data/existing_backlog.json
  └─ rag_service.build(items)   ← TF-IDF index, built once

Per request (no backlog_items in body)
  └─ ContextAgent queries rag_service directly
  └─ rag_source: "singleton (8 items from 'data/existing_backlog.json')"

Per request (custom backlog_items in body)
  └─ per-request BacklogRetriever built from provided items
  └─ passed to ContextAgent as override_retriever
  └─ global singleton is NOT modified
  └─ rag_source: "override (N items)"
```

Use `GET /api/rag/status` to inspect the live index.
Use `POST /api/rag/reload` to rebuild it from disk without restarting the server.

---

## Agent communication

Agents communicate via typed **AgentMessage** envelopes:

```
AgentMessage
├── sender      : name of the agent that produced this message
├── recipient   : name of the next agent
├── payload     : dict of structured data (only what the next agent needs)
└── trace       : AgentTrace — full execution record

AgentTrace
├── agent_name, role, status, mode (live )
├── ai_call_made : bool
├── total_tool_calls : int
├── tool_calls  : [ToolCallRecord]  ← name, inputs, output_summary, duration_ms
└── duration_ms
```

The **Orchestrator** sequences the agents, injects the reviewer's
duplicate-detection snapshot at the right moment, and assembles the
final `PipelineResult`.

---

## Features

- **Multi-format input** — `.txt`, `.md`, `.pdf`
- **6-agent pipeline** — each agent has a dedicated role and tool set
- **RAG-grounded generation** — startup index queried directly; no backlog list in request payloads
- **Structured stories** — title, user story, description, 2-4 acceptance criteria, priority, category, tags, rationale
- **Quality review** — per-story quality score, duplicate detection, AC validation
- **Executive summary** — key themes, priority and category breakdowns
- **Live AI** — runs end-to-end ; every story flagged `generation_mode: "ai"`
- **Full pipeline trace** — per-agent tool calls, timings, and mode in every response
- **RAG hot-reload** — `POST /api/rag/reload` rebuilds the index from disk without a restart

---

## Technologies

| | |
|---|---|
| **Python 3.10+** | Implementation language |
| **Anthropic SDK** (`anthropic`) | Claude API — tool-use loop + story/summary completion (`claude-sonnet-4-6`) |
| **scikit-learn** | TF-IDF vectoriser + cosine similarity for the RAG retriever |
| **FastAPI + Uvicorn** | HTTP service with auto-generated Swagger docs |
| **pypdf** | PDF text extraction |
| **python-dotenv** | `.env` loading |

---

## Project structure

```
smart-backlog-assistant/
│
├── agents_api.py              ← FastAPI service entry point
├── requirements.txt
├── .env.example
│
├── src/
│   ├── config.py              ← env/config loading
│   ├── logger_setup.py        ← structured logging
│   ├── models.py              ← BacklogItem, RequirementChunk, GeneratedUserStory
│   ├── document_loader.py     ← .txt / .md / .pdf ingestion
│   ├── text_chunker.py        ← rule-based requirement chunking
│   ├── backlog_store.py       ← backlog JSON loader
│   ├── rag_retriever.py       ← BacklogRetriever (TF-IDF + cosine similarity)
│   ├── rag_service.py         ← RAGService singleton (built at startup)
│   ├── story_generator.py     ← rule-based fallback story generator
│   └── ai_client.py           ← Anthropic SDK wrapper + JSON extraction
│
└── src/agents/
    ├── schemas.py             ← AgentMessage, AgentTrace, ToolCallRecord
    ├── base.py                ← BaseAgent — tool-use loop
    ├── document_agent.py      ← Agent 1: Document Inspector
    ├── chunker_agent.py       ← Agent 2: Requirement Extractor
    ├── context_agent.py       ← Agent 3: Backlog Analyst (RAG)
    ├── story_agent.py         ← Agent 4: Story Writer
    ├── reviewer_agent.py      ← Agent 5: Quality Reviewer
    ├── summary_agent.py       ← Agent 6: Executive Briefer
    └── orchestrator.py        ← Sequential orchestrator + PipelineResult

data/
    ├── existing_backlog.json          ← 10-item backlog (RAG source)
    └── meeting_notes_sprint_planning.txt ← sample input document

docs/
    ├── ARCHITECTURE.md        ← component diagram, data flow, design decisions
    ├── PROMPT_ENGINEERING.md  ← prompt design, iteration history
    └── AI_USAGE_REFLECTION.md ← how AI was used to build this, lessons learned
```

---

## Setup

```bash
git clone <repo> && cd smart-backlog-assistant

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt

# Enable live AI generation
cp .env.example .env
# Edit .env and set:  ANTHROPIC_API_KEY=sk-ant-...
```

---

## Run

```bash
uvicorn agents_api:app --reload --port 8001
```

On startup the server logs:

```
RAG index built over 8 item(s).
Startup RAG index ready: 8 item(s).
Uvicorn running on http://127.0.0.1:8001
```

Interactive Swagger docs: **http://127.0.0.1:8001/docs**

---

## API reference

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Service info, pipeline overview, RAG status |
| `GET` | `/health` | Liveness check, AI mode, RAG ready flag |
| `GET` | `/api/agents` | Ordered list of agents with roles and tools |
| `GET` | `/api/rag/status` | Current RAG index: ready, item count, source |
| `POST` | `/api/rag/reload` | Rebuild the RAG index from disk |
| `POST` | `/api/pipeline/text` | Process raw text (JSON body) |
| `POST` | `/api/pipeline/file` | Process uploaded `.txt` / `.md` / `.pdf` |

---

## Example requests

### Process raw text — no backlog list needed

```bash
curl -X POST http://localhost:8001/api/pipeline/text \
  -H "Content-Type: application/json" \
  -d '{
    "document_name": "sprint_notes.txt",
    "text": "1. Customers want Apple Pay support during checkout. Only Stripe credit cards are supported today.\n\n2. The login API is seeing brute-force attacks. We need rate limiting and account lockout after 5 failed attempts."
  }'
```

ContextAgent automatically queries the startup RAG index. No backlog list
required in the request body.

### Process with a custom backlog (per-request override)

```bash
curl -X POST http://localhost:8001/api/pipeline/text \
  -H "Content-Type: application/json" \
  -d '{
    "document_name": "sprint_notes.txt",
    "text": "1. Customers want Apple Pay support during checkout.",
    "backlog_items": [
      {
        "id": "PROJ-101",
        "title": "Stripe payment integration",
        "description": "Integrate Stripe for credit card checkout.",
        "status": "done",
        "priority": "High",
        "tags": ["payments", "backend"]
      }
    ]
  }'
```

A per-request retriever is built from `backlog_items`. The global startup
index is not modified. The response includes `"rag_source": "override (1 items)"`.

### Upload a file

```bash
curl -X POST http://localhost:8001/api/pipeline/file \
  -F "file=@data/meeting_notes_sprint_planning.txt"
```

### Check RAG index status

```bash
curl http://localhost:8001/api/rag/status
```

```json
{
  "rag_index": {
    "ready": true,
    "item_count": 8,
    "source": "data/existing_backlog.json"
  },
  "note": "ContextAgent queries this index directly. No backlog list is required in the pipeline request."
}
```

### Reload the RAG index after updating the backlog file

```bash
curl -X POST http://localhost:8001/api/rag/reload
```

---

## Response shape

```json
{
  "source_name": "sprint_notes.txt",
  "summary": "- 2 High-priority security and performance items identified…",
  "stories": [
    {
      "title": "Add Apple Pay support at checkout",
      "user_story": "As a customer, I want to pay with Apple Pay so that checkout is one tap.",
      "description": "Integrate Apple Pay via the Stripe Payment Request Button API…",
      "acceptance_criteria": [
        "Given Apple Pay is available, when selected, then payment completes.",
        "Given Apple Pay fails, when error occurs, then user sees a clear message."
      ],
      "priority": "Medium",
      "category": "Backend",
      "tags": ["payments", "apple-pay"],
      "related_backlog_items": ["BL-101", "BL-104"],
      "source_excerpt": "Customers want Apple Pay support…",
      "rationale": "Extends existing Stripe integration; overlaps with BL-101 (done).",
      "generation_mode": "ai",
      "review": {
        "quality_score": 90,
        "quality_issues": [],
        "needs_review": false,
        "is_likely_duplicate": false,
        "duplicate_note": "No duplicate detected",
        "ac_issues": []
      }
    }
  ],
  "priority_breakdown": { "High": 1, "Medium": 1, "Low": 0 },
  "category_breakdown": { "Backend": 1, "Security": 1 },
  "top_themes": ["payments", "security", "backend"],
  "pipeline": {
    "framework": "custom",
    "total_duration_ms": 312,
    "agents_executed": 6,
    "total_tool_calls": 20,
    "ai_calls_made": 2,
    "ai_mode": "live",
    "rag_source": "singleton (8 items from 'data/existing_backlog.json')",
    "agent_sequence": [
      "DocumentAgent", "ChunkerAgent", "ContextAgent",
      "StoryDrafterAgent", "ReviewerAgent", "SummaryAgent"
    ],
    "trace": [
      {
        "agent_name": "DocumentAgent",
        "role": "Document Inspector",
        "status": "completed",
        "mode": "live",
        "ai_call_made": true,
        "total_tool_calls": 2,
        "tool_calls": [
          {
            "tool_name": "read_raw_text",
            "inputs": { "source_name": "sprint_notes.txt" },
            "output_summary": "Extracted 340 chars from 'sprint_notes.txt'",
            "duration_ms": 48
          },
          {
            "tool_name": "detect_document_structure",
            "inputs": { "text": "…" },
            "output_summary": "Detected 'meeting_notes' — 0 sections, ~2 requirements",
            "duration_ms": 12
          }
        ],
        "duration_ms": 180
      }
    ]
  }
}
```

---

## Key design decisions

**RAG as a startup singleton, not a per-request rebuild**
`BacklogRetriever` is built once from the backlog JSON at server startup and
stored in `rag_service`. ContextAgent queries it directly. This means the
backlog list never travels through the pipeline state, and indexing cost is
paid once rather than on every request. Per-request overrides use a
temporary retriever scoped to that call only.

**Batched story generation**
All requirement chunks are sent to Claude in a single batched prompt rather
than one call per chunk. This cuts latency and cost, at the cost of slightly
more complex response-alignment logic in `StoryDrafterAgent`.

**Typed agent messages**
Agents communicate via `AgentMessage` envelopes with explicit `sender`,
`recipient`, `payload`, and `trace` fields. The Orchestrator wires them
sequentially; no agent knows about any other agent directly.

**Payload discipline**
Only the data a downstream agent actually needs flows forward. `backlog_items`
is injected into ReviewerAgent's payload at call-time for duplicate detection
only — it is not present in any other agent's payload.
