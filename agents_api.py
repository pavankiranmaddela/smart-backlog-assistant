"""
Smart Backlog Assistant — Multi-Agent FastAPI Service
=====================================================
Single POST → 6 agents → full result with pipeline trace.

RAG architecture:
  At startup, agents_api builds the default RAG index from the backlog
  JSON file and stores it in rag_service (singleton). ContextAgent queries
  it directly — no backlog list in the pipeline payload at all.

  If a request includes custom backlog_items, a per-request override
  retriever is built and scoped to that request only. The default index
  is never modified.

    uvicorn agents_api:app --reload --port 8001
    # docs: http://127.0.0.1:8001/docs
"""
import logging, os, tempfile
from typing import List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from src import config
from src.logger_setup import setup_logging
from src.ai_client import AIClient
from src.backlog_store import load_backlog, BacklogStoreError
from src.document_loader import load_document, DocumentLoadError
from src.rag_service import rag_service
from src.rag_retriever import BacklogRetriever
from src.agents.orchestrator import Orchestrator

setup_logging(config.LOG_LEVEL)
logger = logging.getLogger("backlog_assistant.agents_api")

# ── Build RAG index at startup ─────────────────────────────────────────────
# ContextAgent will query this singleton directly — no backlog_items
# need to travel through the pipeline payload.
try:
    _startup_backlog = load_backlog(config.DEFAULT_BACKLOG_PATH)
    rag_service.build(_startup_backlog, source=config.DEFAULT_BACKLOG_PATH)
    logger.info("Startup RAG index ready: %d item(s).", rag_service.item_count)
except BacklogStoreError as exc:
    logger.warning("Startup backlog unavailable (%s) — RAG disabled until /api/rag/reload.", exc)

_default_client = AIClient(api_key=config.ANTHROPIC_API_KEY)
ALLOWED_EXTENSIONS = (".txt", ".md", ".pdf")

AGENT_REGISTRY = [
    {"name": "DocumentAgent",     "role": "Document Inspector",
     "tools": ["read_raw_text", "detect_document_structure"], "type": "tool_use"},
    {"name": "ChunkerAgent",      "role": "Requirement Extractor",
     "tools": ["segment_text", "filter_noise_chunks", "count_requirements"], "type": "tool_use"},
    {"name": "ContextAgent",      "role": "Backlog Analyst (RAG)",
     "tools": ["search_backlog_for", "format_context_block"],
     "type": "tool_use",
     "rag_note": "Queries rag_service singleton (startup index) — no backlog list in payload"},
    {"name": "StoryDrafterAgent", "role": "Story Writer",
     "tools": ["claude_completion_draft_stories"], "type": "completion"},
    {"name": "ReviewerAgent",     "role": "Quality Reviewer",
     "tools": ["score_story_quality", "detect_duplicate_coverage",
               "validate_acceptance_criteria"], "type": "tool_use"},
    {"name": "SummaryAgent",      "role": "Executive Briefer",
     "tools": ["tally_by_priority", "tally_by_category", "extract_top_themes",
               "claude_completion_summary"], "type": "hybrid"},
]

app = FastAPI(
    title="Smart Backlog Assistant — Multi-Agent Pipeline",
    description=(
        "6 specialised AI agents in sequence. The RAG index is built ONCE at "
        "startup from the default backlog file and queried by ContextAgent directly "
        "— no backlog list flows through the pipeline payload. "
        "Pass custom `backlog_items` in the request body to use a per-request "
        "override index instead."
    ),
    version="2.1.0",
)


# ── Pydantic schemas ──────────────────────────────────────────────────────

class BacklogItemIn(BaseModel):
    id: str
    title: str
    description: str
    type: str = "story"
    status: str = "backlog"
    priority: str = "Medium"
    tags: List[str] = Field(default_factory=list)
    created_date: str = ""


class PipelineTextRequest(BaseModel):
    document_name: str = "input.txt"
    text: str
    backlog_items: Optional[List[BacklogItemIn]] = None
    """
    Optional custom backlog items for this request only.
    If omitted, ContextAgent queries the startup RAG index.
    If provided, a per-request override index is built from these items.
    """


# ── helpers ───────────────────────────────────────────────────────────────

def _build_pipeline(custom_items: Optional[List[BacklogItemIn]]) -> Orchestrator:
    """
    Build an Orchestrator for one request.

    If custom_items are provided: build a per-request BacklogRetriever
    and pass it as override_retriever — ContextAgent uses it instead of
    the global rag_service.

    If no custom_items: pass override_retriever=None so ContextAgent
    queries rag_service directly. No backlog data in the payload at all.
    """
    override_retriever = None
    if custom_items:
        from src.models import BacklogItem
        items = [BacklogItem(**i.model_dump()) for i in custom_items]
        override_retriever = BacklogRetriever(items)
        logger.info("Per-request RAG override: %d custom item(s).", len(items))
    else:
        logger.info("Using startup RAG index (%d items) — no backlog in payload.",
                    rag_service.item_count)

    return Orchestrator(
        ai_client=_default_client,
        override_retriever=override_retriever,
    )


def _run(text: str, source_name: str, custom_items=None) -> dict:
    pipeline = _build_pipeline(custom_items)
    return pipeline.run(source_name=source_name, text=text).to_dict()


# ── routes ────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {
        "service": "Smart Backlog Assistant — Multi-Agent Pipeline",
        "version": "2.1.0",
        "docs": "/docs",
        "ai_mode": "live",
        "rag": rag_service.status(),
        "pipeline": [a["name"] for a in AGENT_REGISTRY],
        "endpoints": [
            "GET  /health", "GET  /api/agents", "GET  /api/rag/status",
            "POST /api/rag/reload",
            "POST /api/pipeline/text", "POST /api/pipeline/file",
        ],
    }


@app.get("/health")
def health():
    return {"status": "ok", "ai_mode": "live",
            "agents": len(AGENT_REGISTRY), "rag": rag_service.status()}


@app.get("/api/agents")
def list_agents():
    return AGENT_REGISTRY


@app.get("/api/rag/status")
def rag_status():
    """Show the current state of the startup RAG index."""
    return {
        "rag_index": rag_service.status(),
        "note": (
            "ContextAgent queries this index directly. "
            "No backlog list is required in the pipeline request."
        ),
    }


@app.post("/api/rag/reload")
def rag_reload():
    """
    Reload the default RAG index from disk.
    Call this if the backlog JSON file has been updated.
    """
    try:
        items = load_backlog(config.DEFAULT_BACKLOG_PATH)
        rag_service.build(items, source=config.DEFAULT_BACKLOG_PATH)
        return {"status": "rebuilt", "item_count": rag_service.item_count,
                "source": rag_service.source}
    except BacklogStoreError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/pipeline/text")
def pipeline_text(payload: PipelineTextRequest):
    """
    Run the full 6-agent pipeline on raw text.

    backlog_items is OPTIONAL:
    - Omit it → ContextAgent queries the startup RAG index automatically.
    - Provide it → a per-request override index is built from those items only.
    """
    if not payload.text.strip():
        raise HTTPException(status_code=422, detail="'text' must not be empty.")
    return _run(payload.text, payload.document_name, payload.backlog_items)


@app.post("/api/pipeline/file")
async def pipeline_file(
    file: UploadFile = File(..., description=".txt, .md, or .pdf"),
    backlog_file: Optional[UploadFile] = File(None, description="Optional custom backlog JSON"),
):
    """
    Run the full pipeline on an uploaded file.
    backlog_file is optional — omit it to use the startup RAG index.
    """
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400,
                            detail=f"Unsupported type '{ext}'. Use: {', '.join(ALLOWED_EXTENSIONS)}")
    contents = await file.read()
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp.write(contents); tmp_path = tmp.name
    try:
        text = load_document(tmp_path)
    except DocumentLoadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        os.unlink(tmp_path)

    custom_items = None
    if backlog_file:
        bl = await backlog_file.read()
        with tempfile.NamedTemporaryFile(mode="wb", suffix=".json", delete=False) as btmp:
            btmp.write(bl); btmp_path = btmp.name
        try:
            from src.models import BacklogItem
            items = load_backlog(btmp_path)
            custom_items = [BacklogItemIn(**i.to_dict()) for i in items]
        except BacklogStoreError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            os.unlink(btmp_path)

    return _run(text, file.filename or "uploaded", custom_items)
