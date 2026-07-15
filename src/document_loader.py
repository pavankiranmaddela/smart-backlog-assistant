import os, logging
logger = logging.getLogger("backlog_assistant.loader")

class DocumentLoadError(Exception):
    pass

def load_document(path: str) -> str:
    if not os.path.exists(path):
        raise DocumentLoadError(f"File not found: {path}")
    ext = os.path.splitext(path)[1].lower()
    try:
        if ext in (".txt", ".md"):
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
        elif ext == ".pdf":
            text = _load_pdf(path)
        else:
            raise DocumentLoadError(f"Unsupported file type '{ext}'. Use .txt, .md, or .pdf")
    except DocumentLoadError:
        raise
    except Exception as exc:
        raise DocumentLoadError(f"Failed to read '{path}': {exc}") from exc
    text = text.strip()
    if not text:
        raise DocumentLoadError(f"'{path}' contains no text.")
    logger.info("Loaded '%s' (%d chars)", path, len(text))
    return text

def _load_pdf(path: str) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise DocumentLoadError("pypdf required: pip install pypdf") from exc
    reader = PdfReader(path)
    return "\n".join(page.extract_text() or "" for page in reader.pages)
