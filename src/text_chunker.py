import re
from typing import List
from .models import RequirementChunk

MIN_CHUNK_LENGTH = 30

_METADATA_PATTERNS = [
    r"^date\s*:", r"^attendees?\s*:", r"^author\s*:", r"^status\s*:",
    r"^location\s*:", r"^time\s*:", r"^agenda\s*:", r"^summary\s*:",
    r"^next sprint planning",
]
_METADATA_RE = re.compile("|".join(_METADATA_PATTERNS), re.IGNORECASE)
_LEADING_MARKER_RE = re.compile(r"^(?:[-*•]\s*|[A-Z]{1,4}\d+[\.\)]\s*|\d+[\.\)]\s*)")

def _is_header_like(text: str) -> bool:
    if any(p in text for p in ".!?"):
        return False
    return len(text.split()) <= 8

def _strip_metadata_lines(text: str) -> str:
    return "\n".join(l for l in text.splitlines() if not _METADATA_RE.match(l.strip()))

def _insert_break_after_bare_headers(text: str) -> str:
    lines = text.split("\n")
    out = []
    for i, line in enumerate(lines):
        out.append(line)
        candidate = _LEADING_MARKER_RE.sub("", line.strip()).strip()
        next_is_content = i + 1 < len(lines) and lines[i + 1].strip() != ""
        if candidate and _is_header_like(candidate) and next_is_content:
            out.append("")
    return "\n".join(out)

def chunk_text(text: str, source_document: str) -> List[RequirementChunk]:
    if not text.strip():
        return []
    text = _strip_metadata_lines(text)
    text = _insert_break_after_bare_headers(text)
    raw_pieces = re.split(r"\n\s*\n|\n(?=[-*•]\s)|\n(?=[A-Z]*\d+[\.\)]\s)", text)
    pieces = [p.strip(" \n\t-*•") for p in raw_pieces if p.strip()]
    pieces = [_LEADING_MARKER_RE.sub("", p).strip() for p in pieces]
    pieces = [p for p in pieces if p and not _is_header_like(p)]
    merged: List[str] = []
    buffer = ""
    for piece in pieces:
        candidate = (buffer + " " + piece).strip() if buffer else piece
        if len(candidate) < MIN_CHUNK_LENGTH:
            buffer = candidate
            continue
        merged.append(candidate)
        buffer = ""
    if buffer:
        merged.append(buffer)
    return [
        RequirementChunk(chunk_id=f"{source_document}-{i+1}", text=t, source_document=source_document)
        for i, t in enumerate(merged)
    ]
