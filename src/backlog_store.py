import json, logging
from typing import List
from .models import BacklogItem
logger = logging.getLogger("backlog_assistant.backlog_store")

class BacklogStoreError(Exception):
    pass

def load_backlog(path: str) -> List[BacklogItem]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except FileNotFoundError as exc:
        raise BacklogStoreError(f"Backlog file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise BacklogStoreError(f"Backlog file '{path}' is not valid JSON: {exc}") from exc
    if not isinstance(raw, list):
        raise BacklogStoreError(f"Backlog file must contain a JSON array.")
    items = []
    for entry in raw:
        try:
            items.append(BacklogItem(**entry))
        except TypeError as exc:
            logger.warning("Skipping malformed backlog entry: %s", exc)
    logger.info("Loaded %d backlog item(s) from %s", len(items), path)
    return items
