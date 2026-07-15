from dataclasses import dataclass, field, asdict
from typing import List

@dataclass
class BacklogItem:
    id: str
    title: str
    description: str
    type: str = "story"
    status: str = "backlog"
    priority: str = "Medium"
    tags: List[str] = field(default_factory=list)
    created_date: str = ""

    def to_text(self) -> str:
        return f"{self.title} {self.description} {' '.join(self.tags)}"

    def to_dict(self):
        return asdict(self)

@dataclass
class RequirementChunk:
    chunk_id: str
    text: str
    source_document: str

@dataclass
class GeneratedUserStory:
    title: str
    user_story: str
    description: str
    acceptance_criteria: List[str]
    priority: str
    category: str
    tags: List[str]
    related_backlog_items: List[str]
    source_excerpt: str
    rationale: str = ""
    generation_mode: str = "ai"

    def to_dict(self):
        return asdict(self)
