
from datetime import datetime, timezone
from enum import Enum

from pydantic import BaseModel, Field, field_validator


class MemoryType(str, Enum):
    RESEARCH_TOPIC = "research_topic"
    RESEARCH_FINDING = "research_finding"
    VERIFIED_CLAIM = "verified_claim"
    CONTRADICTION = "contradiction"
    KNOWLEDGE_GAP = "knowledge_gap"
    RESEARCH_OPPORTUNITY = "research_opportunity"


class MemorySource(BaseModel):
    paper_title: str = Field(min_length=1)
    source_url: str | None = None
    doi: str | None = None
    arxiv_id: str | None = None
    page_number: int | None = Field(default=None, ge=1)
    chunk_id: str | None = None


class MemoryCreateRequest(BaseModel):
    topic: str = Field(min_length=5, max_length=500)
    memory_type: MemoryType
    content: str = Field(min_length=1, max_length=10000)
    sources: list[MemorySource] = Field(default_factory=list)
    metadata: dict = Field(default_factory=dict)

    @field_validator("topic", "content")
    @classmethod
    def clean_text(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Memory text cannot be empty.")

        return value


class ResearchMemory(BaseModel):
    memory_id: str
    fingerprint: str
    topic: str
    memory_type: MemoryType
    content: str
    sources: list[MemorySource] = Field(default_factory=list)
    metadata: dict = Field(default_factory=dict)
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


class MemorySearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=1000)
    limit: int = Field(default=10, ge=1, le=100)


class MemorySearchResult(BaseModel):
    query: str
    memories: list[ResearchMemory] = Field(default_factory=list)
    total_results: int = 0
