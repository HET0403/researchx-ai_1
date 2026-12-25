
from pydantic import BaseModel, Field, field_validator


class ResearchRequest(BaseModel):
    topic: str = Field(
        min_length=5,
        max_length=500,
        description="Research topic or question"
    )

    @field_validator("topic")
    @classmethod
    def validate_topic(cls, value: str) -> str:
        value = value.strip()

        if len(value) < 5:
            raise ValueError("Research topic is too short.")

        return value


class ResearchPlan(BaseModel):
    topic: str = Field(min_length=5)
    objectives: list[str] = Field(min_length=3, max_length=6)
    search_queries: list[str] = Field(min_length=3, max_length=6)
    evidence_requirements: list[str] = Field(min_length=3, max_length=6)
    evaluation_criteria: list[str] = Field(min_length=3, max_length=6)

    @field_validator(
        "objectives",
        "search_queries",
        "evidence_requirements",
        "evaluation_criteria"
    )
    @classmethod
    def validate_list_items(cls, items: list[str]) -> list[str]:
        cleaned = [item.strip() for item in items]

        if any(not item for item in cleaned):
            raise ValueError("Research plan items cannot be empty.")

        return cleaned

class AcademicPaper(BaseModel):
    title: str = Field(min_length=1)
    authors: list[str] = Field(default_factory=list)
    abstract: str | None = None

    publication_year: int | None = None
    source: str

    url: str | None = None
    pdf_url: str | None = None

    doi: str | None = None
    arxiv_id: str | None = None

    citation_count: int | None = Field(
        default=None,
        ge=0,
    )


class DiscoveryRequest(BaseModel):
    queries: list[str] = Field(
        min_length=1,
        max_length=6,
    )

    max_results_per_source: int = Field(
        default=5,
        ge=1,
        le=10,
    )

    @field_validator("queries")
    @classmethod
    def validate_queries(
        cls,
        queries: list[str],
    ) -> list[str]:
        cleaned = [
            query.strip()
            for query in queries
        ]

        if any(not query for query in cleaned):
            raise ValueError(
                "Search queries cannot be empty."
            )

        return cleaned


class DiscoveryResult(BaseModel):
    queries: list[str]
    papers: list[AcademicPaper]

    successful_sources: list[str] = Field(
        default_factory=list
    )

    failed_sources: list[str] = Field(
        default_factory=list
    )

    warnings: list[str] = Field(
        default_factory=list
    )

    @property
    def total_papers(self) -> int:
        return len(self.papers)