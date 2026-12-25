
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
