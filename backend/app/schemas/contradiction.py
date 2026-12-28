from enum import Enum
from backend.app.schemas.verification import VerifiedClaim
from pydantic import BaseModel, Field, field_validator


class RelationshipType(str, Enum):
    CONTRADICTION = "contradiction"
    AGREEMENT = "agreement"
    PARTIAL_AGREEMENT = "partial_agreement"
    CONTEXT_DEPENDENT = "context_dependent"
    UNRELATED = "unrelated"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class ComparisonStatus(str, Enum):
    COMPLETED = "completed"
    SKIPPED = "skipped"
    FAILED = "failed"


class ClaimReference(BaseModel):
    claim: str = Field(min_length=1, max_length=2000)
    paper_title: str = Field(min_length=1)
    source_url: str | None = None
    doi: str | None = None
    arxiv_id: str | None = None
    page_number: int = Field(ge=1)
    chunk_id: str = Field(min_length=1)

    @field_validator("claim", "paper_title", "chunk_id")
    @classmethod
    def reject_blank_text(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Value cannot be blank")

        return value


class ClaimComparison(BaseModel):
    claim_a: ClaimReference
    claim_b: ClaimReference

    relationship: RelationshipType

    confidence: float = Field(ge=0, le=1)

    explanation: str = Field(
        min_length=1,
        max_length=4000,
    )

    differences: list[str] = Field(default_factory=list)

    contextual_factors: list[str] = Field(
        default_factory=list
    )

    status: ComparisonStatus = (
        ComparisonStatus.COMPLETED
    )

    @field_validator("explanation")
    @classmethod
    def validate_explanation(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError(
                "Explanation cannot be blank"
            )

        return value


class ContradictionRequest(BaseModel):
    topic: str = Field(min_length=5, max_length=500)

    claims: list[ClaimReference] = Field(
        default_factory=list
    )

    verified_claims: list[VerifiedClaim] = Field(
        default_factory=list
    )

    max_comparisons: int = Field(
        default=10,
        ge=1,
        le=50,
    )


class ContradictionResult(BaseModel):
    topic: str = Field(min_length=5, max_length=500)

    comparisons: list[ClaimComparison] = Field(
        default_factory=list
    )

    total_comparisons: int = 0

    contradictions: int = 0
    agreements: int = 0
    partial_agreements: int = 0
    context_dependent: int = 0
    unrelated: int = 0
    insufficient_evidence: int = 0

    failed_comparisons: int = 0
    skipped_comparisons: int = 0

    warnings: list[str] = Field(
        default_factory=list
    )