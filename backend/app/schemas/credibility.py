from enum import Enum

from pydantic import BaseModel, Field, model_validator


class AssessmentLevel(str, Enum):
    HIGH = "high"
    MODERATE = "moderate"
    LOW = "low"
    UNKNOWN = "unknown"


class ScoringDimension(str, Enum):
    SOURCE_CREDIBILITY = "source_credibility"
    EVIDENCE_STRENGTH = "evidence_strength"
    CLAIM_SUPPORT = "claim_support"
    TRANSPARENCY = "transparency"


class ScoreComponent(BaseModel):
    name: str = Field(min_length=1)
    score: float | None = Field(default=None, ge=0, le=100)
    reason: str = Field(min_length=1)
    available: bool

    @model_validator(mode="after")
    def validate_availability(self):
        if self.available != (self.score is not None):
            raise ValueError(
                "Available components must have a score; "
                "unavailable components must not."
            )
        return self


class DimensionScore(BaseModel):
    dimension: ScoringDimension
    score: float | None = Field(default=None, ge=0, le=100)
    level: AssessmentLevel
    components: list[ScoreComponent] = Field(default_factory=list)


class AssessmentWeights(BaseModel):
    source_credibility: float = Field(default=0.30, ge=0, le=1)
    evidence_strength: float = Field(default=0.30, ge=0, le=1)
    claim_support: float = Field(default=0.25, ge=0, le=1)
    transparency: float = Field(default=0.15, ge=0, le=1)

    @model_validator(mode="after")
    def validate_total(self):
        total = sum(
            getattr(self, field)
            for field in type(self).model_fields
        )

        if abs(total - 1.0) > 1e-9:
            raise ValueError("Assessment weights must sum to 1.")

        return self


class ClaimAssessment(BaseModel):
    claim: str = Field(min_length=1)
    paper_title: str = Field(min_length=1)
    source_url: str | None = None
    doi: str | None = None
    arxiv_id: str | None = None
    page_number: int = Field(ge=1)
    chunk_id: str = Field(min_length=1)

    dimensions: list[DimensionScore] = Field(
        min_length=4,
        max_length=4,
    )

    overall_score: float | None = Field(
        default=None,
        ge=0,
        le=100,
    )
    overall_level: AssessmentLevel

    coverage: float = Field(ge=0, le=1)
    limitations: list[str] = Field(default_factory=list)
    explanation: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_dimensions(self):
        dimensions = {item.dimension for item in self.dimensions}

        if dimensions != set(ScoringDimension):
            raise ValueError(
                "Exactly one score per assessment dimension is required."
            )

        if (self.overall_score is None) != (
            self.overall_level == AssessmentLevel.UNKNOWN
        ):
            raise ValueError(
                "Unknown assessments must not have an overall score."
            )

        return self


class CredibilityAssessmentRequest(BaseModel):
    topic: str = Field(min_length=5, max_length=500)
    papers: list["AcademicPaper"] = Field(
        default_factory=list,
        max_length=100,
    )
    verified_claims: list["VerifiedClaim"] = Field(
        default_factory=list,
        max_length=500,
    )
    weights: AssessmentWeights = Field(
        default_factory=AssessmentWeights
    )


class CredibilityAssessmentResult(BaseModel):
    topic: str = Field(min_length=5, max_length=500)
    assessments: list[ClaimAssessment] = Field(
        default_factory=list
    )

    total_assessments: int = Field(default=0, ge=0)
    high: int = Field(default=0, ge=0)
    moderate: int = Field(default=0, ge=0)
    low: int = Field(default=0, ge=0)
    unknown: int = Field(default=0, ge=0)

    average_score: float | None = Field(
        default=None,
        ge=0,
        le=100,
    )

    scoring_version: str = "1.0"
    warnings: list[str] = Field(default_factory=list)


from backend.app.schemas.research import AcademicPaper
from backend.app.schemas.verification import VerifiedClaim


CredibilityAssessmentRequest.model_rebuild()
