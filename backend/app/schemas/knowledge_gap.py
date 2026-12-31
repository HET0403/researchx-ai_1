
from enum import Enum

from pydantic import BaseModel, Field

from backend.app.schemas.contradiction import ContradictionResult
from backend.app.schemas.credibility import CredibilityAssessmentResult
from backend.app.schemas.verification import VerificationResult


class KnowledgeGapType(str, Enum):
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    VERIFICATION_FAILURE = "verification_failure"
    CONTRADICTED_CLAIM = "contradicted_claim"
    CROSS_PAPER_CONTRADICTION = "cross_paper_contradiction"
    CONTEXTUAL_UNCERTAINTY = "contextual_uncertainty"
    INCOMPLETE_COMPARISON = "incomplete_comparison"
    LOW_CREDIBILITY = "low_credibility"
    ASSESSMENT_LIMITATION = "assessment_limitation"
    NO_VERIFIED_EVIDENCE = "no_verified_evidence"


class GapPriority(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class GapSourceReference(BaseModel):
    claim: str = Field(min_length=1, max_length=2000)
    paper_title: str = Field(min_length=1)
    source_url: str | None = None
    doi: str | None = None
    arxiv_id: str | None = None
    page_number: int | None = Field(default=None, ge=1)
    chunk_id: str | None = None


class KnowledgeGap(BaseModel):
    gap_id: str = Field(min_length=1)
    gap_type: KnowledgeGapType
    title: str = Field(min_length=1, max_length=500)
    description: str = Field(min_length=1, max_length=4000)

    priority: GapPriority
    priority_score: int = Field(ge=0, le=100)
    priority_reason: str = Field(min_length=1)

    sources: list[GapSourceReference] = Field(
        default_factory=list
    )

    limitations: list[str] = Field(default_factory=list)


class ResearchOpportunity(BaseModel):
    opportunity_id: str = Field(min_length=1)
    research_question: str = Field(min_length=1, max_length=1000)
    rationale: str = Field(min_length=1, max_length=4000)

    priority: GapPriority
    priority_score: int = Field(ge=0, le=100)

    gap_ids: list[str] = Field(min_length=1)

    sources: list[GapSourceReference] = Field(
        default_factory=list
    )


class KnowledgeGapRequest(BaseModel):
    topic: str = Field(min_length=5, max_length=500)

    verification_result: VerificationResult | None = None
    contradiction_result: ContradictionResult | None = None
    credibility_result: CredibilityAssessmentResult | None = None

    max_opportunities: int = Field(
        default=10,
        ge=1,
        le=50,
    )


class KnowledgeGapResult(BaseModel):
    topic: str = Field(min_length=5, max_length=500)

    gaps: list[KnowledgeGap] = Field(default_factory=list)
    opportunities: list[ResearchOpportunity] = Field(
        default_factory=list
    )

    total_gaps: int = Field(default=0, ge=0)
    total_opportunities: int = Field(default=0, ge=0)

    high_priority_gaps: int = Field(default=0, ge=0)
    medium_priority_gaps: int = Field(default=0, ge=0)
    low_priority_gaps: int = Field(default=0, ge=0)

    analyzed_claims: int = Field(default=0, ge=0)
    analyzed_comparisons: int = Field(default=0, ge=0)
    analyzed_assessments: int = Field(default=0, ge=0)

    detection_version: str = "1.0"

    warnings: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
