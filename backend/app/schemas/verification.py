from enum import Enum

from pydantic import BaseModel, Field, field_validator
from backend.app.schemas.document import ProcessedDocument
from backend.app.schemas.evidence import EvidenceItem


class VerificationStatus(str, Enum):
    SUPPORTED = "supported"
    PARTIALLY_SUPPORTED = "partially_supported"
    CONTRADICTED = "contradicted"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    VERIFICATION_FAILED = "verification_failed"


class VerificationMethod(str, Enum):
    LLM_ANALYSIS = "llm_analysis"
    RULE_BASED = "rule_based"


class VerifiedClaim(BaseModel):
    claim: str = Field(min_length=1, max_length=2000)

    supporting_text: str = Field(min_length=1, max_length=4000)

    status: VerificationStatus

    confidence: float = Field(ge=0.0, le=1.0)

    reasoning: str = Field(min_length=1, max_length=3000)

    method: VerificationMethod

    paper_title: str = Field(min_length=1)

    source_url: str | None = None

    doi: str | None = None

    arxiv_id: str | None = None

    page_number: int = Field(ge=1)

    chunk_id: str = Field(min_length=1)

    limitations: list[str] = Field(default_factory=list)

    @field_validator(
        "claim",
        "supporting_text",
        "reasoning",
    )
    @classmethod
    def validate_text(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError(
                "Verification text cannot be empty."
            )

        return value


class PaperVerificationResult(BaseModel):
    paper_title: str = Field(min_length=1)

    verified_claims: list[VerifiedClaim] = Field(
        default_factory=list
    )

    total_claims: int = Field(default=0, ge=0)

    supported_claims: int = Field(default=0, ge=0)

    partially_supported_claims: int = Field(
        default=0,
        ge=0,
    )

    contradicted_claims: int = Field(default=0, ge=0)

    insufficient_evidence_claims: int = Field(
        default=0,
        ge=0,
    )

    failed_claims: int = Field(default=0, ge=0)

    warnings: list[str] = Field(default_factory=list)


class VerificationRequest(BaseModel):
    topic: str = Field(min_length=5, max_length=500)

    evidence: list[EvidenceItem] = Field(
        default_factory=list
    )

    documents: list[ProcessedDocument] = Field(
        default_factory=list
    )

class VerificationResult(BaseModel):
    topic: str = Field(min_length=5, max_length=500)

    paper_results: list[PaperVerificationResult] = Field(
        default_factory=list
    )

    total_claims: int = Field(default=0, ge=0)

    supported_claims: int = Field(default=0, ge=0)

    partially_supported_claims: int = Field(
        default=0,
        ge=0,
    )

    contradicted_claims: int = Field(default=0, ge=0)

    insufficient_evidence_claims: int = Field(
        default=0,
        ge=0,
    )

    failed_claims: int = Field(default=0, ge=0)

    warnings: list[str] = Field(default_factory=list)