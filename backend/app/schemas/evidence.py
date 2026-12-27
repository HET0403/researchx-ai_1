from enum import Enum

from pydantic import BaseModel, Field, field_validator

from backend.app.schemas.document import ProcessedDocument


class EvidenceType(str, Enum):
    EXPERIMENTAL_FINDING = "experimental_finding"
    EMPIRICAL_RESULT = "empirical_result"
    STATISTICAL_RESULT = "statistical_result"
    METHODOLOGICAL = "methodological"
    OBSERVATION = "observation"
    LIMITATION = "limitation"
    CONCLUSION = "conclusion"
    OTHER = "other"


class EvidenceStatus(str, Enum):
    EXTRACTED = "extracted"
    PARTIAL = "partial"
    NO_EVIDENCE = "no_evidence"
    FAILED = "failed"
    SKIPPED = "skipped"


class EvidenceItem(BaseModel):
    """A claim grounded in an identifiable source passage."""

    claim: str = Field(
        min_length=1,
        max_length=2000,
    )

    supporting_text: str = Field(
        min_length=1,
        max_length=4000,
    )

    evidence_type: EvidenceType

    paper_title: str = Field(
        min_length=1,
    )

    source_url: str | None = None

    doi: str | None = None

    arxiv_id: str | None = None

    page_number: int = Field(
        ge=1,
    )

    chunk_id: str = Field(
        min_length=1,
    )

    verification_status: str = "not_verified"

    @field_validator("claim", "supporting_text")
    @classmethod
    def validate_nonempty_text(
        cls,
        value: str,
    ) -> str:
        value = value.strip()

        if not value:
            raise ValueError(
                "Evidence text cannot be empty."
            )

        return value


class PaperEvidenceResult(BaseModel):
    """Evidence extraction outcome for one paper."""

    paper_title: str = Field(
        min_length=1,
    )

    status: EvidenceStatus

    evidence: list[EvidenceItem] = Field(
        default_factory=list,
    )

    processed_chunks: int = Field(
        default=0,
        ge=0,
    )

    warnings: list[str] = Field(
        default_factory=list,
    )


class EvidenceExtractionRequest(BaseModel):
    """Input contract for the evidence extraction pipeline."""

    topic: str = Field(
        min_length=5,
        max_length=500,
    )

    papers: list[ProcessedDocument] = Field(
        default_factory=list,
    )


class EvidenceExtractionResult(BaseModel):
    """Complete structured evidence extraction outcome."""

    topic: str

    paper_results: list[PaperEvidenceResult] = Field(
        default_factory=list,
    )

    total_papers: int = Field(
        default=0,
        ge=0,
    )

    total_evidence: int = Field(
        default=0,
        ge=0,
    )

    warnings: list[str] = Field(
        default_factory=list,
    )