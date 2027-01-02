from datetime import datetime, timezone
from enum import Enum

from pydantic import BaseModel, Field

from backend.app.schemas.research import (
    ResearchPlan,
    DiscoveryResult,
)
from backend.app.schemas.evidence import EvidenceExtractionResult
from backend.app.schemas.verification import VerificationResult
from backend.app.schemas.contradiction import ContradictionResult
from backend.app.schemas.credibility import CredibilityAssessmentResult
from backend.app.schemas.knowledge_gap import KnowledgeGapResult


class ReportFormat(str, Enum):
    MARKDOWN = "markdown"
    PDF = "pdf"


class ReportCitation(BaseModel):
    citation_id: str
    paper_title: str
    source_url: str | None = None
    doi: str | None = None
    arxiv_id: str | None = None
    page_number: int | None = Field(default=None, ge=1)
    chunk_id: str | None = None
    claim: str | None = None


class ReportSection(BaseModel):
    section_id: str
    heading: str
    content: str = ""
    bullet_points: list[str] = Field(default_factory=list)
    citation_ids: list[str] = Field(default_factory=list)


class ReportStatistics(BaseModel):
    total_papers: int = 0
    total_evidence: int = 0
    total_claims: int = 0
    supported_claims: int = 0
    partially_supported_claims: int = 0
    contradicted_claims: int = 0
    total_contradictions: int = 0
    total_credibility_assessments: int = 0
    total_knowledge_gaps: int = 0
    total_research_opportunities: int = 0


class ResearchReport(BaseModel):
    title: str
    topic: str
    generated_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    executive_summary: str
    sections: list[ReportSection] = Field(default_factory=list)
    citations: list[ReportCitation] = Field(default_factory=list)
    statistics: ReportStatistics = Field(
        default_factory=ReportStatistics
    )
    warnings: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class ReportGenerationRequest(BaseModel):
    topic: str = Field(min_length=5, max_length=500)
    research_plan: ResearchPlan | None = None
    discovery_result: DiscoveryResult | None = None
    evidence_result: EvidenceExtractionResult | None = None
    verification_result: VerificationResult | None = None
    contradiction_result: ContradictionResult | None = None
    credibility_result: CredibilityAssessmentResult | None = None
    knowledge_gap_result: KnowledgeGapResult | None = None
