
from typing import TypedDict

from backend.app.schemas.research import (
    DiscoveryResult,
    ResearchPlan,
)
from backend.app.schemas.document import ProcessedDocument
from backend.app.schemas.evidence import EvidenceExtractionResult
from backend.app.schemas.verification import VerificationResult
from backend.app.schemas.contradiction import ContradictionResult
from backend.app.schemas.credibility import CredibilityAssessmentResult
from backend.app.schemas.knowledge_gap import KnowledgeGapResult
from backend.app.schemas.research_memory import ResearchMemory
from backend.app.schemas.research_memory import ResearchMemory


class ResearchState(TypedDict, total=False):
    topic: str
    research_plan: ResearchPlan
    discovery_result: DiscoveryResult
    verification_result: VerificationResult
    document_results: list[ProcessedDocument]
    evidence_result: EvidenceExtractionResult
    current_agent: str
    errors: list[str]
    contradiction_result: ContradictionResult
    credibility_result: CredibilityAssessmentResult
    knowledge_gap_result: KnowledgeGapResult
    memory_results: list[ResearchMemory]
    retrieved_memories: list[ResearchMemory]