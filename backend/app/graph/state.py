
from typing import TypedDict

from backend.app.schemas.research import (
    DiscoveryResult,
    ResearchPlan,
)
from backend.app.schemas.document import ProcessedDocument
from backend.app.schemas.evidence import EvidenceExtractionResult


class ResearchState(TypedDict, total=False):
    topic: str
    research_plan: ResearchPlan
    discovery_result: DiscoveryResult
    document_results: list[ProcessedDocument]
    evidence_result: EvidenceExtractionResult
    current_agent: str
    errors: list[str]
