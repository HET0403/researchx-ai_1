
import logging

from fastapi import APIRouter, Depends, HTTPException

from backend.app.agents.discovery import DiscoveryAgent
from backend.app.agents.evidence import EvidenceExtractionAgent
from backend.app.agents.planner import (
    PlanningAgent,
    PlanningAgentError,
)
from backend.app.agents.contradiction import ContradictionAgent
from backend.app.agents.credibility import CredibilityAssessmentAgent
from backend.app.agents.knowledge_gap import KnowledgeGapAgent
from backend.app.agents.verification import ClaimVerificationAgent

from backend.app.api.dependencies import get_llm_provider

from backend.app.graph.workflow import run_full_research_workflow

from backend.app.providers.academic.factory import create_discovery_service
from backend.app.providers.llm.base import LLMProvider, LLMProviderError

from backend.app.schemas.credibility import (
    CredibilityAssessmentRequest,
    CredibilityAssessmentResult,
)
from backend.app.schemas.contradiction import (
    ContradictionRequest,
    ContradictionResult,
)
from backend.app.schemas.evidence import (
    EvidenceExtractionRequest,
    EvidenceExtractionResult,
)
from backend.app.schemas.knowledge_gap import (
    KnowledgeGapRequest,
    KnowledgeGapResult,
)
from backend.app.schemas.report import ReportGenerationRequest
from backend.app.schemas.research import (
    DiscoveryRequest,
    DiscoveryResult,
    ResearchPlan,
    ResearchRequest,
)
from backend.app.schemas.verification import (
    VerificationRequest,
    VerificationResult,
)

from backend.app.services.discovery import AcademicDiscoveryService
from backend.app.services.document_processing import DocumentProcessingService
from backend.app.services.report_generation import ResearchReportGenerator

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/v1/research",
    tags=["Research"],
)

report_generator = ResearchReportGenerator()


def get_discovery_service() -> AcademicDiscoveryService:
    return create_discovery_service()


def get_document_processing_service() -> DocumentProcessingService:
    return DocumentProcessingService()


@router.post("/plan", response_model=ResearchPlan)
async def create_research_plan(
    request: ResearchRequest,
    provider: LLMProvider = Depends(get_llm_provider),
):
    planner = PlanningAgent(provider)

    try:
        return await planner.run(request)

    except LLMProviderError:
        logger.exception("Research planning provider failed")
        raise HTTPException(
            status_code=502,
            detail="The AI provider could not complete research planning.",
        )

    except PlanningAgentError:
        logger.exception("Research planning failed")
        raise HTTPException(
            status_code=502,
            detail="A valid research plan could not be generated.",
        )


@router.post("/discover", response_model=DiscoveryResult)
async def discover_research_papers(
    request: DiscoveryRequest,
    service: AcademicDiscoveryService = Depends(get_discovery_service),
):
    agent = DiscoveryAgent(service=service)
    result = await agent.run(request)

    if not result.successful_sources:
        raise HTTPException(
            status_code=503,
            detail={
                "message": "All academic discovery sources are unavailable.",
                "failed_sources": result.failed_sources,
                "warnings": result.warnings,
            },
        )

    return result


@router.post(
    "/extract-evidence",
    response_model=EvidenceExtractionResult,
)
async def extract_research_evidence(
    request: EvidenceExtractionRequest,
    provider: LLMProvider = Depends(get_llm_provider),
):
    """Extract evidence from documents that have already been processed."""
    agent = EvidenceExtractionAgent(provider)

    try:
        return await agent.run(request)

    except LLMProviderError:
        logger.exception("Evidence extraction provider failed")
        raise HTTPException(
            status_code=502,
            detail="The AI provider could not complete evidence extraction.",
        )

    except Exception:
        logger.exception("Evidence extraction failed")
        raise HTTPException(
            status_code=500,
            detail="Evidence extraction could not be completed.",
        )


@router.post("/start")
async def start_research(
    request: ResearchRequest,
    include_report: bool = False,
    provider: LLMProvider = Depends(get_llm_provider),
    discovery_service: AcademicDiscoveryService = Depends(
        get_discovery_service
    ),
    document_service: DocumentProcessingService = Depends(
        get_document_processing_service
    ),
):
    """
    Run the complete research workflow.

    Set include_report=true to generate an evidence-traceable report
    as part of the workflow response.
    """

    try:
        state = await run_full_research_workflow(
            topic=request.topic,
            provider=provider,
            discovery_service=discovery_service,
            document_service=document_service,
        )

    except LLMProviderError:
        logger.exception("Research workflow LLM provider failed")
        raise HTTPException(
            status_code=502,
            detail="The AI provider could not complete the research workflow.",
        )

    except PlanningAgentError:
        logger.exception("Research planning validation failed")
        raise HTTPException(
            status_code=502,
            detail="A valid research plan could not be generated.",
        )

    except Exception:
        logger.exception("Research workflow failed")
        raise HTTPException(
            status_code=500,
            detail="The research workflow could not be completed.",
        )

    discovery_result = state["discovery_result"]

    if not discovery_result.successful_sources:
        raise HTTPException(
            status_code=503,
            detail={
                "message": "All academic discovery sources are unavailable.",
                "failed_sources": discovery_result.failed_sources,
            },
        )

    response = {
        "topic": state["topic"],
        "current_agent": state.get("current_agent"),
        "research_plan": state.get("research_plan"),
        "discovery_result": state.get("discovery_result"),
        "document_results": state.get("document_results"),
        "evidence_result": state.get("evidence_result"),
        "verification_result": state.get("verification_result"),
        "contradiction_result": state.get("contradiction_result"),
        "credibility_result": state.get("credibility_result"),
        "knowledge_gap_result": state.get("knowledge_gap_result"),
        "warnings": state.get("errors", []),
    }

    if include_report:
        try:
            report_request = ReportGenerationRequest(
                topic=state["topic"],
                research_plan=state.get("research_plan"),
                discovery_result=state.get("discovery_result"),
                evidence_result=state.get("evidence_result"),
                verification_result=state.get("verification_result"),
                contradiction_result=state.get("contradiction_result"),
                credibility_result=state.get("credibility_result"),
                knowledge_gap_result=state.get("knowledge_gap_result"),
            )

            response["report"] = report_generator.generate(report_request)

        except Exception:
            logger.exception("Research workflow report generation failed")
            raise HTTPException(
                status_code=500,
                detail="The research report could not be generated.",
            )

    return response


@router.post(
    "/verify-claims",
    response_model=VerificationResult,
)
async def verify_claims(
    request: VerificationRequest,
    provider: LLMProvider = Depends(get_llm_provider),
) -> VerificationResult:
    agent = ClaimVerificationAgent(provider=provider)

    try:
        return await agent.run(request)

    except Exception:
        logger.exception("Claim verification endpoint failed")
        raise HTTPException(
            status_code=500,
            detail="Claim verification failed.",
        )


@router.post(
    "/assess-credibility",
    response_model=CredibilityAssessmentResult,
)
async def assess_research_credibility(
    request: CredibilityAssessmentRequest,
) -> CredibilityAssessmentResult:
    """Run deterministic credibility assessment without an LLM call."""
    agent = CredibilityAssessmentAgent()

    try:
        return await agent.run(request)

    except Exception:
        logger.exception("Credibility assessment endpoint failed")
        raise HTTPException(
            status_code=500,
            detail="Credibility assessment failed.",
        )


@router.post(
    "/detect-contradictions",
    response_model=ContradictionResult,
)
async def detect_contradictions(
    request: ContradictionRequest,
    provider: LLMProvider = Depends(get_llm_provider),
) -> ContradictionResult:
    agent = ContradictionAgent(provider=provider)

    try:
        return await agent.run(request)

    except Exception:
        logger.exception("Contradiction detection endpoint failed")
        raise HTTPException(
            status_code=500,
            detail="Contradiction detection failed.",
        )


@router.post(
    "/detect-knowledge-gaps",
    response_model=KnowledgeGapResult,
)
async def detect_knowledge_gaps(
    request: KnowledgeGapRequest,
) -> KnowledgeGapResult:
    """
    Identify observed knowledge gaps and generate
    prioritized research opportunities.
    """
    agent = KnowledgeGapAgent()

    try:
        return await agent.run(request)

    except Exception:
        logger.exception("Knowledge gap detection endpoint failed")
        raise HTTPException(
            status_code=500,
            detail="Knowledge gap detection failed.",
        )
