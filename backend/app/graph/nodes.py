
from backend.app.agents.discovery import DiscoveryAgent
from backend.app.agents.evidence import EvidenceExtractionAgent
from backend.app.agents.planner import PlanningAgent
from backend.app.graph.state import ResearchState
from backend.app.providers.llm.base import LLMProvider
from backend.app.schemas.evidence import EvidenceExtractionRequest
from backend.app.schemas.research import DiscoveryRequest, ResearchRequest
from backend.app.services.discovery import AcademicDiscoveryService
from backend.app.services.document_processing import DocumentProcessingService
from backend.app.agents.contradiction import ContradictionAgent
from backend.app.agents.credibility import CredibilityAssessmentAgent
from backend.app.schemas.contradiction import ContradictionRequest
from backend.app.schemas.credibility import CredibilityAssessmentRequest
from backend.app.agents.verification import (
    ClaimVerificationAgent,
)
from backend.app.schemas.verification import (
    VerificationRequest,
)
from backend.app.agents.knowledge_gap import KnowledgeGapAgent

from backend.app.schemas.knowledge_gap import (
    KnowledgeGapRequest,
)



async def planning_node(
    state: ResearchState,
    provider: LLMProvider,
) -> ResearchState:
    topic = state["topic"]

    planner = PlanningAgent(provider)
    plan = await planner.run(ResearchRequest(topic=topic))

    return {
        **state,
        "research_plan": plan,
        "current_agent": "planning_agent",
    }


async def discovery_node(
    state: ResearchState,
    service: AcademicDiscoveryService,
) -> ResearchState:
    if "research_plan" not in state:
        raise ValueError("Research plan is required before discovery.")

    plan = state["research_plan"]

    request = DiscoveryRequest(
        queries=plan.search_queries,
        max_results_per_source=5,
    )

    agent = DiscoveryAgent(service=service)
    result = await agent.run(request)

    return {
        **state,
        "discovery_result": result,
        "current_agent": "discovery_agent",
        "errors": [
            *state.get("errors", []),
            *result.warnings,
        ],
    }


async def document_processing_node(
    state: ResearchState,
    service: DocumentProcessingService,
) -> ResearchState:
    if "discovery_result" not in state:
        raise ValueError("Discovery results are required before PDF processing.")

    papers = state["discovery_result"].papers
    documents = await service.process_papers(papers)

    warnings = [
        warning
        for document in documents
        for warning in document.warnings
    ]

    return {
        **state,
        "document_results": documents,
        "current_agent": "document_processing",
        "errors": [
            *state.get("errors", []),
            *warnings,
        ],
    }


async def evidence_extraction_node(
    state: ResearchState,
    provider: LLMProvider,
) -> ResearchState:
    if "document_results" not in state:
        raise ValueError(
            "Processed documents are required before evidence extraction."
        )

    agent = EvidenceExtractionAgent(provider)

    request = EvidenceExtractionRequest(
        topic=state["topic"],
        papers=state["document_results"],
    )

    result = await agent.run(request)

    return {
        **state,
        "evidence_result": result,
        "current_agent": "evidence_extraction_agent",
        "errors": [
            *state.get("errors", []),
            *result.warnings,
        ],
    }

async def claim_verification_node(
    state: ResearchState,
    provider: LLMProvider,
) -> dict:
    evidence_result = state.get("evidence_result")
    document_results = state.get("document_results")

    if evidence_result is None:
        raise ValueError(
            "Evidence extraction result is required."
        )

    if document_results is None:
        raise ValueError(
            "Processed documents are required."
        )

    evidence = [
        item
        for paper_result in evidence_result.paper_results
        for item in paper_result.evidence
    ]

    agent = ClaimVerificationAgent(
        provider=provider
    )

    result = await agent.run(
        VerificationRequest(
            topic=state["topic"],
            evidence=evidence,
            documents=document_results,
        )
    )

    return {
        "verification_result": result,
        "current_agent": "claim_verification_agent",
        "errors": [
            *state.get("errors", []),
            *result.warnings,
        ],
    }

async def contradiction_detection_node(
    state: ResearchState,
    provider: LLMProvider,
) -> dict:
    verification_result = state.get(
        "verification_result"
    )

    if verification_result is None:
        raise ValueError(
            "Verification result is required "
            "before contradiction detection."
        )

    verified_claims = [
        claim
        for paper_result in verification_result.paper_results
        for claim in paper_result.verified_claims
    ]

    agent = ContradictionAgent(
        provider=provider
    )

    result = await agent.run(
        ContradictionRequest(
            topic=state["topic"],
            verified_claims=verified_claims,
            max_comparisons=10,
        )
    )

    return {
        "contradiction_result": result,
        "current_agent": "contradiction_agent",
        "errors": [
            *state.get("errors", []),
            *result.warnings,
        ],
    }

async def credibility_assessment_node(
    state: ResearchState,
) -> dict:
    verification_result = state.get("verification_result")
    if verification_result is None:
        raise ValueError(
            "Verification result is required before credibility assessment."
        )

    discovery_result = state.get("discovery_result")
    papers = discovery_result.papers if discovery_result else []

    verified_claims = [
        claim
        for paper_result in verification_result.paper_results
        for claim in paper_result.verified_claims
    ]

    agent = CredibilityAssessmentAgent()
    result = await agent.run(
        CredibilityAssessmentRequest(
            topic=state["topic"],
            papers=papers,
            verified_claims=verified_claims,
        )
    )

    return {
        "credibility_result": result,
        "current_agent": "credibility_assessment_agent",
        "errors": [
            *state.get("errors", []),
            *result.warnings,
        ],
    }

async def knowledge_gap_detection_node(
    state: ResearchState,
) -> dict:
    """
    Identify observed knowledge gaps and generate
    prioritized research opportunities from the
    existing research intelligence results.

    This node performs deterministic analysis without
    additional LLM or external API calls.
    """

    agent = KnowledgeGapAgent()

    result = await agent.run(
        KnowledgeGapRequest(
            topic=state["topic"],
            verification_result=state.get(
                "verification_result"
            ),
            contradiction_result=state.get(
                "contradiction_result"
            ),
            credibility_result=state.get(
                "credibility_result"
            ),
        )
    )

    return {
        "knowledge_gap_result": result,
        "current_agent": "knowledge_gap_agent",
        "errors": [
            *state.get("errors", []),
            *result.warnings,
        ],
    }