
from backend.app.agents.discovery import DiscoveryAgent
from backend.app.agents.evidence import EvidenceExtractionAgent
from backend.app.agents.planner import PlanningAgent
from backend.app.graph.state import ResearchState
from backend.app.providers.llm.base import LLMProvider
from backend.app.schemas.evidence import EvidenceExtractionRequest
from backend.app.schemas.research import DiscoveryRequest, ResearchRequest
from backend.app.services.discovery import AcademicDiscoveryService
from backend.app.services.document_processing import DocumentProcessingService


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
