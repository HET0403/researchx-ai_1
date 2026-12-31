
from backend.app.graph import state
from backend.app.graph.nodes import (
    discovery_node,
    document_processing_node,
    evidence_extraction_node,
    planning_node,
)
from backend.app.graph.state import ResearchState
from backend.app.providers.llm.base import LLMProvider
from backend.app.services.discovery import AcademicDiscoveryService
from backend.app.services.document_processing import DocumentProcessingService
from backend.app.graph.nodes import (
    claim_verification_node,
    discovery_node,
    document_processing_node,
    evidence_extraction_node,
    planning_node,
    claim_verification_node,
    contradiction_detection_node,
    credibility_assessment_node,
    knowledge_gap_detection_node,
)

async def run_planning_workflow(
    topic: str,
    provider: LLMProvider,
) -> ResearchState:
    initial_state: ResearchState = {
        "topic": topic,
        "current_agent": "initialization",
        "errors": [],
    }

    return await planning_node(initial_state, provider)


async def run_discovery_workflow(
    topic: str,
    provider: LLMProvider,
    discovery_service: AcademicDiscoveryService,
) -> ResearchState:
    state = await run_planning_workflow(
        topic=topic,
        provider=provider,
    )

    return await discovery_node(
        state=state,
        service=discovery_service,
    )


async def run_full_research_workflow(
    topic: str,
    provider: LLMProvider,
    discovery_service: AcademicDiscoveryService,
    document_service: DocumentProcessingService,
) -> ResearchState:
    """
    Execute the complete ResearchX research workflow:

    planning
    -> academic discovery
    -> document processing
    -> evidence extraction
    -> claim verification
    -> contradiction detection
    -> credibility assessment
    -> knowledge gap discovery.
    """

    state = await run_planning_workflow(
        topic=topic,
        provider=provider,
    )

    state = await discovery_node(
        state=state,
        service=discovery_service,
    )

    state = await document_processing_node(
        state=state,
        service=document_service,
    )

    state = await evidence_extraction_node(
        state=state,
        provider=provider,
    )
    verification_update = await claim_verification_node(
        state=state,
        provider=provider,
    )

    state.update(verification_update)


    # Phase 7: Cross-paper contradiction detection

    contradiction_update = (
    await contradiction_detection_node(
        state,
        provider,
    )
)

    state.update(contradiction_update)

        # Phase 8: Deterministic credibility assessment
    credibility_update = await credibility_assessment_node(state)
    state.update(credibility_update)

    # Phase 9: Knowledge gap discovery
    knowledge_gap_update = await knowledge_gap_detection_node(
        state
    )
    state.update(knowledge_gap_update)

    # All research intelligence stages completed
    state["current_agent"] = "research_workflow_completed"

    return state
