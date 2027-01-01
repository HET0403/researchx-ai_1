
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
from backend.app.agents.research_memory import ResearchMemoryAgent

from backend.app.schemas.research_memory import (
    MemoryCreateRequest,
    MemorySource,
    MemoryType,
)
from backend.app.services.research_memory import ResearchMemoryService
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

    planner = PlanningAgent(
    provider,
    memory_context=state.get("retrieved_memories", []),
)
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


async def research_memory_storage_node(
    state: ResearchState,
    service: ResearchMemoryService | None = None,
) -> dict:
    """Persist completed research outputs with their source references."""

    memory_service = service or ResearchMemoryService()
    topic = state["topic"]
    requests: list[MemoryCreateRequest] = []

    # Store the research topic.
    requests.append(
        MemoryCreateRequest(
            topic=topic,
            memory_type=MemoryType.RESEARCH_TOPIC,
            content=f"Research completed for topic: {topic}",
            metadata={"stage": "completed_research"},
        )
    )

    # Store verified claims.
    verification = state.get("verification_result")
    if verification:
        for paper in verification.paper_results:
            for claim in paper.verified_claims:
                sources = [
                    MemorySource(
                        paper_title=claim.paper_title,
                        source_url=claim.source_url,
                        doi=claim.doi,
                        arxiv_id=claim.arxiv_id,
                        page_number=claim.page_number,
                        chunk_id=claim.chunk_id,
                    )
                ]

                requests.append(
                    MemoryCreateRequest(
                        topic=topic,
                        memory_type=MemoryType.VERIFIED_CLAIM,
                        content=(
                            f"Claim: {claim.claim}\n"
                            f"Status: {claim.status.value}\n"
                            f"Reasoning: {claim.reasoning}"
                        )[:10000],
                        sources=sources,
                        metadata={
                            "confidence": claim.confidence,
                            "method": claim.method,
                            "limitations": claim.limitations,
                        },
                    )
                )

    # Store cross-paper comparisons and contradictions.
    contradiction = state.get("contradiction_result")
    if contradiction:
        for comparison in contradiction.comparisons:
            sources = [
                MemorySource(
                    paper_title=reference.paper_title,
                    source_url=reference.source_url,
                    doi=reference.doi,
                    arxiv_id=reference.arxiv_id,
                    page_number=reference.page_number,
                    chunk_id=reference.chunk_id,
                )
                for reference in (
                    comparison.claim_a,
                    comparison.claim_b,
                )
            ]

            requests.append(
                MemoryCreateRequest(
                    topic=topic,
                    memory_type=MemoryType.CONTRADICTION,
                    content=(
                        f"Claim A: {comparison.claim_a.claim}\n"
                        f"Claim B: {comparison.claim_b.claim}\n"
                        f"Relationship: {comparison.relationship.value}\n"
                        f"Explanation: {comparison.explanation}"
                    )[:10000],
                    sources=sources,
                    metadata={
                        "confidence": comparison.confidence,
                        "status": comparison.status.value,
                        "differences": comparison.differences,
                        "contextual_factors": comparison.contextual_factors,
                    },
                )
            )

    # Store identified knowledge gaps.
    knowledge_gaps = state.get("knowledge_gap_result")
    if knowledge_gaps:
        for gap in knowledge_gaps.gaps:
            sources = [
                MemorySource(
                    paper_title=source.paper_title,
                    source_url=source.source_url,
                    doi=source.doi,
                    arxiv_id=source.arxiv_id,
                    page_number=source.page_number,
                    chunk_id=source.chunk_id,
                )
                for source in gap.sources
            ]

            requests.append(
                MemoryCreateRequest(
                    topic=topic,
                    memory_type=MemoryType.KNOWLEDGE_GAP,
                    content=(
                        f"{gap.title}\n{gap.description}"
                    )[:10000],
                    sources=sources,
                    metadata={
                        "gap_id": gap.gap_id,
                        "gap_type": gap.gap_type.value,
                        "priority": gap.priority.value,
                        "priority_score": gap.priority_score,
                        "priority_reason": gap.priority_reason,
                        "limitations": gap.limitations,
                    },
                )
            )

        # Store research opportunities.
        for opportunity in knowledge_gaps.opportunities:
            sources = [
                MemorySource(
                    paper_title=source.paper_title,
                    source_url=source.source_url,
                    doi=source.doi,
                    arxiv_id=source.arxiv_id,
                    page_number=source.page_number,
                    chunk_id=source.chunk_id,
                )
                for source in opportunity.sources
            ]

            requests.append(
                MemoryCreateRequest(
                    topic=topic,
                    memory_type=MemoryType.RESEARCH_OPPORTUNITY,
                    content=(
                        f"Research question: {opportunity.research_question}\n"
                        f"Rationale: {opportunity.rationale}"
                    )[:10000],
                    sources=sources,
                    metadata={
                        "opportunity_id": opportunity.opportunity_id,
                        "priority": opportunity.priority.value,
                        "priority_score": opportunity.priority_score,
                        "gap_ids": opportunity.gap_ids,
                    },
                )
            )

    stored_memories = [
        memory_service.store(request)
        for request in requests
    ]

    return {
        "memory_results": stored_memories,
        "current_agent": "research_memory_storage_agent",
    }