
import logging
from backend.app.agents.discovery import (
    DiscoveryAgent,
)
from backend.app.graph.workflow import (
    run_discovery_workflow,
)
from backend.app.providers.academic.factory import (
    create_discovery_service,
)

from backend.app.schemas.research import (
    DiscoveryRequest,
    DiscoveryResult,
)

from backend.app.services.discovery import (
    AcademicDiscoveryService,
)
from fastapi import APIRouter, Depends, HTTPException

from backend.app.api.dependencies import get_llm_provider
from backend.app.agents.planner import (
    PlanningAgent,
    PlanningAgentError,
)
from backend.app.providers.llm.base import (
    LLMProvider,
    LLMProviderError,
)
from backend.app.schemas.research import (
    ResearchPlan,
    ResearchRequest,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/v1/research",
    tags=["Research"],
)
def get_discovery_service() -> AcademicDiscoveryService:
    return create_discovery_service()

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

@router.post(
    "/discover",
    response_model=DiscoveryResult,
)
async def discover_research_papers(
    request: DiscoveryRequest,
    service: AcademicDiscoveryService = Depends(
        get_discovery_service
    ),
):
    agent = DiscoveryAgent(
        service=service
    )

    result = await agent.run(request)

    if not result.successful_sources:
        raise HTTPException(
            status_code=503,
            detail={
                "message": (
                    "All academic discovery "
                    "sources are unavailable."
                ),
                "failed_sources": (
                    result.failed_sources
                ),
                "warnings": result.warnings,
            },
        )

    return result

@router.post(
    "/start",
)
async def start_research(
    request: ResearchRequest,
    provider: LLMProvider = Depends(
        get_llm_provider
    ),
    service: AcademicDiscoveryService = Depends(
        get_discovery_service
    ),
):

    try:
        state = await run_discovery_workflow(
            topic=request.topic,
            provider=provider,
            discovery_service=service,
        )

    except LLMProviderError:
        logger.exception(
            "Research planning provider failed"
        )

        raise HTTPException(
            status_code=502,
            detail="Research planning failed.",
        )

    except PlanningAgentError:
        logger.exception(
            "Research planning validation failed"
        )

        raise HTTPException(
            status_code=502,
            detail=(
                "A valid research plan "
                "could not be generated."
            ),
        )

    discovery_result = state[
        "discovery_result"
    ]

    if not discovery_result.successful_sources:
        raise HTTPException(
            status_code=503,
            detail={
                "message": (
                    "All academic discovery "
                    "sources are unavailable."
                ),
                "failed_sources": (
                    discovery_result.failed_sources
                ),
            },
        )

    return {
        "topic": state["topic"],
        "current_agent": state["current_agent"],
        "research_plan": state["research_plan"],
        "discovery_result": discovery_result,
    }