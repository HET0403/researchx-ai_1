
import logging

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
