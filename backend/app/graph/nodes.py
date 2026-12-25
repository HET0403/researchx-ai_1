from backend.app.agents.discovery import (
    DiscoveryAgent,
)

from backend.app.schemas.research import (
    DiscoveryRequest,
)

from backend.app.services.discovery import (
    AcademicDiscoveryService,
)
from backend.app.agents.planner import PlanningAgent
from backend.app.providers.llm.base import LLMProvider
from backend.app.schemas.research import ResearchRequest
from backend.app.graph.state import ResearchState


async def planning_node(
    state: ResearchState,
    provider: LLMProvider,
) -> ResearchState:
    """
    Execute the planning agent and update shared research state.
    """

    topic = state["topic"]

    planner = PlanningAgent(provider)

    plan = await planner.run(
        ResearchRequest(topic=topic)
    )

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
        raise ValueError(
            "Research plan is required "
            "before discovery."
        )

    plan = state["research_plan"]

    request = DiscoveryRequest(
        queries=plan.search_queries,
        max_results_per_source=5,
    )

    agent = DiscoveryAgent(
        service=service
    )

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