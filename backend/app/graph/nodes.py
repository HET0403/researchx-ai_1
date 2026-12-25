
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
