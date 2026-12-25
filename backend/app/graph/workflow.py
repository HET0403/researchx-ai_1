
from backend.app.graph.nodes import planning_node
from backend.app.graph.state import ResearchState
from backend.app.providers.llm.base import LLMProvider


async def run_planning_workflow(
    topic: str,
    provider: LLMProvider,
) -> ResearchState:
    """
    Run the initial ResearchX planning workflow.
    """

    initial_state: ResearchState = {
        "topic": topic,
        "current_agent": "initialization",
        "errors": [],
    }

    result = await planning_node(
        initial_state,
        provider,
    )

    return result
