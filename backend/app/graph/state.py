from typing import TypedDict

from backend.app.schemas.research import ResearchPlan


class ResearchState(TypedDict, total=False):
    """
    Shared state passed between research agents.
    """

    topic: str
    research_plan: ResearchPlan
    current_agent: str
    errors: list[str]