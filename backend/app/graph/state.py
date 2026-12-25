from typing import TypedDict

from backend.app.schemas.research import (
    DiscoveryResult,
    ResearchPlan,
)


class ResearchState(TypedDict, total=False):

    topic: str

    research_plan: ResearchPlan

    discovery_result: DiscoveryResult

    current_agent: str

    errors: list[str]