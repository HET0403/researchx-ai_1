
from backend.app.agents.base import BaseAgent
from backend.app.schemas.research_memory import (
    MemoryCreateRequest,
    MemoryType,
    ResearchMemory,
)
from backend.app.services.research_memory import ResearchMemoryService


class ResearchMemoryAgent(
    BaseAgent[list[MemoryCreateRequest], list[ResearchMemory]]
):
    """Stores completed research intelligence in persistent memory."""

    name = "research_memory_agent"

    def __init__(
        self,
        service: ResearchMemoryService | None = None,
    ):
        self.service = service or ResearchMemoryService()

    async def run(
        self,
        input_data: list[MemoryCreateRequest],
    ) -> list[ResearchMemory]:
        stored = []

        for request in input_data:
            stored.append(self.service.store(request))

        return stored
