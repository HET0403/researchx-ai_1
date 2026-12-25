from backend.app.agents.base import BaseAgent

from backend.app.schemas.research import (
    DiscoveryRequest,
    DiscoveryResult,
)

from backend.app.services.discovery import (
    AcademicDiscoveryService,
)


class DiscoveryAgent(
    BaseAgent[
        DiscoveryRequest,
        DiscoveryResult,
    ]
):

    name = "discovery_agent"

    def __init__(
        self,
        service: AcademicDiscoveryService,
    ):
        self.service = service

    async def run(
        self,
        input_data: DiscoveryRequest,
    ) -> DiscoveryResult:

        return await self.service.discover(
            input_data
        )