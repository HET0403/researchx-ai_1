from backend.app.agents.base import BaseAgent
from backend.app.providers.llm.base import LLMProvider
from backend.app.schemas.contradiction import (
    ContradictionRequest,
    ContradictionResult,
)
from backend.app.services.contradiction_detection import (
    ContradictionDetectionService,
)


class ContradictionAgent(
    BaseAgent[
        ContradictionRequest,
        ContradictionResult,
    ]
):
    def __init__(self, provider: LLMProvider):
        self.name = "contradiction_agent"

        self.service = ContradictionDetectionService(
            llm_provider=provider
        )

    async def run(
        self,
        request: ContradictionRequest,
    ) -> ContradictionResult:
        return await self.service.analyze(request)