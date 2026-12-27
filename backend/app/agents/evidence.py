
from backend.app.agents.base import BaseAgent
from backend.app.providers.llm.base import LLMProvider
from backend.app.schemas.evidence import (
    EvidenceExtractionRequest,
    EvidenceExtractionResult,
)
from backend.app.services.evidence_extraction import (
    EvidenceExtractionService,
)


class EvidenceExtractionAgent(
    BaseAgent[EvidenceExtractionRequest, EvidenceExtractionResult]
):
    name = "evidence_extraction_agent"

    def __init__(
        self,
        llm_provider: LLMProvider,
    ):
        self.service = EvidenceExtractionService(
            llm_provider=llm_provider,
        )

    async def run(
        self,
        input_data: EvidenceExtractionRequest,
    ) -> EvidenceExtractionResult:

        return await self.service.extract(input_data)
