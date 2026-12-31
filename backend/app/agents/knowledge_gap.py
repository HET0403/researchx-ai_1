from backend.app.agents.base import BaseAgent
from backend.app.schemas.knowledge_gap import (
    KnowledgeGapRequest,
    KnowledgeGapResult,
)
from backend.app.services.knowledge_gap_detection import (
    KnowledgeGapDetectionService,
)


class KnowledgeGapAgent(
    BaseAgent[KnowledgeGapRequest, KnowledgeGapResult]
):
    """
    Agent responsible for identifying observed knowledge gaps
    and generating prioritized research opportunities.

    This agent performs deterministic analysis without
    additional LLM or external API calls.
    """

    name = "knowledge_gap_agent"

    def __init__(
        self,
        service: KnowledgeGapDetectionService | None = None,
    ):
        self.service = (
            service or KnowledgeGapDetectionService()
        )

    async def run(
        self,
        input_data: KnowledgeGapRequest,
    ) -> KnowledgeGapResult:
        return self.service.detect(input_data)
