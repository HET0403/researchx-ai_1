from backend.app.agents.base import BaseAgent
from backend.app.schemas.credibility import (
    CredibilityAssessmentRequest,
    CredibilityAssessmentResult,
)
from backend.app.services.credibility_scoring import (
    CredibilityScoringService,
)


class CredibilityAssessmentAgent(
    BaseAgent[
        CredibilityAssessmentRequest,
        CredibilityAssessmentResult,
    ]
):
    """
    Agent responsible for deterministic source credibility
    and evidence assessment.

    This agent intentionally performs no LLM calls.
    """

    def __init__(
        self,
        service: CredibilityScoringService | None = None,
    ):
        self.service = (
            service or CredibilityScoringService()
        )

    async def run(
        self,
        input_data: CredibilityAssessmentRequest,
    ) -> CredibilityAssessmentResult:
        return self.service.assess(input_data)
