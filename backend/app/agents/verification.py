from backend.app.agents.base import BaseAgent
from backend.app.providers.llm.base import LLMProvider
from backend.app.schemas.verification import (
    VerificationRequest,
    VerificationResult,
)
from backend.app.services.claim_verification import (
    ClaimVerificationService,
)


class ClaimVerificationAgent(
    BaseAgent[VerificationRequest, VerificationResult]
):
    def __init__(self, provider: LLMProvider):
        self.name = "claim_verification_agent"

        self.service = ClaimVerificationService(
            llm_provider=provider
        )

    async def run(
        self,
        request: VerificationRequest,
    ) -> VerificationResult:
        return await self.service.verify(request)