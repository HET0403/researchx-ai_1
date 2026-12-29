import pytest

from backend.app.agents.credibility import (
    CredibilityAssessmentAgent,
)
from backend.app.schemas.credibility import (
    CredibilityAssessmentRequest,
    CredibilityAssessmentResult,
)
from backend.app.services.credibility_scoring import (
    CredibilityScoringService,
)


@pytest.mark.asyncio
async def test_agent_returns_assessment_result():
    agent = CredibilityAssessmentAgent()

    request = CredibilityAssessmentRequest(
        topic="Artificial intelligence research"
    )

    result = await agent.run(request)

    assert isinstance(result, CredibilityAssessmentResult)
    assert result.topic == request.topic
    assert result.total_assessments == 0
    assert result.average_score is None


@pytest.mark.asyncio
async def test_agent_accepts_injected_service():
    class FakeScoringService:
        def __init__(self):
            self.called = False

        def assess(self, request):
            self.called = True

            return CredibilityAssessmentResult(
                topic=request.topic,
                warnings=["Fake service used."],
            )

    service = FakeScoringService()

    agent = CredibilityAssessmentAgent(
        service=service
    )

    request = CredibilityAssessmentRequest(
        topic="Artificial intelligence research"
    )

    result = await agent.run(request)

    assert service.called is True
    assert result.warnings == ["Fake service used."]


@pytest.mark.asyncio
async def test_agent_uses_default_service():
    agent = CredibilityAssessmentAgent()

    assert isinstance(
        agent.service,
        CredibilityScoringService,
    )


@pytest.mark.asyncio
async def test_agent_is_deterministic():
    agent = CredibilityAssessmentAgent()

    request = CredibilityAssessmentRequest(
        topic="Artificial intelligence research"
    )

    first = await agent.run(request)
    second = await agent.run(request)

    assert first.model_dump() == second.model_dump()
