import pytest

from backend.app.agents.knowledge_gap import KnowledgeGapAgent
from backend.app.schemas.knowledge_gap import KnowledgeGapRequest


class FakeService:
    def __init__(self):
        self.received = None

    def detect(self, request):
        self.received = request
        from backend.app.schemas.knowledge_gap import KnowledgeGapResult
        return KnowledgeGapResult(topic=request.topic)


@pytest.mark.asyncio
async def test_agent_uses_injected_service():
    service = FakeService()
    agent = KnowledgeGapAgent(service=service)
    request = KnowledgeGapRequest(
        topic="Artificial intelligence research"
    )

    result = await agent.run(request)

    assert service.received is request
    assert result.topic == request.topic


@pytest.mark.asyncio
async def test_agent_uses_default_service():
    agent = KnowledgeGapAgent()
    request = KnowledgeGapRequest(
        topic="Artificial intelligence research"
    )

    result = await agent.run(request)

    assert result.topic == request.topic
    assert result.total_gaps == 0
