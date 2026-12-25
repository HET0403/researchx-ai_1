import pytest

from backend.app.agents.discovery import (
    DiscoveryAgent,
)

from backend.app.schemas.research import (
    AcademicPaper,
    DiscoveryRequest,
)

from backend.app.services.discovery import (
    AcademicDiscoveryService,
)


class FakeProvider:

    name = "fake_source"

    async def search(self, query, limit):
        return [
            AcademicPaper(
                title="AI research paper",
                source=self.name,
                abstract="Example abstract.",
                publication_year=2025,
            )
        ]


@pytest.mark.asyncio
async def test_discovery_agent():

    service = AcademicDiscoveryService(
        providers=[FakeProvider()]
    )

    agent = DiscoveryAgent(
        service=service
    )

    result = await agent.run(
        DiscoveryRequest(
            queries=["AI research"]
        )
    )

    assert agent.name == "discovery_agent"

    assert result.total_papers == 1

    assert result.papers[0].title == (
        "AI research paper"
    )