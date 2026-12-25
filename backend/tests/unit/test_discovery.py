import pytest

from backend.app.schemas.research import (
    AcademicPaper,
    DiscoveryRequest,
)

from backend.app.services.discovery import (
    AcademicDiscoveryService,
)


class FakeAcademicProvider:

    def __init__(
        self,
        name,
        papers=None,
        fail=False,
    ):
        self.name = name
        self.papers = papers or []
        self.fail = fail
        self.calls = 0

    async def search(self, query, limit):
        self.calls += 1

        if self.fail:
            raise RuntimeError(
                "Simulated source failure"
            )

        return self.papers[:limit]


def make_paper(
    title,
    source="fake",
    doi=None,
    arxiv_id=None,
):
    return AcademicPaper(
        title=title,
        source=source,
        doi=doi,
        arxiv_id=arxiv_id,
    )


@pytest.mark.asyncio
async def test_discovery_returns_papers():

    provider = FakeAcademicProvider(
        name="fake",
        papers=[
            make_paper("RAG research paper"),
        ],
    )

    service = AcademicDiscoveryService(
        providers=[provider]
    )

    result = await service.discover(
        DiscoveryRequest(
            queries=["RAG research"],
            max_results_per_source=5,
        )
    )

    assert result.total_papers == 1
    assert result.successful_sources == [
        "fake"
    ]
    assert result.failed_sources == []


@pytest.mark.asyncio
async def test_discovery_removes_duplicate_titles():

    provider_a = FakeAcademicProvider(
        name="source_a",
        papers=[
            make_paper(
                "GraphRAG Research",
                source="source_a",
            ),
        ],
    )

    provider_b = FakeAcademicProvider(
        name="source_b",
        papers=[
            make_paper(
                "graphrag research!",
                source="source_b",
            ),
        ],
    )

    service = AcademicDiscoveryService(
        providers=[
            provider_a,
            provider_b,
        ]
    )

    result = await service.discover(
        DiscoveryRequest(
            queries=["GraphRAG"]
        )
    )

    assert result.total_papers == 1
    assert len(result.successful_sources) == 2


@pytest.mark.asyncio
async def test_discovery_removes_duplicate_dois():

    provider = FakeAcademicProvider(
        name="fake",
        papers=[
            make_paper(
                "Original title",
                doi="10.1000/example",
            ),
            make_paper(
                "Different title",
                doi=(
                    "https://doi.org/"
                    "10.1000/EXAMPLE"
                ),
            ),
        ],
    )

    service = AcademicDiscoveryService(
        providers=[provider]
    )

    result = await service.discover(
        DiscoveryRequest(
            queries=["RAG"]
        )
    )

    assert result.total_papers == 1


@pytest.mark.asyncio
async def test_discovery_removes_arxiv_versions():

    provider = FakeAcademicProvider(
        name="fake",
        papers=[
            make_paper(
                "Paper version one",
                arxiv_id="2401.12345v1",
            ),
            make_paper(
                "Paper version two",
                arxiv_id="2401.12345v2",
            ),
        ],
    )

    service = AcademicDiscoveryService(
        providers=[provider]
    )

    result = await service.discover(
        DiscoveryRequest(
            queries=["AI research"]
        )
    )

    assert result.total_papers == 1


@pytest.mark.asyncio
async def test_discovery_handles_partial_failure():

    working = FakeAcademicProvider(
        name="working_source",
        papers=[
            make_paper("Useful paper"),
        ],
    )

    failing = FakeAcademicProvider(
        name="failing_source",
        fail=True,
    )

    service = AcademicDiscoveryService(
        providers=[
            working,
            failing,
        ]
    )

    result = await service.discover(
        DiscoveryRequest(
            queries=["AI research"]
        )
    )

    assert result.total_papers == 1

    assert result.successful_sources == [
        "working_source"
    ]

    assert result.failed_sources == [
        "failing_source"
    ]

    assert len(result.warnings) == 1


@pytest.mark.asyncio
async def test_discovery_handles_all_sources_failing():

    provider = FakeAcademicProvider(
        name="offline",
        fail=True,
    )

    service = AcademicDiscoveryService(
        providers=[provider]
    )

    result = await service.discover(
        DiscoveryRequest(
            queries=["AI research"]
        )
    )

    assert result.total_papers == 0

    assert result.successful_sources == []

    assert result.failed_sources == [
        "offline"
    ]


@pytest.mark.asyncio
async def test_discovery_searches_multiple_queries():

    provider = FakeAcademicProvider(
        name="fake",
        papers=[
            make_paper("Research paper"),
        ],
    )

    service = AcademicDiscoveryService(
        providers=[provider]
    )

    result = await service.discover(
        DiscoveryRequest(
            queries=[
                "RAG research",
                "GraphRAG research",
                "Agentic RAG research",
            ]
        )
    )

    assert provider.calls == 3

    # The same paper returned for three queries
    # should appear only once.
    assert result.total_papers == 1