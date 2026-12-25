import httpx
import pytest

from backend.app.providers.academic.arxiv import (
    ArxivProvider,
)

from backend.app.providers.academic.crossref import (
    CrossrefProvider,
)

from backend.app.providers.academic.semantic_scholar import (
    SemanticScholarProvider,
)


ARXIV_XML = b"""<?xml version="1.0"?>
<feed xmlns="http://www.w3.org/2005/Atom">
    <entry>
        <id>https://arxiv.org/abs/2401.12345v1</id>
        <title>Example RAG Paper</title>
        <summary>Research abstract.</summary>
        <published>2024-01-01T00:00:00Z</published>
        <author>
            <name>Jane Researcher</name>
        </author>
        <link
            title="pdf"
            href="https://arxiv.org/pdf/2401.12345v1"
        />
    </entry>
</feed>
"""


@pytest.mark.asyncio
async def test_arxiv_parses_xml(monkeypatch):

    async def fake_get(*args, **kwargs):
        return httpx.Response(
            200,
            content=ARXIV_XML,
        )

    monkeypatch.setattr(
        "backend.app.providers.academic."
        "arxiv.get_response",
        fake_get,
    )

    provider = ArxivProvider()

    papers = await provider.search(
        "RAG",
        5,
    )

    assert len(papers) == 1
    assert papers[0].title == (
        "Example RAG Paper"
    )
    assert papers[0].publication_year == 2024
    assert papers[0].arxiv_id == (
        "2401.12345v1"
    )


@pytest.mark.asyncio
async def test_crossref_parses_metadata(
    monkeypatch,
):

    async def fake_get(*args, **kwargs):
        return httpx.Response(
            200,
            json={
                "message": {
                    "items": [
                        {
                            "title": [
                                "Example Crossref Paper"
                            ],
                            "DOI": "10.1000/example",
                            "published": {
                                "date-parts": [
                                    [2024, 5, 10]
                                ]
                            },
                            "author": [
                                {
                                    "given": "Jane",
                                    "family": "Researcher",
                                }
                            ],
                            "is-referenced-by-count": 12,
                        }
                    ]
                }
            },
        )

    monkeypatch.setattr(
        "backend.app.providers.academic."
        "crossref.get_response",
        fake_get,
    )

    papers = await CrossrefProvider().search(
        "RAG",
        5,
    )

    assert len(papers) == 1
    assert papers[0].doi == "10.1000/example"
    assert papers[0].citation_count == 12
    assert papers[0].publication_year == 2024


@pytest.mark.asyncio
async def test_semantic_scholar_parses_metadata(
    monkeypatch,
):

    async def fake_get(*args, **kwargs):
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "title": (
                            "Example Semantic Paper"
                        ),
                        "authors": [
                            {
                                "name": "Jane Researcher"
                            }
                        ],
                        "year": 2024,
                        "citationCount": 20,
                        "externalIds": {
                            "DOI": "10.1000/example"
                        },
                    }
                ]
            },
        )

    monkeypatch.setattr(
        "backend.app.providers.academic."
        "semantic_scholar.get_response",
        fake_get,
    )

    papers = await (
        SemanticScholarProvider().search(
            "RAG",
            5,
        )
    )

    assert len(papers) == 1
    assert papers[0].citation_count == 20
    assert papers[0].authors == [
        "Jane Researcher"
    ]