import json

import pytest

from httpx import ASGITransport, AsyncClient

from backend.app.main import app
from backend.app.api.routes.research import (
    get_llm_provider,
)


class FakeLLMProvider:
    def __init__(self):
        self.calls = 0

    async def generate(
        self,
        prompt,
        system_instruction=None,
    ):
        self.calls += 1

        return json.dumps(
            {
                "relationship": "contradiction",
                "confidence": 0.85,
                "explanation": (
                    "The reported findings conflict "
                    "under the supplied assumptions."
                ),
                "differences": [],
                "contextual_factors": [],
            }
        )


@pytest.fixture
def fake_provider():
    provider = FakeLLMProvider()

    app.dependency_overrides[
        get_llm_provider
    ] = lambda: provider

    try:
        yield provider

    finally:
        app.dependency_overrides.pop(
            get_llm_provider,
            None,
        )


@pytest.mark.asyncio
async def test_contradiction_endpoint_empty(
    fake_provider,
):
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        response = await client.post(
            "/api/v1/research/detect-contradictions",
            json={
                "topic": (
                    "Energy-efficient artificial intelligence"
                ),
                "claims": [],
            },
        )

    assert response.status_code == 200

    data = response.json()

    assert data["total_comparisons"] == 0
    assert data["contradictions"] == 0
    assert fake_provider.calls == 0


@pytest.mark.asyncio
async def test_contradiction_endpoint_with_claims(
    fake_provider,
):
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        response = await client.post(
            "/api/v1/research/detect-contradictions",
            json={
                "topic": (
                    "Energy-efficient artificial intelligence"
                ),
                "claims": [
                    {
                        "claim": (
                            "Method X reduces "
                            "energy consumption."
                        ),
                        "paper_title": "Paper A",
                        "page_number": 3,
                        "chunk_id": "chunk-a",
                    },
                    {
                        "claim": (
                            "Method X increases "
                            "energy consumption."
                        ),
                        "paper_title": "Paper B",
                        "page_number": 5,
                        "chunk_id": "chunk-b",
                    },
                ],
            },
        )

    assert response.status_code == 200

    data = response.json()

    assert data["total_comparisons"] == 1
    assert data["contradictions"] == 1

    assert data["comparisons"][0][
        "relationship"
    ] == "contradiction"

    assert data["comparisons"][0][
        "claim_a"
    ]["paper_title"] == "Paper A"

    assert data["comparisons"][0][
        "claim_b"
    ]["paper_title"] == "Paper B"

    assert fake_provider.calls == 1


@pytest.mark.asyncio
async def test_invalid_budget_returns_422(
    fake_provider,
):
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        response = await client.post(
            "/api/v1/research/detect-contradictions",
            json={
                "topic": (
                    "Energy-efficient artificial intelligence"
                ),
                "claims": [],
                "max_comparisons": 1000,
            },
        )

    assert response.status_code == 422
    assert fake_provider.calls == 0


@pytest.mark.asyncio
async def test_same_paper_returns_no_comparison(
    fake_provider,
):
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        response = await client.post(
            "/api/v1/research/detect-contradictions",
            json={
                "topic": (
                    "Energy-efficient artificial intelligence"
                ),
                "claims": [
                    {
                        "claim": "First finding.",
                        "paper_title": "Paper A",
                        "page_number": 1,
                        "chunk_id": "chunk-1",
                    },
                    {
                        "claim": "Second finding.",
                        "paper_title": "Paper A",
                        "page_number": 2,
                        "chunk_id": "chunk-2",
                    },
                ],
            },
        )

    assert response.status_code == 200

    data = response.json()

    assert data["total_comparisons"] == 0
    assert fake_provider.calls == 0