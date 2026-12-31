import pytest
from httpx import ASGITransport, AsyncClient

from backend.app.main import app


@pytest.mark.asyncio
async def test_knowledge_gap_endpoint_without_inputs():
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        response = await client.post(
            "/api/v1/research/detect-knowledge-gaps",
            json={
                "topic": "Artificial intelligence research"
            },
        )

    assert response.status_code == 200

    data = response.json()

    assert data["topic"] == "Artificial intelligence research"
    assert data["total_gaps"] == 0
    assert data["total_opportunities"] == 0
    assert len(data["warnings"]) == 4


@pytest.mark.asyncio
async def test_knowledge_gap_endpoint_rejects_invalid_topic():
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        response = await client.post(
            "/api/v1/research/detect-knowledge-gaps",
            json={"topic": "AI"},
        )

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_knowledge_gap_endpoint_rejects_invalid_opportunity_limit():
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        response = await client.post(
            "/api/v1/research/detect-knowledge-gaps",
            json={
                "topic": "Artificial intelligence research",
                "max_opportunities": 0,
            },
        )

    assert response.status_code == 422
