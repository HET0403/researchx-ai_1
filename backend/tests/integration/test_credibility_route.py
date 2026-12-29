import pytest
from httpx import ASGITransport, AsyncClient

from backend.app.main import app


@pytest.mark.asyncio
async def test_credibility_endpoint_with_no_claims():
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        response = await client.post(
            "/api/v1/research/assess-credibility",
            json={
                "topic": "Artificial intelligence research",
                "papers": [],
                "verified_claims": [],
            },
        )

    assert response.status_code == 200

    data = response.json()

    assert data["topic"] == "Artificial intelligence research"
    assert data["total_assessments"] == 0
    assert data["assessments"] == []
    assert data["average_score"] is None
    assert data["unknown"] == 0
    assert any(
        "No verified claims" in warning
        for warning in data["warnings"]
    )


@pytest.mark.asyncio
async def test_credibility_endpoint_rejects_invalid_topic():
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        response = await client.post(
            "/api/v1/research/assess-credibility",
            json={
                "topic": "AI",
                "papers": [],
                "verified_claims": [],
            },
        )

    assert response.status_code == 422
