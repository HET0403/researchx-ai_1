
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.api.routes.research_memory import get_memory_service
from backend.app.repositories.memory_repository import MemoryRepository
from backend.app.services.research_memory import ResearchMemoryService


@pytest.fixture
def client(tmp_path):
    repository = MemoryRepository(
        tmp_path / "api_test_memory.sqlite3"
    )
    service = ResearchMemoryService(repository=repository)

    app.dependency_overrides[get_memory_service] = lambda: service

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()


def make_memory_payload():
    return {
        "topic": "AI in Healthcare",
        "memory_type": "verified_claim",
        "content": "AI models can support medical diagnosis.",
        "sources": [
            {
                "paper_title": "AI Healthcare Research",
                "source_url": "https://example.com/paper",
                "doi": "10.1234/example",
            }
        ],
        "metadata": {
            "confidence": "high"
        },
    }


def test_store_memory(client):
    response = client.post(
        "/api/v1/memory/",
        json=make_memory_payload(),
    )

    assert response.status_code == 201

    data = response.json()
    assert data["topic"] == "AI in Healthcare"
    assert data["memory_type"] == "verified_claim"
    assert data["memory_id"].startswith("mem_")


def test_search_memories(client):
    client.post(
        "/api/v1/memory/",
        json=make_memory_payload(),
    )

    response = client.post(
        "/api/v1/memory/search",
        json={"query": "healthcare", "limit": 10},
    )

    assert response.status_code == 200
    data = response.json()

    assert data["total_results"] == 1
    assert len(data["memories"]) == 1


def test_search_returns_empty_results(client):
    response = client.post(
        "/api/v1/memory/search",
        json={"query": "quantum physics", "limit": 10},
    )

    assert response.status_code == 200
    assert response.json()["total_results"] == 0


def test_get_memory(client):
    created = client.post(
        "/api/v1/memory/",
        json=make_memory_payload(),
    ).json()

    response = client.get(
        f"/api/v1/memory/{created['memory_id']}"
    )

    assert response.status_code == 200
    assert response.json()["memory_id"] == created["memory_id"]


def test_get_missing_memory_returns_404(client):
    response = client.get("/api/v1/memory/nonexistent")

    assert response.status_code == 404


def test_delete_memory(client):
    created = client.post(
        "/api/v1/memory/",
        json=make_memory_payload(),
    ).json()

    response = client.delete(
        f"/api/v1/memory/{created['memory_id']}"
    )

    assert response.status_code == 200
    assert response.json()["deleted"] is True

    get_response = client.get(
        f"/api/v1/memory/{created['memory_id']}"
    )

    assert get_response.status_code == 404


def test_delete_missing_memory_returns_404(client):
    response = client.delete("/api/v1/memory/nonexistent")

    assert response.status_code == 404


def test_memory_count(client):
    client.post(
        "/api/v1/memory/",
        json=make_memory_payload(),
    )

    response = client.get("/api/v1/memory/stats/count")

    assert response.status_code == 200
    assert response.json()["total_memories"] == 1


def test_duplicate_memory_api_request(client):
    first = client.post(
        "/api/v1/memory/",
        json=make_memory_payload(),
    )
    second = client.post(
        "/api/v1/memory/",
        json=make_memory_payload(),
    )

    assert first.status_code == 201
    assert second.status_code == 201
    assert first.json()["memory_id"] == second.json()["memory_id"]

    count = client.get("/api/v1/memory/stats/count")
    assert count.json()["total_memories"] == 1


def test_invalid_memory_request(client):
    response = client.post(
        "/api/v1/memory/",
        json={
            "topic": "AI",
            "memory_type": "invalid_type",
            "content": "",
        },
    )

    assert response.status_code == 422
