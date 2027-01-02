
import json

from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.api.dependencies import get_llm_provider
from backend.app.schemas.research import DiscoveryResult
import backend.app.api.routes.research as research_routes


VALID_PLAN = {
    "topic": "Compare RAG and GraphRAG",
    "objectives": [
        "Understand RAG",
        "Understand GraphRAG",
        "Compare their capabilities",
    ],
    "search_queries": [
        "RAG research",
        "GraphRAG research",
        "RAG GraphRAG comparison",
    ],
    "evidence_requirements": [
        "Academic papers",
        "Benchmark results",
        "Experimental evidence",
    ],
    "evaluation_criteria": [
        "Accuracy",
        "Efficiency",
        "Scalability",
    ],
}


class FakeLLMProvider:
    async def generate(self, prompt, system_instruction=None):
        return json.dumps(VALID_PLAN)


def get_fake_provider():
    return FakeLLMProvider()


def create_fake_research_state(topic):
    discovery_result = DiscoveryResult(
        queries=[],
        papers=[],
        successful_sources=["arxiv"],
        failed_sources=[],
        warnings=[],
    )

    return {
        "topic": topic,
        "current_agent": "report",
        "research_plan": None,
        "discovery_result": discovery_result,
        "document_results": [],
        "evidence_result": None,
        "verification_result": None,
        "contradiction_result": None,
        "credibility_result": None,
        "knowledge_gap_result": None,
        "errors": [],
    }


async def fake_research_workflow(
    topic,
    provider,
    discovery_service,
    document_service,
):
    return create_fake_research_state(topic)


def configure_fake_dependencies(monkeypatch):
    app.dependency_overrides[get_llm_provider] = get_fake_provider

    app.dependency_overrides[
        research_routes.get_discovery_service
    ] = lambda: None

    app.dependency_overrides[
        research_routes.get_document_processing_service
    ] = lambda: None

    monkeypatch.setattr(
        research_routes,
        "run_full_research_workflow",
        fake_research_workflow,
    )


def test_create_research_plan():
    app.dependency_overrides[get_llm_provider] = get_fake_provider

    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/v1/research/plan",
                json={"topic": "Compare RAG and GraphRAG"},
            )

        assert response.status_code == 200
        assert response.json()["topic"] == "Compare RAG and GraphRAG"

    finally:
        app.dependency_overrides.clear()


def test_reject_invalid_research_topic():
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/research/plan",
            json={"topic": "AI"},
        )

    assert response.status_code == 422


def test_start_research_without_report(monkeypatch):
    configure_fake_dependencies(monkeypatch)

    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/v1/research/start",
                json={"topic": "Compare RAG and GraphRAG"},
            )

        assert response.status_code == 200

        data = response.json()

        assert data["topic"] == "Compare RAG and GraphRAG"
        assert data["discovery_result"]["successful_sources"] == ["arxiv"]
        assert "report" not in data

    finally:
        app.dependency_overrides.clear()


def test_start_research_with_generated_report(monkeypatch):
    configure_fake_dependencies(monkeypatch)

    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/v1/research/start?include_report=true",
                json={"topic": "Compare RAG and GraphRAG"},
            )

        assert response.status_code == 200

        data = response.json()

        assert data["topic"] == "Compare RAG and GraphRAG"
        assert "report" in data
        assert data["report"]["topic"] == "Compare RAG and GraphRAG"
        assert isinstance(data["report"]["sections"], list)
        assert isinstance(data["report"]["citations"], list)
        assert "statistics" in data["report"]

    finally:
        app.dependency_overrides.clear()
