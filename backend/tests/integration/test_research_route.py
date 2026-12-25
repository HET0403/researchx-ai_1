
import json

from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.api.dependencies import get_llm_provider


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
