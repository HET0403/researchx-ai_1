from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.api.dependencies import get_llm_provider


class FakeLLMProvider:
    async def generate(
        self,
        prompt: str,
        system_instruction: str | None = None
    ) -> str:
        return f"ResearchX test response: {prompt}"


def get_fake_provider():
    return FakeLLMProvider()


def test_generate_response():
    app.dependency_overrides[get_llm_provider] = get_fake_provider

    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/v1/llm/generate",
                json={
                    "prompt": "Explain artificial intelligence",
                    "system_instruction": "Be concise"
                }
            )

        assert response.status_code == 200

        data = response.json()

        assert data["success"] is True
        assert "ResearchX test response" in data["response"]

    finally:
        app.dependency_overrides.clear()


def test_empty_prompt():
    app.dependency_overrides[get_llm_provider] = get_fake_provider

    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/v1/llm/generate",
                json={
                    "prompt": "",
                    "system_instruction": "Be concise"
                }
            )

        assert response.status_code == 422

    finally:
        app.dependency_overrides.clear()