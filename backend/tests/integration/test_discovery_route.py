from fastapi.testclient import TestClient

from backend.app.main import app

from backend.app.api.routes.research import (
    get_discovery_service,
)

from backend.app.schemas.research import (
    AcademicPaper,
)

from backend.app.services.discovery import (
    AcademicDiscoveryService,
)


class FakeAcademicProvider:

    name = "fake_source"

    async def search(self, query, limit):
        return [
            AcademicPaper(
                title="ResearchX test paper",
                source=self.name,
                abstract="Example research abstract.",
                publication_year=2025,
                doi="10.1000/example",
            )
        ]


class FailingProvider:

    name = "offline_source"

    async def search(self, query, limit):
        raise RuntimeError(
            "Simulated failure"
        )


def get_fake_discovery_service():
    return AcademicDiscoveryService(
        providers=[FakeAcademicProvider()]
    )


def get_failing_discovery_service():
    return AcademicDiscoveryService(
        providers=[FailingProvider()]
    )


def test_discovery_endpoint():

    app.dependency_overrides[
        get_discovery_service
    ] = get_fake_discovery_service

    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/v1/research/discover",
                json={
                    "queries": [
                        "RAG research"
                    ],
                    "max_results_per_source": 5,
                },
            )

        assert response.status_code == 200

        data = response.json()

        assert len(data["papers"]) == 1

        assert data["papers"][0]["title"] == (
            "ResearchX test paper"
        )

        assert data["successful_sources"] == [
            "fake_source"
        ]

    finally:
        app.dependency_overrides.pop(
            get_discovery_service,
            None,
        )


def test_discovery_endpoint_rejects_empty_queries():

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/research/discover",
            json={
                "queries": []
            },
        )

    assert response.status_code == 422


def test_discovery_endpoint_all_sources_offline():

    app.dependency_overrides[
        get_discovery_service
    ] = get_failing_discovery_service

    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/v1/research/discover",
                json={
                    "queries": [
                        "AI research"
                    ]
                },
            )

        assert response.status_code == 503

    finally:
        app.dependency_overrides.pop(
            get_discovery_service,
            None,
        )