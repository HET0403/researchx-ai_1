import pytest
from fastapi.testclient import TestClient

from backend.app.main import app


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def make_report_payload():
    return {
        "topic": "Artificial Intelligence in Healthcare"
    }


def test_generate_report_api(client):
    response = client.post(
        "/api/v1/reports/generate",
        json=make_report_payload(),
    )

    assert response.status_code == 200

    data = response.json()
    assert data["topic"] == "Artificial Intelligence in Healthcare"
    assert data["title"].startswith("Research Report:")
    assert "executive_summary" in data
    assert "statistics" in data
    assert "sections" in data
    assert "citations" in data


def test_export_markdown_api(client):
    response = client.post(
        "/api/v1/reports/export/markdown",
        json=make_report_payload(),
    )

    assert response.status_code == 200
    assert "text/markdown" in response.headers["content-type"]
    assert "attachment" in response.headers["content-disposition"]
    assert response.headers["content-disposition"].endswith(
        'filename="researchx-report.md"'
    )
    assert b"# Research Report:" in response.content


def test_export_pdf_api(client):
    response = client.post(
        "/api/v1/reports/export/pdf",
        json=make_report_payload(),
    )

    assert response.status_code == 200
    assert "application/pdf" in response.headers["content-type"]
    assert "attachment" in response.headers["content-disposition"]
    assert response.headers["content-disposition"].endswith(
        'filename="researchx-report.pdf"'
    )
    assert response.content.startswith(b"%PDF-")
    assert len(response.content) > 500


def test_generate_report_invalid_request(client):
    response = client.post(
        "/api/v1/reports/generate",
        json={},
    )

    assert response.status_code == 422
    