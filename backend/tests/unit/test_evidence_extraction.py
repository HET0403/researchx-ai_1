
import json

import pytest

from backend.app.providers.llm.base import LLMProvider
from backend.app.schemas.document import (
    DocumentChunk,
    DocumentPage,
    DocumentStatus,
    ProcessedDocument,
)
from backend.app.schemas.evidence import (
    EvidenceExtractionRequest,
    EvidenceStatus,
)
from backend.app.schemas.research import AcademicPaper
from backend.app.services.evidence_extraction import (
    EvidenceExtractionService,
)


class FakeLLMProvider:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    async def generate(
        self,
        prompt: str,
        system_instruction: str | None = None,
    ) -> str:
        self.calls += 1

        response = self.responses.pop(0)

        if isinstance(response, Exception):
            raise response

        return response


def make_document():
    paper = AcademicPaper(
        title="Example Research Paper",
        authors=["Test Author"],
        abstract="An example abstract.",
        publication_year=2025,
        source="arxiv",
        url="https://arxiv.org/abs/1234.5678",
        pdf_url="https://arxiv.org/pdf/1234.5678",
        arxiv_id="1234.5678",
    )

    text = (
        "The proposed method improved classification "
        "accuracy by 12 percent on the test dataset."
    )

    chunk = DocumentChunk(
        chunk_id="p1-c1-example",
        page_number=1,
        text=text,
        character_count=len(text),
    )

    return ProcessedDocument(
        paper=paper,
        status=DocumentStatus.SUCCESS,
        source_url=paper.pdf_url,
        total_pages=1,
        pages=[
            DocumentPage(
                page_number=1,
                text=text,
            )
        ],
        chunks=[chunk],
    )


def make_request():
    return EvidenceExtractionRequest(
        topic="Improving machine learning accuracy",
        papers=[make_document()],
    )


@pytest.mark.asyncio
async def test_extracts_and_validates_evidence():
    provider = FakeLLMProvider([
        json.dumps({
            "evidence": [
                {
                    "claim": (
                        "The proposed method improved "
                        "classification accuracy."
                    ),
                    "supporting_text": (
                        "The proposed method improved classification "
                        "accuracy by 12 percent on the test dataset."
                    ),
                    "evidence_type": "experimental_finding",
                }
            ]
        })
    ])

    service = EvidenceExtractionService(provider)

    result = await service.extract(make_request())

    assert result.total_evidence == 1
    assert result.total_papers == 1

    paper_result = result.paper_results[0]

    assert paper_result.status == EvidenceStatus.EXTRACTED
    assert paper_result.evidence[0].page_number == 1
    assert (
        paper_result.evidence[0].verification_status
        == "quote_validated"
    )


@pytest.mark.asyncio
async def test_rejects_fabricated_supporting_quote():
    provider = FakeLLMProvider([
        json.dumps({
            "evidence": [
                {
                    "claim": "A fabricated claim.",
                    "supporting_text": (
                        "This quotation does not exist in the paper."
                    ),
                    "evidence_type": "other",
                }
            ]
        })
    ])

    service = EvidenceExtractionService(provider)

    result = await service.extract(make_request())

    assert result.total_evidence == 0
    assert (
        result.paper_results[0].status
        == EvidenceStatus.NO_EVIDENCE
    )


@pytest.mark.asyncio
async def test_handles_empty_evidence():
    provider = FakeLLMProvider([
        json.dumps({"evidence": []})
    ])

    service = EvidenceExtractionService(provider)

    result = await service.extract(make_request())

    assert result.total_evidence == 0
    assert (
        result.paper_results[0].status
        == EvidenceStatus.NO_EVIDENCE
    )


@pytest.mark.asyncio
async def test_handles_invalid_json():
    provider = FakeLLMProvider([
        "This is not JSON"
    ])

    service = EvidenceExtractionService(provider)

    result = await service.extract(make_request())

    assert result.total_evidence == 0
    assert (
        result.paper_results[0].status
        == EvidenceStatus.FAILED
    )


@pytest.mark.asyncio
async def test_handles_llm_failure():
    provider = FakeLLMProvider([
        RuntimeError("Provider unavailable")
    ])

    service = EvidenceExtractionService(provider)

    result = await service.extract(make_request())

    assert result.total_evidence == 0
    assert (
        result.paper_results[0].status
        == EvidenceStatus.FAILED
    )
    assert result.warnings


@pytest.mark.asyncio
async def test_skips_unprocessed_document():
    document = make_document()
    document.status = DocumentStatus.DOWNLOAD_FAILED

    provider = FakeLLMProvider([])

    service = EvidenceExtractionService(provider)

    request = EvidenceExtractionRequest(
        topic="Example research topic",
        papers=[document],
    )

    result = await service.extract(request)

    assert (
        result.paper_results[0].status
        == EvidenceStatus.SKIPPED
    )
    assert provider.calls == 0


@pytest.mark.asyncio
async def test_handles_markdown_json_response():
    provider = FakeLLMProvider([
        """```json
        {"evidence": []}
        ```"""
    ])

    service = EvidenceExtractionService(provider)

    result = await service.extract(make_request())

    assert result.total_evidence == 0
    assert (
        result.paper_results[0].status
        == EvidenceStatus.NO_EVIDENCE
    )


@pytest.mark.asyncio
async def test_quote_validation_ignores_whitespace_differences():
    provider = FakeLLMProvider([
        json.dumps({
            "evidence": [
                {
                    "claim": "The method improved accuracy.",
                    "supporting_text": (
                        "The proposed method improved   classification "
                        "accuracy by 12 percent on the test dataset."
                    ),
                    "evidence_type": "experimental_finding",
                }
            ]
        })
    ])

    service = EvidenceExtractionService(provider)

    result = await service.extract(make_request())

    assert result.total_evidence == 1
