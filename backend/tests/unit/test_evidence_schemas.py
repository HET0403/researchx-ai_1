import pytest

from pydantic import ValidationError

from backend.app.schemas.document import (
    DocumentChunk,
    DocumentPage,
    DocumentStatus,
    ProcessedDocument,
)

from backend.app.schemas.evidence import (
    EvidenceExtractionRequest,
    EvidenceExtractionResult,
    EvidenceItem,
    EvidenceStatus,
    EvidenceType,
    PaperEvidenceResult,
)

from backend.app.schemas.research import AcademicPaper


def create_paper() -> AcademicPaper:
    return AcademicPaper(
        title="Example Academic Paper",
        authors=["Research Author"],
        abstract="An example research abstract.",
        publication_year=2025,
        source="arxiv",
        url="https://arxiv.org/abs/1234.56789",
        pdf_url="https://arxiv.org/pdf/1234.56789",
        arxiv_id="1234.56789",
    )


def test_document_page_creation():
    page = DocumentPage(
        page_number=1,
        text="Example research page content.",
    )

    assert page.page_number == 1
    assert page.text == "Example research page content."


def test_document_page_rejects_empty_text():
    with pytest.raises(ValidationError):
        DocumentPage(
            page_number=1,
            text="   ",
        )


def test_document_page_rejects_invalid_page_number():
    with pytest.raises(ValidationError):
        DocumentPage(
            page_number=0,
            text="Valid text.",
        )


def test_document_chunk_creation():
    chunk = DocumentChunk(
        chunk_id="page-1-chunk-1",
        page_number=1,
        text="Example chunk.",
        character_count=14,
    )

    assert chunk.chunk_id == "page-1-chunk-1"
    assert chunk.character_count == len(chunk.text)


def test_processed_document_creation():
    paper = create_paper()

    document = ProcessedDocument(
        paper=paper,
        status=DocumentStatus.SUCCESS,
        source_url=paper.pdf_url,
        total_pages=1,
        pages=[
            DocumentPage(
                page_number=1,
                text="Example research content.",
            )
        ],
    )

    assert document.status == DocumentStatus.SUCCESS
    assert document.total_pages == 1
    assert document.paper.title == paper.title


def test_unavailable_document_can_be_represented():
    document = ProcessedDocument(
        paper=create_paper(),
        status=DocumentStatus.UNAVAILABLE,
        warnings=["No accessible PDF URL."],
    )

    assert document.status == DocumentStatus.UNAVAILABLE
    assert document.pages == []
    assert len(document.warnings) == 1


def test_evidence_item_creation():
    evidence = EvidenceItem(
        claim="The proposed approach improved retrieval.",
        supporting_text="Retrieval accuracy improved.",
        evidence_type=EvidenceType.EXPERIMENTAL_FINDING,
        paper_title="Example Academic Paper",
        source_url="https://example.org/paper.pdf",
        page_number=2,
        chunk_id="page-2-chunk-1",
    )

    assert evidence.page_number == 2
    assert evidence.verification_status == "not_verified"
    assert evidence.evidence_type == EvidenceType.EXPERIMENTAL_FINDING


def test_evidence_rejects_empty_supporting_text():
    with pytest.raises(ValidationError):
        EvidenceItem(
            claim="A research claim.",
            supporting_text="   ",
            evidence_type=EvidenceType.OTHER,
            paper_title="Example Paper",
            page_number=1,
            chunk_id="page-1-chunk-1",
        )


def test_evidence_rejects_invalid_page_number():
    with pytest.raises(ValidationError):
        EvidenceItem(
            claim="A research claim.",
            supporting_text="Supporting text.",
            evidence_type=EvidenceType.OTHER,
            paper_title="Example Paper",
            page_number=0,
            chunk_id="page-1-chunk-1",
        )


def test_paper_evidence_result_defaults():
    result = PaperEvidenceResult(
        paper_title="Example Paper",
        status=EvidenceStatus.NO_EVIDENCE,
    )

    assert result.evidence == []
    assert result.processed_chunks == 0


def test_evidence_extraction_request_creation():
    request = EvidenceExtractionRequest(
        topic="Compare RAG and GraphRAG",
        papers=[],
    )

    assert request.topic == "Compare RAG and GraphRAG"
    assert request.papers == []


def test_evidence_extraction_result_creation():
    result = EvidenceExtractionResult(
        topic="Compare RAG and GraphRAG",
        total_papers=1,
        total_evidence=0,
        paper_results=[
            PaperEvidenceResult(
                paper_title="Example Paper",
                status=EvidenceStatus.NO_EVIDENCE,
            )
        ],
    )

    assert result.total_papers == 1
    assert result.total_evidence == 0
    assert len(result.paper_results) == 1


def test_evidence_enums_have_expected_values():
    assert DocumentStatus.SUCCESS.value == "success"
    assert EvidenceStatus.EXTRACTED.value == "extracted"
    assert EvidenceType.LIMITATION.value == "limitation"