import httpx
import pytest

try:
    import pymupdf
except ImportError:
    import fitz as pymupdf

from backend.app.retrieval.pdf_downloader import (
    PDFDownloader,
)
from backend.app.retrieval.pdf_parser import PDFParser
from backend.app.schemas.document import (
    DocumentPage,
    DocumentStatus,
)
from backend.app.schemas.research import AcademicPaper
from backend.app.services.document_processing import (
    DocumentProcessingService,
)


# -----------------------------------
# Shared test fixtures
# -----------------------------------

def make_paper(
    title="Example Academic Paper",
    pdf_url="https://arxiv.org/pdf/1234.5678",
):
    return AcademicPaper(
        title=title,
        authors=["Example Author"],
        abstract="Example academic abstract.",
        publication_year=2025,
        source="arxiv",
        url="https://arxiv.org/abs/1234.5678",
        pdf_url=pdf_url,
        arxiv_id="1234.5678",
    )


def make_pdf(texts=None):
    if texts is None:
        texts = [
            "The experiment improved accuracy by 12 percent.",
            "The study identified several important limitations.",
        ]

    pdf = pymupdf.open()

    try:
        for text in texts:
            page = pdf.new_page()

            if text:
                page.insert_text(
                    (72, 72),
                    text,
                    fontsize=11,
                )

        return pdf.tobytes()
    finally:
        pdf.close()


def mock_downloader(handler, max_bytes=15 * 1024 * 1024):
    return PDFDownloader(
        max_bytes=max_bytes,
        transport=httpx.MockTransport(handler),
    )


# -----------------------------------
# Step 3: Downloader tests
# -----------------------------------

@pytest.mark.asyncio
async def test_downloader_accepts_valid_pdf():

    content = make_pdf()

    downloader = mock_downloader(
        lambda request: httpx.Response(
            200,
            content=content,
            headers={"content-type": "application/pdf"},
        )
    )

    result = await downloader.download(
        "https://arxiv.org/pdf/1234.5678"
    )

    assert result.success is True
    assert result.content == content


@pytest.mark.asyncio
async def test_downloader_rejects_http():

    downloader = mock_downloader(
        lambda request: httpx.Response(
            200,
            content=make_pdf(),
        )
    )

    result = await downloader.download(
        "http://arxiv.org/pdf/1234.5678"
    )

    assert result.success is False
    assert "HTTPS" in result.error


@pytest.mark.asyncio
async def test_downloader_rejects_untrusted_host():

    downloader = mock_downloader(
        lambda request: httpx.Response(
            200,
            content=make_pdf(),
        )
    )

    result = await downloader.download(
        "https://example.com/paper.pdf"
    )

    assert result.success is False
    assert "Untrusted" in result.error


@pytest.mark.asyncio
async def test_downloader_rejects_localhost():

    downloader = mock_downloader(
        lambda request: httpx.Response(
            200,
            content=make_pdf(),
        )
    )

    result = await downloader.download(
        "https://127.0.0.1/paper.pdf"
    )

    assert result.success is False


@pytest.mark.asyncio
async def test_downloader_rejects_redirect():

    downloader = mock_downloader(
        lambda request: httpx.Response(
            302,
            headers={
                "location": "https://example.com/paper.pdf"
            },
        )
    )

    result = await downloader.download(
        "https://arxiv.org/pdf/1234.5678"
    )

    assert result.success is False
    assert "redirect" in result.error.lower()


@pytest.mark.asyncio
async def test_downloader_rejects_html():

    downloader = mock_downloader(
        lambda request: httpx.Response(
            200,
            content=b"<html>Not a PDF</html>",
        )
    )

    result = await downloader.download(
        "https://arxiv.org/pdf/1234.5678"
    )

    assert result.success is False
    assert "PDF" in result.error


@pytest.mark.asyncio
async def test_downloader_rejects_large_pdf():

    content = make_pdf()

    downloader = mock_downloader(
        lambda request: httpx.Response(
            200,
            content=content,
        ),
        max_bytes=100,
    )

    result = await downloader.download(
        "https://arxiv.org/pdf/1234.5678"
    )

    assert result.success is False
    assert "size" in result.error.lower()


@pytest.mark.asyncio
async def test_downloader_handles_http_failure():

    downloader = mock_downloader(
        lambda request: httpx.Response(404)
    )

    result = await downloader.download(
        "https://arxiv.org/pdf/1234.5678"
    )

    assert result.success is False
    assert "404" in result.error


@pytest.mark.asyncio
async def test_downloader_handles_timeout():

    def handler(request):
        raise httpx.ReadTimeout("Simulated timeout")

    downloader = mock_downloader(handler)

    result = await downloader.download(
        "https://arxiv.org/pdf/1234.5678"
    )

    assert result.success is False
    assert "timed out" in result.error


@pytest.mark.asyncio
async def test_downloader_handles_missing_url():

    downloader = mock_downloader(
        lambda request: httpx.Response(200)
    )

    result = await downloader.download(None)

    assert result.success is False
    assert result.content is None


# -----------------------------------
# Step 4: PDF parser tests
# -----------------------------------

def test_parser_extracts_page_text():

    parser = PDFParser()

    result = parser.parse(
        make_paper(),
        make_pdf(),
    )

    assert result.status == DocumentStatus.SUCCESS
    assert result.total_pages == 2
    assert len(result.pages) == 2
    assert "accuracy" in result.pages[0].text
    assert "limitations" in result.pages[1].text


def test_parser_preserves_page_numbers():

    parser = PDFParser()

    result = parser.parse(
        make_paper(),
        make_pdf(["First page", "Second page", "Third page"]),
    )

    assert [p.page_number for p in result.pages] == [
        1, 2, 3
    ]


def test_parser_rejects_invalid_pdf():

    parser = PDFParser()

    result = parser.parse(
        make_paper(),
        b"not a PDF",
    )

    assert result.status == DocumentStatus.INVALID_PDF


def test_parser_handles_corrupted_pdf():

    parser = PDFParser()

    result = parser.parse(
        make_paper(),
        b"%PDF-1.7 corrupted content",
    )

    assert result.status == DocumentStatus.PROCESSING_FAILED


def test_parser_handles_empty_text():

    parser = PDFParser()

    result = parser.parse(
        make_paper(),
        make_pdf([""]),
    )

    assert result.status == DocumentStatus.EMPTY
    assert len(result.chunks) == 0


def test_parser_respects_page_limit():

    parser = PDFParser(max_pages=2)

    result = parser.parse(
        make_paper(),
        make_pdf(["Page one", "Page two", "Page three"]),
    )

    assert result.status == DocumentStatus.SUCCESS
    assert result.total_pages == 3
    assert len(result.pages) == 2
    assert any("first 2 pages" in w for w in result.warnings)


def test_chunking_respects_maximum_size():

    parser = PDFParser(
        chunk_size=100,
        chunk_overlap=20,
        max_chunks=10,
    )

    page = DocumentPage(
        page_number=1,
        text="A" * 250,
    )

    chunks = parser.create_chunks([page])

    assert len(chunks) == 3
    assert all(len(c.text) <= 100 for c in chunks)


def test_chunking_preserves_overlap():

    parser = PDFParser(
        chunk_size=100,
        chunk_overlap=20,
        max_chunks=10,
    )

    page = DocumentPage(
        page_number=1,
        text="".join(
            chr(65 + (i % 26)) for i in range(250)
        ),
    )

    chunks = parser.create_chunks([page])

    assert chunks[0].text[-20:] == chunks[1].text[:20]


def test_chunking_respects_maximum_chunks():

    parser = PDFParser(
        chunk_size=100,
        chunk_overlap=20,
        max_chunks=3,
    )

    page = DocumentPage(
        page_number=1,
        text="A" * 1000,
    )

    chunks = parser.create_chunks([page])

    assert len(chunks) == 3


def test_chunking_is_deterministic():

    parser = PDFParser()

    page = DocumentPage(
        page_number=2,
        text="Academic evidence. " * 100,
    )

    first = parser.create_chunks([page])
    second = parser.create_chunks([page])

    assert first == second


def test_chunks_preserve_original_page():

    parser = PDFParser()

    result = parser.parse(
        make_paper(),
        make_pdf(),
    )

    assert result.chunks[0].page_number == 1
    assert result.chunks[1].page_number == 2


def test_chunk_character_count_is_correct():

    parser = PDFParser()

    result = parser.parse(
        make_paper(),
        make_pdf(),
    )

    for chunk in result.chunks:
        assert chunk.character_count == len(chunk.text)


def test_parser_preserves_source_url():

    parser = PDFParser()

    url = "https://arxiv.org/pdf/1234.5678"

    result = parser.parse(
        make_paper(),
        make_pdf(),
        url,
    )

    assert result.source_url == url


# -----------------------------------
# Step 5: Document service tests
# -----------------------------------

@pytest.mark.asyncio
async def test_service_processes_valid_paper():

    content = make_pdf()

    downloader = mock_downloader(
        lambda request: httpx.Response(
            200,
            content=content,
        )
    )

    service = DocumentProcessingService(
        downloader=downloader,
    )

    result = await service.process_paper(make_paper())

    assert result.status == DocumentStatus.SUCCESS
    assert result.paper.title == "Example Academic Paper"
    assert len(result.pages) == 2
    assert len(result.chunks) == 2


@pytest.mark.asyncio
async def test_service_handles_missing_pdf_url():

    service = DocumentProcessingService()

    result = await service.process_paper(
        make_paper(pdf_url=None)
    )

    assert result.status == DocumentStatus.UNAVAILABLE
    assert result.chunks == []


@pytest.mark.asyncio
async def test_service_handles_download_failure():

    downloader = mock_downloader(
        lambda request: httpx.Response(404)
    )

    service = DocumentProcessingService(
        downloader=downloader,
    )

    result = await service.process_paper(make_paper())

    assert result.status == DocumentStatus.DOWNLOAD_FAILED


@pytest.mark.asyncio
async def test_service_handles_invalid_pdf():

    downloader = mock_downloader(
        lambda request: httpx.Response(
            200,
            content=b"HTML instead of PDF",
        )
    )

    service = DocumentProcessingService(
        downloader=downloader,
    )

    result = await service.process_paper(make_paper())

    assert result.status == DocumentStatus.INVALID_PDF


@pytest.mark.asyncio
async def test_service_isolates_paper_failures():

    def handler(request):

        if "1234.5678" in str(request.url):
            return httpx.Response(404)

        return httpx.Response(
            200,
            content=make_pdf(),
        )

    downloader = mock_downloader(handler)

    service = DocumentProcessingService(
        downloader=downloader,
    )

    papers = [
        make_paper(title="Failed paper"),
        make_paper(
            title="Successful paper",
            pdf_url="https://arxiv.org/pdf/9999.9999",
        ),
    ]

    results = await service.process_papers(papers)

    assert len(results) == 2

    assert (
        results[0].status
        == DocumentStatus.DOWNLOAD_FAILED
    )

    assert results[1].status == DocumentStatus.SUCCESS


@pytest.mark.asyncio
async def test_service_respects_paper_limit():

    downloader = mock_downloader(
        lambda request: httpx.Response(
            200,
            content=make_pdf(),
        )
    )

    service = DocumentProcessingService(
        downloader=downloader,
        max_papers=1,
    )

    papers = [
        make_paper(title="Paper one"),
        make_paper(title="Paper two"),
    ]

    results = await service.process_papers(papers)

    assert len(results) == 2
    assert results[0].status == DocumentStatus.SUCCESS
    assert results[1].status == DocumentStatus.UNAVAILABLE
    assert any(
        "limit" in warning
        for warning in results[1].warnings
    )


@pytest.mark.asyncio
async def test_service_handles_empty_paper_list():

    service = DocumentProcessingService()

    results = await service.process_papers([])

    assert results == []


@pytest.mark.asyncio
async def test_service_handles_unexpected_downloader_error():

    class BrokenDownloader:

        async def download(self, url):
            raise RuntimeError("Unexpected test error")

    service = DocumentProcessingService(
        downloader=BrokenDownloader(),
    )

    result = await service.process_paper(make_paper())

    assert result.status == DocumentStatus.PROCESSING_FAILED


@pytest.mark.asyncio
async def test_service_handles_unexpected_parser_error():

    class BrokenParser:

        def parse(self, paper, content, source_url):
            raise RuntimeError("Unexpected parser error")

    downloader = mock_downloader(
        lambda request: httpx.Response(
            200,
            content=make_pdf(),
        )
    )

    service = DocumentProcessingService(
        downloader=downloader,
        parser=BrokenParser(),
    )

    result = await service.process_paper(make_paper())

    assert result.status == DocumentStatus.PROCESSING_FAILED