import asyncio
from collections.abc import Callable

from backend.app.retrieval.pdf_downloader import PDFDownloader
from backend.app.retrieval.pdf_parser import PDFParser
from backend.app.schemas.document import (
    DocumentStatus,
    ProcessedDocument,
)
from backend.app.schemas.research import AcademicPaper


class DocumentProcessingService:
    """
    Converts discovered academic papers into structured,
    page-aware ProcessedDocument objects.

    A failure in one paper must not stop other papers.
    """

    def __init__(
        self,
        downloader: PDFDownloader | None = None,
        parser: PDFParser | None = None,
        max_papers: int = 3,
    ):
        if max_papers < 1:
            raise ValueError("max_papers must be positive.")

        self.downloader = (
            downloader
            if downloader is not None
            else PDFDownloader()
        )

        self.parser = (
            parser
            if parser is not None
            else PDFParser()
        )

        self.max_papers = max_papers

    async def process_paper(
        self,
        paper: AcademicPaper,
    ) -> ProcessedDocument:

        if not paper.pdf_url:
            return ProcessedDocument(
                paper=paper,
                status=DocumentStatus.UNAVAILABLE,
                warnings=["No PDF URL available for this paper."],
            )

        try:
            download = await self.downloader.download(
                paper.pdf_url
            )

            if not download.success:
                error = download.error or "Unknown download error."

                if (
                    "not a valid PDF" in error
                ):
                    status = DocumentStatus.INVALID_PDF
                else:
                    status = DocumentStatus.DOWNLOAD_FAILED

                return ProcessedDocument(
                    paper=paper,
                    status=status,
                    source_url=paper.pdf_url,
                    warnings=[error],
                )

            if download.content is None:
                return ProcessedDocument(
                    paper=paper,
                    status=DocumentStatus.DOWNLOAD_FAILED,
                    source_url=paper.pdf_url,
                    warnings=["Downloader returned no content."],
                )

            # PDF parsing is synchronous and can block the
            # event loop. Run it in a worker thread.
            return await asyncio.to_thread(
                self.parser.parse,
                paper,
                download.content,
                download.source_url,
            )

        except Exception as exc:
            return ProcessedDocument(
                paper=paper,
                status=DocumentStatus.PROCESSING_FAILED,
                source_url=paper.pdf_url,
                warnings=[
                    "Unexpected document processing failure: "
                    f"{type(exc).__name__}"
                ],
            )

    async def process_papers(
        self,
        papers: list[AcademicPaper],
    ) -> list[ProcessedDocument]:

        results: list[ProcessedDocument] = []

        # Sequential processing intentionally limits resource
        # usage during the first Codespaces implementation.
        for index, paper in enumerate(papers):

            if index >= self.max_papers:
                results.append(
                    ProcessedDocument(
                        paper=paper,
                        status=DocumentStatus.UNAVAILABLE,
                        source_url=paper.pdf_url,
                        warnings=[
                            "Paper skipped because the document "
                            "processing limit was reached."
                        ],
                    )
                )
                continue

            result = await self.process_paper(paper)
            results.append(result)

        return results