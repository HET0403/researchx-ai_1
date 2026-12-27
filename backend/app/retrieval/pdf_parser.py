import hashlib
import re

try:
    import pymupdf
except ImportError:
    import fitz as pymupdf

from backend.app.schemas.document import (
    DocumentChunk,
    DocumentPage,
    DocumentStatus,
    ProcessedDocument,
)
from backend.app.schemas.research import AcademicPaper


class PDFParser:
    """
    Extracts page-level text from academic PDFs and creates
    deterministic, bounded chunks.
    """

    def __init__(
        self,
        max_pages: int = 20,
        chunk_size: int = 3000,
        chunk_overlap: int = 300,
        max_chunks: int = 5,
    ):
        if max_pages < 1:
            raise ValueError("max_pages must be positive.")

        if chunk_size < 1:
            raise ValueError("chunk_size must be positive.")

        if not 0 <= chunk_overlap < chunk_size:
            raise ValueError(
                "chunk_overlap must be smaller than chunk_size."
            )

        if max_chunks < 1:
            raise ValueError("max_chunks must be positive.")

        self.max_pages = max_pages
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.max_chunks = max_chunks

    @staticmethod
    def _clean_text(text: str) -> str:
        # Preserve paragraph boundaries while normalizing whitespace.
        lines = [
            re.sub(r"[ \t]+", " ", line).strip()
            for line in text.splitlines()
        ]

        cleaned = "\n".join(lines)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

        return cleaned.strip()

    def create_chunks(
        self,
        pages: list[DocumentPage],
    ) -> list[DocumentChunk]:

        chunks: list[DocumentChunk] = []

        for page in pages:
            text = page.text
            start = 0
            index = 0

            while start < len(text):

                if len(chunks) >= self.max_chunks:
                    return chunks

                end = min(start + self.chunk_size, len(text))

                # Prefer a paragraph or sentence boundary,
                # without creating excessively short chunks.
                if end < len(text):
                    lower_bound = start + self.chunk_size // 2

                    paragraph_end = text.rfind(
                        "\n\n", lower_bound, end
                    )

                    sentence_end = text.rfind(
                        ". ", lower_bound, end
                    )

                    if paragraph_end != -1:
                        end = paragraph_end + 2
                    elif sentence_end != -1:
                        end = sentence_end + 2

                chunk_text = text[start:end].strip()

                if chunk_text:
                    index += 1

                    digest = hashlib.sha256(
                        (
                            f"{page.page_number}:{index}:"
                            f"{chunk_text}"
                        ).encode("utf-8")
                    ).hexdigest()[:12]

                    chunks.append(
                        DocumentChunk(
                            chunk_id=(
                                f"p{page.page_number}-"
                                f"c{index}-{digest}"
                            ),
                            page_number=page.page_number,
                            text=chunk_text,
                            character_count=len(chunk_text),
                        )
                    )

                if end >= len(text):
                    break

                next_start = end - self.chunk_overlap

                # Guarantee forward progress even when a preferred
                # boundary creates a short chunk.
                start = max(start + 1, next_start)

        return chunks

    def parse(
        self,
        paper: AcademicPaper,
        content: bytes,
        source_url: str | None = None,
    ) -> ProcessedDocument:

        if not content or not content.lstrip().startswith(b"%PDF-"):
            return ProcessedDocument(
                paper=paper,
                status=DocumentStatus.INVALID_PDF,
                source_url=source_url,
                warnings=["Invalid PDF signature."],
            )

        try:
            with pymupdf.open(
                stream=content,
                filetype="pdf",
            ) as pdf:

                if pdf.is_encrypted:
                    return ProcessedDocument(
                        paper=paper,
                        status=DocumentStatus.INVALID_PDF,
                        source_url=source_url,
                        warnings=["Encrypted PDF is not supported."],
                    )

                total_pages = len(pdf)

                if total_pages == 0:
                    return ProcessedDocument(
                        paper=paper,
                        status=DocumentStatus.EMPTY,
                        source_url=source_url,
                        warnings=["PDF contains no pages."],
                    )

                pages: list[DocumentPage] = []

                for index in range(
                    min(total_pages, self.max_pages)
                ):
                    raw_text = pdf[index].get_text(
                        "text",
                        sort=True,
                    )

                    text = self._clean_text(raw_text)

                    if text:
                        pages.append(
                            DocumentPage(
                                page_number=index + 1,
                                text=text,
                            )
                        )

            if not pages:
                return ProcessedDocument(
                    paper=paper,
                    status=DocumentStatus.EMPTY,
                    source_url=source_url,
                    total_pages=total_pages,
                    warnings=[
                        "No extractable text found. "
                        "Scanned PDFs may require OCR."
                    ],
                )

            chunks = self.create_chunks(pages)

            warnings: list[str] = []

            if total_pages > self.max_pages:
                warnings.append(
                    f"PDF limited to the first "
                    f"{self.max_pages} pages."
                )

            covered_pages = {
                chunk.page_number for chunk in chunks
            }

            if (
                len(chunks) == self.max_chunks
                and (
                    len(covered_pages) < len(pages)
                    or chunks[-1].text
                    not in pages[-1].text[-self.chunk_size:]
                )
            ):
                warnings.append(
                    f"Chunk limit of {self.max_chunks} reached; "
                    "some document text may be omitted."
                )

            return ProcessedDocument(
                paper=paper,
                status=DocumentStatus.SUCCESS,
                source_url=source_url,
                total_pages=total_pages,
                pages=pages,
                chunks=chunks,
                warnings=warnings,
            )

        except Exception as exc:
            return ProcessedDocument(
                paper=paper,
                status=DocumentStatus.PROCESSING_FAILED,
                source_url=source_url,
                warnings=[
                    f"PDF parsing failed: {type(exc).__name__}"
                ],
            )