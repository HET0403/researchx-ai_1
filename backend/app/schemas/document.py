from enum import Enum

from pydantic import BaseModel, Field, field_validator

from backend.app.schemas.research import AcademicPaper


class DocumentStatus(str, Enum):
    SUCCESS = "success"
    UNAVAILABLE = "unavailable"
    DOWNLOAD_FAILED = "download_failed"
    INVALID_PDF = "invalid_pdf"
    EMPTY = "empty"
    PROCESSING_FAILED = "processing_failed"


class DocumentPage(BaseModel):
    """Text extracted from one physical PDF page."""

    page_number: int = Field(ge=1)

    text: str = Field(
        min_length=1,
    )

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError(
                "Document page text cannot be empty."
            )

        return value


class DocumentChunk(BaseModel):
    """A bounded, traceable text segment."""

    chunk_id: str = Field(
        min_length=1,
    )

    page_number: int = Field(
        ge=1,
    )

    text: str = Field(
        min_length=1,
    )

    character_count: int = Field(
        ge=1,
    )

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError(
                "Document chunk text cannot be empty."
            )

        return value


class ProcessedDocument(BaseModel):
    """Result of retrieving and processing a paper."""

    paper: AcademicPaper

    status: DocumentStatus

    source_url: str | None = None

    total_pages: int = Field(
        default=0,
        ge=0,
    )

    pages: list[DocumentPage] = Field(
        default_factory=list,
    )

    chunks: list[DocumentChunk] = Field(
        default_factory=list,
    )

    warnings: list[str] = Field(
        default_factory=list,
    )