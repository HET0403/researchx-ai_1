import json

import pytest

from backend.app.schemas.document import (
    DocumentChunk,
    DocumentStatus,
    ProcessedDocument,
)
from backend.app.schemas.evidence import (
    EvidenceItem,
    EvidenceType,
)
from backend.app.schemas.research import AcademicPaper
from backend.app.schemas.verification import (
    VerificationMethod,
    VerificationRequest,
    VerificationStatus,
)
from backend.app.services.claim_verification import (
    ClaimVerificationService,
)


class FakeLLMProvider:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = 0

    async def generate(
        self,
        prompt: str,
        system_instruction: str | None = None,
    ) -> str:
        self.calls += 1

        if self.error:
            raise self.error

        return self.response


def make_response(
    status="supported",
    confidence=0.9,
    reasoning="The source supports the claim.",
    limitations=None,
):
    return json.dumps({
        "status": status,
        "confidence": confidence,
        "reasoning": reasoning,
        "limitations": limitations or [],
    })


def make_paper():
    return AcademicPaper(
        title="Sample Research Paper",
        authors=["Test Author"],
        abstract="A sample academic research paper.",
        publication_year=2025,
        source="arxiv",
        url="https://arxiv.org/abs/1234.5678",
        pdf_url="https://arxiv.org/pdf/1234.5678",
        doi=None,
        arxiv_id="1234.5678",
        citation_count=10,
    )


def make_document(
    text="The model improved accuracy by 10 percent.",
):
    return ProcessedDocument(
        paper=make_paper(),
        status=DocumentStatus.SUCCESS,
        source_url="https://arxiv.org/pdf/1234.5678",
        total_pages=1,
        chunks=[
            DocumentChunk(
                chunk_id="chunk_001",
                page_number=1,
                text=text,
                character_count=len(text),
            )
        ],
    )


def make_evidence(
    claim="The model improved accuracy.",
    quote="The model improved accuracy by 10 percent.",
    chunk_id="chunk_001",
):
    return EvidenceItem(
        claim=claim,
        supporting_text=quote,
        evidence_type=EvidenceType.EMPIRICAL_RESULT,
        paper_title="Sample Research Paper",
        source_url="https://arxiv.org/pdf/1234.5678",
        doi=None,
        arxiv_id="1234.5678",
        page_number=1,
        chunk_id=chunk_id,
        verification_status="quote_validated",
    )


def make_request(
    evidence=None,
    documents=None,
):
    return VerificationRequest(
        topic="Artificial intelligence research",
        evidence=evidence if evidence is not None else [
            make_evidence()
        ],
        documents=documents if documents is not None else [
            make_document()
        ],
    )


@pytest.mark.asyncio
async def test_supported_claim():
    provider = FakeLLMProvider(
        make_response("supported")
    )
    service = ClaimVerificationService(provider)

    result = await service.verify(make_request())

    assert result.total_claims == 1
    assert result.supported_claims == 1
    assert provider.calls == 1

    claim = result.paper_results[0].verified_claims[0]

    assert claim.status == VerificationStatus.SUPPORTED
    assert claim.method == VerificationMethod.LLM_ANALYSIS


@pytest.mark.asyncio
async def test_partially_supported_claim():
    provider = FakeLLMProvider(
        make_response("partially_supported")
    )
    service = ClaimVerificationService(provider)

    result = await service.verify(make_request())

    assert result.partially_supported_claims == 1


@pytest.mark.asyncio
async def test_contradicted_claim():
    provider = FakeLLMProvider(
        make_response("contradicted")
    )
    service = ClaimVerificationService(provider)

    result = await service.verify(make_request())

    assert result.contradicted_claims == 1


@pytest.mark.asyncio
async def test_insufficient_evidence():
    provider = FakeLLMProvider(
        make_response("insufficient_evidence")
    )
    service = ClaimVerificationService(provider)

    result = await service.verify(make_request())

    assert result.insufficient_evidence_claims == 1


@pytest.mark.asyncio
async def test_missing_document():
    provider = FakeLLMProvider(
        make_response()
    )
    service = ClaimVerificationService(provider)

    result = await service.verify(
        make_request(documents=[])
    )

    assert result.insufficient_evidence_claims == 1
    assert provider.calls == 0

    claim = result.paper_results[0].verified_claims[0]

    assert claim.method == VerificationMethod.RULE_BASED


@pytest.mark.asyncio
async def test_missing_chunk():
    provider = FakeLLMProvider(
        make_response()
    )
    service = ClaimVerificationService(provider)

    request = make_request(
        evidence=[
            make_evidence(chunk_id="unknown_chunk")
        ]
    )

    result = await service.verify(request)

    assert result.insufficient_evidence_claims == 1
    assert provider.calls == 0


@pytest.mark.asyncio
async def test_fabricated_quotation():
    provider = FakeLLMProvider(
        make_response()
    )
    service = ClaimVerificationService(provider)

    request = make_request(
        evidence=[
            make_evidence(
                quote="Accuracy improved by 99 percent."
            )
        ]
    )

    result = await service.verify(request)

    assert result.insufficient_evidence_claims == 1
    assert provider.calls == 0


@pytest.mark.asyncio
async def test_invalid_json():
    provider = FakeLLMProvider(
        response="This is not JSON."
    )
    service = ClaimVerificationService(provider)

    result = await service.verify(make_request())

    assert result.failed_claims == 1


@pytest.mark.asyncio
async def test_provider_failure():
    provider = FakeLLMProvider(
        error=RuntimeError("Provider unavailable")
    )
    service = ClaimVerificationService(provider)

    result = await service.verify(make_request())

    assert result.failed_claims == 1


@pytest.mark.asyncio
async def test_invalid_confidence():
    provider = FakeLLMProvider(
        make_response(confidence=1.5)
    )
    service = ClaimVerificationService(provider)

    result = await service.verify(make_request())

    assert result.failed_claims == 1


@pytest.mark.asyncio
async def test_negative_confidence():
    provider = FakeLLMProvider(
        make_response(confidence=-0.5)
    )
    service = ClaimVerificationService(provider)

    result = await service.verify(make_request())

    assert result.failed_claims == 1


@pytest.mark.asyncio
async def test_boolean_confidence_rejected():
    provider = FakeLLMProvider(
        make_response(confidence=True)
    )
    service = ClaimVerificationService(provider)

    result = await service.verify(make_request())

    assert result.failed_claims == 1


@pytest.mark.asyncio
async def test_invalid_status():
    provider = FakeLLMProvider(
        make_response(status="invented_status")
    )
    service = ClaimVerificationService(provider)

    result = await service.verify(make_request())

    assert result.failed_claims == 1


@pytest.mark.asyncio
async def test_llm_cannot_return_technical_failure():
    provider = FakeLLMProvider(
        make_response(status="verification_failed")
    )
    service = ClaimVerificationService(provider)

    result = await service.verify(make_request())

    assert result.failed_claims == 1


@pytest.mark.asyncio
async def test_markdown_json():
    provider = FakeLLMProvider(
        "```json\n"
        + make_response()
        + "\n```"
    )
    service = ClaimVerificationService(provider)

    result = await service.verify(make_request())

    assert result.supported_claims == 1


@pytest.mark.asyncio
async def test_whitespace_normalized_quote():
    provider = FakeLLMProvider(
        make_response()
    )
    service = ClaimVerificationService(provider)

    request = make_request(
        evidence=[
            make_evidence(
                quote="The model improved accuracy by 10 percent."
            )
        ],
        documents=[
            make_document(
                "The model improved\naccuracy by 10 percent."
            )
        ],
    )

    result = await service.verify(request)

    assert result.supported_claims == 1


@pytest.mark.asyncio
async def test_case_normalized_quote():
    provider = FakeLLMProvider(
        make_response()
    )
    service = ClaimVerificationService(provider)

    request = make_request(
        evidence=[
            make_evidence(
                quote="THE MODEL IMPROVED ACCURACY BY 10 PERCENT."
            )
        ]
    )

    result = await service.verify(request)

    assert result.supported_claims == 1


@pytest.mark.asyncio
async def test_duplicate_chunks_are_ambiguous():
    provider = FakeLLMProvider(
        make_response()
    )
    service = ClaimVerificationService(provider)

    document = make_document()

    result = await service.verify(
        make_request(
            documents=[
                document,
                document,
                document,
            ]
        )
    )

    assert result.insufficient_evidence_claims == 1
    assert provider.calls == 0


@pytest.mark.asyncio
async def test_automatic_counts():
    provider = FakeLLMProvider(
        make_response()
    )
    service = ClaimVerificationService(provider)

    request = make_request(
        evidence=[
            make_evidence(),
            make_evidence(),
            make_evidence(),
        ]
    )

    result = await service.verify(request)

    assert result.total_claims == 3
    assert result.supported_claims == 3
    assert result.paper_results[0].total_claims == 3
    assert result.paper_results[0].supported_claims == 3


@pytest.mark.asyncio
async def test_empty_evidence():
    provider = FakeLLMProvider(
        make_response()
    )
    service = ClaimVerificationService(provider)

    result = await service.verify(
        make_request(evidence=[])
    )

    assert result.total_claims == 0
    assert result.paper_results == []
    assert provider.calls == 0


@pytest.mark.asyncio
async def test_claim_limit():
    provider = FakeLLMProvider(
        make_response()
    )
    service = ClaimVerificationService(
        provider,
        max_claims=1,
    )

    request = make_request(
        evidence=[
            make_evidence(),
            make_evidence(),
        ]
    )

    result = await service.verify(request)

    assert result.total_claims == 2
    assert result.supported_claims == 1
    assert result.failed_claims == 1
    assert provider.calls == 1
    assert result.warnings


@pytest.mark.asyncio
async def test_invalid_limitations():
    provider = FakeLLMProvider(
        json.dumps({
            "status": "supported",
            "confidence": 0.9,
            "reasoning": "Supported.",
            "limitations": "This must be a list.",
        })
    )

    service = ClaimVerificationService(provider)

    result = await service.verify(make_request())

    assert result.failed_claims == 1


@pytest.mark.asyncio
async def test_source_metadata_mismatch():
    provider = FakeLLMProvider(
        make_response()
    )
    service = ClaimVerificationService(provider)

    document = make_document().model_copy(
        update={
            "source_url": "https://example.com/other.pdf"
        }
    )

    result = await service.verify(
        make_request(documents=[document])
    )

    assert result.insufficient_evidence_claims == 1
    assert provider.calls == 0