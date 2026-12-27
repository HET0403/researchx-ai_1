import pytest

from pydantic import ValidationError

from backend.app.schemas.verification import (
    PaperVerificationResult,
    VerificationMethod,
    VerificationRequest,
    VerificationResult,
    VerificationStatus,
    VerifiedClaim,
)


def create_verified_claim(
    status=VerificationStatus.SUPPORTED,
    confidence=0.95,
):
    return VerifiedClaim(
        claim="The model improves accuracy.",
        supporting_text=(
            "The proposed model improves accuracy "
            "by 12 percent."
        ),
        status=status,
        confidence=confidence,
        reasoning=(
            "The reported experimental result "
            "supports the claim."
        ),
        method=VerificationMethod.LLM_ANALYSIS,
        paper_title="Sample Research Paper",
        source_url="https://arxiv.org/pdf/1234.5678",
        doi=None,
        arxiv_id="1234.5678",
        page_number=3,
        chunk_id="chunk_001",
        limitations=[],
    )


def test_create_verified_claim():
    claim = create_verified_claim()

    assert claim.status == VerificationStatus.SUPPORTED
    assert claim.confidence == 0.95
    assert claim.page_number == 3


def test_invalid_confidence():
    with pytest.raises(ValidationError):
        create_verified_claim(confidence=1.5)


def test_negative_confidence():
    with pytest.raises(ValidationError):
        create_verified_claim(confidence=-0.1)


def test_invalid_page_number():
    with pytest.raises(ValidationError):
        VerifiedClaim(
            claim="Sample claim",
            supporting_text="Sample evidence",
            status=VerificationStatus.SUPPORTED,
            confidence=0.9,
            reasoning="Supported by evidence.",
            method=VerificationMethod.LLM_ANALYSIS,
            paper_title="Sample Paper",
            page_number=0,
            chunk_id="chunk_001",
        )


def test_empty_reasoning():
    with pytest.raises(ValidationError):
        VerifiedClaim(
            claim="Sample claim",
            supporting_text="Sample evidence",
            status=VerificationStatus.SUPPORTED,
            confidence=0.9,
            reasoning="   ",
            method=VerificationMethod.LLM_ANALYSIS,
            paper_title="Sample Paper",
            page_number=1,
            chunk_id="chunk_001",
        )


def test_all_verification_statuses():
    expected = {
        "supported",
        "partially_supported",
        "contradicted",
        "insufficient_evidence",
        "verification_failed",
    }

    actual = {
        status.value
        for status in VerificationStatus
    }

    assert actual == expected


def test_paper_verification_result():
    claim = create_verified_claim()

    result = PaperVerificationResult(
        paper_title="Sample Research Paper",
        verified_claims=[claim],
        total_claims=1,
        supported_claims=1,
    )

    assert result.total_claims == 1
    assert result.supported_claims == 1
    assert len(result.verified_claims) == 1


def test_empty_verification_request():
    request = VerificationRequest(
        topic="Artificial intelligence research",
        evidence=[],
    )

    assert request.evidence == []


def test_verification_result():
    result = VerificationResult(
        topic="Artificial intelligence research",
        total_claims=10,
        supported_claims=5,
        partially_supported_claims=2,
        contradicted_claims=1,
        insufficient_evidence_claims=1,
        failed_claims=1,
    )

    assert result.total_claims == 10
    assert result.contradicted_claims == 1
    assert result.failed_claims == 1


def test_invalid_verification_status():
    with pytest.raises(ValidationError):
        create_verified_claim(
            status="completely_fake_status"
        )