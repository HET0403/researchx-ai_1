import pytest

from pydantic import ValidationError

from backend.app.schemas.contradiction import (
    ClaimComparison,
    ClaimReference,
    ComparisonStatus,
    ContradictionRequest,
    ContradictionResult,
    RelationshipType,
)


def make_claim(
    claim="Method X reduces energy consumption",
    title="Research Paper A",
    chunk_id="chunk-1",
):
    return ClaimReference(
        claim=claim,
        paper_title=title,
        source_url="https://example.com/paper",
        doi=None,
        arxiv_id=None,
        page_number=1,
        chunk_id=chunk_id,
    )


def test_create_claim_reference():
    claim = make_claim()

    assert claim.page_number == 1
    assert claim.chunk_id == "chunk-1"


def test_reject_empty_claim():
    with pytest.raises(ValidationError):
        make_claim(claim="")


def test_reject_whitespace_claim():
    with pytest.raises(ValidationError):
        make_claim(claim="   ")


def test_reject_invalid_page_number():
    with pytest.raises(ValidationError):
        ClaimReference(
            claim="Valid claim",
            paper_title="Paper A",
            page_number=0,
            chunk_id="chunk-1",
        )


@pytest.mark.parametrize(
    "relationship",
    list(RelationshipType),
)
def test_all_relationship_types(relationship):
    comparison = ClaimComparison(
        claim_a=make_claim(),
        claim_b=make_claim(
            title="Research Paper B"
        ),
        relationship=relationship,
        confidence=0.8,
        explanation="Scientific comparison.",
    )

    assert comparison.relationship == relationship


def test_default_comparison_status():
    comparison = ClaimComparison(
        claim_a=make_claim(),
        claim_b=make_claim(),
        relationship=RelationshipType.AGREEMENT,
        confidence=0.9,
        explanation="The findings agree.",
    )

    assert comparison.status == ComparisonStatus.COMPLETED


def test_reject_confidence_above_one():
    with pytest.raises(ValidationError):
        ClaimComparison(
            claim_a=make_claim(),
            claim_b=make_claim(),
            relationship=RelationshipType.AGREEMENT,
            confidence=1.5,
            explanation="Invalid confidence.",
        )


def test_reject_negative_confidence():
    with pytest.raises(ValidationError):
        ClaimComparison(
            claim_a=make_claim(),
            claim_b=make_claim(),
            relationship=RelationshipType.AGREEMENT,
            confidence=-0.2,
            explanation="Invalid confidence.",
        )


def test_empty_request_is_valid():
    request = ContradictionRequest(
        topic="Artificial intelligence research"
    )

    assert request.claims == []


def test_empty_result_is_valid():
    result = ContradictionResult(
        topic="Artificial intelligence research"
    )

    assert result.total_comparisons == 0
    assert result.comparisons == []


def test_claim_text_is_trimmed():
    claim = make_claim(
        claim="  Valid scientific claim  "
    )

    assert claim.claim == "Valid scientific claim"


def test_result_default_counts():
    result = ContradictionResult(
        topic="Artificial intelligence research"
    )

    assert result.contradictions == 0
    assert result.agreements == 0
    assert result.failed_comparisons == 0


def test_request_rejects_short_topic():
    with pytest.raises(ValidationError):
        ContradictionRequest(topic="AI")


def test_comparison_serialization():
    comparison = ClaimComparison(
        claim_a=make_claim(),
        claim_b=make_claim(),
        relationship=RelationshipType.CONTRADICTION,
        confidence=0.7,
        explanation="The findings conflict.",
    )

    data = comparison.model_dump(mode="json")

    assert data["relationship"] == "contradiction"