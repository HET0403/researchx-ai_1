from backend.app.schemas.contradiction import (
    ClaimReference,
    ContradictionRequest,
)
from backend.app.services.claim_pairing import (
    extract_eligible_claims,
    select_claim_pairs,
)


def make_claim(
    title,
    text="Method X reduces energy consumption.",
    chunk_id="chunk-1",
):
    return ClaimReference(
        claim=text,
        paper_title=title,
        page_number=1,
        chunk_id=chunk_id,
    )


def test_empty_claims():
    request = ContradictionRequest(
        topic="Energy-efficient artificial intelligence"
    )

    assert select_claim_pairs(request) == []


def test_single_claim():
    request = ContradictionRequest(
        topic="Energy-efficient artificial intelligence",
        claims=[make_claim("Paper A")],
    )

    assert select_claim_pairs(request) == []


def test_two_different_papers():
    request = ContradictionRequest(
        topic="Energy-efficient artificial intelligence",
        claims=[
            make_claim("Paper A"),
            make_claim("Paper B"),
        ],
    )

    assert len(select_claim_pairs(request)) == 1


def test_same_paper_excluded():
    request = ContradictionRequest(
        topic="Energy-efficient artificial intelligence",
        claims=[
            make_claim(
                "Paper A",
                chunk_id="chunk-1",
            ),
            make_claim(
                "Paper A",
                chunk_id="chunk-2",
            ),
        ],
    )

    assert select_claim_pairs(request) == []


def test_three_papers():
    request = ContradictionRequest(
        topic="Energy-efficient artificial intelligence",
        claims=[
            make_claim("Paper A"),
            make_claim("Paper B"),
            make_claim("Paper C"),
        ],
    )

    assert len(select_claim_pairs(request)) == 3


def test_duplicate_claim_removed():
    claim = make_claim("Paper A")

    request = ContradictionRequest(
        topic="Energy-efficient artificial intelligence",
        claims=[
            claim,
            claim,
            make_claim("Paper B"),
        ],
    )

    assert len(extract_eligible_claims(request)) == 2
    assert len(select_claim_pairs(request)) == 1


def test_comparison_budget():
    request = ContradictionRequest(
        topic="Energy-efficient artificial intelligence",
        claims=[
            make_claim(f"Paper {i}")
            for i in range(20)
        ],
        max_comparisons=5,
    )

    assert len(select_claim_pairs(request)) == 5


def test_pair_order_is_deterministic():
    request = ContradictionRequest(
        topic="Energy-efficient artificial intelligence",
        claims=[
            make_claim("Paper A"),
            make_claim("Paper B"),
            make_claim("Paper C"),
        ],
    )

    assert (
        select_claim_pairs(request)
        == select_claim_pairs(request)
    )


def test_same_doi_excluded():
    claim_a = make_claim("Paper A").model_copy(
        update={"doi": "10.1000/example"}
    )

    claim_b = make_claim("Paper B").model_copy(
        update={"doi": "10.1000/example"}
    )

    request = ContradictionRequest(
        topic="Energy-efficient artificial intelligence",
        claims=[claim_a, claim_b],
    )

    assert select_claim_pairs(request) == []


def test_invalid_budget():
    import pytest

    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        ContradictionRequest(
            topic="Energy-efficient artificial intelligence",
            max_comparisons=100,
        )