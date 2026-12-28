import pytest

from backend.app.graph.nodes import (
    contradiction_detection_node,
)

from backend.app.schemas.verification import (
    PaperVerificationResult,
    VerificationMethod,
    VerificationResult,
    VerificationStatus,
    VerifiedClaim,
)


class FakeProvider:
    async def generate(
        self,
        prompt,
        system_instruction=None,
    ):
        raise AssertionError(
            "No LLM call expected in empty workflow"
        )


def make_verified_claim(
    title: str,
    status: VerificationStatus,
    chunk_id: str,
) -> VerifiedClaim:
    return VerifiedClaim(
        claim=(
            "Method X affects energy consumption."
        ),
        supporting_text=(
            "The experiment measured energy consumption."
        ),
        status=status,
        confidence=0.85,
        reasoning="The original evidence was examined.",
        method=VerificationMethod.LLM_ANALYSIS,
        paper_title=title,
        source_url=(
            f"https://example.com/{chunk_id}"
        ),
        doi=None,
        arxiv_id=None,
        page_number=1,
        chunk_id=chunk_id,
        limitations=[],
    )


@pytest.mark.asyncio
async def test_empty_verification_result():
    state = {
        "topic": "Energy-efficient artificial intelligence",
        "verification_result": VerificationResult(
            topic=(
                "Energy-efficient artificial intelligence"
            ),
            paper_results=[],
        ),
        "errors": [],
    }

    update = await contradiction_detection_node(
        state,
        FakeProvider(),
    )

    result = update["contradiction_result"]

    assert result.total_comparisons == 0

    assert update["current_agent"] == (
        "contradiction_agent"
    )

    assert len(result.warnings) == 1


@pytest.mark.asyncio
async def test_missing_verification_result():
    state = {
        "topic": "Energy-efficient artificial intelligence",
        "errors": [],
    }

    with pytest.raises(ValueError):
        await contradiction_detection_node(
            state,
            FakeProvider(),
        )


@pytest.mark.asyncio
async def test_failed_claims_do_not_trigger_llm():
    claim_a = make_verified_claim(
        "Paper A",
        VerificationStatus.VERIFICATION_FAILED,
        "chunk-a",
    )

    claim_b = make_verified_claim(
        "Paper B",
        VerificationStatus.INSUFFICIENT_EVIDENCE,
        "chunk-b",
    )

    verification_result = VerificationResult(
        topic=(
            "Energy-efficient artificial intelligence"
        ),
        paper_results=[
            PaperVerificationResult(
                paper_title="Paper A",
                verified_claims=[claim_a],
                total_claims=1,
                failed_claims=1,
            ),
            PaperVerificationResult(
                paper_title="Paper B",
                verified_claims=[claim_b],
                total_claims=1,
                insufficient_evidence_claims=1,
            ),
        ],
        total_claims=2,
        failed_claims=1,
        insufficient_evidence_claims=1,
    )

    state = {
        "topic": "Energy-efficient artificial intelligence",
        "verification_result": verification_result,
        "errors": [],
    }

    update = await contradiction_detection_node(
        state,
        FakeProvider(),
    )

    assert (
        update["contradiction_result"].total_comparisons
        == 0
    )


@pytest.mark.asyncio
async def test_existing_errors_are_preserved():
    state = {
        "topic": "Energy-efficient artificial intelligence",
        "verification_result": VerificationResult(
            topic=(
                "Energy-efficient artificial intelligence"
            ),
            paper_results=[],
        ),
        "errors": ["Existing warning"],
    }

    update = await contradiction_detection_node(
        state,
        FakeProvider(),
    )

    assert "Existing warning" in update["errors"]