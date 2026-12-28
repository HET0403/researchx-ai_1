import asyncio
import json

import pytest

from backend.app.schemas.contradiction import (
    ClaimReference,
    ComparisonStatus,
    ContradictionRequest,
    RelationshipType,
)
from backend.app.services.contradiction_detection import (
    ContradictionDetectionService,
)


class FakeLLMProvider:
    def __init__(
        self,
        response=None,
        error=None,
        delay=0,
    ):
        self.response = response
        self.error = error
        self.delay = delay
        self.calls = 0
        self.active = 0
        self.max_active = 0

    async def generate(
        self,
        prompt,
        system_instruction=None,
    ):
        self.calls += 1
        self.active += 1

        self.max_active = max(
            self.max_active,
            self.active,
        )

        try:
            if self.delay:
                await asyncio.sleep(self.delay)

            if self.error:
                raise self.error

            return self.response

        finally:
            self.active -= 1


def make_response(
    relationship="contradiction",
    confidence=0.85,
):
    return json.dumps(
        {
            "relationship": relationship,
            "confidence": confidence,
            "explanation": (
                "The reported findings conflict."
            ),
            "differences": [],
            "contextual_factors": [],
        }
    )


def make_request(count=2, budget=10):
    return ContradictionRequest(
        topic="Energy-efficient artificial intelligence",
        claims=[
            ClaimReference(
                claim=(
                    f"Finding {i} concerning "
                    "energy consumption."
                ),
                paper_title=f"Paper {i}",
                page_number=1,
                chunk_id=f"chunk-{i}",
            )
            for i in range(count)
        ],
        max_comparisons=budget,
    )


@pytest.mark.asyncio
async def test_detect_contradiction():
    provider = FakeLLMProvider(
        response=make_response()
    )

    result = await ContradictionDetectionService(
        provider
    ).analyze(make_request())

    assert result.contradictions == 1
    assert result.total_comparisons == 1
    assert provider.calls == 1


@pytest.mark.asyncio
async def test_detect_agreement():
    provider = FakeLLMProvider(
        response=make_response("agreement")
    )

    result = await ContradictionDetectionService(
        provider
    ).analyze(make_request())

    assert result.agreements == 1
    assert result.contradictions == 0


@pytest.mark.asyncio
async def test_partial_agreement():
    provider = FakeLLMProvider(
        response=make_response(
            "partial_agreement"
        )
    )

    result = await ContradictionDetectionService(
        provider
    ).analyze(make_request())

    assert result.partial_agreements == 1


@pytest.mark.asyncio
async def test_context_dependent():
    provider = FakeLLMProvider(
        response=make_response(
            "context_dependent"
        )
    )

    result = await ContradictionDetectionService(
        provider
    ).analyze(make_request())

    assert result.context_dependent == 1


@pytest.mark.asyncio
async def test_unrelated():
    provider = FakeLLMProvider(
        response=make_response("unrelated")
    )

    result = await ContradictionDetectionService(
        provider
    ).analyze(make_request())

    assert result.unrelated == 1


@pytest.mark.asyncio
async def test_insufficient_evidence():
    provider = FakeLLMProvider(
        response=make_response(
            "insufficient_evidence"
        )
    )

    result = await ContradictionDetectionService(
        provider
    ).analyze(make_request())

    assert result.insufficient_evidence == 1
    assert result.failed_comparisons == 0


@pytest.mark.asyncio
async def test_invalid_json():
    provider = FakeLLMProvider(
        response="not valid json"
    )

    result = await ContradictionDetectionService(
        provider
    ).analyze(make_request())

    assert result.failed_comparisons == 1
    assert result.contradictions == 0


@pytest.mark.asyncio
async def test_provider_error():
    provider = FakeLLMProvider(
        error=RuntimeError("Provider failed")
    )

    result = await ContradictionDetectionService(
        provider
    ).analyze(make_request())

    assert result.failed_comparisons == 1


@pytest.mark.asyncio
async def test_empty_input_no_provider_call():
    provider = FakeLLMProvider(
        response=make_response()
    )

    result = await ContradictionDetectionService(
        provider
    ).analyze(make_request(count=0))

    assert result.total_comparisons == 0
    assert provider.calls == 0


@pytest.mark.asyncio
async def test_markdown_json():
    provider = FakeLLMProvider(
        response=(
            "```json\n"
            + make_response("agreement")
            + "\n```"
        )
    )

    result = await ContradictionDetectionService(
        provider
    ).analyze(make_request())

    assert result.agreements == 1


@pytest.mark.asyncio
async def test_invalid_confidence():
    provider = FakeLLMProvider(
        response=make_response(
            confidence=1.5
        )
    )

    result = await ContradictionDetectionService(
        provider
    ).analyze(make_request())

    assert result.failed_comparisons == 1


@pytest.mark.asyncio
async def test_boolean_confidence_rejected():
    provider = FakeLLMProvider(
        response=make_response(
            confidence=True
        )
    )

    result = await ContradictionDetectionService(
        provider
    ).analyze(make_request())

    assert result.failed_comparisons == 1


@pytest.mark.asyncio
async def test_invalid_relationship():
    provider = FakeLLMProvider(
        response=make_response(
            "invented_relationship"
        )
    )

    result = await ContradictionDetectionService(
        provider
    ).analyze(make_request())

    assert result.failed_comparisons == 1


@pytest.mark.asyncio
async def test_comparison_timeout():
    provider = FakeLLMProvider(
        response=make_response(),
        delay=0.1,
    )

    service = ContradictionDetectionService(
        provider,
        timeout_seconds=0.01,
    )

    result = await service.analyze(
        make_request()
    )

    assert result.failed_comparisons == 1


@pytest.mark.asyncio
async def test_bounded_concurrency():
    provider = FakeLLMProvider(
        response=make_response("agreement"),
        delay=0.02,
    )

    service = ContradictionDetectionService(
        provider,
        concurrency=2,
    )

    result = await service.analyze(
        make_request(count=5)
    )

    assert result.total_comparisons == 10
    assert provider.max_active <= 2
    assert provider.max_active == 2


@pytest.mark.asyncio
async def test_budget_limits_llm_calls():
    provider = FakeLLMProvider(
        response=make_response("agreement")
    )

    result = await ContradictionDetectionService(
        provider
    ).analyze(
        make_request(count=10, budget=4)
    )

    assert result.total_comparisons == 4
    assert provider.calls == 4


@pytest.mark.asyncio
async def test_claim_traceability():
    provider = FakeLLMProvider(
        response=make_response()
    )

    result = await ContradictionDetectionService(
        provider
    ).analyze(make_request())

    comparison = result.comparisons[0]

    assert comparison.claim_a.paper_title == "Paper 0"
    assert comparison.claim_b.paper_title == "Paper 1"
    assert comparison.claim_a.chunk_id == "chunk-0"
    assert comparison.claim_b.chunk_id == "chunk-1"


@pytest.mark.asyncio
async def test_failed_status_is_explicit():
    provider = FakeLLMProvider(
        error=RuntimeError("Failure")
    )

    result = await ContradictionDetectionService(
        provider
    ).analyze(make_request())

    assert (
        result.comparisons[0].status
        == ComparisonStatus.FAILED
    )


@pytest.mark.asyncio
async def test_result_serialization():
    provider = FakeLLMProvider(
        response=make_response()
    )

    result = await ContradictionDetectionService(
        provider
    ).analyze(make_request())

    data = result.model_dump(mode="json")

    assert (
        data["comparisons"][0]["relationship"]
        == "contradiction"
    )


def test_invalid_concurrency():
    provider = FakeLLMProvider()

    with pytest.raises(ValueError):
        ContradictionDetectionService(
            provider,
            concurrency=0,
        )


def test_invalid_timeout():
    provider = FakeLLMProvider()

    with pytest.raises(ValueError):
        ContradictionDetectionService(
            provider,
            timeout_seconds=0,
        )