
import pytest

from backend.app.schemas.contradiction import (
    ClaimComparison,
    ClaimReference,
    ComparisonStatus,
    ContradictionResult,
    RelationshipType,
)
from backend.app.schemas.credibility import (
    AssessmentLevel,
    ClaimAssessment,
    CredibilityAssessmentResult,
    DimensionScore,
    ScoringDimension,
)
from backend.app.schemas.knowledge_gap import (
    GapPriority,
    KnowledgeGapRequest,
    KnowledgeGapType,
)
from backend.app.schemas.verification import (
    PaperVerificationResult,
    VerificationMethod,
    VerificationResult,
    VerificationStatus,
    VerifiedClaim,
)
from backend.app.services.knowledge_gap_detection import (
    KnowledgeGapDetectionService,
)


TOPIC = "Artificial intelligence research"


def make_claim(
    status,
    claim="Method X improves accuracy.",
    chunk_id="chunk-a",
):
    return VerifiedClaim(
        claim=claim,
        supporting_text="The study evaluated Method X.",
        status=status,
        confidence=0.8,
        reasoning="The original evidence was examined.",
        method=VerificationMethod.LLM_ANALYSIS,
        paper_title="Paper A",
        source_url="https://example.com/paper-a",
        doi=None,
        arxiv_id=None,
        page_number=1,
        chunk_id=chunk_id,
        limitations=[],
    )


def make_verification(claims):
    return VerificationResult(
        topic=TOPIC,
        paper_results=[
            PaperVerificationResult(
                paper_title="Paper A",
                verified_claims=claims,
                total_claims=len(claims),
            )
        ],
        total_claims=len(claims),
    )


def make_reference(claim, title, chunk_id):
    return ClaimReference(
        claim=claim,
        paper_title=title,
        source_url=f"https://example.com/{chunk_id}",
        doi=None,
        arxiv_id=None,
        page_number=1,
        chunk_id=chunk_id,
    )


def make_comparison(
    relationship,
    status=ComparisonStatus.COMPLETED,
):
    return ClaimComparison(
        claim_a=make_reference(
            "Method X improves accuracy.",
            "Paper A",
            "chunk-a",
        ),
        claim_b=make_reference(
            "Method X reduces accuracy.",
            "Paper B",
            "chunk-b",
        ),
        relationship=relationship,
        confidence=0.8,
        explanation="The findings were compared.",
        differences=["Different datasets"],
        contextual_factors=["Different evaluation settings"],
        status=status,
    )


def make_contradiction(comparisons):
    return ContradictionResult(
        topic=TOPIC,
        comparisons=comparisons,
        total_comparisons=len(comparisons),
    )


def make_assessment(
    level=AssessmentLevel.LOW,
    missing=False,
):
    dimensions = []

    for index, dimension in enumerate(ScoringDimension):
        unavailable = missing and index == 0

        dimensions.append(
            DimensionScore(
                dimension=dimension,
                score=None if unavailable else 40,
                level=(
                    AssessmentLevel.UNKNOWN
                    if unavailable
                    else AssessmentLevel.LOW
                ),
            )
        )

    return ClaimAssessment(
        claim="Method X improves accuracy.",
        paper_title="Paper A",
        source_url="https://example.com/paper-a",
        doi=None,
        arxiv_id=None,
        page_number=1,
        chunk_id="chunk-a",
        dimensions=dimensions,
        overall_score=40,
        overall_level=level,
        coverage=0.75 if missing else 1.0,
        limitations=[],
        explanation="The claim has limited credibility.",
    )


def make_credibility(assessments):
    return CredibilityAssessmentResult(
        topic=TOPIC,
        assessments=assessments,
        total_assessments=len(assessments),
    )


def detect(**kwargs):
    service = KnowledgeGapDetectionService()

    return service.detect(
        KnowledgeGapRequest(
            topic=TOPIC,
            **kwargs,
        )
    )


def gap_types(result):
    return {gap.gap_type for gap in result.gaps}


def test_no_upstream_results():
    result = detect()

    assert result.total_gaps == 0
    assert result.total_opportunities == 0
    assert result.analyzed_claims == 0
    assert len(result.warnings) == 4


def test_empty_upstream_results():
    result = detect(
        verification_result=make_verification([]),
        contradiction_result=make_contradiction([]),
        credibility_result=make_credibility([]),
    )

    assert result.total_gaps == 1
    assert gap_types(result) == {
        KnowledgeGapType.NO_VERIFIED_EVIDENCE
    }
    assert result.warnings == []


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (
            VerificationStatus.INSUFFICIENT_EVIDENCE,
            KnowledgeGapType.INSUFFICIENT_EVIDENCE,
        ),
        (
            VerificationStatus.VERIFICATION_FAILED,
            KnowledgeGapType.VERIFICATION_FAILURE,
        ),
        (
            VerificationStatus.CONTRADICTED,
            KnowledgeGapType.CONTRADICTED_CLAIM,
        ),
    ],
)
def test_unresolved_verification_claims(status, expected):
    result = detect(
        verification_result=make_verification(
            [make_claim(status)]
        )
    )

    assert result.total_gaps == 1
    assert result.gaps[0].gap_type == expected
    assert result.analyzed_claims == 1


@pytest.mark.parametrize(
    "status",
    [
        VerificationStatus.SUPPORTED,
        VerificationStatus.PARTIALLY_SUPPORTED,
    ],
)
def test_supported_claims_do_not_create_verification_gaps(status):
    result = detect(
        verification_result=make_verification(
            [make_claim(status)]
        )
    )

    assert result.total_gaps == 0
    assert result.analyzed_claims == 1


@pytest.mark.parametrize(
    ("relationship", "expected"),
    [
        (
            RelationshipType.CONTRADICTION,
            KnowledgeGapType.CROSS_PAPER_CONTRADICTION,
        ),
        (
            RelationshipType.CONTEXT_DEPENDENT,
            KnowledgeGapType.CONTEXTUAL_UNCERTAINTY,
        ),
        (
            RelationshipType.INSUFFICIENT_EVIDENCE,
            KnowledgeGapType.INCOMPLETE_COMPARISON,
        ),
    ],
)
def test_contradiction_relationships(relationship, expected):
    result = detect(
        contradiction_result=make_contradiction(
            [make_comparison(relationship)]
        )
    )

    assert result.total_gaps == 1
    assert result.gaps[0].gap_type == expected
    assert len(result.gaps[0].sources) == 2
    assert result.analyzed_comparisons == 1


@pytest.mark.parametrize(
    "status",
    [
        ComparisonStatus.FAILED,
        ComparisonStatus.SKIPPED,
    ],
)
def test_incomplete_comparisons(status):
    result = detect(
        contradiction_result=make_contradiction(
            [
                make_comparison(
                    RelationshipType.CONTRADICTION,
                    status,
                )
            ]
        )
    )

    assert gap_types(result) == {
        KnowledgeGapType.INCOMPLETE_COMPARISON
    }


@pytest.mark.parametrize(
    "relationship",
    [
        RelationshipType.AGREEMENT,
        RelationshipType.PARTIAL_AGREEMENT,
        RelationshipType.UNRELATED,
    ],
)
def test_resolved_relationships_do_not_create_gaps(relationship):
    result = detect(
        contradiction_result=make_contradiction(
            [make_comparison(relationship)]
        )
    )

    assert result.total_gaps == 0
    assert result.analyzed_comparisons == 1


def test_low_credibility_creates_gap():
    result = detect(
        credibility_result=make_credibility(
            [make_assessment()]
        )
    )

    assert gap_types(result) == {
        KnowledgeGapType.LOW_CREDIBILITY
    }


def test_missing_assessment_dimension_creates_gap():
    result = detect(
        credibility_result=make_credibility(
            [
                make_assessment(
                    level=AssessmentLevel.MODERATE,
                    missing=True,
                )
            ]
        )
    )

    assert gap_types(result) == {
        KnowledgeGapType.ASSESSMENT_LIMITATION
    }
    assert result.gaps[0].priority == GapPriority.LOW


def test_duplicate_claims_are_deduplicated():
    claim = make_claim(
        VerificationStatus.INSUFFICIENT_EVIDENCE
    )

    result = detect(
        verification_result=make_verification(
            [claim, claim]
        )
    )

    assert result.analyzed_claims == 2
    assert result.total_gaps == 1
    assert result.total_opportunities == 1


def test_ids_are_deterministic():
    request = {
        "verification_result": make_verification(
            [
                make_claim(
                    VerificationStatus.CONTRADICTED
                )
            ]
        )
    }

    first = detect(**request)
    second = detect(**request)

    assert first.gaps[0].gap_id == second.gaps[0].gap_id
    assert (
        first.opportunities[0].opportunity_id
        == second.opportunities[0].opportunity_id
    )


def test_priority_ordering_and_counts():
    result = detect(
        verification_result=make_verification(
            [
                make_claim(
                    VerificationStatus.CONTRADICTED,
                    "Claim A",
                    "chunk-a",
                ),
                make_claim(
                    VerificationStatus.VERIFICATION_FAILED,
                    "Claim B",
                    "chunk-b",
                ),
            ]
        ),
        credibility_result=make_credibility(
            [make_assessment(missing=True)]
        ),
    )

    scores = [gap.priority_score for gap in result.gaps]

    assert scores == sorted(scores, reverse=True)
    assert result.high_priority_gaps == 1
    assert result.medium_priority_gaps == 2
    assert result.low_priority_gaps == 1
    assert (
        result.high_priority_gaps
        + result.medium_priority_gaps
        + result.low_priority_gaps
        == result.total_gaps
    )


def test_maximum_opportunities():
    result = detect(
        verification_result=make_verification(
            [
                make_claim(
                    VerificationStatus.CONTRADICTED,
                    f"Claim number {index}",
                    f"chunk-{index}",
                )
                for index in range(5)
            ]
        ),
        max_opportunities=2,
    )

    assert result.total_gaps == 5
    assert result.total_opportunities == 2
    assert len(result.opportunities) == 2


def test_topic_mismatch_is_rejected():
    verification = VerificationResult(
        topic="A completely different research topic",
        paper_results=[],
    )

    with pytest.raises(ValueError, match="topics must match"):
        detect(verification_result=verification)


def test_opportunities_preserve_source_traceability():
    result = detect(
        contradiction_result=make_contradiction(
            [
                make_comparison(
                    RelationshipType.CONTRADICTION
                )
            ]
        )
    )

    gap = result.gaps[0]
    opportunity = result.opportunities[0]

    assert opportunity.gap_ids == [gap.gap_id]
    assert opportunity.priority_score == gap.priority_score
    assert len(opportunity.sources) == 2
    assert opportunity.sources[0].page_number == 1
    assert opportunity.sources[1].chunk_id == "chunk-b"


def test_limitations_are_explicit():
    result = detect()

    assert len(result.limitations) == 4
    assert any(
        "not probabilities" in limitation
        for limitation in result.limitations
    )
    assert any(
        "Unretrieved literature" in limitation
        for limitation in result.limitations
    )
