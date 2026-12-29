import pytest

from backend.app.schemas.credibility import (
    AssessmentLevel,
    AssessmentWeights,
    CredibilityAssessmentRequest,
    ScoreComponent,
    ScoringDimension,
)
from backend.app.schemas.research import AcademicPaper
from backend.app.schemas.verification import (
    VerifiedClaim,
    VerificationMethod,
    VerificationStatus,
)
from backend.app.services.credibility_scoring import (
    CredibilityScoringService,
)


@pytest.fixture
def service():
    return CredibilityScoringService()


@pytest.fixture
def paper():
    return AcademicPaper(
        title="ResearchX Evidence Study",
        authors=["Research Author"],
        publication_year=2025,
        source="crossref",
        doi="10.1234/researchx",
        citation_count=100,
    )


@pytest.fixture
def claim():
    return VerifiedClaim(
        claim="The model improves performance.",
        supporting_text="The model improves performance.",
        status=VerificationStatus.SUPPORTED,
        confidence=0.9,
        reasoning="The supporting text directly matches.",
        method=list(VerificationMethod)[0],
        paper_title="ResearchX Evidence Study",
        doi="10.1234/researchx",
        page_number=1,
        chunk_id="chunk-1",
        limitations=[],
    )


def test_high_classification(service):
    assert service.classify(80) == AssessmentLevel.HIGH


def test_moderate_classification(service):
    assert service.classify(79.99) == AssessmentLevel.MODERATE


def test_low_classification(service):
    assert service.classify(49.99) == AssessmentLevel.LOW


def test_unknown_classification(service):
    assert service.classify(None) == AssessmentLevel.UNKNOWN


def test_invalid_weights_rejected():
    with pytest.raises(ValueError):
        AssessmentWeights(
            source_credibility=0.8,
            evidence_strength=0.8,
            claim_support=0.2,
            transparency=0.1,
        )


def test_component_availability_validation():
    with pytest.raises(ValueError):
        ScoreComponent(
            name="Invalid component",
            score=None,
            reason="Testing validation",
            available=True,
        )


def test_source_metadata_scoring(service, paper):
    result = service.source_credibility(paper)

    assert result.score == 100
    assert result.level == AssessmentLevel.HIGH
    assert len(result.components) == 4


def test_missing_paper_is_unknown(service):
    result = service.source_credibility(None)

    assert result.score is None
    assert result.level == AssessmentLevel.UNKNOWN


def test_citation_count_is_capped(service, paper):
    updated = paper.model_copy(
        update={"citation_count": 100000}
    )

    result = service.source_credibility(updated)

    citation = next(
        item
        for item in result.components
        if item.name == "Citation metadata"
    )

    assert citation.score == 100


def test_missing_citations_not_scored_zero(service, paper):
    updated = paper.model_copy(
        update={"citation_count": None}
    )

    result = service.source_credibility(updated)

    citation = next(
        item
        for item in result.components
        if item.name == "Citation metadata"
    )

    assert citation.score is None
    assert citation.available is False


def test_evidence_strength_is_honestly_unknown(
    service,
    claim,
):
    result = service.evidence_strength(claim)

    assert result.score is None
    assert result.level == AssessmentLevel.UNKNOWN
    assert all(
        item.score is None
        for item in result.components
    )


def test_supported_claim(service, claim):
    result = service.claim_support(claim)

    assert result.score == 90
    assert result.level == AssessmentLevel.HIGH


def test_partially_supported_claim(service, claim):
    updated = claim.model_copy(
        update={
            "status": VerificationStatus.PARTIALLY_SUPPORTED
        }
    )

    result = service.claim_support(updated)

    assert result.score == 45
    assert result.level == AssessmentLevel.LOW


def test_contradicted_claim(service, claim):
    updated = claim.model_copy(
        update={
            "status": VerificationStatus.CONTRADICTED
        }
    )

    result = service.claim_support(updated)

    assert result.score == 0


def test_insufficient_evidence_is_unknown(
    service,
    claim,
):
    updated = claim.model_copy(
        update={
            "status": VerificationStatus.INSUFFICIENT_EVIDENCE
        }
    )

    result = service.claim_support(updated)

    assert result.score is None


def test_transparency_scoring(service, claim):
    result = service.transparency(claim)

    assert result.score == 100


def test_missing_source_locator(service, claim):
    updated = claim.model_copy(
        update={
            "doi": None,
            "source_url": None,
            "arxiv_id": None,
        }
    )

    result = service.transparency(updated)

    assert result.score == 80


def test_weighted_assessment(service, claim, paper):
    result = service.assess_claim(
        claim,
        paper,
        AssessmentWeights(),
    )

    assert result.overall_score is not None
    assert result.coverage == 0.70
    assert len(result.dimensions) == 4
    assert result.limitations


def test_missing_paper_reduces_coverage(service, claim):
    result = service.assess_claim(
        claim,
        None,
        AssessmentWeights(),
    )

    assert result.coverage == 0.40


def test_all_weight_on_unknown_dimension(
    service,
    claim,
    paper,
):
    weights = AssessmentWeights(
        source_credibility=0,
        evidence_strength=1,
        claim_support=0,
        transparency=0,
    )

    result = service.assess_claim(
        claim,
        paper,
        weights,
    )

    assert result.overall_score is None
    assert result.overall_level == AssessmentLevel.UNKNOWN
    assert result.coverage == 0


def test_assessment_matches_doi(service, claim, paper):
    request = CredibilityAssessmentRequest(
        topic="Artificial intelligence research",
        papers=[paper],
        verified_claims=[claim],
    )

    result = service.assess(request)

    assert result.total_assessments == 1
    assert result.assessments[0].coverage == 0.70


def test_empty_request(service):
    request = CredibilityAssessmentRequest(
        topic="Artificial intelligence research"
    )

    result = service.assess(request)

    assert result.total_assessments == 0
    assert result.average_score is None
    assert result.warnings


def test_duplicate_papers_are_not_arbitrarily_matched(
    service,
    claim,
    paper,
):
    request = CredibilityAssessmentRequest(
        topic="Artificial intelligence research",
        papers=[paper, paper],
        verified_claims=[claim],
    )

    result = service.assess(request)

    assert result.assessments[0].coverage == 0.40
    assert any(
        "duplicate" in warning
        for warning in result.warnings
    )


def test_title_matching_without_identifiers(
    service,
    claim,
    paper,
):
    updated_paper = paper.model_copy(
        update={"doi": None}
    )

    updated_claim = claim.model_copy(
        update={"doi": None}
    )

    request = CredibilityAssessmentRequest(
        topic="Artificial intelligence research",
        papers=[updated_paper],
        verified_claims=[updated_claim],
    )

    result = service.assess(request)

    assert result.assessments[0].coverage == 0.70
