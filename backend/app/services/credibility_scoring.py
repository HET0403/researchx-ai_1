import math

from backend.app.schemas.credibility import (
    AssessmentLevel,
    AssessmentWeights,
    ClaimAssessment,
    CredibilityAssessmentRequest,
    CredibilityAssessmentResult,
    DimensionScore,
    ScoreComponent,
    ScoringDimension,
)
from backend.app.schemas.research import AcademicPaper
from backend.app.schemas.verification import VerifiedClaim


class CredibilityScoringService:
    """
    Deterministic, explainable evidence assessment.

    Scores are engineering heuristics, not probabilities of truth.
    """

    @staticmethod
    def classify(score: float | None) -> AssessmentLevel:
        if score is None:
            return AssessmentLevel.UNKNOWN

        if score >= 80:
            return AssessmentLevel.HIGH

        if score >= 50:
            return AssessmentLevel.MODERATE

        return AssessmentLevel.LOW

    @staticmethod
    def component(
        name: str,
        score: float | None,
        reason: str,
    ) -> ScoreComponent:
        return ScoreComponent(
            name=name,
            score=score,
            reason=reason,
            available=score is not None,
        )

    def dimension(
        self,
        dimension: ScoringDimension,
        components: list[ScoreComponent],
    ) -> DimensionScore:
        scores = [
            item.score
            for item in components
            if item.score is not None
        ]

        score = (
            round(sum(scores) / len(scores), 2)
            if scores
            else None
        )

        return DimensionScore(
            dimension=dimension,
            score=score,
            level=self.classify(score),
            components=components,
        )

    def source_credibility(
        self,
        paper: AcademicPaper | None,
    ) -> DimensionScore:
        if paper is None:
            return self.dimension(
                ScoringDimension.SOURCE_CREDIBILITY,
                [
                    self.component(
                        "Source metadata",
                        None,
                        "Matching academic paper metadata unavailable.",
                    )
                ],
            )

        components = []

        # Identifiers support traceability, not truth.
        has_identifier = bool(
            paper.doi or paper.arxiv_id
        )

        components.append(
            self.component(
                "Research identifier",
                100.0 if has_identifier else 0.0,
                (
                    "DOI or arXiv identifier is available; "
                    "this supports identification, not correctness."
                    if has_identifier
                    else "No DOI or arXiv identifier was provided."
                ),
            )
        )

        components.append(
            self.component(
                "Author metadata",
                100.0 if paper.authors else 0.0,
                (
                    "Author metadata is available; "
                    "author expertise has not been independently verified."
                    if paper.authors
                    else "Author metadata is missing."
                ),
            )
        )

        components.append(
            self.component(
                "Publication year",
                100.0 if paper.publication_year else 0.0,
                (
                    "Publication year is available."
                    if paper.publication_year
                    else "Publication year is missing."
                ),
            )
        )

        if paper.citation_count is None:
            citation_score = None
            citation_reason = "Citation count is unavailable."
        else:
            # Logarithmic heuristic with a maximum at 100 citations.
            # Zero citations does not prove poor quality.
            citation_score = round(
                min(
                    100.0,
                    100.0
                    * math.log1p(paper.citation_count)
                    / math.log1p(100),
                ),
                2,
            )
            citation_reason = (
                f"{paper.citation_count} citation(s) reported. "
                "Citation count is field- and age-dependent "
                "and is not proof of correctness."
            )

        components.append(
            self.component(
                "Citation metadata",
                citation_score,
                citation_reason,
            )
        )

        return self.dimension(
            ScoringDimension.SOURCE_CREDIBILITY,
            components,
        )

    def evidence_strength(
        self,
        claim: VerifiedClaim,
    ) -> DimensionScore:
        # The current schemas do not contain structured study design,
        # sample size, statistical power or risk-of-bias information.
        # We deliberately avoid inventing those values.

        components = [
            self.component(
                "Study design",
                None,
                "Structured study design has not been assessed.",
            ),
            self.component(
                "Sample size",
                None,
                "Structured sample-size information is unavailable.",
            ),
            self.component(
                "Statistical strength",
                None,
                "Statistical power and uncertainty have not been assessed.",
            ),
            self.component(
                "Risk of bias",
                None,
                "Formal risk-of-bias assessment is unavailable.",
            ),
        ]

        return self.dimension(
            ScoringDimension.EVIDENCE_STRENGTH,
            components,
        )

    def claim_support(
        self,
        claim: VerifiedClaim,
    ) -> DimensionScore:
        status = claim.status.value

        # Confidence scales positive support, but is not treated as
        # calibrated probability.
        if status == "supported":
            score = 100.0 * claim.confidence
            reason = (
                f"Claim marked supported with verifier confidence "
                f"{claim.confidence:.2f}."
            )

        elif status == "partially_supported":
            score = 50.0 * claim.confidence
            reason = (
                "Claim marked partially supported; "
                "a maximum partial-support weight of 50 is applied."
            )

        elif status == "contradicted":
            score = 0.0
            reason = "The source evidence contradicts the claim."

        elif status in {"insufficient_evidence", "failed"}:
            score = None
            reason = (
                f"Verification status is {status}; "
                "no reliable claim-support score is assigned."
            )

        else:
            score = None
            reason = (
                f"Unrecognized verification status: {status}."
            )

        return self.dimension(
            ScoringDimension.CLAIM_SUPPORT,
            [
                self.component(
                    "Verified claim support",
                    round(score, 2)
                    if score is not None
                    else None,
                    reason,
                )
            ],
        )

    def transparency(
        self,
        claim: VerifiedClaim,
    ) -> DimensionScore:
        checks = [
            (
                "Supporting quotation",
                bool(claim.supporting_text.strip()),
                "Original supporting text is available.",
                "Original supporting text is missing.",
            ),
            (
                "Page reference",
                claim.page_number >= 1,
                "Page reference is available.",
                "Page reference is missing.",
            ),
            (
                "Document chunk",
                bool(claim.chunk_id.strip()),
                "Document chunk reference is available.",
                "Document chunk reference is missing.",
            ),
            (
                "Source identifier",
                bool(
                    claim.source_url
                    or claim.doi
                    or claim.arxiv_id
                ),
                "At least one source locator is available.",
                "No external source locator is available.",
            ),
            (
                "Verification reasoning",
                bool(claim.reasoning.strip()),
                "Verification reasoning is available.",
                "Verification reasoning is missing.",
            ),
        ]

        return self.dimension(
            ScoringDimension.TRANSPARENCY,
            [
                self.component(
                    name,
                    100.0 if present else 0.0,
                    positive if present else negative,
                )
                for name, present, positive, negative in checks
            ],
        )

    @staticmethod
    def normalize(value: str | None) -> str:
        return " ".join(
            (value or "").lower().split()
        )

    def paper_key(
        self,
        doi: str | None,
        arxiv_id: str | None,
        title: str,
    ) -> tuple[str, str]:
        if doi:
            return ("doi", self.normalize(doi))

        if arxiv_id:
            return ("arxiv", self.normalize(arxiv_id))

        return ("title", self.normalize(title))

    def assess_claim(
        self,
        claim: VerifiedClaim,
        paper: AcademicPaper | None,
        weights: AssessmentWeights,
    ) -> ClaimAssessment:
        dimensions = [
            self.source_credibility(paper),
            self.evidence_strength(claim),
            self.claim_support(claim),
            self.transparency(claim),
        ]

        configured_weights = weights.model_dump()

        available = [
            (item, configured_weights[item.dimension.value])
            for item in dimensions
            if item.score is not None
        ]

        available_weight = sum(
            weight for _, weight in available
        )

        total_weight = sum(configured_weights.values())

        coverage = (
            round(available_weight / total_weight, 4)
            if total_weight > 0
            else 0.0
        )

        if available_weight > 0:
            overall_score = round(
                sum(
                    item.score * weight
                    for item, weight in available
                )
                / available_weight,
                2,
            )
        else:
            overall_score = None

        limitations = list(claim.limitations)

        if paper is None:
            limitations.append(
                "Matching academic source metadata was unavailable."
            )
        else:
            limitations.append(
                "Source metadata and citations are not proof "
                "of scientific correctness or peer-review quality."
            )

        limitations.append(
            "Formal methodology, sample size, statistical power "
            "and risk-of-bias assessment are unavailable."
        )

        limitations.append(
            "Verifier confidence is not a calibrated probability."
        )

        if coverage < 1:
            limitations.append(
                "Overall score excludes unavailable dimensions."
            )

        explanation = (
            "Deterministic weighted assessment based on available "
            "metadata, verification and traceability. "
            f"Configured weight coverage: {coverage:.0%}. "
            "This is not a probability that the claim is true."
        )

        return ClaimAssessment(
            claim=claim.claim,
            paper_title=claim.paper_title,
            source_url=claim.source_url,
            doi=claim.doi,
            arxiv_id=claim.arxiv_id,
            page_number=claim.page_number,
            chunk_id=claim.chunk_id,
            dimensions=dimensions,
            overall_score=overall_score,
            overall_level=self.classify(overall_score),
            coverage=coverage,
            limitations=list(dict.fromkeys(limitations)),
            explanation=explanation,
        )

    def assess(
        self,
        request: CredibilityAssessmentRequest,
    ) -> CredibilityAssessmentResult:
        warnings = []
        paper_index = {}
        ambiguous_keys = set()

        for paper in request.papers:
            key = self.paper_key(
                paper.doi,
                paper.arxiv_id,
                paper.title,
            )

            if key in paper_index:
                ambiguous_keys.add(key)
                paper_index.pop(key, None)
                continue

            if key in ambiguous_keys:
                continue

            paper_index[key] = paper

        if ambiguous_keys:
            warnings.append(
                f"{len(ambiguous_keys)} duplicate source key(s) "
                "were excluded from metadata matching."
            )

        assessments = []

        for claim in request.verified_claims:
            key = self.paper_key(
                claim.doi,
                claim.arxiv_id,
                claim.paper_title,
            )

            paper = paper_index.get(key)

            assessments.append(
                self.assess_claim(
                    claim=claim,
                    paper=paper,
                    weights=request.weights,
                )
            )

        if not assessments:
            warnings.append(
                "No verified claims were supplied for assessment."
            )

        if any(
            item.coverage < 1
            for item in assessments
        ):
            warnings.append(
                "Some scoring dimensions are unavailable; "
                "review coverage and limitations."
            )

        if any(
            item.overall_score is None
            for item in assessments
        ):
            warnings.append(
                "Some claims could not receive an overall score."
            )

        scores = [
            item.overall_score
            for item in assessments
            if item.overall_score is not None
        ]

        average_score = (
            round(sum(scores) / len(scores), 2)
            if scores
            else None
        )

        return CredibilityAssessmentResult(
            topic=request.topic,
            assessments=assessments,
            total_assessments=len(assessments),
            high=sum(
                item.overall_level == AssessmentLevel.HIGH
                for item in assessments
            ),
            moderate=sum(
                item.overall_level == AssessmentLevel.MODERATE
                for item in assessments
            ),
            low=sum(
                item.overall_level == AssessmentLevel.LOW
                for item in assessments
            ),
            unknown=sum(
                item.overall_level == AssessmentLevel.UNKNOWN
                for item in assessments
            ),
            average_score=average_score,
            warnings=warnings,
        )
