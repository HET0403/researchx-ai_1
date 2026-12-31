from hashlib import sha256

from backend.app.schemas.contradiction import (
    ComparisonStatus,
    RelationshipType,
)
from backend.app.schemas.credibility import AssessmentLevel
from backend.app.schemas.knowledge_gap import (
    GapPriority,
    GapSourceReference,
    KnowledgeGap,
    KnowledgeGapRequest,
    KnowledgeGapResult,
    KnowledgeGapType,
    ResearchOpportunity,
)
from backend.app.schemas.verification import VerificationStatus


class KnowledgeGapDetectionService:
    """
    Deterministic knowledge gap detection using existing
    ResearchX verification, contradiction and credibility results.

    No external API or LLM calls are performed.
    """

    PRIORITIES = {
        KnowledgeGapType.CROSS_PAPER_CONTRADICTION: (
            95,
            "Conflicting findings require further investigation.",
        ),
        KnowledgeGapType.CONTRADICTED_CLAIM: (
            90,
            "The claim was contradicted during verification.",
        ),
        KnowledgeGapType.INSUFFICIENT_EVIDENCE: (
            85,
            "Available evidence was insufficient for verification.",
        ),
        KnowledgeGapType.CONTEXTUAL_UNCERTAINTY: (
            80,
            "Findings may depend on different research contexts.",
        ),
        KnowledgeGapType.NO_VERIFIED_EVIDENCE: (
            80,
            "No verified claims were available for analysis.",
        ),
        KnowledgeGapType.VERIFICATION_FAILURE: (
            75,
            "Verification did not complete successfully.",
        ),
        KnowledgeGapType.LOW_CREDIBILITY: (
            70,
            "The existing credibility assessment was low.",
        ),
        KnowledgeGapType.INCOMPLETE_COMPARISON: (
            65,
            "The relationship between findings remains unresolved.",
        ),
        KnowledgeGapType.ASSESSMENT_LIMITATION: (
            50,
            "Assessment information is incomplete.",
        ),
    }

    @staticmethod
    def _stable_id(prefix: str, value: str) -> str:
        digest = sha256(value.encode("utf-8")).hexdigest()[:20]
        return f"{prefix}_{digest}"

    @staticmethod
    def _normalize(value: str) -> str:
        return " ".join(value.casefold().split())

    @staticmethod
    def _priority(score: int) -> GapPriority:
        if score >= 80:
            return GapPriority.HIGH
        if score >= 60:
            return GapPriority.MEDIUM
        return GapPriority.LOW

    def _source(self, item) -> GapSourceReference:
        return GapSourceReference(
            claim=item.claim,
            paper_title=item.paper_title,
            source_url=item.source_url,
            doi=item.doi,
            arxiv_id=item.arxiv_id,
            page_number=item.page_number,
            chunk_id=item.chunk_id,
        )

    def _source_key(self, source: GapSourceReference) -> str:
        paper = (
            source.doi
            or source.arxiv_id
            or source.paper_title
        )
        return "|".join(
            [
                self._normalize(paper),
                self._normalize(source.claim),
                str(source.page_number or ""),
                source.chunk_id or "",
            ]
        )

    def _make_gap(
        self,
        gap_type: KnowledgeGapType,
        title: str,
        description: str,
        sources: list[GapSourceReference],
        limitations: list[str] | None = None,
        identity: str = "",
    ) -> KnowledgeGap:
        score, reason = self.PRIORITIES[gap_type]

        source_keys = sorted(
            {self._source_key(source) for source in sources}
        )

        key = "|".join(
            [
                gap_type.value,
                identity,
                *source_keys,
            ]
        )

        return KnowledgeGap(
            gap_id=self._stable_id("gap", key),
            gap_type=gap_type,
            title=title[:500],
            description=description[:4000],
            priority=self._priority(score),
            priority_score=score,
            priority_reason=reason,
            sources=sources,
            limitations=limitations or [],
        )

    def _verification_gaps(
        self,
        request: KnowledgeGapRequest,
    ) -> list[KnowledgeGap]:
        result = request.verification_result

        if result is None:
            return []

        gaps = []

        status_mapping = {
            VerificationStatus.INSUFFICIENT_EVIDENCE: (
                KnowledgeGapType.INSUFFICIENT_EVIDENCE
            ),
            VerificationStatus.VERIFICATION_FAILED: (
                KnowledgeGapType.VERIFICATION_FAILURE
            ),
            VerificationStatus.CONTRADICTED: (
                KnowledgeGapType.CONTRADICTED_CLAIM
            ),
        }

        for paper in result.paper_results:
            for claim in paper.verified_claims:
                gap_type = status_mapping.get(claim.status)

                if gap_type is None:
                    continue

                gaps.append(
                    self._make_gap(
                        gap_type=gap_type,
                        title=(
                            f"Unresolved claim: {claim.claim}"
                        ),
                        description=claim.reasoning,
                        sources=[self._source(claim)],
                        limitations=claim.limitations,
                    )
                )

        return gaps

    def _contradiction_gaps(
        self,
        request: KnowledgeGapRequest,
    ) -> list[KnowledgeGap]:
        result = request.contradiction_result

        if result is None:
            return []

        gaps = []

        for comparison in result.comparisons:
            gap_type = None

            if comparison.status != ComparisonStatus.COMPLETED:
                gap_type = (
                    KnowledgeGapType.INCOMPLETE_COMPARISON
                )

            elif comparison.relationship == RelationshipType.CONTRADICTION:
                gap_type = (
                    KnowledgeGapType.CROSS_PAPER_CONTRADICTION
                )

            elif comparison.relationship == RelationshipType.CONTEXT_DEPENDENT:
                gap_type = (
                    KnowledgeGapType.CONTEXTUAL_UNCERTAINTY
                )

            elif comparison.relationship == RelationshipType.INSUFFICIENT_EVIDENCE:
                gap_type = (
                    KnowledgeGapType.INCOMPLETE_COMPARISON
                )

            if gap_type is None:
                continue

            gaps.append(
                self._make_gap(
                    gap_type=gap_type,
                    title="Unresolved relationship between findings",
                    description=comparison.explanation,
                    sources=[
                        self._source(comparison.claim_a),
                        self._source(comparison.claim_b),
                    ],
                    limitations=[
                        *comparison.differences,
                        *comparison.contextual_factors,
                    ],
                )
            )

        return gaps

    def _credibility_gaps(
        self,
        request: KnowledgeGapRequest,
    ) -> list[KnowledgeGap]:
        result = request.credibility_result

        if result is None:
            return []

        gaps = []

        for assessment in result.assessments:
            source = self._source(assessment)

            if assessment.overall_level == AssessmentLevel.LOW:
                gaps.append(
                    self._make_gap(
                        gap_type=KnowledgeGapType.LOW_CREDIBILITY,
                        title=(
                            f"Low assessment: {assessment.claim}"
                        ),
                        description=assessment.explanation,
                        sources=[source],
                        limitations=assessment.limitations,
                    )
                )

            missing = [
                dimension.dimension.value
                for dimension in assessment.dimensions
                if dimension.score is None
            ]

            if missing:
                gaps.append(
                    self._make_gap(
                        gap_type=KnowledgeGapType.ASSESSMENT_LIMITATION,
                        title=(
                            f"Incomplete assessment: {assessment.claim}"
                        ),
                        description=(
                            "Unavailable assessment dimensions: "
                            + ", ".join(missing)
                        ),
                        sources=[source],
                        limitations=assessment.limitations,
                        identity="|".join(sorted(missing)),
                    )
                )

        return gaps

    def _deduplicate(
        self,
        gaps: list[KnowledgeGap],
    ) -> list[KnowledgeGap]:
        unique = {}

        for gap in gaps:
            if gap.gap_id not in unique:
                unique[gap.gap_id] = gap

        return sorted(
            unique.values(),
            key=lambda gap: (
                -gap.priority_score,
                gap.gap_id,
            ),
        )

    def _build_opportunities(
        self,
        gaps: list[KnowledgeGap],
        maximum: int,
    ) -> list[ResearchOpportunity]:
        opportunities = []

        for gap in gaps[:maximum]:
            if gap.sources:
                claim = gap.sources[0].claim

                if gap.gap_type == KnowledgeGapType.CROSS_PAPER_CONTRADICTION:
                    question = (
                        "What additional evidence can explain or "
                        f"resolve the conflicting findings concerning: {claim}?"
                    )

                elif gap.gap_type == KnowledgeGapType.CONTEXTUAL_UNCERTAINTY:
                    question = (
                        "Under which research conditions do the "
                        f"findings concerning '{claim}' differ?"
                    )

                else:
                    question = (
                        "What additional evidence or investigation "
                        f"is needed to address the identified gap "
                        f"concerning: {claim}?"
                    )
            else:
                question = (
                    "What relevant primary studies can provide "
                    "verifiable evidence for this research topic?"
                )

            opportunities.append(
                ResearchOpportunity(
                    opportunity_id=self._stable_id(
                        "opp",
                        gap.gap_id,
                    ),
                    research_question=question[:1000],
                    rationale=(
                        f"{gap.description} "
                        f"Priority rationale: {gap.priority_reason}"
                    )[:4000],
                    priority=gap.priority,
                    priority_score=gap.priority_score,
                    gap_ids=[gap.gap_id],
                    sources=gap.sources,
                )
            )

        return opportunities

    def detect(
        self,
        request: KnowledgeGapRequest,
    ) -> KnowledgeGapResult:
        verification = request.verification_result
        contradiction = request.contradiction_result
        credibility = request.credibility_result

        inputs = [
            item
            for item in (
                verification,
                contradiction,
                credibility,
            )
            if item is not None
        ]

        if any(item.topic != request.topic for item in inputs):
            raise ValueError(
                "All supplied result topics must match "
                "the requested research topic."
            )

        analyzed_claims = (
            sum(
                len(paper.verified_claims)
                for paper in verification.paper_results
            )
            if verification is not None
            else 0
        )

        analyzed_comparisons = (
            len(contradiction.comparisons)
            if contradiction is not None
            else 0
        )

        analyzed_assessments = (
            len(credibility.assessments)
            if credibility is not None
            else 0
        )

        gaps = [
            *self._verification_gaps(request),
            *self._contradiction_gaps(request),
            *self._credibility_gaps(request),
        ]

        if inputs and analyzed_claims == 0 and analyzed_assessments == 0 and analyzed_comparisons == 0:
            gaps.append(
                self._make_gap(
                    gap_type=KnowledgeGapType.NO_VERIFIED_EVIDENCE,
                    title="No verified evidence available",
                    description=(
                        "The supplied research results contain no "
                        "verified claims or claim assessments."
                    ),
                    sources=[],
                    identity=self._normalize(request.topic),
                )
            )

        gaps = self._deduplicate(gaps)

        opportunities = self._build_opportunities(
            gaps,
            request.max_opportunities,
        )

        warnings = []

        if not inputs:
            warnings.append(
                "No upstream research results were supplied."
            )

        if verification is None:
            warnings.append(
                "Verification result was not supplied."
            )

        if contradiction is None:
            warnings.append(
                "Contradiction result was not supplied."
            )

        if credibility is None:
            warnings.append(
                "Credibility assessment was not supplied."
            )

        return KnowledgeGapResult(
            topic=request.topic,
            gaps=gaps,
            opportunities=opportunities,
            total_gaps=len(gaps),
            total_opportunities=len(opportunities),
            high_priority_gaps=sum(
                gap.priority == GapPriority.HIGH
                for gap in gaps
            ),
            medium_priority_gaps=sum(
                gap.priority == GapPriority.MEDIUM
                for gap in gaps
            ),
            low_priority_gaps=sum(
                gap.priority == GapPriority.LOW
                for gap in gaps
            ),
            analyzed_claims=analyzed_claims,
            analyzed_comparisons=analyzed_comparisons,
            analyzed_assessments=analyzed_assessments,
            warnings=warnings,
            limitations=[
                "Gaps describe the supplied research results only.",
                "Priority scores are deterministic heuristics, "
                "not probabilities or measures of scientific importance.",
                "Unretrieved literature has not been evaluated.",
                "Opportunities are suggested questions, "
                "not independently validated novel research problems.",
            ],
        )
