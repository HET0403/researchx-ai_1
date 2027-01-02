
from backend.app.schemas.report import (
    ReportCitation,
    ReportSection,
    ReportStatistics,
    ResearchReport,
    ReportGenerationRequest,
)


class ResearchReportGenerator:
    """Build an evidence-traceable report from ResearchX results."""

    def generate(
        self,
        request: ReportGenerationRequest,
    ) -> ResearchReport:
        sections: list[ReportSection] = []
        citations: list[ReportCitation] = []
        warnings: list[str] = []
        limitations: list[str] = []

        citation_lookup: dict[tuple, str] = {}

        def add_citation(
            paper_title: str,
            source_url: str | None = None,
            doi: str | None = None,
            arxiv_id: str | None = None,
            page_number: int | None = None,
            chunk_id: str | None = None,
            claim: str | None = None,
        ) -> str:
            key = (
                paper_title,
                source_url,
                doi,
                arxiv_id,
                page_number,
                chunk_id,
                claim,
            )

            if key in citation_lookup:
                return citation_lookup[key]

            citation_id = f"REF-{len(citations) + 1:03d}"

            citations.append(
                ReportCitation(
                    citation_id=citation_id,
                    paper_title=paper_title,
                    source_url=source_url,
                    doi=doi,
                    arxiv_id=arxiv_id,
                    page_number=page_number,
                    chunk_id=chunk_id,
                    claim=claim,
                )
            )

            citation_lookup[key] = citation_id
            return citation_id

        def unique_refs(refs: list[str]) -> list[str]:
            """Return citation IDs without duplicates, preserving order."""
            return list(dict.fromkeys(refs))

        plan = request.research_plan

        if plan:
            sections.append(
                ReportSection(
                    section_id="research_plan",
                    heading="Research Plan",
                    content=(
                        "Objectives and evaluation criteria used "
                        "to guide the research."
                    ),
                    bullet_points=(
                        ["Objectives:"]
                        + plan.objectives
                        + ["Search queries:"]
                        + plan.search_queries
                        + ["Evidence requirements:"]
                        + plan.evidence_requirements
                        + ["Evaluation criteria:"]
                        + plan.evaluation_criteria
                    ),
                )
            )

        discovery = request.discovery_result

        if discovery:
            paper_points = []
            paper_refs = []

            for paper in discovery.papers:
                reference_id = add_citation(
                    paper_title=paper.title,
                    source_url=paper.url,
                    doi=paper.doi,
                    arxiv_id=paper.arxiv_id,
                )
                paper_refs.append(reference_id)

                details = (
                    f"{paper.title} [{reference_id}]"
                    f" | Authors: {', '.join(paper.authors) or 'Not provided'}"
                    f" | Year: {paper.publication_year or 'Not provided'}"
                    f" | Source: {paper.source}"
                )
                paper_points.append(details)

            sections.append(
                ReportSection(
                    section_id="academic_discovery",
                    heading="Academic Literature Discovery",
                    content=(
                        f"Discovered {len(discovery.papers)} academic papers."
                    ),
                    bullet_points=paper_points,
                    citation_ids=unique_refs(paper_refs),
                )
            )

            warnings.extend(discovery.warnings)

        evidence = request.evidence_result
        evidence_count = 0

        if evidence:
            evidence_points = []
            evidence_refs = []

            for paper_result in evidence.paper_results:
                for item in paper_result.evidence:
                    evidence_count += 1

                    reference_id = add_citation(
                        paper_title=item.paper_title,
                        source_url=item.source_url,
                        doi=item.doi,
                        arxiv_id=item.arxiv_id,
                        page_number=item.page_number,
                        chunk_id=item.chunk_id,
                        claim=item.claim,
                    )
                    evidence_refs.append(reference_id)

                    evidence_points.append(
                        f"Claim: {item.claim}\n"
                        f"Evidence: {item.supporting_text}\n"
                        f"Type: {item.evidence_type.value}\n"
                        f"Status: {item.verification_status}\n"
                        f"Reference: {reference_id}"
                    )

                warnings.extend(paper_result.warnings)

            sections.append(
                ReportSection(
                    section_id="extracted_evidence",
                    heading="Extracted Evidence",
                    content=f"Extracted {evidence_count} evidence items.",
                    bullet_points=evidence_points,
                    citation_ids=unique_refs(evidence_refs),
                )
            )

            warnings.extend(evidence.warnings)

        verification = request.verification_result

        if verification:
            claim_points = []
            verification_refs = []

            for paper_result in verification.paper_results:
                for item in paper_result.verified_claims:
                    reference_id = add_citation(
                        paper_title=item.paper_title,
                        source_url=item.source_url,
                        doi=item.doi,
                        arxiv_id=item.arxiv_id,
                        page_number=item.page_number,
                        chunk_id=item.chunk_id,
                        claim=item.claim,
                    )
                    verification_refs.append(reference_id)

                    claim_points.append(
                        f"Claim: {item.claim}\n"
                        f"Status: {item.status.value}\n"
                        f"Confidence: {item.confidence:.2f}\n"
                        f"Reasoning: {item.reasoning}\n"
                        f"Reference: {reference_id}"
                    )
                    limitations.extend(item.limitations)

                warnings.extend(paper_result.warnings)

            sections.append(
                ReportSection(
                    section_id="claim_verification",
                    heading="Claim Verification",
                    content=(
                        f"Verified claims: {verification.total_claims}. "
                        f"Supported: {verification.supported_claims}; "
                        f"partially supported: "
                        f"{verification.partially_supported_claims}; "
                        f"contradicted: {verification.contradicted_claims}; "
                        f"insufficient evidence: "
                        f"{verification.insufficient_evidence_claims}; "
                        f"failed: {verification.failed_claims}."
                    ),
                    bullet_points=claim_points,
                    citation_ids=unique_refs(verification_refs),
                )
            )

            warnings.extend(verification.warnings)

        contradiction = request.contradiction_result

        if contradiction:
            comparison_points = []
            comparison_refs = []

            for item in contradiction.comparisons:
                ref_a = add_citation(
                    paper_title=item.claim_a.paper_title,
                    source_url=item.claim_a.source_url,
                    doi=item.claim_a.doi,
                    arxiv_id=item.claim_a.arxiv_id,
                    page_number=item.claim_a.page_number,
                    chunk_id=item.claim_a.chunk_id,
                    claim=item.claim_a.claim,
                )

                ref_b = add_citation(
                    paper_title=item.claim_b.paper_title,
                    source_url=item.claim_b.source_url,
                    doi=item.claim_b.doi,
                    arxiv_id=item.claim_b.arxiv_id,
                    page_number=item.claim_b.page_number,
                    chunk_id=item.claim_b.chunk_id,
                    claim=item.claim_b.claim,
                )

                comparison_refs.extend([ref_a, ref_b])

                comparison_points.append(
                    f"Relationship: {item.relationship.value}\n"
                    f"Claim A: {item.claim_a.claim} [{ref_a}]\n"
                    f"Claim B: {item.claim_b.claim} [{ref_b}]\n"
                    f"Explanation: {item.explanation}\n"
                    f"Confidence: {item.confidence:.2f}\n"
                    f"Differences: "
                    f"{', '.join(item.differences) or 'None provided'}\n"
                    f"Context: "
                    f"{', '.join(item.contextual_factors) or 'None provided'}"
                )

            sections.append(
                ReportSection(
                    section_id="cross_paper_analysis",
                    heading="Cross-Paper Comparison and Contradictions",
                    content=(
                        f"Comparisons: {contradiction.total_comparisons}; "
                        f"contradictions: {contradiction.contradictions}; "
                        f"agreements: {contradiction.agreements}; "
                        f"partial agreements: "
                        f"{contradiction.partial_agreements}."
                    ),
                    bullet_points=comparison_points,
                    citation_ids=unique_refs(comparison_refs),
                )
            )

            warnings.extend(contradiction.warnings)

        credibility = request.credibility_result

        if credibility:
            assessment_points = []
            credibility_refs = []

            for item in credibility.assessments:
                reference_id = add_citation(
                    paper_title=item.paper_title,
                    source_url=item.source_url,
                    doi=item.doi,
                    arxiv_id=item.arxiv_id,
                    page_number=item.page_number,
                    chunk_id=item.chunk_id,
                    claim=item.claim,
                )
                credibility_refs.append(reference_id)

                assessment_points.append(
                    f"Claim: {item.claim}\n"
                    f"Overall score: "
                    f"{item.overall_score if item.overall_score is not None else 'Unknown'}\n"
                    f"Assessment: {item.overall_level.value}\n"
                    f"Coverage: {item.coverage:.2f}\n"
                    f"Explanation: {item.explanation}\n"
                    f"Reference: {reference_id}"
                )
                limitations.extend(item.limitations)

            sections.append(
                ReportSection(
                    section_id="credibility_assessment",
                    heading="Credibility and Evidence Strength",
                    content=(
                        f"Assessments: {credibility.total_assessments}; "
                        f"average score: "
                        f"{credibility.average_score if credibility.average_score is not None else 'Unknown'}; "
                        f"high: {credibility.high}; "
                        f"moderate: {credibility.moderate}; "
                        f"low: {credibility.low}; "
                        f"unknown: {credibility.unknown}."
                    ),
                    bullet_points=assessment_points,
                    citation_ids=unique_refs(credibility_refs),
                )
            )

            warnings.extend(credibility.warnings)

        gaps = request.knowledge_gap_result

        if gaps:
            gap_points = []
            gap_refs = []

            for gap in gaps.gaps:
                current_gap_refs = []

                for source in gap.sources:
                    reference_id = add_citation(
                        paper_title=source.paper_title,
                        source_url=source.source_url,
                        doi=source.doi,
                        arxiv_id=source.arxiv_id,
                        page_number=source.page_number,
                        chunk_id=source.chunk_id,
                        claim=source.claim,
                    )
                    current_gap_refs.append(reference_id)
                    gap_refs.append(reference_id)

                gap_points.append(
                    f"{gap.title}\n"
                    f"Type: {gap.gap_type.value}\n"
                    f"Priority: {gap.priority.value} "
                    f"({gap.priority_score}/100)\n"
                    f"Description: {gap.description}\n"
                    f"Reason: {gap.priority_reason}\n"
                    f"References: "
                    f"{', '.join(current_gap_refs) or 'None provided'}"
                )
                limitations.extend(gap.limitations)

            opportunity_points = [
                (
                    f"Research question: {item.research_question}\n"
                    f"Rationale: {item.rationale}\n"
                    f"Priority: {item.priority.value} "
                    f"({item.priority_score}/100)\n"
                    f"Related gaps: {', '.join(item.gap_ids)}"
                )
                for item in gaps.opportunities
            ]

            sections.append(
                ReportSection(
                    section_id="knowledge_gaps",
                    heading="Knowledge Gaps",
                    content=f"Identified {gaps.total_gaps} knowledge gaps.",
                    bullet_points=gap_points,
                    citation_ids=unique_refs(gap_refs),
                )
            )

            sections.append(
                ReportSection(
                    section_id="research_opportunities",
                    heading="Future Research Opportunities",
                    content=(
                        f"Identified {gaps.total_opportunities} "
                        "research opportunities."
                    ),
                    bullet_points=opportunity_points,
                )
            )

            warnings.extend(gaps.warnings)
            limitations.extend(gaps.limitations)

        paper_count = len(discovery.papers) if discovery else 0

        total_claims = (
            verification.total_claims if verification else 0
        )

        summary = (
            f"ResearchX analyzed the topic '{request.topic}'. "
            f"The workflow discovered {paper_count} academic papers, "
            f"extracted {evidence_count} evidence items, and processed "
            f"{total_claims} claims for verification. "
        )

        if gaps:
            summary += (
                f"It identified {gaps.total_gaps} knowledge gaps and "
                f"{gaps.total_opportunities} future research opportunities."
            )
        else:
            summary += "Knowledge-gap analysis was not supplied."

        statistics = ReportStatistics(
            total_papers=paper_count,
            total_evidence=evidence_count,
            total_claims=total_claims,
            supported_claims=(
                verification.supported_claims if verification else 0
            ),
            partially_supported_claims=(
                verification.partially_supported_claims
                if verification else 0
            ),
            contradicted_claims=(
                verification.contradicted_claims if verification else 0
            ),
            total_contradictions=(
                contradiction.contradictions if contradiction else 0
            ),
            total_credibility_assessments=(
                credibility.total_assessments if credibility else 0
            ),
            total_knowledge_gaps=gaps.total_gaps if gaps else 0,
            total_research_opportunities=(
                gaps.total_opportunities if gaps else 0
            ),
        )

        return ResearchReport(
            title=f"Research Report: {request.topic}",
            topic=request.topic,
            executive_summary=summary,
            sections=sections,
            citations=citations,
            statistics=statistics,
            warnings=list(dict.fromkeys(warnings)),
            limitations=list(dict.fromkeys(limitations)),
        )
