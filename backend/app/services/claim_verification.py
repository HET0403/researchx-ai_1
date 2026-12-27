import json
import logging
import math
import re
from collections import defaultdict
from typing import Any

from backend.app.agents.prompts.verification_prompt import (
    VERIFICATION_SYSTEM_PROMPT,
    build_verification_prompt,
)
from backend.app.providers.llm.base import LLMProvider
from backend.app.schemas.document import (
    DocumentChunk,
    DocumentStatus,
    ProcessedDocument,
)
from backend.app.schemas.evidence import EvidenceItem
from backend.app.schemas.verification import (
    PaperVerificationResult,
    VerificationMethod,
    VerificationRequest,
    VerificationResult,
    VerificationStatus,
    VerifiedClaim,
)


logger = logging.getLogger(__name__)


class ClaimVerificationService:
    def __init__(
        self,
        llm_provider: LLMProvider,
        max_claims: int = 50,
    ):
        if max_claims < 1:
            raise ValueError("max_claims must be positive.")

        self.llm_provider = llm_provider
        self.max_claims = max_claims

    @staticmethod
    def _normalize_text(text: str) -> str:
        return " ".join(text.casefold().split())

    @staticmethod
    def _parse_json(raw_response: str) -> dict[str, Any]:
        text = raw_response.strip()

        text = re.sub(
            r"^```(?:json)?\s*",
            "",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(r"\s*```$", "", text)

        parsed = json.loads(text)

        if not isinstance(parsed, dict):
            raise ValueError(
                "Verification response must be a JSON object."
            )

        return parsed

    def _quote_exists(
        self,
        quotation: str,
        source_text: str,
    ) -> bool:
        normalized_quote = self._normalize_text(quotation)
        normalized_source = self._normalize_text(source_text)

        return bool(
            normalized_quote
            and normalized_quote in normalized_source
        )

    @staticmethod
    def _paper_key(
        paper_title: str,
        source_url: str | None,
        doi: str | None,
        arxiv_id: str | None,
    ) -> tuple[str, str | None, str | None, str | None]:
        return (
            paper_title,
            source_url,
            doi,
            arxiv_id,
        )

    def _build_chunk_index(
        self,
        documents: list[ProcessedDocument],
    ) -> dict[tuple, DocumentChunk]:
        index: dict[tuple, DocumentChunk] = {}
        ambiguous: set[tuple] = set()

        for document in documents:
            if document.status != DocumentStatus.SUCCESS:
                continue

            paper = document.paper

            paper_key = self._paper_key(
                paper.title,
                document.source_url,
                paper.doi,
                paper.arxiv_id,
            )

            for chunk in document.chunks:
                key = (
                    paper_key,
                    chunk.page_number,
                    chunk.chunk_id,
                )

                if key in ambiguous:
                    continue

                if key in index:
                    index.pop(key, None)
                    ambiguous.add(key)
                    continue

                index[key] = chunk

        return index


    @staticmethod
    def _validate_llm_result(
        data: dict[str, Any],
    ) -> tuple[
        VerificationStatus,
        float,
        str,
        list[str],
    ]:
        allowed_statuses = {
            VerificationStatus.SUPPORTED,
            VerificationStatus.PARTIALLY_SUPPORTED,
            VerificationStatus.CONTRADICTED,
            VerificationStatus.INSUFFICIENT_EVIDENCE,
        }

        status = VerificationStatus(data["status"])

        if status not in allowed_statuses:
            raise ValueError("Invalid LLM verdict.")

        confidence = data["confidence"]

        if isinstance(confidence, bool) or not isinstance(
            confidence, (int, float)
        ):
            raise ValueError("Invalid confidence type.")

        confidence = float(confidence)

        if (
            not math.isfinite(confidence)
            or not 0.0 <= confidence <= 1.0
        ):
            raise ValueError("Confidence outside valid range.")

        reasoning = data["reasoning"]

        if (
            not isinstance(reasoning, str)
            or not reasoning.strip()
            or len(reasoning.strip()) > 3000
        ):
            raise ValueError("Invalid verification reasoning.")

        limitations = data.get("limitations", [])

        if not isinstance(limitations, list):
            raise ValueError("Limitations must be a list.")

        if len(limitations) > 20:
            raise ValueError("Too many limitations.")

        if any(
            not isinstance(item, str)
            or not item.strip()
            or len(item) > 1000
            for item in limitations
        ):
            raise ValueError("Invalid limitation.")

        return (
            status,
            confidence,
            reasoning.strip(),
            [item.strip() for item in limitations],
        )

    @staticmethod
    def _make_claim(
        evidence: EvidenceItem,
        status: VerificationStatus,
        confidence: float,
        reasoning: str,
        method: VerificationMethod,
        limitations: list[str] | None = None,
    ) -> VerifiedClaim:
        return VerifiedClaim(
            claim=evidence.claim,
            supporting_text=evidence.supporting_text,
            status=status,
            confidence=confidence,
            reasoning=reasoning,
            method=method,
            paper_title=evidence.paper_title,
            source_url=evidence.source_url,
            doi=evidence.doi,
            arxiv_id=evidence.arxiv_id,
            page_number=evidence.page_number,
            chunk_id=evidence.chunk_id,
            limitations=limitations or [],
        )

    async def _verify_one(
        self,
        topic: str,
        evidence: EvidenceItem,
        chunk: DocumentChunk | None,
    ) -> VerifiedClaim:
        if chunk is None:
            return self._make_claim(
                evidence=evidence,
                status=VerificationStatus.INSUFFICIENT_EVIDENCE,
                confidence=0.0,
                reasoning=(
                    "The original referenced document chunk "
                    "is unavailable or ambiguous."
                ),
                method=VerificationMethod.RULE_BASED,
                limitations=[
                    "Source context could not be validated."
                ],
            )

        if not self._quote_exists(
            evidence.supporting_text,
            chunk.text,
        ):
            return self._make_claim(
                evidence=evidence,
                status=VerificationStatus.INSUFFICIENT_EVIDENCE,
                confidence=0.0,
                reasoning=(
                    "The supplied quotation could not be "
                    "matched to the referenced source chunk."
                ),
                method=VerificationMethod.RULE_BASED,
                limitations=[
                    "The quotation is not validated against "
                    "the supplied original text."
                ],
            )

        prompt = build_verification_prompt(
            topic=topic,
            claim=evidence.claim,
            supporting_text=evidence.supporting_text,
            paper_title=evidence.paper_title,
            source_context=chunk.text,
        )

        try:
            raw_response = await self.llm_provider.generate(
                prompt=prompt,
                system_instruction=VERIFICATION_SYSTEM_PROMPT,
            )

            data = self._parse_json(raw_response)

            (
                status,
                confidence,
                reasoning,
                limitations,
            ) = self._validate_llm_result(data)

            return self._make_claim(
                evidence=evidence,
                status=status,
                confidence=confidence,
                reasoning=reasoning,
                method=VerificationMethod.LLM_ANALYSIS,
                limitations=limitations,
            )

        except Exception as exc:
            logger.warning(
                "Claim verification failed: %s",
                type(exc).__name__,
            )

            return self._make_claim(
                evidence=evidence,
                status=VerificationStatus.VERIFICATION_FAILED,
                confidence=0.0,
                reasoning=(
                    "Independent verification could not "
                    "be completed."
                ),
                method=VerificationMethod.LLM_ANALYSIS,
                limitations=[
                    f"Verification error: {type(exc).__name__}"
                ],
            )

    @staticmethod
    def _count_statuses(
        claims: list[VerifiedClaim],
    ) -> dict[str, int]:
        counts = {
            "total_claims": len(claims),
            "supported_claims": 0,
            "partially_supported_claims": 0,
            "contradicted_claims": 0,
            "insufficient_evidence_claims": 0,
            "failed_claims": 0,
        }

        mapping = {
            VerificationStatus.SUPPORTED:
                "supported_claims",
            VerificationStatus.PARTIALLY_SUPPORTED:
                "partially_supported_claims",
            VerificationStatus.CONTRADICTED:
                "contradicted_claims",
            VerificationStatus.INSUFFICIENT_EVIDENCE:
                "insufficient_evidence_claims",
            VerificationStatus.VERIFICATION_FAILED:
                "failed_claims",
        }

        for claim in claims:
            counts[mapping[claim.status]] += 1

        return counts

    async def verify(
        self,
        request: VerificationRequest,
    ) -> VerificationResult:
        index = self._build_chunk_index(request.documents)

        grouped_claims: dict[
            tuple,
            list[VerifiedClaim],
        ] = defaultdict(list)

        warnings: list[str] = []
        all_claims: list[VerifiedClaim] = []

        for position, evidence in enumerate(request.evidence):
            paper_key = self._paper_key(
                evidence.paper_title,
                evidence.source_url,
                evidence.doi,
                evidence.arxiv_id,
            )

            if position >= self.max_claims:
                verified = self._make_claim(
                    evidence=evidence,
                    status=(
                        VerificationStatus.VERIFICATION_FAILED
                    ),
                    confidence=0.0,
                    reasoning=(
                        "Verification skipped because the "
                        "configured claim limit was reached."
                    ),
                    method=VerificationMethod.RULE_BASED,
                    limitations=[
                        "Claim was not evaluated."
                    ],
                )
            else:
                chunk_key = (
                    paper_key,
                    evidence.page_number,
                    evidence.chunk_id,
                )

                verified = await self._verify_one(
                    topic=request.topic,
                    evidence=evidence,
                    chunk=index.get(chunk_key),
                )

            grouped_claims[paper_key].append(verified)
            all_claims.append(verified)

        if len(request.evidence) > self.max_claims:
            warnings.append(
                "Some claims were not evaluated because "
                "the configured verification limit was reached."
            )

        paper_results: list[PaperVerificationResult] = []

        for paper_key, claims in grouped_claims.items():
            paper_results.append(
                PaperVerificationResult(
                    paper_title=paper_key[0],
                    verified_claims=claims,
                    **self._count_statuses(claims),
                )
            )

        return VerificationResult(
            topic=request.topic,
            paper_results=paper_results,
            warnings=warnings,
            **self._count_statuses(all_claims),
        )