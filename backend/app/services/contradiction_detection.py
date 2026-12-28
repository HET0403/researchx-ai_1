
import asyncio
import json
import logging
import math
import re

from backend.app.agents.prompts.contradiction_prompt import (
    CONTRADICTION_SYSTEM_PROMPT,
    build_contradiction_prompt,
)
from backend.app.providers.llm.base import LLMProvider
from backend.app.schemas.contradiction import (
    ClaimComparison,
    ClaimReference,
    ComparisonStatus,
    ContradictionRequest,
    ContradictionResult,
    RelationshipType,
)
from backend.app.services.claim_pairing import (
    select_claim_pairs,
)


logger = logging.getLogger(__name__)


class ContradictionDetectionService:
    def __init__(
        self,
        llm_provider: LLMProvider,
        timeout_seconds: float = 100.0,
        concurrency: int = 2,
    ):
        if timeout_seconds <= 0:
            raise ValueError("Invalid timeout")

        if concurrency < 1:
            raise ValueError("Invalid concurrency")

        self.llm_provider = llm_provider
        self.timeout_seconds = timeout_seconds
        self.semaphore = asyncio.Semaphore(concurrency)

    @staticmethod
    def _parse_json(raw: str) -> dict:
        raw = raw.strip()

        if len(raw) > 30000:
            raise ValueError("Response too large")

        raw = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            raw,
            flags=re.IGNORECASE,
        )

        data = json.loads(raw)

        if not isinstance(data, dict):
            raise ValueError("Expected JSON object")

        return data

    @staticmethod
    def _validate_response(
        data: dict,
    ) -> tuple[
        RelationshipType,
        float,
        str,
        list[str],
        list[str],
    ]:
        relationship = RelationshipType(
            data["relationship"]
        )

        confidence = data["confidence"]

        if (
            isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or not math.isfinite(confidence)
            or not 0 <= confidence <= 1
        ):
            raise ValueError("Invalid confidence")

        explanation = data["explanation"]

        if (
            not isinstance(explanation, str)
            or not explanation.strip()
            or len(explanation) > 4000
        ):
            raise ValueError("Invalid explanation")

        def validate_list(name: str) -> list[str]:
            values = data[name]

            if (
                not isinstance(values, list)
                or len(values) > 20
            ):
                raise ValueError(f"Invalid {name}")

            cleaned = []

            for value in values:
                if (
                    not isinstance(value, str)
                    or not value.strip()
                    or len(value) > 1000
                ):
                    raise ValueError(
                        f"Invalid {name} item"
                    )

                cleaned.append(value.strip())

            return cleaned

        return (
            relationship,
            float(confidence),
            explanation.strip(),
            validate_list("differences"),
            validate_list("contextual_factors"),
        )

    async def _compare(
        self,
        topic: str,
        claim_a: ClaimReference,
        claim_b: ClaimReference,
    ) -> ClaimComparison:
        prompt = build_contradiction_prompt(
            topic=topic,
            claim_a=claim_a.model_dump(mode="json"),
            claim_b=claim_b.model_dump(mode="json"),
        )

        try:
            async with self.semaphore:
                raw = await asyncio.wait_for(
                    self.llm_provider.generate(
                        prompt=prompt,
                        system_instruction=(
                            CONTRADICTION_SYSTEM_PROMPT
                        ),
                    ),
                    timeout=self.timeout_seconds,
                )

            data = self._parse_json(raw)

            (
                relationship,
                confidence,
                explanation,
                differences,
                contextual_factors,
            ) = self._validate_response(data)

            return ClaimComparison(
                claim_a=claim_a,
                claim_b=claim_b,
                relationship=relationship,
                confidence=confidence,
                explanation=explanation,
                differences=differences,
                contextual_factors=contextual_factors,
                status=ComparisonStatus.COMPLETED,
            )

        except asyncio.TimeoutError:
            logger.warning(
                "Claim comparison timed out after %s seconds.",
                self.timeout_seconds,
            )

            return ClaimComparison(
                claim_a=claim_a,
                claim_b=claim_b,
                relationship=(
                    RelationshipType.INSUFFICIENT_EVIDENCE
                ),
                confidence=0.0,
                explanation=(
                    f"Comparison timed out after "
                    f"{self.timeout_seconds:g} seconds. "
                    "No scientific classification was completed."
                ),
                differences=[],
                contextual_factors=[],
                status=ComparisonStatus.FAILED,
            )

        except Exception as exc:
            logger.exception(
                "Claim comparison failed: %s: %s",
                type(exc).__name__,
                str(exc),
            )

            return ClaimComparison(
                claim_a=claim_a,
                claim_b=claim_b,
                relationship=(
                    RelationshipType.INSUFFICIENT_EVIDENCE
                ),
                confidence=0.0,
                explanation=(
                    "Comparison could not be completed."
                ),
                differences=[],
                contextual_factors=[],
                status=ComparisonStatus.FAILED,
            )

    async def analyze(
        self,
        request: ContradictionRequest,
    ) -> ContradictionResult:
        pairs = select_claim_pairs(request)

        if not pairs:
            return ContradictionResult(
                topic=request.topic,
                warnings=[
                    "No eligible cross-paper claim pairs found."
                ],
            )

        comparisons = await asyncio.gather(
            *[
                self._compare(
                    request.topic,
                    claim_a,
                    claim_b,
                )
                for claim_a, claim_b in pairs
            ]
        )

        completed = [
            comparison
            for comparison in comparisons
            if comparison.status == ComparisonStatus.COMPLETED
        ]

        def count(
            relationship: RelationshipType,
        ) -> int:
            return sum(
                comparison.relationship == relationship
                for comparison in completed
            )

        failed = sum(
            comparison.status == ComparisonStatus.FAILED
            for comparison in comparisons
        )

        warnings = []

        if failed:
            warnings.append(
                f"{failed} comparison(s) could not be completed."
            )

        return ContradictionResult(
            topic=request.topic,
            comparisons=comparisons,
            total_comparisons=len(comparisons),
            contradictions=count(
                RelationshipType.CONTRADICTION
            ),
            agreements=count(
                RelationshipType.AGREEMENT
            ),
            partial_agreements=count(
                RelationshipType.PARTIAL_AGREEMENT
            ),
            context_dependent=count(
                RelationshipType.CONTEXT_DEPENDENT
            ),
            unrelated=count(
                RelationshipType.UNRELATED
            ),
            insufficient_evidence=count(
                RelationshipType.INSUFFICIENT_EVIDENCE
            ),
            failed_comparisons=failed,
            skipped_comparisons=0,
            warnings=warnings,
        )
