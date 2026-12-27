
import json
import re

from backend.app.providers.llm.base import LLMProvider
from backend.app.schemas.document import (
    DocumentStatus,
    ProcessedDocument,
)
from backend.app.schemas.evidence import (
    EvidenceExtractionRequest,
    EvidenceExtractionResult,
    EvidenceItem,
    EvidenceStatus,
    PaperEvidenceResult,
)


class EvidenceExtractionService:
    """
    Extracts structured evidence from page-aware PDF chunks.

    Every supporting quotation is checked against its original
    chunk before it is accepted.
    """

    SYSTEM_INSTRUCTION = """
You are ResearchX AI, an academic evidence extraction assistant.

Extract factual claims explicitly supported by the supplied text.
Do not invent facts, citations, statistics, or quotations.
Do not use outside knowledge.
Return only valid JSON.
"""

    def __init__(
        self,
        llm_provider: LLMProvider,
        max_evidence_per_chunk: int = 5,
    ):
        if max_evidence_per_chunk < 1:
            raise ValueError(
                "max_evidence_per_chunk must be positive."
            )

        self.llm_provider = llm_provider
        self.max_evidence_per_chunk = max_evidence_per_chunk

    @staticmethod
    def _normalize_text(text: str) -> str:
        return " ".join(text.casefold().split())

    @staticmethod
    def _parse_json(response: str) -> dict:
        cleaned = response.strip()

        if cleaned.startswith("```"):
            cleaned = re.sub(
                r"^```(?:json)?\s*",
                "",
                cleaned,
                flags=re.IGNORECASE,
            )
            cleaned = re.sub(r"\s*```$", "", cleaned)

        parsed = json.loads(cleaned)

        if not isinstance(parsed, dict):
            raise ValueError("LLM response must be a JSON object.")

        return parsed

    def _build_prompt(
        self,
        topic: str,
        paper_title: str,
        page_number: int,
        chunk_text: str,
    ) -> str:

        return f"""
Research topic:
{topic}

Paper title:
{paper_title}

Page number:
{page_number}

Extract up to {self.max_evidence_per_chunk} distinct evidence
items from the following original academic text.

Return this exact JSON structure:

{{
  "evidence": [
    {{
      "claim": "A concise factual claim supported by the text.",
      "supporting_text": "An exact quotation copied from the text.",
      "evidence_type": "experimental_finding"
    }}
  ]
}}

Allowed evidence_type values:
- experimental_finding
- empirical_result
- statistical_result
- methodological
- observation
- limitation
- conclusion
- other

Rules:
1. Only extract claims supported by this text.
2. supporting_text must be copied exactly from the supplied text.
3. Do not fabricate quotations or statistics.
4. If no useful evidence exists, return an empty evidence array.
5. Do not include Markdown or explanations outside JSON.

Original text:
<source_text>
{chunk_text}
</source_text>
"""

    async def _extract_chunk(
        self,
        topic: str,
        document: ProcessedDocument,
        chunk,
    ) -> tuple[list[EvidenceItem], str | None]:

        prompt = self._build_prompt(
            topic=topic,
            paper_title=document.paper.title,
            page_number=chunk.page_number,
            chunk_text=chunk.text,
        )

        response = await self.llm_provider.generate(
            prompt=prompt,
            system_instruction=self.SYSTEM_INSTRUCTION,
        )

        parsed = self._parse_json(response)
        raw_evidence = parsed.get("evidence")

        if not isinstance(raw_evidence, list):
            raise ValueError(
                "LLM response must contain an evidence list."
            )

        evidence_items: list[EvidenceItem] = []
        source_normalized = self._normalize_text(chunk.text)

        for item in raw_evidence[:self.max_evidence_per_chunk]:

            if not isinstance(item, dict):
                continue

            claim = item.get("claim")
            supporting_text = item.get("supporting_text")
            evidence_type = item.get("evidence_type", "other")

            if not isinstance(claim, str) or not claim.strip():
                continue

            if (
                not isinstance(supporting_text, str)
                or not supporting_text.strip()
            ):
                continue

            # Validate that the quotation really exists in the
            # original source chunk, allowing whitespace differences.
            quote_normalized = self._normalize_text(supporting_text)

            if not quote_normalized:
                continue

            if quote_normalized not in source_normalized:
                continue

            evidence_items.append(
                EvidenceItem(
                    claim=claim.strip(),
                    supporting_text=supporting_text.strip(),
                    evidence_type=evidence_type,
                    paper_title=document.paper.title,
                    source_url=document.source_url,
                    doi=document.paper.doi,
                    arxiv_id=document.paper.arxiv_id,
                    page_number=chunk.page_number,
                    chunk_id=chunk.chunk_id,
                    verification_status="quote_validated",
                )
            )

        return evidence_items, None

    async def extract(
        self,
        request: EvidenceExtractionRequest,
    ) -> EvidenceExtractionResult:

        paper_results: list[PaperEvidenceResult] = []
        all_warnings: list[str] = []

        for document in request.papers:

            if document.status != DocumentStatus.SUCCESS:
                paper_results.append(
                    PaperEvidenceResult(
                        paper_title=document.paper.title,
                        status=EvidenceStatus.SKIPPED,
                        warnings=[
                            "Document was not successfully processed."
                        ],
                    )
                )
                continue

            paper_evidence: list[EvidenceItem] = []
            warnings: list[str] = []
            processed_chunks = 0
            failed_chunks = 0

            for chunk in document.chunks:
                processed_chunks += 1

                try:
                    extracted, _ = await self._extract_chunk(
                        topic=request.topic,
                        document=document,
                        chunk=chunk,
                    )
                    paper_evidence.extend(extracted)

                except Exception as exc:
                    failed_chunks += 1
                    warnings.append(
                        f"Chunk {chunk.chunk_id} extraction failed: "
                        f"{type(exc).__name__}"
                    )

            if failed_chunks == processed_chunks and processed_chunks:
                status = EvidenceStatus.FAILED

            elif paper_evidence and warnings:
                status = EvidenceStatus.PARTIAL

            elif paper_evidence:
                status = EvidenceStatus.EXTRACTED

            elif failed_chunks:
                status = EvidenceStatus.PARTIAL

            else:
                status = EvidenceStatus.NO_EVIDENCE

            paper_results.append(
                PaperEvidenceResult(
                    paper_title=document.paper.title,
                    status=status,
                    evidence=paper_evidence,
                    processed_chunks=processed_chunks,
                    warnings=warnings,
                )
            )

            all_warnings.extend(
                f"{document.paper.title}: {warning}"
                for warning in warnings
            )

        total_evidence = sum(
            len(result.evidence)
            for result in paper_results
        )

        return EvidenceExtractionResult(
            topic=request.topic,
            paper_results=paper_results,
            total_papers=len(request.papers),
            total_evidence=total_evidence,
            warnings=all_warnings,
        )
