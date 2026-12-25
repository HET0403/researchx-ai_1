import asyncio
import logging
import re

from backend.app.providers.academic.base import (
    AcademicProvider,
)
from backend.app.schemas.research import (
    AcademicPaper,
    DiscoveryRequest,
    DiscoveryResult,
)

logger = logging.getLogger(__name__)


class AcademicDiscoveryService:

    def __init__(
        self,
        providers: list[AcademicProvider],
    ):
        self.providers = providers

    @staticmethod
    def _normalize_title(title: str) -> str:
        title = title.casefold()

        title = re.sub(
            r"[^\w\s]",
            " ",
            title,
        )

        return " ".join(title.split())

    @staticmethod
    def _normalize_doi(
        doi: str | None,
    ) -> str | None:
        if not doi:
            return None

        normalized = doi.strip().lower()

        normalized = re.sub(
            r"^(https?://(dx\.)?doi\.org/|doi:)",
            "",
            normalized,
        )

        return normalized or None

    @staticmethod
    def _normalize_arxiv_id(
        arxiv_id: str | None,
    ) -> str | None:
        if not arxiv_id:
            return None

        normalized = arxiv_id.strip().lower()

        normalized = re.sub(
            r"v\d+$",
            "",
            normalized,
        )

        return normalized or None

    def _deduplicate(
        self,
        papers: list[AcademicPaper],
    ) -> list[AcademicPaper]:

        unique: list[AcademicPaper] = []

        seen_dois: set[str] = set()
        seen_arxiv_ids: set[str] = set()
        seen_titles: set[str] = set()

        for paper in papers:
            doi = self._normalize_doi(
                paper.doi
            )

            arxiv_id = self._normalize_arxiv_id(
                paper.arxiv_id
            )

            title = self._normalize_title(
                paper.title
            )

            if (
                (doi and doi in seen_dois)
                or (
                    arxiv_id
                    and arxiv_id in seen_arxiv_ids
                )
                or title in seen_titles
            ):
                continue

            unique.append(paper)

            if doi:
                seen_dois.add(doi)

            if arxiv_id:
                seen_arxiv_ids.add(arxiv_id)

            seen_titles.add(title)

        return unique

    async def _search_provider(
        self,
        provider: AcademicProvider,
        queries: list[str],
        limit: int,
    ) -> tuple[
        list[AcademicPaper],
        list[str],
        bool,
    ]:

        collected: list[AcademicPaper] = []
        warnings: list[str] = []
        success_count = 0

        # Sequential queries within one provider
        # reduce unnecessary concurrent requests.
        for query in queries:
            try:
                papers = await provider.search(
                    query=query,
                    limit=limit,
                )

                collected.extend(papers)
                success_count += 1

            except Exception:
                logger.exception(
                    "Academic source failed: %s",
                    provider.name,
                )

                warnings.append(
                    f"{provider.name} could not "
                    f"complete query: {query}"
                )

        return (
            collected,
            warnings,
            success_count > 0,
        )

    async def discover(
        self,
        request: DiscoveryRequest,
    ) -> DiscoveryResult:

        tasks = [
            self._search_provider(
                provider=provider,
                queries=request.queries,
                limit=request.max_results_per_source,
            )
            for provider in self.providers
        ]

        provider_results = await asyncio.gather(
            *tasks
        )

        all_papers: list[AcademicPaper] = []
        all_warnings: list[str] = []

        successful_sources: list[str] = []
        failed_sources: list[str] = []

        for provider, result in zip(
            self.providers,
            provider_results,
        ):
            papers, warnings, succeeded = result

            all_papers.extend(papers)
            all_warnings.extend(warnings)

            if succeeded:
                successful_sources.append(
                    provider.name
                )
            else:
                failed_sources.append(
                    provider.name
                )

        unique_papers = self._deduplicate(
            all_papers
        )

        return DiscoveryResult(
            queries=request.queries,
            papers=unique_papers,
            successful_sources=successful_sources,
            failed_sources=failed_sources,
            warnings=all_warnings,
        )