import re

from backend.app.providers.academic.base import (
    AcademicProvider,
    AcademicProviderError,
    get_response,
)
from backend.app.schemas.research import AcademicPaper


class CrossrefProvider(AcademicProvider):
    name = "crossref"

    BASE_URL = "https://api.crossref.org/works"

    @staticmethod
    def _extract_year(
        item: dict,
    ) -> int | None:
        for field in [
            "published",
            "published-online",
            "published-print",
            "issued",
        ]:
            date_parts = (
                item.get(field, {})
                .get("date-parts", [])
            )

            if date_parts and date_parts[0]:
                year = date_parts[0][0]

                if isinstance(year, int):
                    return year

        return None

    @staticmethod
    def _clean_abstract(
        value: str | None,
    ) -> str | None:
        if not value:
            return None

        cleaned = re.sub(
            r"<[^>]+>",
            " ",
            value,
        )

        return " ".join(cleaned.split()) or None

    async def search(
        self,
        query: str,
        limit: int,
    ) -> list[AcademicPaper]:

        try:
            response = await get_response(
                self.BASE_URL,
                params={
                    "query.bibliographic": query,
                    "rows": limit,
                },
            )

            payload = response.json()

            items = (
                payload.get("message", {})
                .get("items", [])
            )

            papers: list[AcademicPaper] = []

            for item in items:
                titles = item.get("title") or []

                if not titles or not titles[0]:
                    continue

                authors = []

                for author in item.get("author", []):
                    name = " ".join(
                        part
                        for part in [
                            author.get("given"),
                            author.get("family"),
                        ]
                        if part
                    )

                    if name:
                        authors.append(name)

                citation_count = item.get(
                    "is-referenced-by-count"
                )

                papers.append(
                    AcademicPaper(
                        title=titles[0],
                        authors=authors,
                        abstract=self._clean_abstract(
                            item.get("abstract")
                        ),
                        publication_year=(
                            self._extract_year(item)
                        ),
                        source=self.name,
                        url=item.get("URL"),
                        doi=item.get("DOI"),
                        citation_count=(
                            citation_count
                            if isinstance(
                                citation_count,
                                int,
                            )
                            and citation_count >= 0
                            else None
                        ),
                    )
                )

            return papers

        except Exception as exc:
            raise AcademicProviderError(
                "Crossref discovery failed."
            ) from exc