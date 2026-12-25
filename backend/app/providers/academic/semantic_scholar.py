from backend.app.providers.academic.base import (
    AcademicProvider,
    AcademicProviderError,
    get_response,
)
from backend.app.schemas.research import AcademicPaper


class SemanticScholarProvider(AcademicProvider):
    name = "semantic_scholar"

    BASE_URL = (
        "https://api.semanticscholar.org"
        "/graph/v1/paper/search"
    )

    async def search(
        self,
        query: str,
        limit: int,
    ) -> list[AcademicPaper]:

        try:
            response = await get_response(
                self.BASE_URL,
                params={
                    "query": query,
                    "limit": limit,
                    "fields": (
                        "title,authors,abstract,year,"
                        "url,citationCount,"
                        "externalIds,openAccessPdf"
                    ),
                },
            )

            payload = response.json()
            items = payload.get("data", [])

            papers: list[AcademicPaper] = []

            for item in items:
                title = item.get("title")

                if not title:
                    continue

                external_ids = (
                    item.get("externalIds") or {}
                )

                open_access_pdf = (
                    item.get("openAccessPdf") or {}
                )

                citation_count = item.get(
                    "citationCount"
                )

                papers.append(
                    AcademicPaper(
                        title=title,
                        authors=[
                            author["name"]
                            for author in (
                                item.get("authors") or []
                            )
                            if author.get("name")
                        ],
                        abstract=item.get("abstract"),
                        publication_year=item.get("year"),
                        source=self.name,
                        url=item.get("url"),
                        pdf_url=open_access_pdf.get("url"),
                        doi=external_ids.get("DOI"),
                        arxiv_id=external_ids.get("ArXiv"),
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
                "Semantic Scholar discovery failed."
            ) from exc