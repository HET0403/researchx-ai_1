import re

from defusedxml import ElementTree

from backend.app.providers.academic.base import (
    AcademicProvider,
    AcademicProviderError,
    get_response,
)
from backend.app.schemas.research import AcademicPaper


class ArxivProvider(AcademicProvider):
    name = "arxiv"

    BASE_URL = "https://export.arxiv.org/api/query"

    NAMESPACES = {
        "atom": "http://www.w3.org/2005/Atom",
        "arxiv": "http://arxiv.org/schemas/atom",
    }

    @staticmethod
    def _clean_text(value: str | None) -> str:
        return " ".join((value or "").split())

    @staticmethod
    def _extract_arxiv_id(url: str) -> str | None:
        match = re.search(
            r"/abs/([^/?#]+)",
            url,
        )

        if not match:
            return None

        return match.group(1)

    async def search(
        self,
        query: str,
        limit: int,
    ) -> list[AcademicPaper]:

        safe_query = query.replace('"', " ")

        try:
            response = await get_response(
                self.BASE_URL,
                params={
                    "search_query": f'all:"{safe_query}"',
                    "start": 0,
                    "max_results": limit,
                },
            )

            root = ElementTree.fromstring(
                response.content
            )

            papers: list[AcademicPaper] = []

            entries = root.findall(
                "atom:entry",
                self.NAMESPACES,
            )

            for entry in entries:
                title = self._clean_text(
                    entry.findtext(
                        "atom:title",
                        default="",
                        namespaces=self.NAMESPACES,
                    )
                )

                if not title:
                    continue

                abstract = self._clean_text(
                    entry.findtext(
                        "atom:summary",
                        default="",
                        namespaces=self.NAMESPACES,
                    )
                )

                url = entry.findtext(
                    "atom:id",
                    default="",
                    namespaces=self.NAMESPACES,
                )

                published = entry.findtext(
                    "atom:published",
                    default="",
                    namespaces=self.NAMESPACES,
                )

                authors = [
                    self._clean_text(
                        author.findtext(
                            "atom:name",
                            default="",
                            namespaces=self.NAMESPACES,
                        )
                    )
                    for author in entry.findall(
                        "atom:author",
                        self.NAMESPACES,
                    )
                ]

                authors = [
                    author
                    for author in authors
                    if author
                ]

                pdf_url = None

                for link in entry.findall(
                    "atom:link",
                    self.NAMESPACES,
                ):
                    if (
                        link.attrib.get("title") == "pdf"
                        or link.attrib.get("type")
                        == "application/pdf"
                    ):
                        pdf_url = link.attrib.get("href")
                        break

                doi = entry.findtext(
                    "arxiv:doi",
                    default=None,
                    namespaces=self.NAMESPACES,
                )

                papers.append(
                    AcademicPaper(
                        title=title,
                        authors=authors,
                        abstract=abstract or None,
                        publication_year=(
                            int(published[:4])
                            if published[:4].isdigit()
                            else None
                        ),
                        source=self.name,
                        url=url or None,
                        pdf_url=pdf_url,
                        doi=doi,
                        arxiv_id=self._extract_arxiv_id(
                            url
                        ),
                    )
                )

            return papers

        except Exception as exc:
            raise AcademicProviderError(
                "arXiv discovery failed."
            ) from exc