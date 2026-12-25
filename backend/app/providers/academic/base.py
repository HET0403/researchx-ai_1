from abc import ABC, abstractmethod

import httpx

from backend.app.schemas.research import AcademicPaper


class AcademicProviderError(Exception):
    """Raised when an academic source cannot return results."""


class AcademicProvider(ABC):
    name: str = "academic_provider"

    @abstractmethod
    async def search(
        self,
        query: str,
        limit: int,
    ) -> list[AcademicPaper]:
        raise NotImplementedError


async def get_response(
    url: str,
    params: dict,
    headers: dict | None = None,
) -> httpx.Response:
    async with httpx.AsyncClient(
        timeout=20.0,
        follow_redirects=True,
        headers={
            "User-Agent": "ResearchXAI/0.1 (academic research project)",
            **(headers or {}),
        },
    ) as client:
        response = await client.get(
            url,
            params=params,
        )
        response.raise_for_status()
        return response