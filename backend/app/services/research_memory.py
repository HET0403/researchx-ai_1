
from backend.app.repositories.memory_repository import MemoryRepository
from backend.app.schemas.research_memory import (
    MemoryCreateRequest,
    MemorySearchResult,
    ResearchMemory,
)


class ResearchMemoryService:
    """Business logic for storing and retrieving research memories."""

    def __init__(self, repository: MemoryRepository | None = None):
        self.repository = repository or MemoryRepository()

    def store(self, request: MemoryCreateRequest) -> ResearchMemory:
        return self.repository.save(request)

    def retrieve(
        self,
        query: str,
        limit: int = 10,
    ) -> MemorySearchResult:
        memories = self.repository.search(query=query, limit=limit)

        return MemorySearchResult(
            query=query,
            memories=memories,
            total_results=len(memories),
        )

    def get(self, memory_id: str) -> ResearchMemory | None:
        return self.repository.get(memory_id)

    def delete(self, memory_id: str) -> bool:
        return self.repository.delete(memory_id)

    def count(self) -> int:
        return self.repository.count()
