
from fastapi import APIRouter, Depends, HTTPException, status

from backend.app.schemas.research_memory import (
    MemoryCreateRequest,
    MemorySearchRequest,
    MemorySearchResult,
    ResearchMemory,
)
from backend.app.services.research_memory import ResearchMemoryService


router = APIRouter(
    prefix="/api/v1/memory",
    tags=["Research Memory"],
)


def get_memory_service() -> ResearchMemoryService:
    return ResearchMemoryService()


@router.post(
    "/",
    response_model=ResearchMemory,
    status_code=status.HTTP_201_CREATED,
)
def store_memory(
    request: MemoryCreateRequest,
    service: ResearchMemoryService = Depends(get_memory_service),
):
    return service.store(request)


@router.post(
    "/search",
    response_model=MemorySearchResult,
)
def search_memories(
    request: MemorySearchRequest,
    service: ResearchMemoryService = Depends(get_memory_service),
):
    return service.retrieve(
        query=request.query,
        limit=request.limit,
    )


@router.get(
    "/stats/count",
    response_model=dict[str, int],
)
def memory_count(
    service: ResearchMemoryService = Depends(get_memory_service),
):
    return {"total_memories": service.count()}


@router.get(
    "/{memory_id}",
    response_model=ResearchMemory,
)
def get_memory(
    memory_id: str,
    service: ResearchMemoryService = Depends(get_memory_service),
):
    memory = service.get(memory_id)

    if memory is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Research memory not found.",
        )

    return memory


@router.delete(
    "/{memory_id}",
    response_model=dict[str, str | bool],
)
def delete_memory(
    memory_id: str,
    service: ResearchMemoryService = Depends(get_memory_service),
):
    deleted = service.delete(memory_id)

    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Research memory not found.",
        )

    return {
        "message": "Research memory deleted successfully.",
        "deleted": True,
    }
