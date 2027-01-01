
import pytest

from backend.app.repositories.memory_repository import MemoryRepository
from backend.app.schemas.research_memory import (
    MemoryCreateRequest,
    MemoryType,
)
from backend.app.services.research_memory import ResearchMemoryService


@pytest.fixture
def service(tmp_path):
    repository = MemoryRepository(tmp_path / "service_test.sqlite3")
    return ResearchMemoryService(repository)


def make_request(topic="AI in Healthcare"):
    return MemoryCreateRequest(
        topic=topic,
        memory_type=MemoryType.RESEARCH_FINDING,
        content="AI can assist medical research.",
    )


def test_store_memory(service):
    saved = service.store(make_request())

    assert saved.memory_id.startswith("mem_")
    assert service.count() == 1


def test_retrieve_memory(service):
    service.store(make_request())

    result = service.retrieve("healthcare")

    assert result.total_results == 1
    assert result.memories[0].topic == "AI in Healthcare"


def test_retrieve_returns_empty_result(service):
    result = service.retrieve("unknown topic")

    assert result.total_results == 0
    assert result.memories == []


def test_get_memory(service):
    saved = service.store(make_request())

    retrieved = service.get(saved.memory_id)

    assert retrieved is not None
    assert retrieved.memory_id == saved.memory_id


def test_delete_memory(service):
    saved = service.store(make_request())

    assert service.delete(saved.memory_id) is True
    assert service.get(saved.memory_id) is None
    assert service.count() == 0


def test_duplicate_storage(service):
    first = service.store(make_request())
    second = service.store(make_request())

    assert first.memory_id == second.memory_id
    assert service.count() == 1


def test_retrieve_respects_limit(service):
    service.store(make_request("AI in Healthcare"))
    service.store(make_request("AI in Education"))

    result = service.retrieve("AI", limit=1)

    assert len(result.memories) == 1
    assert result.total_results == 1
