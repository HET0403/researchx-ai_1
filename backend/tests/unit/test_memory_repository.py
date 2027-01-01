
import pytest

from backend.app.repositories.memory_repository import MemoryRepository
from backend.app.schemas.research_memory import (
    MemoryCreateRequest,
    MemorySource,
    MemoryType,
)


@pytest.fixture
def repository(tmp_path):
    return MemoryRepository(tmp_path / "test_memory.sqlite3")


def make_request(**overrides):
    data = {
        "topic": "AI in Healthcare",
        "memory_type": MemoryType.VERIFIED_CLAIM,
        "content": "AI models can support medical diagnosis.",
        "sources": [
            MemorySource(
                paper_title="AI Healthcare Research",
                source_url="https://example.com/paper",
                doi="10.1234/example",
            )
        ],
        "metadata": {"confidence": "high"},
    }
    data.update(overrides)
    return MemoryCreateRequest(**data)


def test_repository_starts_empty(repository):
    assert repository.count() == 0


def test_save_and_get_memory(repository):
    request = make_request()

    saved = repository.save(request)
    retrieved = repository.get(saved.memory_id)

    assert retrieved is not None
    assert retrieved.memory_id == saved.memory_id
    assert retrieved.topic == request.topic
    assert retrieved.content == request.content
    assert retrieved.memory_type == request.memory_type
    assert retrieved.sources[0].paper_title == "AI Healthcare Research"
    assert retrieved.metadata == {"confidence": "high"}
    assert repository.count() == 1


def test_duplicate_memory_is_not_saved(repository):
    first = repository.save(make_request())
    second = repository.save(make_request())

    assert first.memory_id == second.memory_id
    assert repository.count() == 1


def test_fingerprint_ignores_topic_and_content_case_and_whitespace(repository):
    first = repository.save(make_request())

    second = repository.save(
        make_request(
            topic="  ai   in healthcare ",
            content=" AI models CAN support medical diagnosis. ",
        )
    )

    assert first.memory_id == second.memory_id
    assert repository.count() == 1


def test_search_finds_topic_and_content(repository):
    repository.save(make_request())

    topic_results = repository.search("healthcare")
    content_results = repository.search("diagnosis")
    missing_results = repository.search("quantum physics")

    assert len(topic_results) == 1
    assert len(content_results) == 1
    assert missing_results == []


def test_search_respects_limit(repository):
    repository.save(make_request())
    repository.save(
        make_request(
            topic="AI in Education",
            content="AI systems can support personalized learning.",
        )
    )

    results = repository.search("AI", limit=1)

    assert len(results) == 1


def test_search_empty_query_returns_empty_list(repository):
    assert repository.search("   ") == []


def test_delete_memory(repository):
    saved = repository.save(make_request())

    assert repository.delete(saved.memory_id) is True
    assert repository.get(saved.memory_id) is None
    assert repository.count() == 0

    assert repository.delete(saved.memory_id) is False


def test_memory_persists_after_repository_reinitialization(tmp_path):
    database_path = tmp_path / "persistent_memory.sqlite3"

    first_repository = MemoryRepository(database_path)
    saved = first_repository.save(make_request())

    second_repository = MemoryRepository(database_path)
    retrieved = second_repository.get(saved.memory_id)

    assert retrieved is not None
    assert retrieved.memory_id == saved.memory_id
    assert second_repository.count() == 1



def test_search_query_is_parameterized(repository):
    repository.save(make_request())

    results = repository.search(
        "' OR 1=1; DROP TABLE research_memories; --"
    )

    # Search input must not execute SQL or damage the database.
    assert repository.count() == 1
    assert repository.get(results[0].memory_id) is not None
