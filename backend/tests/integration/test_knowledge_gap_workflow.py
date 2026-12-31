import pytest

from backend.app.graph.nodes import knowledge_gap_detection_node
from backend.app.schemas.knowledge_gap import KnowledgeGapResult


@pytest.mark.asyncio
async def test_knowledge_gap_node_with_empty_state():
    topic = "Artificial intelligence research"

    state = {
        "topic": topic,
        "errors": ["Previous warning"],
    }

    update = await knowledge_gap_detection_node(state)

    result = update["knowledge_gap_result"]

    assert isinstance(result, KnowledgeGapResult)
    assert result.topic == topic
    assert result.total_gaps == 0
    assert update["current_agent"] == "knowledge_gap_agent"
    assert "Previous warning" in update["errors"]
    assert len(result.warnings) == 4


@pytest.mark.asyncio
async def test_knowledge_gap_node_propagates_verification_result():
    from backend.app.schemas.verification import VerificationResult

    topic = "Artificial intelligence research"

    state = {
        "topic": topic,
        "verification_result": VerificationResult(
            topic=topic,
            paper_results=[],
        ),
        "errors": [],
    }

    update = await knowledge_gap_detection_node(state)

    result = update["knowledge_gap_result"]

    assert result.topic == topic
    assert result.total_gaps == 1
    assert result.gaps[0].gap_type.value == "no_verified_evidence"
