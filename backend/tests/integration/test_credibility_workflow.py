import pytest

from backend.app.graph.nodes import credibility_assessment_node
from backend.app.schemas.verification import VerificationResult


@pytest.mark.asyncio
async def test_credibility_node_with_empty_verification():
    topic = "Artificial intelligence research"

    state = {
        "topic": topic,
        "verification_result": VerificationResult(
            topic=topic,
            paper_results=[],
        ),
        "errors": ["Previous warning"],
    }

    update = await credibility_assessment_node(state)

    result = update["credibility_result"]

    assert result.topic == topic
    assert result.total_assessments == 0
    assert result.assessments == []
    assert update["current_agent"] == "credibility_assessment_agent"
    assert "Previous warning" in update["errors"]
    assert any(
        "No verified claims" in warning
        for warning in result.warnings
    )


@pytest.mark.asyncio
async def test_credibility_node_requires_verification():
    state = {
        "topic": "Artificial intelligence research",
        "errors": [],
    }

    with pytest.raises(ValueError, match="Verification result"):
        await credibility_assessment_node(state)
