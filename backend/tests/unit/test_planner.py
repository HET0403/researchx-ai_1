
import json

import pytest

from backend.app.agents.planner import (
    PlanningAgent,
    PlanningAgentError,
)
from backend.app.schemas.research import ResearchRequest


VALID_PLAN = {
    "topic": "Compare RAG and GraphRAG",
    "objectives": [
        "Understand RAG architecture",
        "Understand GraphRAG architecture",
        "Compare retrieval performance",
    ],
    "search_queries": [
        "RAG architecture research",
        "GraphRAG evaluation studies",
        "RAG versus GraphRAG benchmarks",
    ],
    "evidence_requirements": [
        "Peer-reviewed research",
        "Experimental benchmarks",
        "Documented limitations",
    ],
    "evaluation_criteria": [
        "Retrieval accuracy",
        "Computational efficiency",
        "Answer quality",
    ],
}


class FakeLLMProvider:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    async def generate(self, prompt, system_instruction=None):
        self.calls += 1
        response = self.responses.pop(0)
        return response


@pytest.mark.asyncio
async def test_planner_generates_valid_plan():
    provider = FakeLLMProvider([json.dumps(VALID_PLAN)])
    agent = PlanningAgent(provider)

    result = await agent.run(
        ResearchRequest(topic="Compare RAG and GraphRAG")
    )

    assert result.topic == "Compare RAG and GraphRAG"
    assert len(result.objectives) >= 3
    assert len(result.search_queries) >= 3
    assert provider.calls == 1


@pytest.mark.asyncio
async def test_planner_retries_invalid_json():
    provider = FakeLLMProvider([
        "This is not valid JSON",
        json.dumps(VALID_PLAN),
    ])

    agent = PlanningAgent(provider)

    result = await agent.run(
        ResearchRequest(topic="Compare RAG and GraphRAG")
    )

    assert result.topic == "Compare RAG and GraphRAG"
    assert provider.calls == 2


@pytest.mark.asyncio
async def test_planner_fails_after_two_invalid_responses():
    provider = FakeLLMProvider([
        "invalid response",
        "still invalid",
    ])

    agent = PlanningAgent(provider)

    with pytest.raises(PlanningAgentError):
        await agent.run(
            ResearchRequest(topic="Compare RAG and GraphRAG")
        )

    assert provider.calls == 2


def test_planner_parses_markdown_json():
    response = "```json\n" + json.dumps(VALID_PLAN) + "\n```"

    result = PlanningAgent._parse_response(response)

    assert result.topic == "Compare RAG and GraphRAG"
