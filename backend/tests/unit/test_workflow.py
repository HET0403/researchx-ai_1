
import json

import pytest

from backend.app.graph.workflow import run_planning_workflow


VALID_PLAN = {
    "topic": "AI in cybersecurity",
    "objectives": [
        "Study AI security applications",
        "Examine detection methods",
        "Identify limitations",
    ],
    "search_queries": [
        "AI cybersecurity research",
        "machine learning threat detection",
        "AI security limitations",
    ],
    "evidence_requirements": [
        "Academic publications",
        "Security benchmark studies",
        "Experimental evaluations",
    ],
    "evaluation_criteria": [
        "Detection accuracy",
        "False positive rate",
        "Computational efficiency",
    ],
}


class FakeLLMProvider:
    async def generate(self, prompt, system_instruction=None):
        return json.dumps(VALID_PLAN)


@pytest.mark.asyncio
async def test_planning_workflow():
    provider = FakeLLMProvider()

    result = await run_planning_workflow(
        topic="AI in cybersecurity",
        provider=provider,
    )

    assert result["topic"] == "AI in cybersecurity"
    assert result["current_agent"] == "planning_agent"
    assert result["research_plan"].topic == "AI in cybersecurity"
    assert result["errors"] == []
