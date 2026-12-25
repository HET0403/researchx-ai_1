import json

import pytest

from backend.app.graph.workflow import (
    run_discovery_workflow,
)

from backend.app.schemas.research import (
    AcademicPaper,
)

from backend.app.services.discovery import (
    AcademicDiscoveryService,
)


VALID_PLAN = {
    "topic": "Compare RAG and GraphRAG",
    "objectives": [
        "Study RAG",
        "Study GraphRAG",
        "Compare their performance",
    ],
    "search_queries": [
        "RAG research",
        "GraphRAG research",
        "RAG GraphRAG comparison",
    ],
    "evidence_requirements": [
        "Academic papers",
        "Benchmark results",
        "Experimental evidence",
    ],
    "evaluation_criteria": [
        "Accuracy",
        "Efficiency",
        "Scalability",
    ],
}


class FakeLLMProvider:

    async def generate(
        self,
        prompt,
        system_instruction=None,
    ):
        return json.dumps(VALID_PLAN)


class FakeAcademicProvider:

    name = "fake_academic"

    async def search(self, query, limit):
        return [
            AcademicPaper(
                title="RAG comparison research",
                source=self.name,
            )
        ]


@pytest.mark.asyncio
async def test_combined_research_workflow():

    llm_provider = FakeLLMProvider()

    service = AcademicDiscoveryService(
        providers=[
            FakeAcademicProvider()
        ]
    )

    result = await run_discovery_workflow(
        topic="Compare RAG and GraphRAG",
        provider=llm_provider,
        discovery_service=service,
    )

    assert result["current_agent"] == (
        "discovery_agent"
    )

    assert result["research_plan"].topic == (
        "Compare RAG and GraphRAG"
    )

    assert (
        result["discovery_result"].total_papers
        == 1
    )

    assert result["errors"] == []