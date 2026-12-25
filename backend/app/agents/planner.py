
import json
import logging

from pydantic import ValidationError

from backend.app.agents.base import BaseAgent
from backend.app.agents.prompts.planner_prompt import (
    PLANNER_SYSTEM_PROMPT,
)
from backend.app.providers.llm.base import (
    LLMProvider,
    LLMProviderError,
)
from backend.app.schemas.research import (
    ResearchPlan,
    ResearchRequest,
)

logger = logging.getLogger(__name__)


class PlanningAgentError(Exception):
    """Raised when the planning agent cannot create a valid plan."""


class PlanningAgent(
    BaseAgent[ResearchRequest, ResearchPlan]
):
    name = "planning_agent"

    def __init__(self, provider: LLMProvider):
        self.provider = provider

    @staticmethod
    def _parse_response(response: str) -> ResearchPlan:
        """
        Parse and validate the model's JSON response.
        Also tolerates Markdown code fences.
        """
        cleaned = response.strip()

        if cleaned.startswith("```"):
            lines = cleaned.splitlines()

            if lines and lines[0].startswith("```"):
                lines = lines[1:]

            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]

            cleaned = "\n".join(lines).strip()

        start = cleaned.find("{")
        end = cleaned.rfind("}")

        if start == -1 or end == -1 or end < start:
            raise ValueError("No JSON object found in model response.")

        payload = json.loads(cleaned[start:end + 1])

        return ResearchPlan.model_validate(payload)

    async def run(
        self,
        input_data: ResearchRequest
    ) -> ResearchPlan:

        topic = input_data.topic.strip()

        prompt = (
            f"Create a detailed academic research plan "
            f"for the following topic:\n\n{topic}"
        )

        for attempt in range(2):
            try:
                response = await self.provider.generate(
                    prompt=prompt,
                    system_instruction=PLANNER_SYSTEM_PROMPT,
                )

                return self._parse_response(response)

            except LLMProviderError:
                logger.exception("Planning agent LLM request failed")
                raise

            except (ValueError, ValidationError) as exc:
                logger.warning(
                    "Invalid planning response on attempt %s: %s",
                    attempt + 1,
                    exc,
                )

                if attempt == 0:
                    prompt = (
                        f"{prompt}\n\n"
                        "Your previous response was invalid. "
                        "Return corrected JSON matching every required "
                        "field and list-length constraint. "
                        "Return JSON only."
                    )

        raise PlanningAgentError(
            "The AI could not generate a valid research plan."
        )
