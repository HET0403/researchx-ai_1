import asyncio
import logging

from google import genai
from google.genai import types

from backend.app.config import Settings
from backend.app.providers.llm.base import LLMProviderError


logger = logging.getLogger(__name__)


class GeminiProvider:

    def __init__(self, settings: Settings):

        if not settings.gemini_api_key:
            raise ValueError("Gemini API key is not configured.")

        self.model = settings.gemini_model

        self.client = genai.Client(
            api_key=settings.gemini_api_key.get_secret_value()
        )

        self.temperature = settings.llm_temperature
        self.max_output_tokens = settings.max_output_tokens

    async def generate(
        self,
        prompt: str,
        system_instruction: str | None = None
    ) -> str:

        try:
            response = await asyncio.to_thread(
                self._generate_sync,
                prompt,
                system_instruction
            )

            result = response.text

            if not result:
                raise LLMProviderError(
                    "The model returned an empty response."
                )

            return result

        except LLMProviderError:
            raise

        except Exception as exc:
            logger.exception("Gemini generation failed")

            raise LLMProviderError(
                "The Gemini provider request failed."
            ) from exc

    def _generate_sync(
        self,
        prompt: str,
        system_instruction: str | None
    ):

        config = types.GenerateContentConfig(
            temperature=self.temperature,
            max_output_tokens=self.max_output_tokens,
            system_instruction=system_instruction
        )

        return self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=config
        )