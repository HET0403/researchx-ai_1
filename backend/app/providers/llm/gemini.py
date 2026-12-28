import asyncio
import logging

from google import genai
from google.genai import errors, types

from backend.app.config import Settings
from backend.app.providers.llm.base import LLMProviderError


logger = logging.getLogger(__name__)


class GeminiProvider:
    """
    Gemini provider with automatic fallback for
    temporary upstream service unavailability.
    """

    def __init__(self, settings: Settings):

        if not settings.gemini_api_key:
            raise ValueError("Gemini API key is not configured.")

        self.model = settings.gemini_model

        # Fallback for temporary capacity failures.
        # Can be made configurable in a later phase.
        self.fallback_model = "gemini-3.5-flash-lite"

        self.client = genai.Client(
            api_key=settings.gemini_api_key.get_secret_value(),
            http_options=types.HttpOptions(
            timeout=90_000,
    ),
        )

        self.temperature = settings.llm_temperature
        self.max_output_tokens = settings.max_output_tokens

    async def generate(
        self,
        prompt: str,
        system_instruction: str | None = None
    ) -> str:

        models = list(
            dict.fromkeys([
                self.model,
                self.fallback_model,
            ])
        )

        for index, model in enumerate(models):

            try:
                logger.info(
                    "Attempting Gemini generation with model: %s",
                    model,
                )

                response = await asyncio.to_thread(
                    self._generate_sync,
                    prompt,
                    system_instruction,
                    model,
                )

                result = response.text

                if not result:
                    raise LLMProviderError(
                        "The model returned an empty response."
                    )

                logger.info(
                    "Gemini generation succeeded with model: %s",
                    model,
                )

                return result

            except errors.ServerError as exc:

                # Only fallback for HTTP 503.
                # Do not hide authentication, quota,
                # validation or configuration errors.
                if (
                    exc.code == 503
                    and index < len(models) - 1
                ):
                    logger.warning(
                        "Model %s unavailable (503). "
                        "Trying fallback model %s.",
                        model,
                        models[index + 1],
                    )
                    continue

                logger.exception(
                    "Gemini server error with model: %s",
                    model,
                )

                raise LLMProviderError(
                    f"Gemini server unavailable: {model}"
                ) from exc

            except LLMProviderError:
                raise

            except Exception as exc:
                logger.exception(
                    "Gemini generation failed with model: %s",
                    model,
                )

                raise LLMProviderError(
                    "The Gemini provider request failed."
                ) from exc

        raise LLMProviderError(
            "All configured Gemini models are unavailable."
        )

    def _generate_sync(
        self,
        prompt: str,
        system_instruction: str | None,
        model: str,
    ):

        config = types.GenerateContentConfig(
            temperature=self.temperature,
            max_output_tokens=self.max_output_tokens,
            system_instruction=system_instruction,
        )

        return self.client.models.generate_content(
            model=model,
            contents=prompt,
            config=config,
        )