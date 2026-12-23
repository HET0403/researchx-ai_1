from backend.app.config import get_settings

from backend.app.providers.llm.gemini import GeminiProvider


def create_llm_provider():

    settings = get_settings()

    provider_name = settings.llm_provider.lower()

    if provider_name == "gemini":
        return GeminiProvider(settings)

    raise ValueError(
        f"Unsupported LLM provider: {provider_name}"
    )