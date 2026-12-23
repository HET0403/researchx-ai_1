
from functools import lru_cache

from fastapi import HTTPException

from backend.app.config import get_settings
from backend.app.providers.llm.base import LLMProvider
from backend.app.providers.llm.factory import create_llm_provider


@lru_cache
def get_llm_provider() -> LLMProvider:
    settings = get_settings()

    if (
        not settings.gemini_api_key
        or not settings.gemini_api_key.get_secret_value().strip()
    ):
        raise HTTPException(
            status_code=503,
            detail="LLM provider is not configured."
        )

    try:
        return create_llm_provider()

    except ValueError:
        raise HTTPException(
            status_code=503,
            detail="Configured LLM provider is unavailable."
        )
