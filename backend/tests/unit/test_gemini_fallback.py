from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from google.genai import errors

from backend.app.providers.llm.base import LLMProviderError
from backend.app.providers.llm.gemini import GeminiProvider


def make_provider():
    provider = GeminiProvider.__new__(GeminiProvider)

    provider.model = "primary-model"
    provider.fallback_model = "fallback-model"
    provider.temperature = 0.2
    provider.max_output_tokens = 1000
    provider.client = MagicMock()

    return provider


@pytest.mark.asyncio
async def test_primary_model_success():

    provider = make_provider()

    provider._generate_sync = MagicMock(
        return_value=SimpleNamespace(
            text="Primary response"
        )
    )

    result = await provider.generate("Test prompt")

    assert result == "Primary response"

    assert provider._generate_sync.call_count == 1

    assert (
        provider._generate_sync.call_args.args[2]
        == "primary-model"
    )


@pytest.mark.asyncio
async def test_fallback_after_503():

    provider = make_provider()

    provider._generate_sync = MagicMock(
        side_effect=[
            errors.ServerError(
                503,
                {
                    "error": {
                        "code": 503,
                        "message": "High demand",
                        "status": "UNAVAILABLE",
                    }
                },
            ),
            SimpleNamespace(
                text="Fallback response"
            ),
        ]
    )

    result = await provider.generate("Test prompt")

    assert result == "Fallback response"

    assert provider._generate_sync.call_count == 2

    attempted_models = [
        call.args[2]
        for call in provider._generate_sync.call_args_list
    ]

    assert attempted_models == [
        "primary-model",
        "fallback-model",
    ]


@pytest.mark.asyncio
async def test_non_503_does_not_fallback():

    provider = make_provider()

    provider._generate_sync = MagicMock(
        side_effect=errors.ClientError(
            429,
            {
                "error": {
                    "code": 429,
                    "message": "Quota exceeded",
                    "status": "RESOURCE_EXHAUSTED",
                }
            },
        )
    )

    with pytest.raises(LLMProviderError):
        await provider.generate("Test prompt")

    assert provider._generate_sync.call_count == 1


@pytest.mark.asyncio
async def test_both_models_unavailable():

    provider = make_provider()

    unavailable = errors.ServerError(
        503,
        {
            "error": {
                "code": 503,
                "message": "High demand",
                "status": "UNAVAILABLE",
            }
        },
    )

    provider._generate_sync = MagicMock(
        side_effect=unavailable
    )

    with pytest.raises(LLMProviderError):
        await provider.generate("Test prompt")

    assert provider._generate_sync.call_count == 2
    