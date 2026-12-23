
import logging

from fastapi import APIRouter, Depends, HTTPException

from backend.app.api.dependencies import get_llm_provider
from backend.app.config import get_settings
from backend.app.providers.llm.base import (
    LLMProvider,
    LLMProviderError,
)
from backend.app.schemas.llm import (
    GenerateRequest,
    GenerateResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/v1/llm",
    tags=["LLM"]
)


@router.post("/generate", response_model=GenerateResponse)
async def generate_response(
    request: GenerateRequest,
    provider: LLMProvider = Depends(get_llm_provider)
):
    try:
        result = await provider.generate(
            prompt=request.prompt,
            system_instruction=request.system_instruction
        )

        settings = get_settings()

        return GenerateResponse(
            success=True,
            provider=settings.llm_provider,
            model=settings.gemini_model,
            response=result
        )

    except LLMProviderError:
        logger.exception("LLM request failed")

        raise HTTPException(
            status_code=502,
            detail="The AI provider could not complete the request."
        )
