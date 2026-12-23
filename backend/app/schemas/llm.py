from pydantic import BaseModel, Field


class GenerateRequest(BaseModel):

    prompt: str = Field(
        min_length=3,
        max_length=10000,
        description="Input prompt for the AI model"
    )

    system_instruction: str | None = Field(
        default=None,
        max_length=3000
    )


class GenerateResponse(BaseModel):

    success: bool

    provider: str

    model: str

    response: str