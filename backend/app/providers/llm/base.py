from typing import Protocol


class LLMProvider(Protocol):

    async def generate(
        self,
        prompt: str,
        system_instruction: str | None = None
    ) -> str:
        ...


class LLMProviderError(Exception):
    """Raised when an LLM provider request fails."""
    pass