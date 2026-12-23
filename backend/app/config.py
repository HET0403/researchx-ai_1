
from functools import lru_cache

from pydantic import SecretStr, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):

    app_name: str = "ResearchX AI"
    app_version: str = "0.1.0"
    app_env: str = "development"
    debug: bool = True

    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-3.8-flash"

    llm_provider: str = "gemini"

    max_output_tokens: int = Field(default=2048, ge=128, le=8192)
    llm_temperature: float = Field(default=0.2, ge=0.0, le=2.0)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
