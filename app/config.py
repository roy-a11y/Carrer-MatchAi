from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "CareerMatch AI"

    database_url: str = "sqlite:///./careermatch.db"

    embedding_model: str = (
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    groq_api_key: str | None = None
    groq_model: str = "openai/gpt-oss-120b"
    llm_timeout_seconds: float = 20.0
    llm_max_retries: int = 1

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore"
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
