from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", env_ignore_empty=True
    )

    openai_api_key: SecretStr | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    chat_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    embedding_size: int = Field(default=1536, ge=1, le=8192)
    qdrant_url: str | None = None
    qdrant_api_key: SecretStr | None = None
    qdrant_path: Path = Path("data/qdrant")
    collection: str = Field(default="business_documents", pattern=r"^[a-zA-Z0-9_-]+$")
    api_key: SecretStr | None = None
    max_upload_bytes: int = Field(default=5_242_880, gt=0, le=20_971_520)
    min_score: float = Field(default=0.25, ge=-1, le=1)
