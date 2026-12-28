from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", env_ignore_empty=True
    )

    demo_mode: bool = True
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

    @property
    def use_demo(self) -> bool:
        key = self.openai_api_key.get_secret_value().strip() if self.openai_api_key else ""
        return self.demo_mode or key.casefold() in {
            "",
            "none",
            "null",
            "unset",
            "demo",
            "test",
            "dummy",
            "fake",
            "mock",
            "placeholder",
            "changeme",
            "your-api-key",
            "your_api_key",
            "your_openai_api_key",
            "your_api_key_here",
            "your_openai_api_key_here",
            "sk-...",
            "sk-test",
            "sk-placeholder",
            "sk-your-api-key",
            "offline-smoke-test",
        }
