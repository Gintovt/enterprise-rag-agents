"""HTTP boundary for the Streamlit process. No vector store or model dependencies."""

from typing import TypeVar

import httpx
from pydantic import AnyHttpUrl, BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.models import Answer, Question, UploadResult

T = TypeVar("T", bound=BaseModel)


class UISettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", env_ignore_empty=True
    )
    rag_api_url: AnyHttpUrl = AnyHttpUrl("http://127.0.0.1:8000")
    max_upload_bytes: int = Field(default=5_242_880, gt=0, le=20_971_520)


class RequestFailed(Exception):
    """A user-facing error. Never include headers, document text or raw server errors."""


ERRORS = {
    401: "Check the API key in the sidebar and try again.",
    413: "This document exceeds the file, page or text limit. Try a smaller file.",
    422: "Check the input. Documents must be UTF-8 text or a readable, unencrypted PDF.",
    503: "The model or document store is unavailable. Check the API configuration.",
}


class DocumentAPI:
    def __init__(self, client: httpx.Client) -> None:
        self.client = client
        self.demo_mode = False

    def ready(self) -> bool:
        try:
            response = self.client.get("/health", timeout=3)
            data = response.json()
            if not response.is_success or not isinstance(data, dict) or data.get("status") != "ok":
                return False
            self.demo_mode = data.get("demo_mode") is True
            return True
        except (httpx.HTTPError, ValueError):
            return False

    def upload(self, name: str, content: bytes) -> UploadResult:
        return self._post("/documents/upload", UploadResult, files={"file": (name, content)})

    def ask(self, request: Question) -> Answer:
        return self._post("/chat/ask", Answer, body=request.model_dump(exclude_none=True))

    def _post(
        self,
        path: str,
        schema: type[T],
        *,
        body: dict[str, object] | None = None,
        files: dict[str, tuple[str, bytes]] | None = None,
    ) -> T:
        try:
            response = self.client.post(path, json=body, files=files)
            response.raise_for_status()
            return schema.model_validate_json(response.content)
        except httpx.HTTPStatusError as exc:
            message = ERRORS.get(
                exc.response.status_code, "The API could not process this request."
            )
            raise RequestFailed(message) from exc
        except httpx.TimeoutException as exc:
            raise RequestFailed(
                "The request timed out. Try a smaller document or fewer excerpts."
            ) from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise RequestFailed(
                "Cannot read the API response. Check the service and RAG_API_URL."
            ) from exc
