from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

Route = Literal["documents", "summary", "general"]
DocumentId = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class Filters(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    document_id: DocumentId | None = None
    filename: str | None = Field(default=None, min_length=1, max_length=255)
    page: int | None = Field(default=None, ge=1)


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question: str = Field(min_length=1, max_length=2000)
    filters: Filters = Field(default_factory=Filters)
    top_k: int = Field(default=6, ge=1, le=16)


class UploadResult(BaseModel):
    document_id: DocumentId
    filename: str
    chunks: int


class Chunk(BaseModel):
    document_id: DocumentId
    filename: str
    page: int
    chunk_index: int
    text: str


class Source(Chunk):
    citation: int


class Answer(BaseModel):
    route: Route
    status: Literal["verified", "general", "no_context", "unverified"]
    answer: str
    sources: list[Source] = Field(default_factory=list)
    trace: list[str]
    context_truncated: bool = False


class Classification(BaseModel):
    route: Route


class Claim(BaseModel):
    text: str = Field(min_length=1, max_length=1200)
    citations: list[int] = Field(min_length=1, max_length=16)


class Draft(BaseModel):
    claims: list[Claim] = Field(max_length=16)


class Verdict(BaseModel):
    grounded: bool
    feedback: str = Field(max_length=1000)


class DependencyError(Exception):
    """External service failure safe to map to a generic 503."""
