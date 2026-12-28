from collections import deque
from collections.abc import Iterator
from pathlib import Path
from typing import TypeVar
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel, SecretStr

from app.config import Settings
from app.main import create_app
from app.models import Claim, Classification, DependencyError, Draft, Verdict

T = TypeVar("T", bound=BaseModel)


class FakeProvider:
    def __init__(self) -> None:
        self.replies: deque[BaseModel] = deque()
        self.calls: list[dict[str, object]] = []
        self.embeddings: list[list[str]] = []

    def complete(self, instruction: str, data: dict[str, object], schema: type[T]) -> T:
        self.calls.append(data)
        reply = self.replies.popleft()
        assert isinstance(reply, schema)
        return reply

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.embeddings.append(texts)
        return [[0.0, 1.0] if "legal" in t.lower() else [1.0, 0.0] for t in texts]


@pytest.fixture
def model() -> FakeProvider:
    return FakeProvider()


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        qdrant_url=None,
        qdrant_path=tmp_path / "vectors",
        api_key=None,
        openai_api_key=None,
        embedding_size=2,
        max_upload_bytes=6000,
        min_score=0.2,
        collection="test",
    )


@pytest.fixture
def client(settings: Settings, model: FakeProvider) -> Iterator[TestClient]:
    with TestClient(create_app(settings, model)) as http:
        yield http


def upload(client: TestClient, name: str = "sales.txt", text: str = "Revenue grew 8%.") -> str:
    response = client.post("/documents/upload", files={"file": (name, text.encode())})
    assert response.status_code == 201
    return str(response.json()["document_id"])


DOC = Classification(route="documents")
SUMMARY = Classification(route="summary")
PASS = Verdict(grounded=True, feedback="")
REJECT = Verdict(grounded=False, feedback="Check the percentage.")
CORRECT = Draft(claims=[Claim(text="Revenue grew 8%.", citations=[1])])
WRONG = Draft(claims=[Claim(text="Revenue grew 70%.", citations=[1])])
QUESTION = {"question": "How did revenue change?"}


def test_grounding_retry_and_sources(client: TestClient, model: FakeProvider) -> None:
    assert client.get("/health").json() == {"status": "ok", "demo_mode": False}
    document = upload(client)
    upload(client, "legal.txt", "Legal obligations.")
    model.replies.extend([DOC, WRONG, REJECT, CORRECT, PASS])
    response = client.post("/chat/ask", json=QUESTION)
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "verified"
    assert body["answer"] == "Revenue grew 8%. [1]"
    assert body["sources"] == [
        {
            "citation": 1,
            "page": 1,
            "chunk_index": 0,
            "filename": "sales.txt",
            "document_id": document,
            "text": "Revenue grew 8%.",
        }
    ]
    assert body["trace"] == [
        "router:documents",
        "retriever:1",
        "generator:1",
        "critic:reject",
        "generator:2",
        "critic:pass",
    ]
    assert model.calls[3]["feedback"] == REJECT.feedback


def test_rejections_never_leak_draft(client: TestClient, model: FakeProvider) -> None:
    upload(client)
    model.replies.extend([DOC, WRONG, REJECT, WRONG, REJECT])
    body = client.post("/chat/ask", json=QUESTION).json()
    assert body["status"] == "unverified"
    assert body["sources"] == []
    assert "70%" not in body["answer"]
    assert body["trace"].count("critic:reject") == 2


@pytest.mark.parametrize(
    "claim",
    [
        Claim(text="Fake", citations=[0]),
        Claim(text="Fake", citations=[2]),
        Claim(text="Fake [99]", citations=[1]),
        Claim(text="Fake", citations=[1, 1]),
    ],
)
def test_invalid_source_is_rejected_before_llm(
    client: TestClient, model: FakeProvider, claim: Claim
) -> None:
    upload(client)
    model.replies.extend([DOC, Draft(claims=[claim]), CORRECT, PASS])
    body = client.post("/chat/ask", json=QUESTION).json()
    assert body["status"] == "verified"
    assert "critic:reject" in body["trace"]
    assert len(model.calls) == 4


def test_empty_claims_abstain(client: TestClient, model: FakeProvider) -> None:
    upload(client)
    model.replies.extend([DOC, Draft(claims=[])])
    assert client.post("/chat/ask", json=QUESTION).json()["status"] == "unverified"


def test_filters_and_idempotence(client: TestClient, model: FakeProvider) -> None:
    doc_id = upload(client)
    assert upload(client) == doc_id
    upload(client, "plan.txt", "Revenue target is 10%.")
    model.replies.extend([DOC, CORRECT, PASS, DOC])
    filters = {"document_id": doc_id, "page": 1, "filename": "sales.txt"}
    result = client.post("/chat/ask", json={**QUESTION, "filters": filters}).json()
    assert result["trace"][1] == "retriever:1"
    assert result["sources"][0]["document_id"] == doc_id
    filters["filename"] = "plan.txt"
    missing = client.post("/chat/ask", json={**QUESTION, "filters": filters}).json()
    assert missing["status"] == "no_context" and missing["sources"] == []


def test_summary_without_embedding(client: TestClient, model: FakeProvider) -> None:
    upload(client)
    upload(client, "other.txt")
    model.replies.extend([SUMMARY, CORRECT, PASS])
    body = client.post("/chat/ask", json={"question": "Summarize", "top_k": 1}).json()
    assert body["route"] == "summary" and body["context_truncated"]
    assert len(model.embeddings) == 2


def test_general_requests_skip_retrieval(client: TestClient, model: FakeProvider) -> None:
    model.replies.append(Classification(route="general"))
    body = client.post("/chat/ask", json={"question": "Hi!"}).json()
    assert body["status"] == "general" and not body["sources"]
    assert not model.embeddings


def test_auth_limits_and_redaction(settings: Settings, model: FakeProvider) -> None:
    settings.api_key = SecretStr("local-test")
    with TestClient(create_app(settings, model)) as client:
        assert client.post("/chat/ask", json=QUESTION).status_code == 401
        assert client.post("/documents/upload").status_code == 401
        client.headers["X-API-Key"] = "local-test"
        assert client.post("/chat/ask", content=b"x" * 65537).status_code == 413
        with patch.object(model, "embed", side_effect=DependencyError("sensitive")):
            result = client.post("/documents/upload", files={"file": ("a.txt", b"Hello")})
        assert result.status_code == 503 and "sensitive" not in result.text


@pytest.mark.parametrize(
    ("name", "content", "status"),
    [
        ("test.pdf", b"not PDF", 422),
        ("bad.txt", b"\xff", 422),
        ("x.txt", b" ", 422),
        ("x.zip", b"x", 422),
        ("large.txt", b"x" * 6001, 413),
        ("../x.txt", b"x", 422),
    ],
)
def test_reject_files(
    client: TestClient, model: FakeProvider, name: str, content: bytes, status: int
) -> None:
    result = client.post("/documents/upload", files={"file": (name, content)})
    assert result.status_code == status
    assert not model.embeddings


def test_validation(client: TestClient) -> None:
    for request in [
        {"question": "  "},
        {**QUESTION, "top_k": 17},
        {**QUESTION, "filters": {"typo": 1}},
    ]:
        assert client.post("/chat/ask", json=request).status_code == 422


def test_persistence(settings: Settings, model: FakeProvider) -> None:
    with TestClient(create_app(settings, model)) as client:
        upload(client)
    with TestClient(create_app(settings, model)) as client:
        model.replies.extend([DOC, CORRECT, PASS])
        assert client.post("/chat/ask", json=QUESTION).json()["status"] == "verified"
