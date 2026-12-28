from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.config import Settings
from app.demo import DemoProvider
from app.main import create_app
from app.models import Verdict
from app.store import Store
from tests.test_documents import make_pdf


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.delenv("DEMO_MODE", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    return Settings(
        _env_file=None,
        qdrant_url=None,
        qdrant_path=tmp_path / "vectors",
        api_key=None,
        collection="reports",
        max_upload_bytes=5242880,
    )


def test_one_command_defaults(settings: Settings) -> None:
    assert settings.demo_mode and settings.use_demo
    with patch("app.provider.OpenAI", side_effect=AssertionError("unexpected SDK call")):
        with TestClient(create_app(settings)) as client:
            assert client.get("/health").json() == {"status": "ok", "demo_mode": True}
            result = client.post(
                "/documents/upload", files={"file": ("sales.pdf", make_pdf(False))}
            )
            assert result.status_code == 201
            doc_id = result.json()["document_id"]
            client.post(
                "/documents/upload", files={"file": ("staff.txt", b"The team hired 17 people.")}
            )
        # A fresh service instance must be able to query persisted vectors.
        with TestClient(create_app(settings)) as client:
            response = client.post("/chat/ask", json={"question": "How did revenue change?"})
            assert response.status_code == 200
            answer = response.json()
            assert answer["status"] == "verified" and answer["answer"] == "Revenue grew 8%. [1]"
            assert answer["trace"] == [
                "router:documents",
                "retriever:1",
                "generator:1",
                "critic:pass",
            ]
            assert answer["sources"][0]["document_id"] == doc_id
            assert answer["sources"][0]["page"] == 2
            missing = client.post(
                "/chat/ask", json={"question": "How did revenue change?", "filters": {"page": 1}}
            )
            assert missing.json()["status"] == "no_context"


@pytest.mark.parametrize(
    ("flag", "key"),
    [
        (True, "provider-secret"),
        (False, None),
        (False, "   "),
        (False, "your_api_key_here"),
        (False, "offline-smoke-test"),
    ],
)
def test_forced_demo_and_key_fallback(settings: Settings, flag: bool, key: str | None) -> None:
    settings.demo_mode = flag
    settings.openai_api_key = SecretStr(key) if key else None
    with patch("app.provider.OpenAI") as sdk, TestClient(create_app(settings)) as client:
        assert client.get("/health").json()["demo_mode"] is True
        text = "Выручка за квартал составила 178 млн рублей. Расходы снизились на 7%."
        result = client.post("/documents/upload", files={"file": ("report.txt", text.encode())})
        assert result.status_code == 201
        answer = client.post("/chat/ask", json={"question": "Какова выручка?"}).json()
        assert answer["answer"] == "Выручка за квартал составила 178 млн рублей. [1]"
        summary = client.post("/chat/ask", json={"question": "Сделай краткое резюме"}).json()
        assert summary["route"] == "summary" and "7%" in summary["answer"]
        assert len(summary["sources"]) == 1
        assert client.post("/chat/ask", json={"question": "Привет!"}).json()["route"] == "general"
        sdk.assert_not_called()


def test_live_mode_is_separate(settings: Settings) -> None:
    with TestClient(create_app(settings)) as client:
        client.post("/documents/upload", files={"file": ("notes.txt", b"Local test report.")})
    settings.demo_mode = False
    settings.openai_api_key = SecretStr("custom-provider-key")
    with patch("app.provider.OpenAI") as sdk, TestClient(create_app(settings)) as client:
        sdk.assert_called_once()
        assert client.get("/health").json()["demo_mode"] is False
    store = Store(settings)
    try:
        assert store.client.count("reports").count == 0
        assert store.client.count("reports_demo_v1").count == 1
    finally:
        store.close()


def test_different_topic_same_quarter_abstains(settings: Settings) -> None:
    with TestClient(create_app(settings)) as client:
        client.post("/documents/upload", files={"file": ("q2.txt", b"Revenue rose 12% in Q2.")})
        answer = client.post("/chat/ask", json={"question": "How did profit change in Q2?"}).json()
        assert answer["status"] == "unverified"
        assert not answer["sources"] and "12%" not in answer["answer"]


def test_demo_vectors_and_critic() -> None:
    first = DemoProvider()
    second = DemoProvider()
    assert first.embed(["Revenue growth"]) == second.embed(["growth REVENUE"])
    assert first.embed(["Revenue"]) != second.embed(["Deadline"])
    verdict = first.complete(
        "",
        {
            "question": "Revenue?",
            "claims": [{"text": "Revenue grew 10%.", "citations": [1]}],
            "excerpts": [
                {"id": 1, "text": "Revenue grew 11%."},
                {"id": 2, "text": "Revenue grew 10%."},
            ],
        },
        Verdict,
    )
    assert not verdict.grounded


def test_financial_metrics_exclude_unrelated_dates(settings: Settings) -> None:
    with TestClient(create_app(settings)) as client:
        report = b"Revenue grew 9%. Costs fell 2%. The renewal deadline is 15 September 2027."
        result = client.post("/documents/upload", files={"file": ("report.txt", report)})
        assert result.status_code == 201
        answer = client.post("/chat/ask", json={"question": "Which key figures are reported?"})
        assert answer.json()["answer"] == "Revenue grew 9%. [1]\nCosts fell 2%. [1]"
        dates = client.post("/chat/ask", json={"question": "Which deadlines are mentioned?"})
        assert dates.json()["answer"] == "The renewal deadline is 15 September 2027. [1]"
