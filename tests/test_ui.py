import json
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from app.models import Question
from app.ui_client import DocumentAPI, RequestFailed

UI = Path(__file__).resolve().parents[1] / "app" / "ui.py"
DOC = {"document_id": "a" * 64, "filename": "report.txt", "chunks": 2}
REPLY = {
    "route": "summary",
    "status": "verified",
    "answer": "Revenue grew 8%. [1]",
    "trace": ["router:summary", "retriever:1", "generator:1", "critic:pass"],
    "sources": [
        {
            "document_id": DOC["document_id"],
            "filename": "report.txt",
            "page": 2,
            "chunk_index": 1,
            "citation": 1,
            "text": "Sales revenue grew 8%.",
        }
    ],
    "context_truncated": True,
}


def test_ui_upload_request() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/documents/upload"
        assert request.headers["content-type"].startswith("multipart/form-data")
        assert b'name="file"; filename="report.txt"' in request.content
        assert b"Sales revenue grew 8%." in request.content
        return httpx.Response(201, json=DOC)

    with httpx.Client(transport=httpx.MockTransport(handler), base_url="http://api") as client:
        result = DocumentAPI(client).upload("report.txt", b"Sales revenue grew 8%.")
        assert result.model_dump() == DOC


@pytest.mark.parametrize("status", [200, 401, 413, 422, 500, 503])
def test_ui_redacts_server_errors(status: int) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"detail": "private data"})

    with httpx.Client(transport=httpx.MockTransport(handler), base_url="http://api") as client:
        api = DocumentAPI(client)
        assert not api.ready()
        with pytest.raises(RequestFailed) as failure:
            api.ask(Question(question="Who signed?"))
        assert "private data" not in str(failure.value)


def test_offline_api() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("internal details")

    with httpx.Client(transport=httpx.MockTransport(handler), base_url="http://api") as client:
        api = DocumentAPI(client)
        assert not api.ready()
        with pytest.raises(RequestFailed, match="timed out"):
            api.ask(Question(question="What changed?"))


def test_chat_filters_history_and_clear(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_API_URL", "http://api:8000")
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "api"
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        requests.append(request)
        return httpx.Response(200, json=REPLY)

    with patch.object(httpx.HTTPTransport, "handle_request", side_effect=handler):
        app = AppTest.from_file(str(UI), default_timeout=15).run()
        assert not app.exception
        app.text_input[0].input("test-key")
        app.text_input(key="filename").input("report.txt")
        app.number_input(key="page").set_value(2)
        app.slider[0].set_value(1)
        app.chat_input[0].set_value("Summarize results").run()
        assert not app.exception
        assert len(requests) == 1
        assert requests[0].url.path == "/chat/ask"
        assert requests[0].headers["x-api-key"] == "test-key"
        assert json.loads(requests[0].read()) == {
            "question": "Summarize results",
            "filters": {"filename": "report.txt", "page": 2},
            "top_k": 1,
        }
        texts = [element.value for element in app.text]
        assert "Revenue grew 8%. [1]" in texts and "Sales revenue grew 8%." in texts
        assert any("critic:pass" in text for text in texts)
        assert "Partial summary" in app.warning[0].value
        assert len(app.chat_message) == 2
        next(button for button in app.button if button.label == "New chat").click().run()
        assert not app.chat_message and not app.exception
        assert len(requests) == 1


def test_index_select_and_summarize() -> None:
    uploads: list[bytes] = []
    questions: list[Question] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/documents/upload":
            uploads.append(request.read())
            return httpx.Response(201, json=DOC)
        questions.append(Question.model_validate_json(request.read()))
        return httpx.Response(200, json=REPLY)

    with patch.object(httpx.HTTPTransport, "handle_request", side_effect=handler):
        app = AppTest.from_file(str(UI), default_timeout=15).run()
        app.number_input(key="page").set_value(3)
        app.file_uploader[0].set_value(("report.txt", b"Growth", "text/plain")).run()
        assert not uploads
        next(button for button in app.button if button.label == "Index document").click().run()
        assert not app.exception
        assert app.selectbox(key="scope").value == DOC["document_id"]
        next(button for button in app.button if button.label == "Summarize").click().run()
        assert not app.exception
        assert len(uploads) == 1 and b"Growth" in uploads[0]
        assert len(questions) == 1 and questions[0].question.startswith("Summarize")
        assert questions[0].filters.document_id == DOC["document_id"]
        assert questions[0].filters.page is None
