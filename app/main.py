from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from secrets import compare_digest
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.config import Settings
from app.demo import DemoProvider
from app.documents import DocumentLimit, InvalidDocument, parse
from app.graph import AgentGraph
from app.models import Answer, DependencyError, Question, UploadResult
from app.provider import OpenAIProvider, Provider
from app.store import Store


class RequestGuard:
    """Validate the key and bound body size before multipart parsing."""

    def __init__(self, app: ASGIApp, settings: Settings):
        self.app = app
        self.settings = settings

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] != "POST":
            await self.app(scope, receive, send)
            return
        request = Request(scope, receive)
        key = self.settings.api_key
        if key and not compare_digest(
            request.headers.get("X-API-Key", "").encode(), key.get_secret_value().encode()
        ):
            await JSONResponse({"detail": "Invalid API key"}, 401)(scope, receive, send)
            return

        limit = 65536
        if scope["path"].rstrip("/").endswith("/documents/upload"):
            limit += self.settings.max_upload_bytes
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            part = message.get("body", b"")
            if len(body) + len(part) > limit:
                await JSONResponse({"detail": "Request too large"}, 413)(scope, receive, send)
                return
            body.extend(part)
            if not message.get("more_body", False):
                break

        sent = False

        async def replay() -> Message:
            nonlocal sent
            if sent:
                return await receive()
            sent = True
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        await self.app(scope, replay, send)


def create_app(settings: Settings | None = None, provider: Provider | None = None) -> FastAPI:
    config = settings or Settings()
    demo = provider is None and config.use_demo
    storage = config
    if demo:
        # Never mix local hash vectors and provider embeddings, even at the same dimension.
        storage = config.model_copy(
            update={
                "collection": f"{config.collection}_demo_v1",
                "embedding_size": DemoProvider.DIMENSIONS,
                "min_score": 0.001,
            }
        )
    store: Store
    model: Provider
    graph: AgentGraph

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        nonlocal store, model, graph
        store = Store(storage)
        try:
            model = provider or (DemoProvider() if demo else OpenAIProvider(config))
            try:
                graph = AgentGraph(model, store)
                yield
            finally:
                if provider is None and isinstance(model, OpenAIProvider):
                    model.client.close()
        finally:
            store.close()

    api = FastAPI(title="Enterprise RAG Agents", version="1.0.0", lifespan=lifespan)
    api.add_middleware(RequestGuard, settings=config)

    @api.exception_handler(DependencyError)
    async def unavailable(_: Request, exc: DependencyError) -> JSONResponse:
        return JSONResponse(
            {"detail": "Model or storage unavailable. Check service configuration."}, 503
        )

    @api.get("/health")
    def health() -> dict[str, str | bool]:
        if not store.ready():
            raise HTTPException(503, "Check Qdrant configuration")
        return {"status": "ok", "demo_mode": demo}

    @api.post("/documents/upload", status_code=201)
    def upload(file: Annotated[UploadFile, File()]) -> UploadResult:
        content = file.file.read(config.max_upload_bytes + 1)
        if len(content) > config.max_upload_bytes:
            raise HTTPException(413, "File too large")
        try:
            chunks = parse(file.filename or "", content)
        except DocumentLimit as exc:
            raise HTTPException(413, str(exc)) from exc
        except InvalidDocument as exc:
            raise HTTPException(422, str(exc)) from exc
        vectors = model.embed([chunk.text for chunk in chunks])
        store.upsert(chunks, vectors)
        return UploadResult(
            document_id=chunks[0].document_id, filename=chunks[0].filename, chunks=len(chunks)
        )

    @api.post("/chat/ask")
    def ask(request: Question) -> Answer:
        return graph.ask(request)

    return api


app = create_app()
