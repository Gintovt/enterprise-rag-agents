from collections.abc import Iterator
from contextlib import contextmanager
from threading import RLock
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ApiException

from app.config import Settings
from app.models import Chunk, DependencyError, Filters


def _filter(filters: Filters) -> models.Filter | None:
    conditions: list[models.Condition] = [
        models.FieldCondition(key=field, match=models.MatchValue(value=value))
        for field, value in filters.model_dump(exclude_none=True).items()
    ]
    return models.Filter(must=conditions) if conditions else None


class Store:
    def __init__(self, settings: Settings) -> None:
        self.name = settings.collection
        self.min_score = settings.min_score
        self._lock = RLock()
        self.client = (
            QdrantClient(
                url=settings.qdrant_url,
                timeout=10,
                api_key=(
                    settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None
                ),
            )
            if settings.qdrant_url
            else QdrantClient(path=str(settings.qdrant_path), force_disable_check_same_thread=True)
        )
        try:
            self._initialize(settings.embedding_size)
        except Exception:
            self.close()
            raise

    def _initialize(self, size: int) -> None:
        if not self.client.collection_exists(self.name):
            self.client.create_collection(
                self.name,
                vectors_config=models.VectorParams(size=size, distance=models.Distance.COSINE),
            )
        config = self.client.get_collection(self.name).config.params.vectors
        if (
            not isinstance(config, models.VectorParams)
            or config.size != size
            or config.distance != models.Distance.COSINE
        ):
            raise ValueError("Incompatible vector collection. Use a new COLLECTION and reindex.")

    def close(self) -> None:
        self.client.close()

    @contextmanager
    def _access(self) -> Iterator[None]:
        # Embedded Qdrant shares a SQLite connection across FastAPI worker threads.
        with self._lock:
            try:
                yield
            except (ApiException, OSError, ValueError, RuntimeError) as exc:
                raise DependencyError("Vector storage unavailable") from exc

    def ready(self) -> bool:
        with self._access():
            return self.client.collection_exists(self.name)

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        points = [
            models.PointStruct(
                id=str(uuid5(NAMESPACE_URL, f"{chunk.document_id}:{chunk.chunk_index}")),
                vector=vector,
                payload=chunk.model_dump(),
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        with self._access():
            self.client.upsert(self.name, points=points, wait=True)

    def search(self, vector: list[float], filters: Filters, limit: int) -> list[Chunk]:
        with self._access():
            hits = self.client.query_points(
                self.name,
                query=vector,
                query_filter=_filter(filters),
                limit=limit,
                score_threshold=self.min_score,
                with_payload=True,
                with_vectors=False,
            )
            return [Chunk.model_validate(hit.payload) for hit in hits.points]

    def summary(self, filters: Filters, limit: int) -> tuple[list[Chunk], bool]:
        # Summary coverage must not depend on similarity to the word "summarize".
        with self._access():
            hits, offset = self.client.scroll(
                self.name,
                scroll_filter=_filter(filters),
                limit=limit,
                with_payload=True,
                with_vectors=False,
            )
            chunks = [Chunk.model_validate(hit.payload) for hit in hits]
            return sorted(chunks, key=lambda c: (c.document_id, c.chunk_index)), offset is not None
