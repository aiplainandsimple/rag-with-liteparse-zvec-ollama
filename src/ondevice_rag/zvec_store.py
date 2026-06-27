from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .chunking import TextChunk
from .prompting import RetrievedChunk


META_FILE = "rag_meta.json"
VECTOR_FIELD = "embedding"
MAX_WRITE_BATCH_SIZE = 1024


@dataclass(frozen=True)
class StoreMetadata:
    path: Path
    exists: bool
    embed_model: str | None = None
    dimension: int | None = None
    warning: str | None = None


def read_store_metadata(path: Path) -> StoreMetadata:
    meta_path = path / META_FILE
    if not meta_path.exists():
        return StoreMetadata(path=path, exists=False)

    try:
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        dimension = metadata.get("dimension")
        return StoreMetadata(
            path=path,
            exists=True,
            embed_model=_optional_string(metadata.get("embed_model")),
            dimension=int(dimension) if dimension is not None else None,
        )
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
        return StoreMetadata(path=path, exists=True, warning=f"Could not read store metadata: {exc}")


def store_exists(path: Path) -> bool:
    return read_store_metadata(path).exists


class ZvecStore:
    def __init__(self, path: Path, embed_model: str, dimension: int) -> None:
        try:
            import zvec
        except ImportError as exc:
            raise RuntimeError("Zvec is not installed. Install with: pip install zvec") from exc

        self.path = path
        self.embed_model = embed_model
        self.dimension = dimension
        self._zvec = zvec
        self.collection = self._open_or_create()

    def upsert_chunks(self, chunks: list[TextChunk], embeddings: list[list[float]]) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError("Chunk and embedding counts must match")
        self._delete_existing_sources(chunks)
        docs = [
            self._zvec.Doc(
                id=chunk.id,
                vectors={VECTOR_FIELD: embedding},
                fields=asdict(chunk) | {"id": chunk.id},
            )
            for chunk, embedding in zip(chunks, embeddings, strict=True)
        ]
        for batch in _batches(docs, MAX_WRITE_BATCH_SIZE):
            self.collection.upsert(batch)
        if docs:
            self.collection.optimize()
        return len(docs)

    def query(self, embedding: list[float], top_k: int) -> list[RetrievedChunk]:
        results = self.collection.query(
            vectors=self._zvec.VectorQuery(field_name=VECTOR_FIELD, vector=embedding),
            topk=top_k,
        )
        return [self._to_retrieved_chunk(result) for result in results]

    def _open_or_create(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        meta_path = self.path / META_FILE
        if meta_path.exists():
            store_metadata = read_store_metadata(self.path)
            if store_metadata.warning:
                raise RuntimeError(store_metadata.warning)
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            if metadata.get("embed_model") != self.embed_model:
                raise RuntimeError(
                    f"Existing store uses embedding model {metadata.get('embed_model')!r}; "
                    f"requested {self.embed_model!r}. Reindex into a new store."
                )
            if int(metadata.get("dimension", -1)) != self.dimension:
                raise RuntimeError(
                    f"Existing store uses dimension {metadata.get('dimension')}; "
                    f"requested {self.dimension}. Reindex into a new store."
                )
            return self._zvec.open(str(self.path), option=self._zvec.CollectionOption(read_only=False))

        schema = self._zvec.CollectionSchema(
            name="rag_docs",
            fields=[
                self._zvec.FieldSchema(name="id", data_type=self._zvec.DataType.STRING),
                self._zvec.FieldSchema(name="content", data_type=self._zvec.DataType.STRING),
                self._zvec.FieldSchema(
                    name="source_path",
                    data_type=self._zvec.DataType.STRING,
                    index_param=self._zvec.InvertIndexParam(),
                ),
                self._zvec.FieldSchema(name="source_name", data_type=self._zvec.DataType.STRING),
                self._zvec.FieldSchema(name="chunk_id", data_type=self._zvec.DataType.INT32),
                self._zvec.FieldSchema(name="content_hash", data_type=self._zvec.DataType.STRING),
                self._zvec.FieldSchema(name="mtime", data_type=self._zvec.DataType.INT64),
            ],
            vectors=[
                self._zvec.VectorSchema(
                    name=VECTOR_FIELD,
                    data_type=self._zvec.DataType.VECTOR_FP32,
                    dimension=self.dimension,
                    index_param=self._zvec.HnswIndexParam(metric_type=self._zvec.MetricType.COSINE),
                ),
            ],
        )
        collection = self._zvec.create_and_open(str(self.path), schema)
        meta_path.write_text(
            json.dumps({"embed_model": self.embed_model, "dimension": self.dimension}, indent=2),
            encoding="utf-8",
        )
        return collection

    def _delete_existing_sources(self, chunks: list[TextChunk]) -> None:
        for source_path in sorted({chunk.source_path for chunk in chunks}):
            self.collection.delete_by_filter(filter=f"source_path = {json.dumps(source_path)}")

    def _to_retrieved_chunk(self, result: object) -> RetrievedChunk:
        fields = getattr(result, "fields", {}) or {}
        return RetrievedChunk(
            id=str(getattr(result, "id", fields.get("id", ""))),
            content=str(fields.get("content", "")),
            source_path=str(fields.get("source_path", "")),
            source_name=str(fields.get("source_name", "")),
            chunk_id=int(fields.get("chunk_id", 0)),
            score=_extract_score(result),
        )


def _extract_score(result: object) -> float | None:
    for attr in ("score", "distance"):
        value = getattr(result, attr, None)
        if value is not None:
            try:
                return float(value)
            except (TypeError, ValueError):
                return None
    return None


def _optional_string(value: object) -> str | None:
    if value is None:
        return None
    return str(value)


def _batches(items: list[object], size: int) -> list[list[object]]:
    return [items[index : index + size] for index in range(0, len(items), size)]
