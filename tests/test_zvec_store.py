import json
from pathlib import Path

from ondevice_rag.chunking import TextChunk
from ondevice_rag.zvec_store import ZvecStore, read_store_metadata


class FakeCollection:
    def __init__(self) -> None:
        self.upsert_sizes: list[int] = []
        self.delete_filters: list[str] = []
        self.optimized = False

    def upsert(self, docs: list[object]) -> None:
        self.upsert_sizes.append(len(docs))

    def optimize(self) -> None:
        self.optimized = True

    def delete_by_filter(self, filter: str) -> None:
        self.delete_filters.append(filter)


class FakeZvec:
    class Doc:
        def __init__(self, id: str, vectors: dict[str, list[float]], fields: dict[str, object]) -> None:
            self.id = id
            self.vectors = vectors
            self.fields = fields


def test_zvec_store_upsert_and_query(tmp_path: Path) -> None:
    chunk = TextChunk(
        id="chunk-1",
        content="Zvec stores local vector embeddings.",
        source_path="/docs/zvec.md",
        source_name="zvec.md",
        chunk_id=0,
        content_hash="abc",
        mtime=123,
    )
    store = ZvecStore(tmp_path / "rag_store", embed_model="all-minilm", dimension=3)

    assert store.upsert_chunks([chunk], [[1.0, 0.0, 0.0]]) == 1
    results = store.query([1.0, 0.0, 0.0], top_k=1)

    assert len(results) == 1
    assert results[0].content == "Zvec stores local vector embeddings."
    assert results[0].source_name == "zvec.md"


def test_zvec_store_rejects_dimension_mismatch(tmp_path: Path) -> None:
    store_path = tmp_path / "rag_store"
    ZvecStore(store_path, embed_model="all-minilm", dimension=3)

    try:
        ZvecStore(store_path, embed_model="all-minilm", dimension=4)
    except RuntimeError as exc:
        assert "Existing store uses dimension" in str(exc)
    else:
        raise AssertionError("Expected a dimension mismatch error")


def test_zvec_store_reingest_replaces_source_chunks(tmp_path: Path) -> None:
    store = ZvecStore(tmp_path / "rag_store", embed_model="all-minilm", dimension=3)
    old_chunk = TextChunk(
        id="old",
        content="Old content",
        source_path="/docs/source.md",
        source_name="source.md",
        chunk_id=0,
        content_hash="old",
        mtime=1,
    )
    new_chunk = TextChunk(
        id="new",
        content="New content",
        source_path="/docs/source.md",
        source_name="source.md",
        chunk_id=0,
        content_hash="new",
        mtime=2,
    )

    store.upsert_chunks([old_chunk], [[1.0, 0.0, 0.0]])
    store.upsert_chunks([new_chunk], [[1.0, 0.0, 0.0]])
    results = store.query([1.0, 0.0, 0.0], top_k=5)

    assert [result.content for result in results] == ["New content"]


def test_zvec_store_batches_large_upserts() -> None:
    collection = FakeCollection()
    store = ZvecStore.__new__(ZvecStore)
    store.collection = collection
    store._zvec = FakeZvec
    chunks = [
        TextChunk(
            id=f"chunk-{index}",
            content=f"Content {index}",
            source_path="/docs/source.md",
            source_name="source.md",
            chunk_id=index,
            content_hash=str(index),
            mtime=123,
        )
        for index in range(2050)
    ]

    indexed = store.upsert_chunks(chunks, [[1.0, 0.0, 0.0] for _ in chunks])

    assert indexed == 2050
    assert collection.upsert_sizes == [1024, 1024, 2]
    assert collection.optimized is True


def test_read_store_metadata_missing_store(tmp_path: Path) -> None:
    metadata = read_store_metadata(tmp_path / "missing_store")

    assert metadata.exists is False
    assert metadata.embed_model is None
    assert metadata.dimension is None
    assert metadata.warning is None


def test_read_store_metadata_valid_metadata(tmp_path: Path) -> None:
    store_path = tmp_path / "rag_store"
    store_path.mkdir()
    (store_path / "rag_meta.json").write_text(
        json.dumps({"embed_model": "all-minilm", "dimension": 384}),
        encoding="utf-8",
    )

    metadata = read_store_metadata(store_path)

    assert metadata.exists is True
    assert metadata.embed_model == "all-minilm"
    assert metadata.dimension == 384
    assert metadata.warning is None


def test_read_store_metadata_malformed_metadata(tmp_path: Path) -> None:
    store_path = tmp_path / "rag_store"
    store_path.mkdir()
    (store_path / "rag_meta.json").write_text("{bad json", encoding="utf-8")

    metadata = read_store_metadata(store_path)

    assert metadata.exists is True
    assert metadata.warning is not None
    assert "Could not read store metadata" in metadata.warning
