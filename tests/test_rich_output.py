from pathlib import Path

from ondevice_rag.prompting import RetrievedChunk
from ondevice_rag.rich_output import (
    IngestSummary,
    RagStatus,
    print_ingest_summary,
    print_no_results_message,
    print_retrieval_stats,
    print_sources,
    print_status,
    print_warnings,
)
from ondevice_rag.zvec_store import StoreMetadata


class FakeConsole:
    def __init__(self) -> None:
        self.items = []

    def print(self, item) -> None:
        self.items.append(item)


def test_print_sources_renders_without_throwing() -> None:
    console = FakeConsole()
    chunks = [
        RetrievedChunk(
            id="1",
            content="content",
            source_path="/docs/a.md",
            source_name="a.md",
            chunk_id=0,
            score=0.9,
        )
    ]

    print_sources(console, chunks)

    assert console.items
    table = console.items[0]
    assert len(table.columns) == 4
    assert "content" in table.columns[3]._cells[0]


def test_print_retrieval_stats_includes_speed() -> None:
    console = FakeConsole()

    print_retrieval_stats(console, chunk_count=5, retrieval_ms=12.345)

    assert "Retrieved 5 chunks in 12.35 ms" in console.items[0]


def test_print_warnings_renders_each_warning() -> None:
    console = FakeConsole()

    print_warnings(console, ["one", "two"])

    assert len(console.items) == 2
    assert "one" in console.items[0]
    assert "two" in console.items[1]


def test_print_ingest_summary_renders_table() -> None:
    console = FakeConsole()

    print_ingest_summary(
        console,
        IngestSummary(
            files_considered=3,
            chunks_indexed=12,
            warnings_count=1,
            store_path=Path("rag_store"),
            embed_model="all-minilm",
        ),
    )

    assert console.items
    table = console.items[0]
    assert table.title == "Ingest Summary"
    assert "Chunks indexed" in table.columns[0]._cells
    assert "12" in table.columns[1]._cells


def test_print_status_renders_missing_store_action() -> None:
    console = FakeConsole()

    print_status(
        console,
        RagStatus(
            store=StoreMetadata(path=Path("rag_store"), exists=False),
            docs_path=Path("docs"),
            docs_exists=False,
            liteparse_available=False,
            liteparse_version=None,
            ollama_reachable=False,
            ollama_models=[],
            ollama_warning="Could not list Ollama models.",
        ),
    )

    assert console.items
    table = console.items[0]
    assert table.title == "RAG Status"
    assert any("uv run rag ingest docs" in cell for cell in table.columns[2]._cells)


def test_print_status_treats_latest_tag_as_same_model() -> None:
    console = FakeConsole()

    print_status(
        console,
        RagStatus(
            store=StoreMetadata(path=Path("rag_store"), exists=True, embed_model="all-minilm", dimension=384),
            docs_path=Path("docs"),
            docs_exists=True,
            liteparse_available=True,
            liteparse_version="2.0.0",
            ollama_reachable=True,
            ollama_models=["all-minilm:latest", "gemma4:e2b-mlx"],
            embed_model="all-minilm",
            generate_model="gemma4:e2b-mlx",
        ),
    )

    table = console.items[0]
    assert "Run: ollama pull all-minilm" not in table.columns[2]._cells


def test_print_no_results_message_mentions_top_k_and_store() -> None:
    console = FakeConsole()

    print_no_results_message(console, top_k=7, store_path=Path("rag_store"))

    assert any("top 7" in str(item) for item in console.items)
    assert any("rag_store" in str(item) for item in console.items)
