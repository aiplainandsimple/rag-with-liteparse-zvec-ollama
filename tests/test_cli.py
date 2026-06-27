import argparse
import json
from pathlib import Path

from ondevice_rag.cli import _build_parser, answer_question, ask, build_parser, chat, ingest
from ondevice_rag.config import RagConfig
from ondevice_rag.prompting import RetrievedChunk


class FakeOllamaClient:
    def embed(self, model: str, text: str) -> list[float]:
        return [1.0, 0.0, 0.0]

    def chat(self, model: str, messages: list[dict[str, str]]) -> str:
        return "Zvec stores local vectors. [source.md:0]"


class FakeStore:
    def __init__(self) -> None:
        self.queries = 0

    def query(self, embedding: list[float], top_k: int) -> list[RetrievedChunk]:
        self.queries += 1
        return [
            RetrievedChunk(
                id="1",
                content="Zvec stores local vectors.",
                source_path="/docs/source.md",
                source_name="source.md",
                chunk_id=0,
            )
        ]


class FakeConsole:
    def __init__(self) -> None:
        self.items = []

    def print(self, item) -> None:
        self.items.append(item)


class FakeStatus:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        return None


class FakeStatusConsole(FakeConsole):
    def status(self, message: str) -> FakeStatus:
        self.items.append(message)
        return FakeStatus()


def test_parser_has_chat_command() -> None:
    args = build_parser().parse_args(["chat", "--top-k", "3"])

    assert args.command == "chat"
    assert args.top_k == 3


def test_parser_has_status_command() -> None:
    args = build_parser().parse_args(["status"])

    assert args.command == "status"


def test_parser_has_liteparse_ingest_options() -> None:
    args = build_parser().parse_args(
        [
            "ingest",
            "docs",
            "--liteparse-no-ocr",
            "--liteparse-ocr-language",
            "eng",
            "--liteparse-dpi",
            "300",
            "--liteparse-max-pages",
            "10",
            "--liteparse-target-pages",
            "1-3,8",
        ]
    )

    assert args.command == "ingest"
    assert args.liteparse_no_ocr is True
    assert args.liteparse_ocr_language == "eng"
    assert args.liteparse_dpi == 300
    assert args.liteparse_max_pages == 10
    assert args.liteparse_target_pages == "1-3,8"


def test_parser_uses_config_defaults_and_cli_overrides() -> None:
    parser = _build_parser(
        RagConfig(
            docs_path=Path("knowledge"),
            store_path=Path(".rag/index"),
            embed_model="nomic-embed-text",
            generate_model="llama3.2",
            top_k=8,
            ollama_host="http://localhost:11435",
            liteparse_cli="/opt/bin/lit",
            liteparse_no_ocr=True,
            liteparse_dpi=300,
        )
    )

    ingest_args = parser.parse_args(["ingest"])
    ask_args = parser.parse_args(["ask", "hello", "--top-k", "2", "--embed-model", "override-embed"])

    assert ingest_args.path == Path("knowledge")
    assert ingest_args.store == Path(".rag/index")
    assert ingest_args.embed_model == "nomic-embed-text"
    assert ingest_args.generate_model == "llama3.2"
    assert ingest_args.ollama_host == "http://localhost:11435"
    assert ingest_args.liteparse_cli == "/opt/bin/lit"
    assert ingest_args.liteparse_no_ocr is True
    assert ingest_args.liteparse_dpi == 300
    assert ask_args.top_k == 2
    assert ask_args.embed_model == "override-embed"


def test_ask_missing_store_prints_ingest_first_message(tmp_path: Path) -> None:
    store_path = tmp_path / "missing_store"
    args = argparse.Namespace(
        question="What stores vectors?",
        embed_model="all-minilm",
        generate_model="granite4.1:3b",
        top_k=5,
        store=store_path,
        ollama_host="http://localhost:11434",
    )
    console = FakeConsole()

    result = ask(args, console)

    assert result == 1
    assert not store_path.exists()
    assert any("No index found" in str(item) for item in console.items)
    assert any("uv run rag ingest" in str(item) for item in console.items)


def test_ask_prints_answer_without_sources_table(tmp_path: Path, monkeypatch) -> None:
    store_path = tmp_path / "rag_store"
    store_path.mkdir()
    (store_path / "rag_meta.json").write_text(
        json.dumps({"embed_model": "all-minilm", "dimension": 3}),
        encoding="utf-8",
    )
    args = argparse.Namespace(
        question="What stores vectors?",
        embed_model="all-minilm",
        generate_model="granite4.1:3b",
        top_k=5,
        store=store_path,
        ollama_host="http://localhost:11434",
    )
    console = FakeConsole()
    monkeypatch.setattr(
        "ondevice_rag.cli.answer_question",
        lambda question, args, ollama_client: argparse.Namespace(
            answer="Zvec stores local vectors. [source.md:0]",
            chunks=[
                RetrievedChunk(
                    id="1",
                    content="Zvec stores local vectors.",
                    source_path="/docs/source.md",
                    source_name="source.md",
                    chunk_id=0,
                    score=0.9,
                )
            ],
            retrieval_ms=1.23,
        ),
    )
    monkeypatch.setattr("ondevice_rag.cli.OllamaRagClient", lambda host: object())

    result = ask(args, console)

    assert result == 0
    assert not any(getattr(item, "title", None) == "Retrieved Sources" for item in console.items)


def test_ingest_empty_supported_files_gives_next_step(tmp_path: Path) -> None:
    args = build_parser().parse_args(["ingest", str(tmp_path)])
    console = FakeStatusConsole()

    result = ingest(args, console)

    assert result == 0
    assert any("No supported documents found" in str(item) for item in console.items)
    assert any("uv run rag ingest /path/to/docs" in str(item) for item in console.items)


def test_chat_help_and_exit_commands(tmp_path: Path, monkeypatch) -> None:
    store_path = tmp_path / "rag_store"
    store_path.mkdir()
    (store_path / "rag_meta.json").write_text(
        json.dumps({"embed_model": "all-minilm", "dimension": 3}),
        encoding="utf-8",
    )
    answers = iter(["/help", "/exit"])
    monkeypatch.setattr("rich.prompt.Prompt.ask", lambda prompt: next(answers))
    monkeypatch.setattr("ondevice_rag.cli.OllamaRagClient", lambda host: object())
    args = argparse.Namespace(
        embed_model="all-minilm",
        generate_model="granite4.1:3b",
        top_k=5,
        store=store_path,
        ollama_host="http://localhost:11434",
    )
    console = FakeConsole()

    result = chat(args, console)

    assert result == 0
    assert any("/help" in str(item) for item in console.items)
    assert any("Goodbye" in str(item) for item in console.items)


def test_chat_quit_command(tmp_path: Path, monkeypatch) -> None:
    store_path = tmp_path / "rag_store"
    store_path.mkdir()
    (store_path / "rag_meta.json").write_text(
        json.dumps({"embed_model": "all-minilm", "dimension": 3}),
        encoding="utf-8",
    )
    monkeypatch.setattr("rich.prompt.Prompt.ask", lambda prompt: "/quit")
    monkeypatch.setattr("ondevice_rag.cli.OllamaRagClient", lambda host: object())
    args = argparse.Namespace(
        embed_model="all-minilm",
        generate_model="granite4.1:3b",
        top_k=5,
        store=store_path,
        ollama_host="http://localhost:11434",
    )
    console = FakeConsole()

    result = chat(args, console)

    assert result == 0
    assert any("Goodbye" in str(item) for item in console.items)


def test_answer_question_returns_retrieval_timing() -> None:
    args = argparse.Namespace(
        embed_model="all-minilm",
        generate_model="granite4.1:3b",
        top_k=5,
        store="unused",
    )
    store = FakeStore()

    result = answer_question("What stores vectors?", args, FakeOllamaClient(), store)

    assert result.answer == "Zvec stores local vectors. [source.md:0]"
    assert result.retrieval_ms >= 0
    assert result.store is store
    assert store.queries == 1
