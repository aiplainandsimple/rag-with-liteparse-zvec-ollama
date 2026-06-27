from __future__ import annotations

import argparse
import subprocess
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from .config import (
    RagConfig,
    load_config,
)
from .liteparse_documents import LiteParseOptions, iter_supported_files, load_chunks
from .ollama_client import OllamaRagClient
from .rich_output import (
    IngestSummary,
    RagStatus,
    get_console,
    print_chat_help,
    print_file_discovery,
    print_ingest_summary,
    print_models,
    print_no_index_message,
    print_no_results_message,
    print_retrieval_stats,
    print_status,
    print_warnings,
)
from .prompting import RetrievedChunk
from .prompting import build_messages
from .zvec_store import ZvecStore, read_store_metadata, store_exists


@dataclass
class AnswerResult:
    answer: str
    chunks: list[RetrievedChunk]
    retrieval_ms: float
    store: ZvecStore


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    console = get_console()

    try:
        if args.command == "models":
            print_models(console, args.embed_model, args.generate_model)
            return 0
        if args.command == "ingest":
            return ingest(args, console)
        if args.command == "ask":
            return ask(args, console)
        if args.command == "chat":
            return chat(args, console)
        if args.command == "status":
            return status(args, console)
    except RuntimeError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        return 1

    parser.print_help()
    return 1


def build_parser() -> argparse.ArgumentParser:
    config = load_config()
    return _build_parser(config)


def _build_parser(config: RagConfig) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rag", description="On-device RAG with Zvec and Ollama")
    parser.set_defaults(command=None)
    subparsers = parser.add_subparsers(dest="command")

    ingest_parser = subparsers.add_parser("ingest", help="Index documents parsed by LiteParse")
    ingest_parser.add_argument("path", nargs="?", type=Path, default=config.docs_path)
    add_liteparse_options(ingest_parser, config)
    add_common_options(ingest_parser, config)

    ask_parser = subparsers.add_parser("ask", help="Ask a question over indexed documents")
    ask_parser.add_argument("question")
    ask_parser.add_argument("--top-k", type=int, default=config.top_k)
    add_common_options(ask_parser, config)

    chat_parser = subparsers.add_parser("chat", help="Start a continuous RAG chat session")
    chat_parser.add_argument("--top-k", type=int, default=config.top_k)
    add_common_options(chat_parser, config)

    status_parser = subparsers.add_parser("status", help="Show local RAG setup and index status")
    status_parser.add_argument("--docs", type=Path, default=config.docs_path)
    add_common_options(status_parser, config)

    models_parser = subparsers.add_parser("models", help="Show required Ollama model pull commands")
    add_common_options(models_parser, config)
    models_parser.set_defaults(command="models")
    return parser


def add_common_options(parser: argparse.ArgumentParser, config: RagConfig) -> None:
    parser.add_argument("--store", type=Path, default=config.store_path)
    parser.add_argument("--embed-model", default=config.embed_model)
    parser.add_argument("--generate-model", default=config.generate_model)
    parser.add_argument("--ollama-host", default=config.ollama_host)


def add_liteparse_options(parser: argparse.ArgumentParser, config: RagConfig) -> None:
    parser.add_argument("--liteparse-cli", default=config.liteparse_cli, help="Path to the LiteParse CLI executable")
    ocr_group = parser.add_mutually_exclusive_group()
    ocr_group.add_argument(
        "--liteparse-no-ocr",
        dest="liteparse_no_ocr",
        action="store_true",
        help="Disable LiteParse OCR",
    )
    ocr_group.add_argument(
        "--liteparse-ocr",
        dest="liteparse_no_ocr",
        action="store_false",
        help="Enable LiteParse OCR",
    )
    parser.set_defaults(liteparse_no_ocr=config.liteparse_no_ocr)
    parser.add_argument("--liteparse-ocr-language", default=config.liteparse_ocr_language, help="OCR language code passed to LiteParse")
    parser.add_argument("--liteparse-dpi", type=int, default=config.liteparse_dpi, help="Rendering DPI passed to LiteParse")
    parser.add_argument("--liteparse-max-pages", type=int, default=config.liteparse_max_pages, help="Maximum pages to parse with LiteParse")
    parser.add_argument("--liteparse-target-pages", default=config.liteparse_target_pages, help='Specific pages to parse, for example "1-5,10"')


def ingest(args: argparse.Namespace, console) -> int:
    source_path = args.path
    if not source_path.exists():
        console.print(f"[bold red]Error:[/bold red] source path does not exist: {source_path}")
        return 1

    liteparse_options = LiteParseOptions(
        cli_path=args.liteparse_cli,
        no_ocr=args.liteparse_no_ocr,
        ocr_language=args.liteparse_ocr_language,
        dpi=args.liteparse_dpi,
        max_pages=args.liteparse_max_pages,
        target_pages=args.liteparse_target_pages,
    )
    files = iter_supported_files(source_path)
    print_file_discovery(console, files)
    if not files:
        return 0

    with _console_status(console, "Parsing documents with LiteParse..."):
        chunks, warnings = load_chunks(source_path, liteparse_options)
    print_warnings(console, warnings)
    if not chunks:
        print_ingest_summary(
            console,
            IngestSummary(
                files_considered=len(files),
                chunks_indexed=0,
                warnings_count=len(warnings),
                store_path=args.store,
                embed_model=args.embed_model,
            ),
        )
        console.print("[yellow]No extractable text found in supported documents.[/yellow]")
        console.print("[dim]Check that your files contain text/OCR-readable pages, or try re-running without --liteparse-no-ocr.[/dim]")
        return 0

    ollama_client = OllamaRagClient(host=args.ollama_host)
    with _console_status(console, f"Embedding {len(chunks)} chunks with {args.embed_model}..."):
        embeddings = ollama_client.embed_many(args.embed_model, [chunk.content for chunk in chunks])
    dimension = len(embeddings[0])
    store = ZvecStore(args.store, args.embed_model, dimension)
    indexed = store.upsert_chunks(chunks, embeddings)
    print_ingest_summary(
        console,
        IngestSummary(
            files_considered=len(files),
            chunks_indexed=indexed,
            warnings_count=len(warnings),
            store_path=args.store,
            embed_model=args.embed_model,
        ),
    )
    return 0


def ask(args: argparse.Namespace, console) -> int:
    if not store_exists(args.store):
        print_no_index_message(console, args.store)
        return 1

    ollama_client = OllamaRagClient(host=args.ollama_host)
    result = answer_question(args.question, args, ollama_client)

    print_retrieval_stats(console, len(result.chunks), result.retrieval_ms)
    if not result.chunks:
        print_no_results_message(console, args.top_k, args.store)
        return 0

    from rich.panel import Panel

    console.print(Panel(result.answer, title=f"Answer from {args.generate_model}", border_style="green"))
    return 0


def chat(args: argparse.Namespace, console) -> int:
    from rich.panel import Panel
    from rich.prompt import Prompt

    if not store_exists(args.store):
        print_no_index_message(console, args.store)
        return 1

    ollama_client = OllamaRagClient(host=args.ollama_host)
    store: ZvecStore | None = None
    console.print(
        Panel(
            "Ask questions over your indexed docs. Type /help for commands, /exit, /quit, or press Ctrl-D to leave.",
            title="RAG Chat",
            border_style="cyan",
        )
    )

    while True:
        try:
            question = Prompt.ask("[bold cyan]You[/bold cyan]").strip()
        except (EOFError, KeyboardInterrupt):
            console.print()
            console.print("[dim]Goodbye.[/dim]")
            return 0

        if not question:
            continue
        if question.lower() == "/help":
            print_chat_help(console)
            continue
        if question.lower() in {"/exit", "/quit", "exit", "quit"}:
            console.print("[dim]Goodbye.[/dim]")
            return 0

        result = answer_question(question, args, ollama_client, store)
        store = result.store
        print_retrieval_stats(console, len(result.chunks), result.retrieval_ms)

        if not result.chunks:
            print_no_results_message(console, args.top_k, args.store)
            continue

        console.print(Panel(result.answer, title=args.generate_model, border_style="green"))


def answer_question(
    question: str,
    args: argparse.Namespace,
    ollama_client: OllamaRagClient,
    store: ZvecStore | None = None,
) -> AnswerResult:
    if store is None and not store_exists(args.store):
        raise RuntimeError(f"No index found at {args.store}. Run: uv run rag ingest")

    query_embedding = ollama_client.embed(args.embed_model, question)
    if store is None:
        store = ZvecStore(args.store, args.embed_model, len(query_embedding))

    retrieval_started = perf_counter()
    chunks = store.query(query_embedding, args.top_k)
    retrieval_ms = (perf_counter() - retrieval_started) * 1000

    if not chunks:
        return AnswerResult(
            answer="I could not find that in the indexed documents.",
            chunks=[],
            retrieval_ms=retrieval_ms,
            store=store,
        )

    messages = build_messages(question, chunks)
    answer = ollama_client.chat(args.generate_model, messages)
    if not answer:
        answer = "I could not find that in the indexed documents."
    return AnswerResult(answer=answer, chunks=chunks, retrieval_ms=retrieval_ms, store=store)


def status(args: argparse.Namespace, console) -> int:
    liteparse_available, liteparse_version = _liteparse_status()
    ollama_reachable = False
    ollama_models: list[str] = []
    ollama_warning: str | None = None

    try:
        ollama_models = OllamaRagClient(host=args.ollama_host).list_models()
        ollama_reachable = True
    except RuntimeError as exc:
        ollama_warning = str(exc)

    print_status(
        console,
        RagStatus(
            store=read_store_metadata(args.store),
            docs_path=args.docs,
            docs_exists=args.docs.exists(),
            liteparse_available=liteparse_available,
            liteparse_version=liteparse_version,
            ollama_reachable=ollama_reachable,
            ollama_models=ollama_models,
            ollama_warning=ollama_warning,
            embed_model=args.embed_model,
            generate_model=args.generate_model,
        ),
    )
    return 0


def _liteparse_status() -> tuple[bool, str | None]:
    try:
        result = subprocess.run(["lit", "--version"], capture_output=True, text=True, check=False)
    except FileNotFoundError:
        return False, None
    if result.returncode != 0:
        return False, None
    version = (result.stdout or result.stderr).strip()
    return True, version or "available"


class _NullStatus:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        return None


def _console_status(console, message: str):
    status_factory = getattr(console, "status", None)
    if status_factory is None:
        console.print(message)
        return _NullStatus()
    return status_factory(message)


if __name__ == "__main__":
    raise SystemExit(main())
