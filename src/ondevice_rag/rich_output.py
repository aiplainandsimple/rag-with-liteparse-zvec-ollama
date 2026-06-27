from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config import DEFAULT_EMBED_MODEL, DEFAULT_GENERATE_MODEL
from .prompting import RetrievedChunk
from .zvec_store import StoreMetadata


@dataclass(frozen=True)
class IngestSummary:
    files_considered: int
    chunks_indexed: int
    warnings_count: int
    store_path: Path
    embed_model: str


@dataclass(frozen=True)
class RagStatus:
    store: StoreMetadata
    docs_path: Path
    docs_exists: bool
    liteparse_available: bool
    liteparse_version: str | None
    ollama_reachable: bool
    ollama_models: list[str]
    ollama_warning: str | None = None
    embed_model: str = DEFAULT_EMBED_MODEL
    generate_model: str = DEFAULT_GENERATE_MODEL


def get_console():
    try:
        from rich.console import Console
    except ImportError as exc:
        raise RuntimeError("Rich is not installed. Install with: pip install rich") from exc
    return Console()


def print_models(console, embed_model: str = DEFAULT_EMBED_MODEL, generate_model: str = DEFAULT_GENERATE_MODEL) -> None:
    try:
        from rich.panel import Panel
        from rich.table import Table
    except ImportError:
        console.print(f"Embeddings: {embed_model} -> ollama pull {embed_model}")
        console.print(f"Generation: {generate_model} -> ollama pull {generate_model}")
        return

    table = Table(title="Required Ollama Models")
    table.add_column("Purpose", style="cyan")
    table.add_column("Model", style="green")
    table.add_column("Pull command", style="yellow")
    table.add_row("Embeddings", embed_model, f"ollama pull {embed_model}")
    table.add_row("Generation", generate_model, f"ollama pull {generate_model}")
    console.print(Panel(table, title="On-device setup"))


def print_sources(console, chunks: list[RetrievedChunk]) -> None:
    try:
        from rich.table import Table
    except ImportError:
        for chunk in chunks:
            score = "" if chunk.score is None else f" score={chunk.score:.4f}"
            console.print(f"{chunk.source_name}:{chunk.chunk_id}{score}")
        return

    table = Table(title="Retrieved Sources")
    table.add_column("Source", style="cyan")
    table.add_column("Chunk", justify="right")
    table.add_column("Score", justify="right")
    table.add_column("Preview", style="dim")
    for chunk in chunks:
        score = "" if chunk.score is None else f"{chunk.score:.4f}"
        table.add_row(chunk.source_name, str(chunk.chunk_id), score, _preview(chunk.content))
    console.print(table)


def print_retrieval_stats(console, chunk_count: int, retrieval_ms: float) -> None:
    console.print(
        f"[dim]Retrieved {chunk_count} chunk{'s' if chunk_count != 1 else ''} "
        f"in {retrieval_ms:.2f} ms[/dim]"
    )


def print_file_discovery(console, files: list[Path]) -> None:
    if not files:
        console.print("[yellow]No supported documents found.[/yellow]")
        console.print("[dim]Add files to ./docs or pass a folder: uv run rag ingest /path/to/docs[/dim]")
        return

    counts: dict[str, int] = {}
    for path in files:
        suffix = path.suffix.lower() or "(none)"
        counts[suffix] = counts.get(suffix, 0) + 1
    summary = ", ".join(f"{suffix}: {count}" for suffix, count in sorted(counts.items()))
    console.print(f"Found [bold]{len(files)}[/bold] supported document{'s' if len(files) != 1 else ''}: {summary}")


def print_warnings(console, warnings: list[str]) -> None:
    for warning in warnings:
        console.print(f"[yellow]Warning:[/yellow] {warning}")


def print_ingest_summary(console, summary: IngestSummary) -> None:
    try:
        from rich.table import Table
    except ImportError:
        console.print(
            f"Indexed {summary.chunks_indexed} chunks from {summary.files_considered} files "
            f"into {summary.store_path} with {summary.embed_model}; warnings={summary.warnings_count}"
        )
        return

    table = Table(title="Ingest Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("Files considered", str(summary.files_considered))
    table.add_row("Chunks indexed", str(summary.chunks_indexed))
    table.add_row("Warnings", str(summary.warnings_count))
    table.add_row("Store", str(summary.store_path))
    table.add_row("Embedding model", summary.embed_model)
    console.print(table)


def print_status(console, status: RagStatus) -> None:
    try:
        from rich.table import Table
    except ImportError:
        console.print(_status_lines(status))
        return

    table = Table(title="RAG Status")
    table.add_column("Check", style="cyan")
    table.add_column("Status")
    table.add_column("Action", style="yellow")

    store_status = "ready" if status.store.exists and not status.store.warning else "missing"
    if status.store.warning:
        store_status = status.store.warning
    store_action = "" if status.store.exists and not status.store.warning else f"Run: uv run rag ingest {status.docs_path}"
    if status.store.exists and not status.store.warning:
        details = []
        if status.store.embed_model:
            details.append(f"model={status.store.embed_model}")
        if status.store.dimension is not None:
            details.append(f"dimension={status.store.dimension}")
        if details:
            store_status = f"{store_status} ({', '.join(details)})"
    table.add_row(f"Index: {status.store.path}", store_status, store_action)

    docs_status = "exists" if status.docs_exists else "missing"
    docs_action = "" if status.docs_exists else f"Create {status.docs_path} or pass a docs path to ingest"
    table.add_row(f"Docs: {status.docs_path}", docs_status, docs_action)

    liteparse_status = status.liteparse_version or ("available" if status.liteparse_available else "missing")
    liteparse_action = "" if status.liteparse_available else "Run: npm i -g @llamaindex/liteparse"
    table.add_row("LiteParse CLI", liteparse_status, liteparse_action)

    if status.ollama_reachable:
        model_count = len(status.ollama_models)
        ollama_status = f"reachable ({model_count} model{'s' if model_count != 1 else ''})"
        ollama_action = _missing_model_action(status.ollama_models, status.embed_model, status.generate_model)
    else:
        ollama_status = status.ollama_warning or "not reachable"
        ollama_action = "Start Ollama and run: uv run rag models"
    table.add_row("Ollama", ollama_status, ollama_action)
    console.print(table)


def print_no_index_message(console, store_path: Path) -> None:
    console.print(f"[yellow]No index found at {store_path}.[/yellow]")
    console.print("[dim]Run: uv run rag ingest[/dim]")


def print_no_results_message(console, top_k: int, store_path: Path) -> None:
    console.print("[yellow]I could not find that in the indexed documents.[/yellow]")
    console.print(
        f"[dim]Searched top {top_k} chunks in {store_path}. "
        "Try re-ingesting updated docs or asking about content in ./docs.[/dim]"
    )


def print_chat_help(console) -> None:
    console.print("[bold]Commands[/bold]")
    console.print("  /help  Show this help")
    console.print("  /exit  Leave chat")
    console.print("  /quit  Leave chat")


def _preview(text: str, limit: int = 96) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    return f"{collapsed[: limit - 3]}..."


def _missing_model_action(models: list[str], embed_model: str, generate_model: str) -> str:
    missing = []
    available = {_normalize_model_name(model) for model in models}
    if _normalize_model_name(embed_model) not in available:
        missing.append(embed_model)
    if _normalize_model_name(generate_model) not in available:
        missing.append(generate_model)
    if not missing:
        return ""
    return "Run: " + " && ".join(f"ollama pull {model}" for model in missing)


def _normalize_model_name(model: str) -> str:
    if model.endswith(":latest"):
        return model.removesuffix(":latest")
    return model


def _status_lines(status: RagStatus) -> str:
    return "\n".join(
        [
            f"Store: {status.store.path} exists={status.store.exists}",
            f"Docs: {status.docs_path} exists={status.docs_exists}",
            f"LiteParse: {status.liteparse_version or status.liteparse_available}",
            f"Ollama: {status.ollama_warning or status.ollama_reachable}",
        ]
    )
