from __future__ import annotations

import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .chunking import TextChunk, chunk_text, normalize_text


DIRECT_TEXT_SUFFIXES = {".txt", ".md"}
LITEPARSE_SUFFIXES = {
    ".bmp",
    ".csv",
    ".doc",
    ".docm",
    ".docx",
    ".gif",
    ".jpeg",
    ".jpg",
    ".odp",
    ".ods",
    ".odt",
    ".pdf",
    ".png",
    ".ppt",
    ".pptm",
    ".pptx",
    ".rtf",
    ".svg",
    ".tiff",
    ".tsv",
    ".webp",
    ".xls",
    ".xlsm",
    ".xlsx",
}
SUPPORTED_SUFFIXES = DIRECT_TEXT_SUFFIXES | LITEPARSE_SUFFIXES

LiteParseRunner = Callable[..., subprocess.CompletedProcess[str]]


@dataclass(frozen=True)
class LoadedDocument:
    path: Path
    text: str
    warning: str | None = None


@dataclass(frozen=True)
class LiteParseOptions:
    cli_path: str = "lit"
    no_ocr: bool = False
    ocr_language: str | None = None
    dpi: int | None = None
    max_pages: int | None = None
    target_pages: str | None = None


def iter_supported_files(root: Path) -> list[Path]:
    if root.is_file():
        return [root] if root.suffix.lower() in SUPPORTED_SUFFIXES else []

    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    )


def load_document(
    path: Path,
    liteparse_options: LiteParseOptions | None = None,
    runner: LiteParseRunner = subprocess.run,
) -> LoadedDocument:
    suffix = path.suffix.lower()
    if suffix in DIRECT_TEXT_SUFFIXES:
        return LoadedDocument(path=path, text=path.read_text(encoding="utf-8", errors="replace"))
    if suffix in LITEPARSE_SUFFIXES:
        return _load_with_liteparse(path, liteparse_options or LiteParseOptions(), runner)
    return LoadedDocument(path=path, text="", warning=f"Unsupported file type: {suffix}")


def load_chunks(root: Path, liteparse_options: LiteParseOptions | None = None) -> tuple[list[TextChunk], list[str]]:
    chunks: list[TextChunk] = []
    warnings: list[str] = []
    for path in iter_supported_files(root):
        document = load_document(path, liteparse_options)
        if document.warning:
            warnings.append(document.warning)
        text = normalize_text(document.text)
        if not text:
            warnings.append(f"No extractable text found in {path}")
            continue
        mtime = int(path.stat().st_mtime)
        chunks.extend(chunk_text(text, path.resolve(), mtime))
    return chunks, warnings


def _load_with_liteparse(
    path: Path,
    options: LiteParseOptions,
    runner: LiteParseRunner,
) -> LoadedDocument:
    command = [
        options.cli_path,
        "parse",
        str(path),
        "--format",
        "text",
    ]
    if options.no_ocr:
        command.append("--no-ocr")
    if options.ocr_language:
        command.extend(["--ocr-language", options.ocr_language])
    if options.dpi:
        command.extend(["--dpi", str(options.dpi)])
    if options.max_pages:
        command.extend(["--max-pages", str(options.max_pages)])
    if options.target_pages:
        command.extend(["--target-pages", options.target_pages])

    try:
        result = runner(command, capture_output=True, text=True, check=False)
    except FileNotFoundError as exc:
        raise RuntimeError(
            "LiteParse CLI not found. Install it with: npm i -g @llamaindex/liteparse"
        ) from exc

    if result.returncode != 0:
        message = (result.stderr or result.stdout).strip() or f"exit code {result.returncode}"
        return LoadedDocument(path=path, text="", warning=f"Could not parse {path} with LiteParse: {message}")
    return LoadedDocument(path=path, text=result.stdout)
