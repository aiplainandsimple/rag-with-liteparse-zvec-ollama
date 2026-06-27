from __future__ import annotations

import os
from dataclasses import dataclass
from collections.abc import Mapping
from pathlib import Path


DEFAULT_STORE_PATH = Path("rag_store")
DEFAULT_DOCS_PATH = Path("docs")
DEFAULT_EMBED_MODEL = "all-minilm"
DEFAULT_GENERATE_MODEL = "granite4.1:3b"
DEFAULT_TOP_K = 5
DEFAULT_OLLAMA_HOST = "http://localhost:11434"
DEFAULT_LITEPARSE_CLI = "lit"
DEFAULT_ENV_PATH = Path(".env")


@dataclass(frozen=True)
class RagConfig:
    store_path: Path = DEFAULT_STORE_PATH
    docs_path: Path = DEFAULT_DOCS_PATH
    embed_model: str = DEFAULT_EMBED_MODEL
    generate_model: str = DEFAULT_GENERATE_MODEL
    top_k: int = DEFAULT_TOP_K
    ollama_host: str = DEFAULT_OLLAMA_HOST
    liteparse_cli: str = DEFAULT_LITEPARSE_CLI
    liteparse_no_ocr: bool = False
    liteparse_ocr_language: str | None = None
    liteparse_dpi: int | None = None
    liteparse_max_pages: int | None = None
    liteparse_target_pages: str | None = None


def load_config(env_path: Path = DEFAULT_ENV_PATH, environ: Mapping[str, str] | None = None) -> RagConfig:
    values = _read_env_file(env_path)
    values.update(environ or os.environ)
    generate_model = _get_first(values, "RAG_GENERATE_MODEL", "RAG_LLM_MODEL") or DEFAULT_GENERATE_MODEL
    return RagConfig(
        store_path=Path(values.get("RAG_STORE_PATH", str(DEFAULT_STORE_PATH))),
        docs_path=Path(values.get("RAG_DOCS_PATH", str(DEFAULT_DOCS_PATH))),
        embed_model=values.get("RAG_EMBED_MODEL", DEFAULT_EMBED_MODEL),
        generate_model=generate_model,
        top_k=_get_int(values, "RAG_TOP_K", DEFAULT_TOP_K),
        ollama_host=values.get("RAG_OLLAMA_HOST", DEFAULT_OLLAMA_HOST),
        liteparse_cli=values.get("RAG_LITEPARSE_CLI", DEFAULT_LITEPARSE_CLI),
        liteparse_no_ocr=_get_bool(values, "RAG_LITEPARSE_NO_OCR", False),
        liteparse_ocr_language=_get_optional(values, "RAG_LITEPARSE_OCR_LANGUAGE"),
        liteparse_dpi=_get_optional_int(values, "RAG_LITEPARSE_DPI"),
        liteparse_max_pages=_get_optional_int(values, "RAG_LITEPARSE_MAX_PAGES"),
        liteparse_target_pages=_get_optional(values, "RAG_LITEPARSE_TARGET_PAGES"),
    )


def _read_env_file(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}

    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line.removeprefix("export ").strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        values[key] = _clean_env_value(value)
    return values


def _clean_env_value(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def _get_first(values: Mapping[str, str], *keys: str) -> str | None:
    for key in keys:
        value = _get_optional(values, key)
        if value is not None:
            return value
    return None


def _get_optional(values: Mapping[str, str], key: str) -> str | None:
    value = values.get(key)
    if value is None or value.strip() == "":
        return None
    return value


def _get_int(values: Mapping[str, str], key: str, default: int) -> int:
    value = _get_optional(values, key)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise RuntimeError(f"{key} must be an integer") from exc


def _get_optional_int(values: Mapping[str, str], key: str) -> int | None:
    value = _get_optional(values, key)
    if value is None:
        return None
    try:
        return int(value)
    except ValueError as exc:
        raise RuntimeError(f"{key} must be an integer") from exc


def _get_bool(values: Mapping[str, str], key: str, default: bool) -> bool:
    value = _get_optional(values, key)
    if value is None:
        return default
    normalized = value.lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise RuntimeError(f"{key} must be true or false")
