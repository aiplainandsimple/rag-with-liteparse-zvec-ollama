from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TextChunk:
    id: str
    content: str
    source_path: str
    source_name: str
    chunk_id: int
    content_hash: str
    mtime: int


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def stable_chunk_id(source_path: Path, chunk_number: int, chunk_hash: str) -> str:
    path_hash = hashlib.sha256(str(source_path).encode("utf-8")).hexdigest()[:16]
    return f"chunk_{path_hash}_{chunk_number}_{chunk_hash}"


def chunk_text(
    text: str,
    source_path: Path,
    mtime: int,
    target_chars: int = 500,
    overlap_chars: int = 80,
) -> list[TextChunk]:
    normalized = normalize_text(text)
    if not normalized:
        return []

    paragraphs = [part.strip() for part in normalized.split("\n\n") if part.strip()]
    raw_chunks: list[str] = []
    current = ""

    for paragraph in paragraphs:
        if not current:
            current = paragraph
            continue

        candidate = f"{current}\n\n{paragraph}"
        if len(candidate) <= target_chars:
            current = candidate
        else:
            raw_chunks.extend(_split_long_block(current, target_chars))
            current = paragraph

    if current:
        raw_chunks.extend(_split_long_block(current, target_chars))

    chunks: list[TextChunk] = []
    previous_tail = ""
    for index, raw in enumerate(raw_chunks):
        content = raw
        if previous_tail:
            content = f"{previous_tail}\n\n{raw}"
        content = normalize_text(content)
        if not content:
            continue
        digest = content_hash(content)
        chunks.append(
            TextChunk(
                id=stable_chunk_id(source_path, len(chunks), digest),
                content=content,
                source_path=str(source_path),
                source_name=source_path.name,
                chunk_id=len(chunks),
                content_hash=digest,
                mtime=mtime,
            )
        )
        previous_tail = content[-overlap_chars:] if overlap_chars > 0 else ""

    return chunks


def _split_long_block(text: str, target_chars: int) -> list[str]:
    if len(text) <= target_chars:
        return [text]

    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if not sentence:
            continue
        candidate = f"{current} {sentence}".strip()
        if len(candidate) <= target_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            if len(sentence) > target_chars:
                chunks.extend(_hard_wrap(sentence, target_chars))
                current = ""
            else:
                current = sentence
    if current:
        chunks.append(current)
    return chunks


def _hard_wrap(text: str, target_chars: int) -> list[str]:
    return [text[index : index + target_chars] for index in range(0, len(text), target_chars)]
