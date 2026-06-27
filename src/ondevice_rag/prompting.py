from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RetrievedChunk:
    id: str
    content: str
    source_path: str
    source_name: str
    chunk_id: int
    score: float | None = None


SYSTEM_PROMPT = (
    "You are a careful local RAG assistant. Answer only from the provided context. "
    "Use the retrieved passages to give a direct, useful answer. If the context does not "
    "contain enough information, say that you could not find the answer in the indexed "
    "documents. Do not invent details or use outside knowledge. Cite sources inline using "
    "the exact [source:chunk] labels from the context."
)


def build_context(chunks: list[RetrievedChunk]) -> str:
    sections = []
    for chunk in chunks:
        sections.append(
            f"[{chunk.source_name}:{chunk.chunk_id}]\n"
            f"Path: {chunk.source_path}\n"
            f"{chunk.content}"
        )
    return "\n\n---\n\n".join(sections)


def build_messages(question: str, chunks: list[RetrievedChunk]) -> list[dict[str, str]]:
    context = build_context(chunks)
    user_prompt = (
        "Context:\n"
        f"{context if context else '(no retrieved context)'}\n\n"
        f"Question: {question}\n\n"
        "Answer clearly and cite every factual claim that comes from the context. "
        "If the context is insufficient, say what is missing."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
