from __future__ import annotations

from collections.abc import Sequence

from .config import DEFAULT_OLLAMA_HOST


DEFAULT_EMBED_BATCH_SIZE = 8


class OllamaRagClient:
    def __init__(self, host: str = DEFAULT_OLLAMA_HOST) -> None:
        try:
            import ollama
        except ImportError as exc:
            raise RuntimeError("Ollama Python client is not installed. Install with: pip install ollama") from exc
        self._client = ollama.Client(host=host)

    def embed(self, model: str, text: str) -> list[float]:
        return self.embed_many(model, [text])[0]

    def embed_many(self, model: str, texts: Sequence[str]) -> list[list[float]]:
        embeddings: list[list[float]] = []
        for batch in _batches(list(texts), DEFAULT_EMBED_BATCH_SIZE):
            embeddings.extend(self._embed_batch_adaptive(model, batch))
        if not embeddings:
            raise RuntimeError(f"Ollama returned no embeddings for model {model!r}")
        return embeddings

    def _embed_batch_adaptive(self, model: str, texts: Sequence[str]) -> list[list[float]]:
        try:
            return self._embed_batch(model, texts)
        except RuntimeError as exc:
            if not _is_context_length_error(str(exc)):
                raise
            if len(texts) == 1:
                return [self._embed_long_text(model, texts[0])]
            midpoint = len(texts) // 2
            return self._embed_batch_adaptive(model, texts[:midpoint]) + self._embed_batch_adaptive(model, texts[midpoint:])

    def _embed_long_text(self, model: str, text: str) -> list[float]:
        left, right = _split_text(text)
        if not left or not right:
            raise RuntimeError(f"Could not split overlong text for Ollama model {model!r}")
        embeddings = self._embed_batch_adaptive(model, [left, right])
        return _average_embeddings(embeddings)

    def _embed_batch(self, model: str, texts: Sequence[str]) -> list[list[float]]:
        try:
            response = self._client.embed(model=model, input=list(texts))
        except Exception as exc:
            raise RuntimeError(
                f"Could not get embeddings from Ollama model {model!r}. "
                "Make sure Ollama is running and run: ollama pull "
                f"{model}. Underlying error: {exc}"
            ) from exc
        embeddings = _get_response_value(response, "embeddings")
        if not embeddings:
            raise RuntimeError(f"Ollama returned no embeddings for model {model!r}")
        return [list(map(float, embedding)) for embedding in embeddings]

    def chat(self, model: str, messages: list[dict[str, str]]) -> str:
        try:
            response = self._client.chat(model=model, messages=messages)
        except Exception as exc:
            raise RuntimeError(
                f"Could not generate with Ollama model {model!r}. "
                "Make sure Ollama is running and run: ollama pull "
                f"{model}"
            ) from exc
        message = _get_response_value(response, "message")
        if isinstance(message, dict):
            return str(message.get("content", "")).strip()
        content = getattr(message, "content", "")
        return str(content).strip()

    def list_models(self) -> list[str]:
        try:
            response = self._client.list()
        except Exception as exc:
            raise RuntimeError("Could not list Ollama models. Make sure Ollama is running.") from exc
        models = _get_response_value(response, "models") or []
        names = []
        for model in models:
            name = _get_response_value(model, "model") or _get_response_value(model, "name")
            if name:
                names.append(str(name))
        return names


def _get_response_value(response: object, key: str) -> object:
    if isinstance(response, dict):
        return response.get(key)
    return getattr(response, key, None)


def _batches(items: list[str], size: int) -> list[list[str]]:
    return [items[index : index + size] for index in range(0, len(items), size)]


def _is_context_length_error(message: str) -> bool:
    lowered = message.lower()
    return "context length" in lowered or "input length" in lowered


def _split_text(text: str) -> tuple[str, str]:
    midpoint = len(text) // 2
    split_at = text.rfind(" ", 0, midpoint)
    if split_at <= 0:
        split_at = midpoint
    return text[:split_at].strip(), text[split_at:].strip()


def _average_embeddings(embeddings: list[list[float]]) -> list[float]:
    if not embeddings:
        return []
    dimension = len(embeddings[0])
    return [sum(embedding[index] for embedding in embeddings) / len(embeddings) for index in range(dimension)]
