import pytest

from ondevice_rag.ollama_client import OllamaRagClient


class FailingClient:
    def embed(self, model: str, input: list[str]):
        raise ConnectionError("not running")

    def chat(self, model: str, messages: list[dict[str, str]]):
        raise ConnectionError("not running")


class RecordingEmbedClient:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed(self, model: str, input: list[str]):
        self.calls.append(input)
        return {"embeddings": [[float(index), 0.0, 0.0] for index, _ in enumerate(input)]}


class ContextLimitedEmbedClient:
    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.calls: list[list[str]] = []

    def embed(self, model: str, input: list[str]):
        self.calls.append(input)
        if len(input) > self.limit:
            raise RuntimeError("the input length exceeds the context length")
        return {"embeddings": [[1.0, 0.0, 0.0] for _ in input]}


class TextLengthLimitedEmbedClient:
    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.calls: list[list[str]] = []

    def embed(self, model: str, input: list[str]):
        self.calls.append(input)
        if any(len(text) > self.limit for text in input):
            raise RuntimeError("the input length exceeds the context length")
        return {"embeddings": [[float(len(text)), 0.0, 0.0] for text in input]}


def test_embed_failure_is_actionable() -> None:
    client = OllamaRagClient.__new__(OllamaRagClient)
    client._client = FailingClient()

    with pytest.raises(RuntimeError, match="ollama pull all-minilm"):
        client.embed_many("all-minilm", ["hello"])


def test_embed_many_batches_large_requests() -> None:
    client = OllamaRagClient.__new__(OllamaRagClient)
    fake_client = RecordingEmbedClient()
    client._client = fake_client

    embeddings = client.embed_many("all-minilm", [f"text {index}" for index in range(70)])

    assert len(embeddings) == 70
    assert [len(call) for call in fake_client.calls] == [8, 8, 8, 8, 8, 8, 8, 8, 6]


def test_embed_many_splits_context_limited_batches() -> None:
    client = OllamaRagClient.__new__(OllamaRagClient)
    fake_client = ContextLimitedEmbedClient(limit=2)
    client._client = fake_client

    embeddings = client.embed_many("all-minilm", [f"text {index}" for index in range(8)])

    assert len(embeddings) == 8
    assert [len(call) for call in fake_client.calls] == [8, 4, 2, 2, 4, 2, 2]


def test_embed_many_averages_split_overlong_text() -> None:
    client = OllamaRagClient.__new__(OllamaRagClient)
    fake_client = TextLengthLimitedEmbedClient(limit=4)
    client._client = fake_client

    embeddings = client.embed_many("all-minilm", ["abcd efgh"])

    assert embeddings == [[4.0, 0.0, 0.0]]
    assert fake_client.calls == [["abcd efgh"], ["abcd", "efgh"]]


def test_chat_failure_is_actionable() -> None:
    client = OllamaRagClient.__new__(OllamaRagClient)
    client._client = FailingClient()

    with pytest.raises(RuntimeError, match="ollama pull granite4.1:3b"):
        client.chat("granite4.1:3b", [])
