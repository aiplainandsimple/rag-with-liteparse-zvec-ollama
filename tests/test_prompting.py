from ondevice_rag.prompting import RetrievedChunk, build_context, build_messages


def test_build_context_includes_source_boundaries() -> None:
    chunk = RetrievedChunk(
        id="1",
        content="Local RAG stores vectors in Zvec.",
        source_path="/docs/a.md",
        source_name="a.md",
        chunk_id=2,
    )

    assert "[a.md:2]" in build_context([chunk])
    assert "Local RAG stores vectors in Zvec." in build_context([chunk])


def test_build_messages_grounding_instruction() -> None:
    messages = build_messages("What stores vectors?", [])

    assert messages[0]["role"] == "system"
    assert "Answer only from the provided context" in messages[0]["content"]
    assert "(no retrieved context)" in messages[1]["content"]


def test_build_messages_uses_generic_rag_instructions() -> None:
    messages = build_messages("What is magneto ignition?", [])

    assert "Do not invent details or use outside knowledge" in messages[0]["content"]
    assert "Cite sources inline" in messages[0]["content"]
    assert "If the context is insufficient" in messages[1]["content"]
    assert "language" not in messages[0]["content"].lower()
    assert "language" not in messages[1]["content"].lower()
