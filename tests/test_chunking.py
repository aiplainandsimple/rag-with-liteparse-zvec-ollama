from pathlib import Path
import re

from ondevice_rag.chunking import chunk_text, normalize_text, stable_chunk_id


def test_normalize_text_collapses_whitespace() -> None:
    assert normalize_text("A   B\r\n\r\n\r\nC") == "A B\n\nC"


def test_chunking_preserves_order_and_ids_are_stable() -> None:
    text = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph."
    path = Path("/tmp/example.md")

    chunks = chunk_text(text, path, mtime=123, target_chars=20, overlap_chars=0)

    assert [chunk.content for chunk in chunks] == [
        "First paragraph.",
        "Second paragraph.",
        "Third paragraph.",
    ]
    assert chunks[0].id == stable_chunk_id(path, 0, chunks[0].content_hash)
    assert re.fullmatch(r"chunk_[a-f0-9]{16}_0_[a-f0-9]{16}", chunks[0].id)
    assert chunks[0].source_name == "example.md"
    assert chunks[0].mtime == 123


def test_empty_text_has_no_chunks() -> None:
    assert chunk_text("   \n\n", Path("/tmp/empty.txt"), mtime=123) == []
