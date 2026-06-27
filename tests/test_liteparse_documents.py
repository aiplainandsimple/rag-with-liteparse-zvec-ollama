from pathlib import Path
import subprocess

from ondevice_rag.liteparse_documents import LiteParseOptions, iter_supported_files, load_document


def test_iter_supported_files_filters_types(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    (tmp_path / "b.md").write_text("b", encoding="utf-8")
    (tmp_path / "c.pdf").write_bytes(b"%PDF")
    (tmp_path / "d.docx").write_bytes(b"docx")
    (tmp_path / "d.json").write_text("{}", encoding="utf-8")

    assert [path.name for path in iter_supported_files(tmp_path)] == ["a.txt", "b.md", "c.pdf", "d.docx"]


def test_load_text_document(tmp_path: Path) -> None:
    path = tmp_path / "note.md"
    path.write_text("# Hello", encoding="utf-8")

    document = load_document(path)

    assert document.text == "# Hello"
    assert document.warning is None


def test_load_pdf_uses_liteparse(tmp_path: Path) -> None:
    path = tmp_path / "paper.pdf"
    path.write_bytes(b"%PDF")
    commands: list[list[str]] = []

    def runner(command: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="Parsed text", stderr="")

    document = load_document(path, LiteParseOptions(no_ocr=True, dpi=300), runner)

    assert document.text == "Parsed text"
    assert document.warning is None
    assert commands == [["lit", "parse", str(path), "--format", "text", "--no-ocr", "--dpi", "300"]]


def test_load_liteparse_warning_on_parse_failure(tmp_path: Path) -> None:
    path = tmp_path / "slides.pptx"
    path.write_bytes(b"pptx")

    def runner(command: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(command, 2, stdout="", stderr="bad input")

    document = load_document(path, runner=runner)

    assert document.text == ""
    assert document.warning == f"Could not parse {path} with LiteParse: bad input"


def test_load_liteparse_missing_cli_error(tmp_path: Path) -> None:
    path = tmp_path / "scan.png"
    path.write_bytes(b"png")

    def runner(command: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError

    try:
        load_document(path, runner=runner)
    except RuntimeError as exc:
        assert "LiteParse CLI not found" in str(exc)
    else:
        raise AssertionError("Expected missing LiteParse CLI error")
