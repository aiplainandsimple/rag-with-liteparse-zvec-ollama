from pathlib import Path

from ondevice_rag.config import load_config


def test_load_config_reads_env_file(tmp_path: Path) -> None:
    env_path = tmp_path / ".env"
    env_path.write_text(
        "\n".join(
            [
                "RAG_DOCS_PATH=knowledge",
                "RAG_STORE_PATH=.rag/index",
                "RAG_EMBED_MODEL=nomic-embed-text",
                "RAG_LLM_MODEL=llama3.2",
                "RAG_TOP_K=8",
                "RAG_OLLAMA_HOST=http://localhost:11435",
                "RAG_LITEPARSE_CLI=/opt/bin/lit",
                "RAG_LITEPARSE_NO_OCR=true",
                "RAG_LITEPARSE_OCR_LANGUAGE=eng",
                "RAG_LITEPARSE_DPI=300",
                "RAG_LITEPARSE_MAX_PAGES=25",
                'RAG_LITEPARSE_TARGET_PAGES="1-5,10"',
            ]
        ),
        encoding="utf-8",
    )

    config = load_config(env_path, environ={})

    assert config.docs_path == Path("knowledge")
    assert config.store_path == Path(".rag/index")
    assert config.embed_model == "nomic-embed-text"
    assert config.generate_model == "llama3.2"
    assert config.top_k == 8
    assert config.ollama_host == "http://localhost:11435"
    assert config.liteparse_cli == "/opt/bin/lit"
    assert config.liteparse_no_ocr is True
    assert config.liteparse_ocr_language == "eng"
    assert config.liteparse_dpi == 300
    assert config.liteparse_max_pages == 25
    assert config.liteparse_target_pages == "1-5,10"


def test_load_config_environment_overrides_env_file(tmp_path: Path) -> None:
    env_path = tmp_path / ".env"
    env_path.write_text("RAG_EMBED_MODEL=file-model\nRAG_TOP_K=3", encoding="utf-8")

    config = load_config(env_path, environ={"RAG_EMBED_MODEL": "env-model"})

    assert config.embed_model == "env-model"
    assert config.top_k == 3


def test_load_config_rejects_invalid_int(tmp_path: Path) -> None:
    env_path = tmp_path / ".env"
    env_path.write_text("RAG_TOP_K=lots", encoding="utf-8")

    try:
        load_config(env_path, environ={})
    except RuntimeError as exc:
        assert "RAG_TOP_K must be an integer" in str(exc)
    else:
        raise AssertionError("Expected invalid integer error")
