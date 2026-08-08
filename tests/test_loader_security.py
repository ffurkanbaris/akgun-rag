import socket

import pytest

from src.ingestion.loader import SourceLoadError, _canonical_url, _validate_web_url, load_source


def test_canonical_url_removes_fragment_and_default_port():
    assert _canonical_url("HTTPS://Example.COM:443/a?q=1#fragment") == "https://example.com/a?q=1"


def test_private_url_is_rejected(monkeypatch):
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *_args, **_kwargs: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 80))],
    )
    with pytest.raises(SourceLoadError, match="Private"):
        _validate_web_url("http://localhost/internal", allow_private=False)


def test_private_url_can_be_explicitly_enabled(monkeypatch):
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *_args, **_kwargs: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.2", 80))],
    )
    _validate_web_url("http://internal.example/path", allow_private=True)


def test_text_file_gets_stable_non_path_source_metadata(tmp_path):
    file_path = tmp_path / "example.txt"
    file_path.write_text("hello world", encoding="utf-8")

    first = load_source(file_path)[0]
    second = load_source(file_path)[0]

    assert first.metadata["source"] == "example.txt"
    assert first.metadata["document_id"] == second.metadata["document_id"]
    assert str(tmp_path) not in first.metadata["source"]
