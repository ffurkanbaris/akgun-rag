"""
Document Loader
===============
Supports common document types with direct, maintained parser integrations:
  - PDF       → pypdf
  - Word      → python-docx
  - Markdown  → decoded plain text
  - Plain txt → decoded plain text
  - Web URL   → requests + BeautifulSoup
  - Directory → recursive glob over all supported types
"""

from __future__ import annotations

import hashlib
import ipaddress
import socket
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union
from urllib.parse import urljoin, urlparse, urlsplit, urlunsplit

import requests
from bs4 import BeautifulSoup
from docx import Document as DocxDocument
from langchain_core.documents import Document
from loguru import logger
from pypdf import PdfReader

from src.config import Settings, get_settings

# File extension → parser mapping
EXTENSION_MAP = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".md": "text",
    ".markdown": "text",
    ".txt": "text",
    ".text": "text",
}


class SourceLoadError(RuntimeError):
    """Raised when a source cannot be loaded safely or completely."""


def _stable_document_id(kind: str, logical_source: str) -> str:
    value = f"{kind}:{logical_source}".encode("utf-8")
    return hashlib.sha256(value).hexdigest()


def _canonical_url(url: str) -> str:
    parsed = urlsplit(url)
    host = (parsed.hostname or "").lower()
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    port = parsed.port
    default_port = (parsed.scheme == "http" and port == 80) or (parsed.scheme == "https" and port == 443)
    netloc = host if port is None or default_port else f"{host}:{port}"
    return urlunsplit((parsed.scheme.lower(), netloc, parsed.path or "/", parsed.query, ""))


def _display_url(url: str) -> str:
    parsed = urlsplit(_canonical_url(url))
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, "", ""))


def _validate_web_url(url: str, allow_private: bool) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise SourceLoadError("Only absolute HTTP(S) URLs are supported")
    if parsed.username or parsed.password:
        raise SourceLoadError("URLs containing credentials are not allowed")
    try:
        addresses = {item[4][0] for item in socket.getaddrinfo(parsed.hostname, parsed.port or 443)}
    except socket.gaierror as exc:
        raise SourceLoadError(f"Could not resolve URL host '{parsed.hostname}'") from exc
    if allow_private:
        return
    for address in addresses:
        ip = ipaddress.ip_address(address)
        if not ip.is_global:
            raise SourceLoadError("Private, loopback, link-local, and reserved URL targets are not allowed")


def _is_url(source: str) -> bool:
    parsed = urlparse(source)
    return parsed.scheme in ("http", "https")


def _load_file(file_path: Path) -> List[Document]:
    """Load a single file based on its extension."""
    ext = file_path.suffix.lower()
    loader_kind = EXTENSION_MAP.get(ext)

    if loader_kind is None:
        raise SourceLoadError(f"Unsupported file type '{ext}'")

    try:
        logger.debug(f"Loading [{ext}] {file_path}")
        if loader_kind == "pdf":
            reader = PdfReader(str(file_path))
            docs = [
                Document(page_content=text, metadata={"page": page_number})
                for page_number, page in enumerate(reader.pages)
                if (text := (page.extract_text() or "").strip())
            ]
        elif loader_kind == "docx":
            word_document = DocxDocument(str(file_path))
            blocks = [paragraph.text.strip() for paragraph in word_document.paragraphs if paragraph.text.strip()]
            for table in word_document.tables:
                for row in table.rows:
                    row_text = " | ".join(cell.text.strip() for cell in row.cells)
                    if row_text.strip(" |"):
                        blocks.append(row_text)
            docs = [Document(page_content="\n\n".join(blocks), metadata={})] if blocks else []
        else:
            raw_text = None
            for encoding in ("utf-8-sig", "cp1254", "latin-1"):
                try:
                    raw_text = file_path.read_text(encoding=encoding)
                    break
                except UnicodeDecodeError:
                    continue
            docs = [Document(page_content=raw_text.strip(), metadata={})] if raw_text and raw_text.strip() else []

        if not docs:
            raise SourceLoadError(f"'{file_path.name}' contains no extractable text")
        source_label = file_path.name
        document_id = _stable_document_id("file", source_label.lower())
        for doc in docs:
            doc.metadata["source"] = source_label
            doc.metadata["file_name"] = source_label
            doc.metadata["document_id"] = document_id
            doc.metadata["source_type"] = "file"
        return docs
    except Exception as exc:
        if isinstance(exc, SourceLoadError):
            raise
        raise SourceLoadError(f"Failed to parse '{file_path.name}'") from exc


def _load_url(url: str, settings: Settings) -> List[Document]:
    """Fetch a web page with SSRF, redirect, timeout, and response-size controls."""
    current_url = _canonical_url(url)
    session = requests.Session()
    try:
        for _ in range(6):
            _validate_web_url(current_url, settings.allow_private_web_urls)
            response = session.get(
                current_url,
                allow_redirects=False,
                stream=True,
                timeout=settings.web_fetch_timeout_seconds,
                headers={"User-Agent": "DocRAG/1.0 (+document-ingestion)"},
            )
            if response.is_redirect or response.is_permanent_redirect:
                location = response.headers.get("location")
                response.close()
                if not location:
                    raise SourceLoadError("URL redirect did not include a Location header")
                current_url = _canonical_url(urljoin(current_url, location))
                continue

            response.raise_for_status()
            content_type = response.headers.get("content-type", "").lower()
            if not any(kind in content_type for kind in ("text/html", "text/plain", "application/xhtml+xml")):
                raise SourceLoadError(f"Unsupported URL content type '{content_type or 'unknown'}'")
            content_length = response.headers.get("content-length")
            if content_length:
                try:
                    if int(content_length) > settings.web_fetch_max_bytes:
                        raise SourceLoadError("URL response exceeded WEB_FETCH_MAX_BYTES")
                except ValueError:
                    logger.debug("Ignoring invalid URL Content-Length header")

            payload = bytearray()
            for block in response.iter_content(chunk_size=64 * 1024):
                payload.extend(block)
                if len(payload) > settings.web_fetch_max_bytes:
                    raise SourceLoadError("URL response exceeded WEB_FETCH_MAX_BYTES")

            encoding = response.encoding or "utf-8"
            raw_text = bytes(payload).decode(encoding, errors="replace")
            if "html" in content_type or "xhtml" in content_type:
                soup = BeautifulSoup(raw_text, "html.parser")
                for element in soup(["script", "style", "noscript"]):
                    element.decompose()
                text = soup.get_text("\n", strip=True)
                title = soup.title.get_text(strip=True) if soup.title else ""
            else:
                text = raw_text.strip()
                title = ""
            if not text:
                raise SourceLoadError("URL returned no extractable text")

            canonical_source = _canonical_url(current_url)
            return [Document(
                page_content=text,
                metadata={
                    "source": _display_url(canonical_source),
                    "document_id": _stable_document_id("url", canonical_source),
                    "source_type": "url",
                    "title": title,
                },
            )]
        raise SourceLoadError("URL exceeded the maximum redirect count")
    except requests.RequestException as exc:
        raise SourceLoadError("URL request failed") from exc
    finally:
        session.close()


def load_source(source: Union[str, Path], settings: Settings | None = None) -> List[Document]:
    """
    Load documents from a single source (file, URL, or directory).

    Args:
        source: File path, directory path, or HTTP(S) URL.

    Returns:
        List of LangChain Document objects.
    """
    source_str = str(source)
    cfg = settings or get_settings()

    if _is_url(source_str):
        return _load_url(source_str, cfg)

    path = Path(source_str)

    if path.is_dir():
        return load_directory(path)

    if path.is_file():
        return _load_file(path)

    raise SourceLoadError(f"Source '{source}' does not exist or is not accessible")


def load_directory(directory: Union[str, Path], recursive: bool = True) -> List[Document]:
    """
    Recursively load all supported documents from a directory.

    Args:
        directory:  Path to the directory.
        recursive:  If True, recurse into subdirectories.

    Returns:
        List of LangChain Document objects.
    """
    dir_path = Path(directory)
    if not dir_path.is_dir():
        raise ValueError(f"'{directory}' is not a valid directory.")

    pattern = "**/*" if recursive else "*"
    all_docs: List[Document] = []

    for file_path in sorted(dir_path.glob(pattern)):
        if file_path.is_file() and file_path.suffix.lower() in EXTENSION_MAP:
            docs = _load_file(file_path)
            relative_source = file_path.relative_to(dir_path).as_posix()
            document_id = _stable_document_id("file", relative_source.lower())
            for doc in docs:
                doc.metadata["source"] = relative_source
                doc.metadata["document_id"] = document_id
            all_docs.extend(docs)

    logger.info(f"Loaded {len(all_docs)} document pages from '{directory}'.")
    return all_docs


def load_sources_with_report(
    sources: List[Union[str, Path]],
    settings: Settings | None = None,
) -> Tuple[List[Document], List[Dict[str, Any]]]:
    """Load sources independently and return documents plus per-source outcomes."""
    cfg = settings or get_settings()
    all_docs: List[Document] = []
    report: List[Dict[str, Any]] = []
    for src in sources:
        source_label = _display_url(str(src)) if _is_url(str(src)) else Path(str(src)).name
        try:
            docs = load_source(src, settings=cfg)
            all_docs.extend(docs)
            report.append({"source": source_label, "status": "loaded", "pages": len(docs)})
            logger.info(f"  → '{source_label}': {len(docs)} pages loaded.")
        except SourceLoadError as exc:
            logger.warning(f"Could not load source '{source_label}': {exc}")
            report.append({"source": source_label, "status": "failed", "pages": 0, "error": str(exc)})
        except Exception:
            logger.exception(f"Unexpected loader failure for '{source_label}'")
            report.append({
                "source": source_label,
                "status": "failed",
                "pages": 0,
                "error": "Unexpected source loader failure",
            })
    return all_docs, report


def load_sources(sources: List[Union[str, Path]], settings: Settings | None = None) -> List[Document]:
    """
    Load documents from multiple sources (files, directories, URLs).

    Args:
        sources: List of file paths, directory paths, or URLs.

    Returns:
        Flat list of all loaded LangChain Document objects.
    """
    all_docs, _ = load_sources_with_report(sources, settings=settings)
    logger.info(f"Total loaded: {len(all_docs)} document pages from {len(sources)} source(s).")
    return all_docs
