"""
Document Loader
===============
Supports all common document types using LangChain loaders:
  - PDF       → PyPDFLoader
  - Word      → Docx2txtLoader
  - Markdown  → TextLoader (raw) or UnstructuredMarkdownLoader
  - Plain txt → TextLoader
  - Web URL   → WebBaseLoader (BeautifulSoup)
  - Directory → recursive glob over all supported types
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Union
from urllib.parse import urlparse

from langchain_community.document_loaders import (
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
    WebBaseLoader,
)
from langchain_community.document_loaders import UnstructuredMarkdownLoader
from langchain_core.documents import Document
from loguru import logger

# File extension → loader class mapping
EXTENSION_MAP = {
    ".pdf": PyPDFLoader,
    ".docx": Docx2txtLoader,
    ".doc": Docx2txtLoader,
    ".md": UnstructuredMarkdownLoader,
    ".markdown": UnstructuredMarkdownLoader,
    ".txt": TextLoader,
    ".text": TextLoader,
}


def _is_url(source: str) -> bool:
    parsed = urlparse(source)
    return parsed.scheme in ("http", "https")


def _load_file(file_path: Path) -> List[Document]:
    """Load a single file based on its extension."""
    ext = file_path.suffix.lower()
    loader_cls = EXTENSION_MAP.get(ext)

    if loader_cls is None:
        logger.warning(f"Unsupported file type '{ext}' for '{file_path}' — skipping.")
        return []

    try:
        logger.debug(f"Loading [{ext}] {file_path}")
        loader = loader_cls(str(file_path))
        docs = loader.load()
        # Inject source metadata
        for doc in docs:
            doc.metadata.setdefault("source", str(file_path))
            doc.metadata.setdefault("file_name", file_path.name)
        return docs
    except Exception as exc:
        logger.error(f"Failed to load '{file_path}': {exc}")
        return []


def _load_url(url: str) -> List[Document]:
    """Load a web page and strip HTML to plain text."""
    try:
        logger.debug(f"Loading [URL] {url}")
        loader = WebBaseLoader(web_paths=[url])
        docs = loader.load()
        for doc in docs:
            doc.metadata.setdefault("source", url)
        return docs
    except Exception as exc:
        logger.error(f"Failed to load URL '{url}': {exc}")
        return []


def load_source(source: Union[str, Path]) -> List[Document]:
    """
    Load documents from a single source (file, URL, or directory).

    Args:
        source: File path, directory path, or HTTP(S) URL.

    Returns:
        List of LangChain Document objects.
    """
    source_str = str(source)

    if _is_url(source_str):
        return _load_url(source_str)

    path = Path(source_str)

    if path.is_dir():
        return load_directory(path)

    if path.is_file():
        return _load_file(path)

    logger.warning(f"Source '{source}' does not exist or is not accessible.")
    return []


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
            all_docs.extend(_load_file(file_path))

    logger.info(f"Loaded {len(all_docs)} document pages from '{directory}'.")
    return all_docs


def load_sources(sources: List[Union[str, Path]]) -> List[Document]:
    """
    Load documents from multiple sources (files, directories, URLs).

    Args:
        sources: List of file paths, directory paths, or URLs.

    Returns:
        Flat list of all loaded LangChain Document objects.
    """
    all_docs: List[Document] = []
    for src in sources:
        docs = load_source(src)
        all_docs.extend(docs)
        logger.info(f"  → '{src}': {len(docs)} pages loaded.")

    logger.info(f"Total loaded: {len(all_docs)} document pages from {len(sources)} source(s).")
    return all_docs
