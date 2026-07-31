"""
Document Chunker
================
Splits LangChain Documents into smaller, overlapping chunks suitable for
embedding and retrieval.

Strategy:
  1. RecursiveCharacterTextSplitter (structure-aware: paragraphs → sentences → words)
  2. TOKEN-based length function using BGE-M3's tokenizer
     → CHUNK_SIZE in .env means TOKENS, not characters
     → 1 Turkish word ≈ 2-4 tokens; much more accurate than char count
  3. Chunk metadata carries parent source info + sequential chunk_id

Recommended token sizes for BGE-M3:
  - Retrieval precision : 256–512 tokens
  - BGE-M3 max context  : 8192 tokens
"""

from __future__ import annotations

from typing import Callable, List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from loguru import logger
from transformers import AutoTokenizer

from src.config import Settings, get_settings


def _build_token_counter(model_name: str) -> Callable[[str], int]:
    """
    Returns a length function that counts tokens using the model's tokenizer.
    This ensures CHUNK_SIZE in config maps directly to model tokens.
    """
    logger.info(f"Loading tokenizer for chunk size measurement: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def count_tokens(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False))

    return count_tokens


class DocumentChunker:

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        # Use BGE-M3's tokenizer so chunk_size means real tokens
        token_counter = _build_token_counter(self._settings.bge_model_name)
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=self._settings.chunk_size,
            chunk_overlap=self._settings.chunk_overlap,
            length_function=token_counter,          # ← TOKEN-based, not char-based
            add_start_index=True,

            separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""],
        )

    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        if not documents:
            logger.warning("chunk_documents called with empty document list.")
            return []

        chunks = self._splitter.split_documents(documents)

        # Enrich metadata with a sequential chunk ID
        for idx, chunk in enumerate(chunks):
            chunk.metadata["chunk_id"] = idx
            chunk.metadata.setdefault("source", "unknown")

        logger.info(
            f"Chunked {len(documents)} document(s) → {len(chunks)} chunks "
            f"(size={self._settings.chunk_size}, overlap={self._settings.chunk_overlap})"
        )
        return chunks

    def chunk_texts(self, texts: List[str], metadata: List[dict] | None = None) -> List[Document]:
        metadata = metadata or [{} for _ in texts]
        documents = [
            Document(page_content=text, metadata=meta)
            for text, meta in zip(texts, metadata)
        ]
        return self.chunk_documents(documents)
