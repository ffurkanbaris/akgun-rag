"""
Ingestion Pipeline
==================
Orchestrates the end-to-end document ingestion flow:

  load sources → chunk documents → embed with BGE-M3 → upsert to Qdrant

Usage:
    pipeline = IngestionPipeline()
    stats = pipeline.ingest(sources=["./data/report.pdf", "https://example.com"])
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Union

from loguru import logger
from tqdm import tqdm

from src.config import Settings, get_settings
from src.embeddings.bge_m3 import BGEM3Embedder
from src.ingestion.chunker import DocumentChunker
from src.ingestion.loader import load_sources
from src.vectorstore.qdrant_store import QdrantStore


class IngestionPipeline:
    """
    Full document ingestion pipeline: load → chunk → embed → store.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._loader_fn = load_sources
        self._chunker = DocumentChunker(self._settings)
        self._embedder = BGEM3Embedder(self._settings)
        self._store = QdrantStore(self._settings)

    def ingest(
        self,
        sources: List[Union[str, Path]],
        project_id: str = "default",
        reset_collection: bool = False,
    ) -> Dict[str, Any]:

        if reset_collection:
            self._store.delete_collection()
        self._store.ensure_collection()
        logger.info(f"Loading documents from {len(sources)} source(s)...")
        documents = self._loader_fn([str(s) for s in sources])
        pages_loaded = len(documents)
        if pages_loaded == 0:
            logger.warning("No documents were loaded. Check your source paths.")
            return {
                "sources": len(sources),
                "pages_loaded": 0,
                "chunks_created": 0,
                "points_upserted": 0,
            }

        logger.info("Chunking documents...")
        chunks = self._chunker.chunk_documents(documents)
        chunks_created = len(chunks)

        if chunks_created == 0:
            logger.warning("No chunks produced. Documents may be empty.")
            return {
                "sources": len(sources),
                "pages_loaded": pages_loaded,
                "chunks_created": 0,
                "points_upserted": 0,
            }

        # 3. Embed chunks in batches
        logger.info(f"Embedding {chunks_created} chunks with BGE-M3...")
        texts = [c.page_content for c in chunks]
        metadatas = []
        for c in chunks:
            m = dict(c.metadata)
            m["project_id"] = project_id
            metadatas.append(m)

        batch_size = self._settings.embedding_batch_size
        all_embeddings = []

        for i in tqdm(range(0, len(texts), batch_size), desc="Embedding batches"):
            batch_texts = texts[i : i + batch_size]
            batch_embs = self._embedder.embed(batch_texts)
            all_embeddings.extend(batch_embs)

        # 4. Upsert to Qdrant
        logger.info("Upserting to Qdrant...")
        ids = self._store.upsert(
            texts=texts,
            embeddings=all_embeddings,
            metadatas=metadatas,
        )
        points_upserted = len(ids)

        stats = {
            "sources": len(sources),
            "pages_loaded": pages_loaded,
            "chunks_created": chunks_created,
            "points_upserted": points_upserted,
        }
        logger.info(f"Ingestion complete: {stats}")
        return stats
