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
from typing import Any, Callable, Dict, List, Union
from uuid import uuid4

from loguru import logger
from tqdm import tqdm

from src.config import Settings, get_settings
from src.embeddings.bge_m3 import BGEM3Embedder
from src.ingestion.chunker import DocumentChunker
from src.ingestion.loader import load_sources_with_report
from src.retrieval.parent_store import ParentDocumentStore
from src.vectorstore.qdrant_store import QdrantStore


def _ingestion_outcome(*, points_upserted: int, sources_failed: int) -> str:
    """Return the public job outcome independently from ARQ's execution state."""
    if points_upserted <= 0:
        return "failed"
    if sources_failed > 0:
        return "partial"
    return "complete"


class IngestionPipeline:
    """
    Full document ingestion pipeline: load → chunk → embed → store.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._loader_fn = load_sources_with_report
        self._embedder = BGEM3Embedder(self._settings)
        self._chunker = DocumentChunker(self._settings, embedder=self._embedder)
        self._store = QdrantStore(self._settings)
        self._parent_store = ParentDocumentStore()

    def ingest(
        self,
        sources: List[Union[str, Path]],
        project_id: str = "default",
        user_id: str = "default",
        reset_collection: bool = False,
        source_id: str | None = None,
        progress_callback: Callable[[str, int, str], None] | None = None,
    ) -> Dict[str, Any]:

        def report(stage: str, percent: int, message: str) -> None:
            if progress_callback is not None:
                progress_callback(stage, percent, message)

        if not sources:
            raise ValueError("At least one source is required")
        if not project_id or not user_id:
            raise ValueError("project_id and user_id are required")

        self._store.ensure_collection()
        self._store.assert_embedding_model(self._settings.bge_model_name)
        if reset_collection:
            self._store.delete_by_project(project_id=project_id, user_id=user_id)
        report("extracting_text", 20, "Metin çıkarılıyor")
        logger.info(f"Loading documents from {len(sources)} source(s)... [user={user_id}]")
        documents, source_results = self._loader_fn(
            [str(s) for s in sources],
            settings=self._settings,
        )
        pages_loaded = len(documents)
        if pages_loaded == 0:
            logger.warning("No documents were loaded. Check your source paths.")
            sources_failed = sum(item["status"] == "failed" for item in source_results)
            return {
                "outcome": "failed",
                "sources": len(sources),
                "pages_loaded": 0,
                "chunks_created": 0,
                "points_upserted": 0,
                "sources_failed": sources_failed,
                "source_results": source_results,
            }

        report("chunking", 45, "Metin anlamlı parçalara ayrılıyor")
        logger.info("Chunking documents...")
        chunking = self._chunker.chunk_with_parents(documents)
        chunks = chunking.children
        chunks_created = len(chunks)

        if chunks_created == 0:
            logger.warning("No chunks produced. Documents may be empty.")
            sources_failed = sum(item["status"] == "failed" for item in source_results)
            return {
                "outcome": "failed",
                "sources": len(sources),
                "pages_loaded": pages_loaded,
                "chunks_created": 0,
                "points_upserted": 0,
                "sources_failed": sources_failed,
                "source_results": source_results,
            }

        # 3. Embed chunks in batches
        report("embedding", 65, f"{chunks_created} parça için embedding oluşturuluyor")
        logger.info(f"Embedding {chunks_created} chunks with BGE-M3...")
        texts = [c.page_content for c in chunks]
        ingestion_id = str(uuid4())
        metadatas = []
        for c in chunks:
            m = dict(c.metadata)
            m["project_id"] = project_id
            m["user_id"] = user_id
            if source_id:
                m["source_id"] = source_id
            m["ingestion_id"] = ingestion_id
            m["embedding_model"] = self._settings.bge_model_name
            metadatas.append(m)

        # Parent passages are stored once in PostgreSQL. They are written before
        # vectors so the following child upsert can never expose a parent_id
        # that does not exist. Failed jobs merely leave unreferenced new rows;
        # the next successful ingestion removes them as stale.
        self._parent_store.upsert(
            chunking.parents,
            project_id=project_id,
            user_id=user_id,
            source_id=source_id,
            ingestion_id=ingestion_id,
        )

        batch_size = self._settings.embedding_batch_size
        all_embeddings = []

        for i in tqdm(range(0, len(texts), batch_size), desc="Embedding batches"):
            batch_texts = texts[i : i + batch_size]
            batch_embs = self._embedder.embed(batch_texts)
            if len(batch_embs) != len(batch_texts):
                raise RuntimeError("Embedding model returned an unexpected number of vectors")
            all_embeddings.extend(batch_embs)

        # 4. Upsert to Qdrant
        report("indexing", 90, "Arama indeksine ekleniyor")
        logger.info("Upserting to Qdrant...")
        ids = self._store.upsert(
            texts=texts,
            embeddings=all_embeddings,
            metadatas=metadatas,
        )
        points_upserted = len(ids)

        # Cleanup happens after a complete upsert, keeping retries safe and preventing
        # old tail chunks from surviving when a document becomes shorter.
        for document_id in {str(meta["document_id"]) for meta in metadatas}:
            self._store.delete_stale_document_chunks(
                project_id=project_id,
                user_id=user_id,
                document_id=document_id,
                ingestion_id=ingestion_id,
            )
            self._parent_store.delete_stale_document_parents(
                project_id=project_id,
                user_id=user_id,
                document_id=document_id,
                ingestion_id=ingestion_id,
            )
        for document_id, source in {
            (str(meta["document_id"]), str(meta["source"])) for meta in metadatas
        }:
            self._store.delete_legacy_source(
                project_id=project_id,
                user_id=user_id,
                source=source,
                document_id=document_id,
            )

        sources_failed = sum(item["status"] == "failed" for item in source_results)
        stats = {
            "outcome": _ingestion_outcome(
                points_upserted=points_upserted,
                sources_failed=sources_failed,
            ),
            "sources": len(sources),
            "pages_loaded": pages_loaded,
            "chunks_created": chunks_created,
            "parents_created": len(chunking.parents),
            "points_upserted": points_upserted,
            "sources_failed": sources_failed,
            "source_results": source_results,
        }
        report("ready", 100, "Kaynak sorgulamaya hazır")
        logger.info(f"Ingestion complete: {stats}")
        return stats
