"""
Hybrid Retriever
================
Embeds a user query with BGE-M3 and runs a hybrid (dense + sparse) search
against Qdrant using Reciprocal Rank Fusion (RRF).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from loguru import logger
from qdrant_client import models as qdrant_models

from src.config import Settings, get_settings
from src.embeddings.bge_m3 import BGEM3Embedder
from src.vectorstore.qdrant_store import QdrantStore


class HybridRetriever:
    """
    Retrieves document chunks using hybrid search (dense + sparse → RRF).
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._embedder = BGEM3Embedder(self._settings)
        self._store = QdrantStore(self._settings)

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        filter: Optional[qdrant_models.Filter] = None,
    ) -> List[Dict[str, Any]]:

        k = top_k or self._settings.retrieval_top_k

        logger.debug(f"Embedding query ({len(query)} chars)")
        query_embedding = self._embedder.embed_query(query)

        logger.debug(f"Running hybrid search (top_k={k}) ...")
        hits = self._store.hybrid_search(
            query_embedding=query_embedding,
            top_k=k,
            filter=filter,
            alpha=self._settings.hybrid_alpha,
        )

        logger.info(f"Retrieved {len(hits)} candidate(s) for query.")
        return hits
