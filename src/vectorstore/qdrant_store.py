"""
Qdrant Vector Store
===================
Manages a Qdrant collection configured for hybrid search:
  - Named dense vector  : "dense"  (1024-dim, Cosine)
  - Named sparse vector : "sparse" (BGE-M3 lexical weights)

Hybrid search uses Qdrant's native Prefetch + RRF fusion.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from uuid import uuid4

from loguru import logger
from qdrant_client import QdrantClient, models
from qdrant_client.http.models import (
    Distance,
    PointStruct,
    SparseIndexParams,
    SparseVectorParams,
    VectorParams,
)

from src.config import Settings, get_settings
from src.embeddings.bge_m3 import M3Embedding, SparseEmbedding

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"
DENSE_DIM = 1024


class QdrantStore:
    """
    Qdrant wrapper for hybrid (dense + sparse) document storage and retrieval.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._client: QdrantClient | None = None
        self._collection = self._settings.qdrant_collection

    # ── Client ────────────────────────────────────────────────────────────────

    @property
    def client(self) -> QdrantClient:
        if self._client is None:
            cfg = self._settings
            logger.info(f"Connecting to Qdrant at {cfg.qdrant_url}")
            self._client = QdrantClient(
                url=cfg.qdrant_url,
                api_key=cfg.qdrant_api_key or None,
                prefer_grpc=cfg.qdrant_prefer_grpc,
                grpc_port=cfg.qdrant_grpc_port,
            )
        return self._client

    # ── Collection Management ─────────────────────────────────────────────────

    def ensure_collection(self) -> None:
        """Create the collection if it doesn't already exist."""
        existing = [c.name for c in self.client.get_collections().collections]
        if self._collection in existing:
            logger.info(f"Collection '{self._collection}' already exists.")
            return

        logger.info(f"Creating collection '{self._collection}' ...")
        self.client.create_collection(
            collection_name=self._collection,
            vectors_config={
                DENSE_VECTOR_NAME: VectorParams(
                    size=DENSE_DIM,
                    distance=Distance.COSINE,
                    on_disk=False,
                )
            },
            sparse_vectors_config={
                SPARSE_VECTOR_NAME: SparseVectorParams(
                    index=SparseIndexParams(on_disk=False)
                )
            },
        )
        
        # Create payload index for project_id for fast filtering
        try:
            self.client.create_payload_index(
                collection_name=self._collection,
                field_name="project_id",
                field_schema=models.PayloadSchemaType.KEYWORD,
            )
            logger.info("Payload index 'project_id' created.")
        except Exception as e:
            logger.warning(f"Could not create payload index: {e}")

        logger.info(f"Collection '{self._collection}' created successfully.")

    def delete_collection(self) -> None:
        """Drop and recreate the collection (full reset)."""
        logger.warning(f"Deleting collection '{self._collection}' ...")
        self.client.delete_collection(self._collection)
        logger.info("Collection deleted.")

    def collection_info(self) -> Dict[str, Any]:
        info = self.client.get_collection(self._collection)
        return {
            "name": self._collection,
            "vectors_count": getattr(info, "vectors_count", getattr(info, "indexed_vectors_count", info.points_count)),
            "points_count": info.points_count,
            "status": str(info.status),
        }

    # ── Upsert ────────────────────────────────────────────────────────────────

    def upsert(
        self,
        texts: List[str],
        embeddings: List[M3Embedding],
        metadatas: List[Dict[str, Any]],
        batch_size: int = 64,
    ) -> List[str]:
        assert len(texts) == len(embeddings) == len(metadatas), (
            "texts, embeddings, and metadatas must have the same length."
        )

        points: List[PointStruct] = []
        ids: List[str] = []

        for text, emb, meta in zip(texts, embeddings, metadatas):
            point_id = str(uuid4())
            ids.append(point_id)

            sparse: SparseEmbedding = emb.sparse
            points.append(
                PointStruct(
                    id=point_id,
                    vector={
                        DENSE_VECTOR_NAME: emb.dense,
                        SPARSE_VECTOR_NAME: models.SparseVector(
                            indices=sparse.indices,
                            values=sparse.values,
                        ),
                    },
                    payload={
                        "text": text,
                        **meta,
                    },
                )
            )

        # Upload in batches
        for i in range(0, len(points), batch_size):
            batch = points[i : i + batch_size]
            self.client.upsert(collection_name=self._collection, points=batch)
            logger.debug(f"Upserted batch {i // batch_size + 1} ({len(batch)} points)")

        logger.info(f"Upserted {len(points)} points to '{self._collection}'.")
        return ids

    # ── Hybrid Search ─────────────────────────────────────────────────────────

    def hybrid_search(
        self,
        query_embedding: M3Embedding,
        top_k: int = 50,
        filter: Optional[models.Filter] = None,
    ) -> List[Dict[str, Any]]:
        sparse = query_embedding.sparse

        results = self.client.query_points(
            collection_name=self._collection,
            prefetch=[
                # Dense (semantic) retrieval
                models.Prefetch(
                    query=query_embedding.dense,
                    using=DENSE_VECTOR_NAME,
                    limit=top_k,
                    filter=filter,
                ),
                # Sparse (lexical) retrieval
                models.Prefetch(
                    query=models.SparseVector(
                        indices=sparse.indices,
                        values=sparse.values,
                    ),
                    using=SPARSE_VECTOR_NAME,
                    limit=top_k,
                    filter=filter,
                ),
            ],
            # RRF fusion combines both ranked lists
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=top_k,
            with_payload=True,
        )

        hits = []
        for point in results.points:
            payload = point.payload or {}
            hits.append(
                {
                    "id": str(point.id),
                    "score": point.score,
                    "text": payload.pop("text", ""),
                    **payload,
                }
            )

        return hits

    # ── File Management ───────────────────────────────────────────────────────

    def delete_by_source(self, project_id: str, source: str) -> None:
        """Delete all chunks for a specific file within a project."""
        logger.warning(f"Deleting source '{source}' from project '{project_id}'")
        self.client.delete(
            collection_name=self._collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="project_id",
                            match=models.MatchValue(value=project_id)
                        ),
                        models.FieldCondition(
                            key="source",
                            match=models.MatchValue(value=source)
                        )
                    ]
                )
            )
        )

    def get_source_content(self, project_id: str, source: str) -> str:
        """Retrieve and concatenate all chunks of a source to reconstruct text."""
        points, _ = self.client.scroll(
            collection_name=self._collection,
            scroll_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="project_id",
                        match=models.MatchValue(value=project_id)
                    ),
                    models.FieldCondition(
                        key="source",
                        match=models.MatchValue(value=source)
                    )
                ]
            ),
            limit=10000,
            with_payload=True,
            with_vectors=False,
        )
        
        # Sort chunks by chunk_id to reconstruct order
        def get_chunk_id(pt):
            return pt.payload.get("chunk_id", 0)
            
        sorted_points = sorted(points, key=get_chunk_id)
        
        text_parts = []
        for pt in sorted_points:
            text = pt.payload.get("text", "")
            if text:
                text_parts.append(text)
                
        return "\n\n".join(text_parts)
