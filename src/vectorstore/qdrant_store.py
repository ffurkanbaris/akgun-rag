"""
Qdrant Vector Store
===================
Manages a Qdrant collection configured for hybrid search:
  - Named dense vector  : "dense"  (1024-dim, Cosine)
  - Named sparse vector : "sparse" (BGE-M3 lexical weights)

Hybrid search uses Qdrant's native Prefetch + RRF fusion.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional
from uuid import NAMESPACE_URL, uuid5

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

    @property
    def collection_name(self) -> str:
        return self._collection

    # ── Collection Management ─────────────────────────────────────────────────

    def ensure_collection(self) -> None:
        """Create the collection if it doesn't already exist."""
        existing = [c.name for c in self.client.get_collections().collections]
        if self._collection in existing:
            self._validate_collection_schema()
            self._ensure_payload_indexes()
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
        
        self._ensure_payload_indexes()
        logger.info(f"Collection '{self._collection}' created successfully.")

    def _validate_collection_schema(self) -> None:
        """Fail fast rather than mixing incompatible embeddings in one collection."""
        info = self.client.get_collection(self._collection)
        vectors = info.config.params.vectors
        dense_config = vectors.get(DENSE_VECTOR_NAME) if isinstance(vectors, dict) else None
        if dense_config is None or dense_config.size != DENSE_DIM or dense_config.distance != Distance.COSINE:
            raise RuntimeError(
                f"Collection '{self._collection}' has an incompatible dense-vector schema; "
                "create a migrated collection before ingesting"
            )
        sparse_vectors = getattr(info.config.params, "sparse_vectors", None) or {}
        if SPARSE_VECTOR_NAME not in sparse_vectors:
            raise RuntimeError(f"Collection '{self._collection}' is missing the sparse vector schema")

    def _ensure_payload_indexes(self) -> None:
        for field_name in ("user_id", "project_id", "document_id", "source_id", "ingestion_id", "embedding_model"):
            try:
                self.client.create_payload_index(
                    collection_name=self._collection,
                    field_name=field_name,
                    field_schema=models.PayloadSchemaType.KEYWORD,
                    wait=True,
                )
            except Exception as exc:
                # Qdrant treats an existing equivalent index as idempotent on recent versions.
                logger.warning(f"Payload index '{field_name}' could not be ensured: {exc}")
        logger.info("Required Qdrant payload indices are available.")

    def assert_embedding_model(self, model_name: str) -> None:
        """Reject ingestion if the collection contains vectors from another model."""
        points, _ = self.client.scroll(
            collection_name=self._collection,
            scroll_filter=models.Filter(must=[
                models.FieldCondition(
                    key="embedding_model",
                    match=models.MatchExcept(**{"except": [model_name]}),
                ),
            ]),
            limit=1,
            with_payload=["embedding_model"],
            with_vectors=False,
        )
        if points:
            existing_model = (points[0].payload or {}).get("embedding_model", "unknown")
            raise RuntimeError(
                f"Collection '{self._collection}' contains embeddings from '{existing_model}', "
                f"not '{model_name}'. Use a new collection or re-index the project."
            )

    def delete_collection(self) -> None:
        """Drop and recreate the collection (full reset)."""
        if not self.client.collection_exists(self._collection):
            logger.info(f"Collection '{self._collection}' does not exist; nothing to delete.")
            return
        logger.warning(f"Deleting collection '{self._collection}' ...")
        self.client.delete_collection(self._collection)
        logger.info("Collection deleted.")

    def collection_info(self, user_id: str | None = None) -> Dict[str, Any]:
        info = self.client.get_collection(self._collection)
        if user_id:
            tenant_count = self.client.count(
                collection_name=self._collection,
                count_filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="user_id",
                            match=models.MatchValue(value=user_id),
                        )
                    ]
                ),
                exact=True,
            ).count
        else:
            tenant_count = info.points_count
        return {
            "name": self._collection,
            "vectors_count": tenant_count,
            "points_count": tenant_count,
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
        if not (len(texts) == len(embeddings) == len(metadatas)):
            raise ValueError("texts, embeddings, and metadatas must have the same length")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")

        points: List[PointStruct] = []
        ids: List[str] = []

        for text, emb, meta in zip(texts, embeddings, metadatas):
            if not text.strip():
                raise ValueError("Cannot upsert an empty chunk")
            if len(emb.dense) != DENSE_DIM or not all(math.isfinite(value) for value in emb.dense):
                raise ValueError(f"Dense embedding must contain {DENSE_DIM} finite values")
            if len(emb.sparse.indices) != len(emb.sparse.values):
                raise ValueError("Sparse embedding indices and values must have the same length")
            identity = ":".join(str(meta.get(key, "")) for key in ("user_id", "project_id", "document_id", "chunk_uid"))
            if not all(meta.get(key) for key in ("user_id", "project_id", "document_id", "chunk_uid")):
                raise ValueError("user_id, project_id, document_id, and chunk_uid metadata are required")
            point_id = str(uuid5(NAMESPACE_URL, identity))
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
            self.client.upsert(collection_name=self._collection, points=batch, wait=True)
            logger.debug(f"Upserted batch {i // batch_size + 1} ({len(batch)} points)")

        logger.info(f"Upserted {len(points)} points to '{self._collection}'.")
        return ids

    # ── Hybrid Search ─────────────────────────────────────────────────────────

    def hybrid_search(
        self,
        query_embedding: M3Embedding,
        top_k: int = 50,
        filter: Optional[models.Filter] = None,
        alpha: float = 0.5,
    ) -> List[Dict[str, Any]]:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0 and 1")
        if not self.client.collection_exists(self._collection):
            return []
        sparse = query_embedding.sparse
        branches: list[tuple[str, float, Any]] = []
        if alpha > 0:
            branches.append((DENSE_VECTOR_NAME, alpha, query_embedding.dense))
        if alpha < 1:
            branches.append((SPARSE_VECTOR_NAME, 1.0 - alpha, models.SparseVector(
                indices=sparse.indices,
                values=sparse.values,
            )))

        fused: Dict[str, Dict[str, Any]] = {}
        rrf_k = 60
        for vector_name, weight, query_vector in branches:
            results = self.client.query_points(
                collection_name=self._collection,
                query=query_vector,
                using=vector_name,
                query_filter=filter,
                limit=top_k,
                with_payload=True,
            )
            for rank, point in enumerate(results.points, start=1):
                point_id = str(point.id)
                entry = fused.setdefault(point_id, {
                    "id": point_id,
                    "score": 0.0,
                    "dense_score": None,
                    "sparse_score": None,
                    "payload": dict(point.payload or {}),
                })
                entry["score"] += weight / (rrf_k + rank)
                entry[f"{vector_name}_score"] = float(point.score)

        ranked = sorted(fused.values(), key=lambda item: item["score"], reverse=True)[:top_k]
        hits: List[Dict[str, Any]] = []
        for item in ranked:
            payload = item.pop("payload")
            text = payload.pop("text", "")
            hits.append({**item, "text": text, **payload})
        return hits

    # ── File Management ───────────────────────────────────────────────────────

    def delete_by_source(self, project_id: str, source: str, user_id: str) -> None:
        """Delete all chunks for a specific file within a project and user scope."""
        if not self.client.collection_exists(self._collection):
            return
        logger.warning(f"Deleting source '{source}' from project '{project_id}' (user='{user_id}')")
        must_conditions = [
            models.FieldCondition(key="project_id", match=models.MatchValue(value=project_id)),
            models.FieldCondition(key="source", match=models.MatchValue(value=source)),
        ]
        must_conditions.append(
            models.FieldCondition(key="user_id", match=models.MatchValue(value=user_id))
        )

        self.client.delete(
            collection_name=self._collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(must=must_conditions)
            ),
            wait=True,
        )

    def delete_by_user(self, user_id: str) -> None:
        """Delete all document chunks belonging to a specific user."""
        if not self.client.collection_exists(self._collection):
            return
        logger.warning(f"Deleting all documents for user '{user_id}'")
        self.client.delete(
            collection_name=self._collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(key="user_id", match=models.MatchValue(value=user_id))
                    ]
                )
            ),
            wait=True,
        )

    def delete_by_project(self, project_id: str, user_id: str) -> None:
        """Delete only one user's project; never reset the shared collection."""
        if not self.client.collection_exists(self._collection):
            return
        self.client.delete(
            collection_name=self._collection,
            points_selector=models.FilterSelector(filter=models.Filter(must=[
                models.FieldCondition(key="project_id", match=models.MatchValue(value=project_id)),
                models.FieldCondition(key="user_id", match=models.MatchValue(value=user_id)),
            ])),
            wait=True,
        )

    def delete_by_document(self, project_id: str, document_id: str, user_id: str) -> None:
        if not self.client.collection_exists(self._collection):
            return
        self.client.delete(
            collection_name=self._collection,
            points_selector=models.FilterSelector(filter=self._document_filter(project_id, document_id, user_id)),
            wait=True,
        )

    def delete_by_source_id(self, project_id: str, source_id: str, user_id: str) -> None:
        """Delete a source by its durable database UUID within tenant scope."""
        if not self.client.collection_exists(self._collection):
            return
        self.client.delete(
            collection_name=self._collection,
            points_selector=models.FilterSelector(filter=models.Filter(must=[
                models.FieldCondition(key="project_id", match=models.MatchValue(value=project_id)),
                models.FieldCondition(key="user_id", match=models.MatchValue(value=user_id)),
                models.FieldCondition(key="source_id", match=models.MatchValue(value=source_id)),
            ])),
            wait=True,
        )

    def get_source_content_by_source_id(self, project_id: str, source_id: str, user_id: str) -> str:
        """Reconstruct text from chunks for a durable source UUID."""
        if not self.client.collection_exists(self._collection):
            return ""
        source_filter = models.Filter(must=[
            models.FieldCondition(key="project_id", match=models.MatchValue(value=project_id)),
            models.FieldCondition(key="user_id", match=models.MatchValue(value=user_id)),
            models.FieldCondition(key="source_id", match=models.MatchValue(value=source_id)),
        ])
        points, next_offset = self.client.scroll(
            collection_name=self._collection,
            scroll_filter=source_filter,
            limit=256,
            with_payload=True,
            with_vectors=False,
        )
        while next_offset is not None:
            next_points, next_offset = self.client.scroll(
                collection_name=self._collection,
                scroll_filter=source_filter,
                offset=next_offset,
                limit=256,
                with_payload=True,
                with_vectors=False,
            )
            points.extend(next_points)
        return self._reconstruct_points(points)

    @staticmethod
    def _document_filter(project_id: str, document_id: str, user_id: str) -> models.Filter:
        """Match current document IDs and legacy points that used source as their ID."""
        return models.Filter(
            must=[
                models.FieldCondition(key="project_id", match=models.MatchValue(value=project_id)),
                models.FieldCondition(key="user_id", match=models.MatchValue(value=user_id)),
            ],
            should=[
                models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id)),
                models.FieldCondition(key="source", match=models.MatchValue(value=document_id)),
            ],
        )

    def delete_legacy_source(self, project_id: str, user_id: str, source: str, document_id: str) -> None:
        """Remove pre-migration points after their replacement was safely written."""
        self.client.delete(
            collection_name=self._collection,
            points_selector=models.FilterSelector(filter=models.Filter(
                must=[
                    models.FieldCondition(key="project_id", match=models.MatchValue(value=project_id)),
                    models.FieldCondition(key="user_id", match=models.MatchValue(value=user_id)),
                    models.FieldCondition(key="source", match=models.MatchValue(value=source)),
                ],
                must_not=[
                    models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id)),
                ],
            )),
            wait=True,
        )

    def delete_stale_document_chunks(
        self,
        project_id: str,
        user_id: str,
        document_id: str,
        ingestion_id: str,
    ) -> None:
        """Remove old chunks only after the replacement ingestion was fully upserted."""
        self.client.delete(
            collection_name=self._collection,
            points_selector=models.FilterSelector(filter=models.Filter(
                must=[
                    models.FieldCondition(key="project_id", match=models.MatchValue(value=project_id)),
                    models.FieldCondition(key="user_id", match=models.MatchValue(value=user_id)),
                    models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id)),
                ],
                must_not=[
                    models.FieldCondition(key="ingestion_id", match=models.MatchValue(value=ingestion_id)),
                ],
            )),
            wait=True,
        )

    def get_source_content(self, project_id: str, document_id: str, user_id: str) -> str:
        """Retrieve and concatenate all chunks of a source to reconstruct text."""
        if not self.client.collection_exists(self._collection):
            return ""
        points, next_offset = self.client.scroll(
            collection_name=self._collection,
            scroll_filter=self._document_filter(project_id, document_id, user_id),
            limit=256,
            with_payload=True,
            with_vectors=False,
        )
        
        while next_offset is not None:
            next_points, next_offset = self.client.scroll(
                collection_name=self._collection,
                scroll_filter=self._document_filter(project_id, document_id, user_id),
                offset=next_offset,
                limit=256,
                with_payload=True,
                with_vectors=False,
            )
            points.extend(next_points)

        return self._reconstruct_points(points)

    @staticmethod
    def _reconstruct_points(points) -> str:
        sorted_points = sorted(points, key=lambda pt: (
            int((pt.payload or {}).get("page", 0) or 0),
            int((pt.payload or {}).get("start_index", 0) or 0),
            int((pt.payload or {}).get("chunk_id", 0) or 0),
        ))
        page_texts: list[str] = []
        current_page = object()
        reconstructed = ""
        covered_until = 0
        for point in sorted_points:
            payload = point.payload or {}
            page = payload.get("page", 0)
            text = str(payload.get("text", ""))
            if not text:
                continue
            start = int(payload.get("start_index", 0) or 0)
            if page != current_page:
                if reconstructed:
                    page_texts.append(reconstructed)
                current_page = page
                reconstructed = text
                covered_until = start + len(text)
                continue
            overlap = max(0, covered_until - start)
            if start > covered_until:
                reconstructed += "\n" + text
            elif overlap < len(text):
                reconstructed += text[overlap:]
            covered_until = max(covered_until, start + len(text))
        if reconstructed:
            page_texts.append(reconstructed)
        return "\n\n".join(page_texts)
