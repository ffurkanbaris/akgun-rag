import pytest
from qdrant_client import QdrantClient, models

from src.config import Settings
from src.embeddings.bge_m3 import M3Embedding, SparseEmbedding
from src.vectorstore.qdrant_store import DENSE_DIM, QdrantStore


class FakeClient:
    def __init__(self):
        self.calls = []

    def upsert(self, **kwargs):
        self.calls.append(kwargs)


def test_upsert_uses_deterministic_point_ids():
    store = QdrantStore.__new__(QdrantStore)
    store._client = FakeClient()
    store._collection = "test"
    embedding = M3Embedding(
        dense=[0.0] * DENSE_DIM,
        sparse=SparseEmbedding(indices=[1], values=[0.5]),
    )
    metadata = {
        "user_id": "u1",
        "project_id": "p1",
        "document_id": "d1",
        "chunk_uid": "c1",
    }

    first = store.upsert(["text"], [embedding], [metadata])
    second = store.upsert(["text"], [embedding], [metadata])

    assert first == second
    assert store._client.calls[0]["wait"] is True


def test_in_memory_hybrid_search_and_tenant_filter():
    store = QdrantStore(Settings(_env_file=None))
    store._client = QdrantClient(":memory:")
    store.ensure_collection()
    store.ensure_collection()  # existing schema must also validate

    dense = [0.0] * DENSE_DIM
    dense[0] = 1.0
    embedding = M3Embedding(dense=dense, sparse=SparseEmbedding(indices=[10], values=[1.0]))
    metadata = {
        "user_id": "u1",
        "project_id": "p1",
        "document_id": "d1",
        "chunk_uid": "c1",
        "ingestion_id": "i1",
        "embedding_model": "BAAI/bge-m3",
        "source": "doc.txt",
    }
    store.upsert(["relevant text"], [embedding], [metadata])
    store.assert_embedding_model("BAAI/bge-m3")
    with pytest.raises(RuntimeError, match="contains embeddings"):
        store.assert_embedding_model("different/model")

    tenant_filter = models.Filter(must=[
        models.FieldCondition(key="user_id", match=models.MatchValue(value="u1")),
        models.FieldCondition(key="project_id", match=models.MatchValue(value="p1")),
    ])
    hits = store.hybrid_search(embedding, top_k=5, filter=tenant_filter, alpha=0.5)

    assert len(hits) == 1
    assert hits[0]["text"] == "relevant text"
    assert hits[0]["user_id"] == "u1"
    assert store.collection_info(user_id="u1")["points_count"] == 1
    assert store.collection_info(user_id="u2")["points_count"] == 0
