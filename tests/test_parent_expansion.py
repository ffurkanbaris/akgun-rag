from src.config import Settings
from src.rag_pipeline import RAGPipeline


class FakeParentStore:
    def fetch(self, ids, **_kwargs):
        return {
            "parent-a": {"parent_id": "parent-a", "text": "expanded A", "source": "a.txt", "page": "0"},
            "parent-b": {"parent_id": "parent-b", "text": "expanded B", "source": "b.txt", "page": "1"},
        }


def test_parent_expansion_deduplicates_children_and_preserves_best_scores():
    pipeline = RAGPipeline.__new__(RAGPipeline)
    pipeline._settings = Settings(_env_file=None, parent_retrieval_top_n=2)
    pipeline._parent_store = FakeParentStore()
    children = [
        {"id": "child-1", "parent_id": "parent-a", "text": "best A", "score": 0.9, "rerank_score": 4.0, "chunk_id": 2},
        {"id": "child-2", "parent_id": "parent-a", "text": "second A", "score": 0.8, "rerank_score": 3.0, "chunk_id": 3},
        {"id": "child-3", "parent_id": "parent-b", "text": "best B", "score": 0.7, "rerank_score": 2.0, "chunk_id": 0},
    ]

    result = pipeline._expand_parents(children, project_id="project", user_id="user")

    assert [item["parent_id"] for item in result] == ["parent-a", "parent-b"]
    assert result[0]["text"] == "expanded A"
    assert result[0]["matched_child_text"] == "best A"
    assert result[0]["rerank_score"] == 4.0
    assert [item["evidence_rank"] for item in result] == [1, 2]


def test_long_context_order_places_the_top_two_hits_at_opposite_edges():
    ranked = [{"parent_id": f"parent-{rank}", "evidence_rank": rank} for rank in range(1, 5)]

    ordered = RAGPipeline._reorder_for_long_context(ranked)

    assert [item["evidence_rank"] for item in ordered] == [1, 3, 4, 2]
