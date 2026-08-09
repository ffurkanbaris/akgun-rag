from qdrant_client import models

from src.config import Settings
from src.rag_pipeline import RAGPipeline


def make_pipeline() -> RAGPipeline:
    pipeline = RAGPipeline.__new__(RAGPipeline)
    pipeline._settings = Settings(_env_file=None)
    return pipeline


def test_tenant_filter_does_not_mutate_caller_filter():
    pipeline = make_pipeline()
    custom = models.Filter(must=[
        models.FieldCondition(key="category", match=models.MatchValue(value="policy")),
    ])

    result = pipeline._tenant_filter("project-a", "user-a", custom)

    assert len(custom.must) == 1
    assert len(result.must) == 3
    keys = {condition.key for condition in result.must if isinstance(condition, models.FieldCondition)}
    assert keys == {"category", "project_id", "user_id"}


def test_retrieval_question_uses_last_user_turn():
    pipeline = make_pipeline()
    result = pipeline._retrieval_question(
        "What happened next?",
        [
            {"role": "user", "content": "Explain the experiment"},
            {"role": "assistant", "content": "It used two groups."},
        ],
    )
    assert "Explain the experiment" in result
    assert "What happened next?" in result


def test_stream_query_forwards_llm_continuation_events():
    pipeline = RAGPipeline.__new__(RAGPipeline)

    class Llm:
        @staticmethod
        def prepare_context(chunks):
            return chunks, "prepared context"

        @staticmethod
        def extract_sources(chunks):
            return ["report.pdf"]

        @staticmethod
        def stream(**kwargs):
            assert kwargs["context_chunks"] == [{"text": "evidence", "source": "report.pdf"}]
            yield {"type": "token", "content": "First segment"}
            yield {"type": "continuation", "continuation": 1}
            yield {"type": "token", "content": " second segment"}
            yield {"type": "complete", "finish_reason": "STOP", "continuations": 1}

    pipeline._llm = Llm()
    pipeline._retrieve_and_rerank = lambda *args, **kwargs: [{"text": "evidence", "source": "report.pdf"}]

    events = list(pipeline.stream_query("Explain", project_id="capsule-a", user_id="user-a"))

    assert events[0] == {
        "type": "metadata",
        "sources": ["report.pdf"],
        "chunks": [{"text": "evidence", "source": "report.pdf"}],
    }
    assert [event["type"] for event in events[1:]] == ["token", "continuation", "token", "complete"]
