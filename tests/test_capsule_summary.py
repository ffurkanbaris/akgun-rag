import asyncio
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from src.api import app as app_module
from src.rag_pipeline import CAPSULE_SUMMARY_RETRIEVAL_QUERY, RAGPipeline


class ScalarResult:
    def __init__(self, values):
        self._values = values

    def scalars(self):
        return iter(self._values)


class SummaryDb:
    def __init__(self, source_ids):
        self.source_ids = source_ids

    async def execute(self, statement):
        return ScalarResult(self.source_ids)


def test_empty_capsule_summary_skips_rag_generation(monkeypatch):
    capsule = SimpleNamespace(id="capsule-db-id", project_key="capsule-empty")

    async def owned_capsule(*args, **kwargs):
        return capsule

    monkeypatch.setattr(app_module, "_require_owned_project", owned_capsule)
    monkeypatch.setattr(app_module, "get_rag_pipeline", lambda: (_ for _ in ()).throw(AssertionError("RAG should not run")))

    response = asyncio.run(
        app_module.summarize_capsule(
            "capsule-empty",
            current_user=SimpleNamespace(id="user-1"),
            db=SummaryDb([]),
        )
    )

    assert response.capsule_id == "capsule-empty"
    assert response.status == "empty"
    assert response.sources == []
    assert response.chunks == []


def test_capsule_summary_uses_only_the_owned_capsule_sources(monkeypatch):
    capsule = SimpleNamespace(id="capsule-db-id", project_key="capsule-a")
    observed = {}

    async def owned_capsule(*args, **kwargs):
        return capsule

    async def selected_sources(*args, **kwargs):
        observed["selected_source_ids"] = kwargs["selected_source_ids"]
        return "capsule-a-source-filter"

    class Pipeline:
        def summarize_capsule(self, **kwargs):
            observed["pipeline"] = kwargs
            return {
                "summary": "The capsule covers access controls. [1]",
                "sources": ["policy.pdf"],
                "chunks": [{"text": "Access controls", "score": 0.9, "source": "policy.pdf"}],
            }

    monkeypatch.setattr(app_module, "_require_owned_project", owned_capsule)
    monkeypatch.setattr(app_module, "_selected_source_filter", selected_sources)
    monkeypatch.setattr(app_module, "get_rag_pipeline", lambda: Pipeline())

    response = asyncio.run(
        app_module.summarize_capsule(
            "capsule-a",
            current_user=SimpleNamespace(id="user-1"),
            db=SummaryDb(["source-a", "source-b"]),
        )
    )

    assert observed["selected_source_ids"] == ["source-a", "source-b"]
    assert observed["pipeline"] == {
        "project_id": "capsule-a",
        "user_id": "user-1",
        "filter": "capsule-a-source-filter",
    }
    assert response.status == "ready"
    assert response.summary == "The capsule covers access controls. [1]"
    assert response.sources == ["policy.pdf"]
    assert response.chunks[0].source == "policy.pdf"


def test_pipeline_summary_reuses_retrieval_and_llm_services():
    pipeline = RAGPipeline.__new__(RAGPipeline)
    observed = {}

    def retrieve(*args, **kwargs):
        observed["retrieve"] = (args, kwargs)
        return [{"text": "Representative passage", "source": "report.pdf"}]

    class Llm:
        def summarize(self, chunks):
            observed["chunks"] = chunks
            return {"summary": "Overview [1]", "sources": ["report.pdf"], "used_chunks": chunks}

    pipeline._retrieve_and_rerank = retrieve
    pipeline._llm = Llm()

    result = pipeline.summarize_capsule("capsule-a", "user-a", filter="source-filter")

    assert observed["retrieve"][0][0] == CAPSULE_SUMMARY_RETRIEVAL_QUERY
    assert observed["retrieve"][0][1:3] == ("capsule-a", "user-a")
    assert observed["retrieve"][1]["filter"] == "source-filter"
    assert observed["chunks"] == [{"text": "Representative passage", "source": "report.pdf"}]
    assert result["summary"] == "Overview [1]"


def test_summary_with_ready_source_but_no_indexed_content_is_empty(monkeypatch):
    capsule = SimpleNamespace(id="capsule-db-id", project_key="capsule-unindexed")

    async def owned_capsule(*args, **kwargs):
        return capsule

    async def selected_sources(*args, **kwargs):
        return "source-filter"

    class Pipeline:
        def summarize_capsule(self, **kwargs):
            return {"summary": "", "sources": [], "chunks": []}

    monkeypatch.setattr(app_module, "_require_owned_project", owned_capsule)
    monkeypatch.setattr(app_module, "_selected_source_filter", selected_sources)
    monkeypatch.setattr(app_module, "get_rag_pipeline", lambda: Pipeline())

    response = asyncio.run(
        app_module.summarize_capsule(
            "capsule-unindexed",
            current_user=SimpleNamespace(id="user-1"),
            db=SummaryDb(["source-a"]),
        )
    )

    assert response.status == "empty"
    assert "indekslenmiş içerik" in response.summary


def test_capsule_summary_generation_failure_returns_api_error(monkeypatch):
    capsule = SimpleNamespace(id="capsule-db-id", project_key="capsule-a")

    async def owned_capsule(*args, **kwargs):
        return capsule

    async def selected_sources(*args, **kwargs):
        return "source-filter"

    class Pipeline:
        def summarize_capsule(self, **kwargs):
            raise RuntimeError("Gemini unavailable")

    monkeypatch.setattr(app_module, "_require_owned_project", owned_capsule)
    monkeypatch.setattr(app_module, "_selected_source_filter", selected_sources)
    monkeypatch.setattr(app_module, "get_rag_pipeline", lambda: Pipeline())

    with pytest.raises(HTTPException, match="Capsule summary failed") as error:
        asyncio.run(
            app_module.summarize_capsule(
                "capsule-a",
                current_user=SimpleNamespace(id="user-1"),
                db=SummaryDb(["source-a"]),
            )
        )

    assert error.value.status_code == 500
