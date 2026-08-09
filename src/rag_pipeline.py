"""
RAG Pipeline
============
Ties together the full query flow:

  User Question
      ↓
  BGE-M3 Embed Query (dense + sparse in one call)
      ↓
  Qdrant Hybrid Search (top-50, RRF fusion)
      ↓
  BGE Reranker (top-5 cross-encoder precision)
      ↓
  Gemini LLM (answer with source citations)
      ↓
  Answer + Sources

Usage:
    from src.rag_pipeline import RAGPipeline

    pipeline = RAGPipeline()
    result = pipeline.query("What is the main conclusion of the paper?")
    print(result["answer"])
    print(result["sources"])
"""

from __future__ import annotations

import hashlib
from typing import Any, Dict, Iterator, List, Optional

from loguru import logger
from qdrant_client import models as qdrant_models

from src.config import Settings, get_settings
from src.generation.llm import GeminiLLM
from src.retrieval.parent_store import ParentDocumentStore
from src.retrieval.reranker import BGEReranker
from src.retrieval.retriever import HybridRetriever

CAPSULE_SUMMARY_RETRIEVAL_QUERY = (
    "Provide a representative overview of this knowledge capsule, including its main topics, "
    "key facts, conclusions, and important information."
)


class RAGPipeline:
    """
    Full RAG pipeline: retrieve → rerank → generate.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._retriever = HybridRetriever(self._settings)
        self._reranker = BGEReranker(self._settings)
        self._parent_store = ParentDocumentStore()
        self._llm = GeminiLLM(self._settings)

    def _validate_query_limits(self, question: str, top_k: int | None, top_n: int | None) -> tuple[int, int]:
        if not question or not question.strip():
            raise ValueError("question must not be empty")
        resolved_k = top_k if top_k is not None else self._settings.retrieval_top_k
        resolved_n = top_n if top_n is not None else self._settings.rerank_top_n
        if not 1 <= resolved_k <= 200:
            raise ValueError("top_k must be between 1 and 200")
        if not 1 <= resolved_n <= min(50, resolved_k):
            raise ValueError("top_n must be between 1 and min(50, top_k)")
        return resolved_k, resolved_n

    def _tenant_filter(
        self,
        project_id: str,
        user_id: str | None,
        custom_filter: Optional[qdrant_models.Filter],
    ) -> qdrant_models.Filter:
        must_conditions = [
            qdrant_models.FieldCondition(
                key="project_id",
                match=qdrant_models.MatchValue(value=project_id),
            )
        ]
        if user_id:
            must_conditions.append(qdrant_models.FieldCondition(
                key="user_id",
                match=qdrant_models.MatchValue(value=user_id),
            ))
        if custom_filter is None:
            return qdrant_models.Filter(must=must_conditions)

        copied = custom_filter.model_copy(deep=True)
        existing_must = copied.must or []
        if not isinstance(existing_must, list):
            existing_must = [existing_must]
        copied.must = [*existing_must, *must_conditions]
        return copied

    def _retrieval_question(self, question: str, conversation_history: list | None) -> str:
        if not self._settings.use_history_for_retrieval:
            return question
        prior_user_turns = [
            str(turn.get("content", "")).strip()
            for turn in (conversation_history or [])
            if turn.get("role") == "user" and str(turn.get("content", "")).strip()
        ]
        if not prior_user_turns:
            return question
        return f"Previous user question: {prior_user_turns[-1][-1500:]}\nCurrent question: {question}"

    def _expand_parents(
        self,
        children: List[Dict[str, Any]],
        *,
        project_id: str,
        user_id: str | None,
    ) -> List[Dict[str, Any]]:
        """Collapse ranked child hits into ordered, unique parent passages."""
        if not children or not user_id:
            return []
        winners: list[Dict[str, Any]] = []
        seen: set[str] = set()
        for child in children:
            parent_id = str(child.get("parent_id") or "")
            if not parent_id or parent_id in seen:
                continue
            seen.add(parent_id)
            winners.append(child)
            if len(winners) >= self._settings.parent_retrieval_top_n:
                break
        parents = self._parent_store.fetch(
            [str(item["parent_id"]) for item in winners],
            project_id=project_id,
            user_id=user_id,
        )
        expanded: list[Dict[str, Any]] = []
        for evidence_rank, child in enumerate(winners, start=1):
            parent = parents.get(str(child["parent_id"]))
            if parent is None:
                logger.warning(f"Parent passage missing for child hit {child.get('id')}")
                continue
            expanded.append({
                **parent,
                "score": child.get("score", 0.0),
                "rerank_score": child.get("rerank_score"),
                "evidence_rank": evidence_rank,
                "chunk_id": child.get("chunk_id"),
                "matched_child_text": child.get("text", ""),
                "matched_child_id": child.get("id"),
            })
        return self._reorder_for_long_context(expanded)

    @staticmethod
    def _reorder_for_long_context(parents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Put the strongest passages at prompt edges, not its middle.

        Input is reranker order. Ranks 1, 3, ... occupy the leading edge and
        ranks 2, 4, ... are placed in reverse at the trailing edge, yielding
        ``1, 3, 4, 2`` for four passages.
        """
        leading = list(parents[::2])
        trailing = list(reversed(parents[1::2]))
        return [*leading, *trailing]

    def _retrieve_and_rerank(
        self,
        question: str,
        project_id: str,
        user_id: str | None,
        top_k: int | None,
        top_n: int | None,
        filter: Optional[qdrant_models.Filter],
        conversation_history: list | None,
    ) -> List[Dict[str, Any]]:
        resolved_k, resolved_n = self._validate_query_limits(question, top_k, top_n)
        final_filter = self._tenant_filter(project_id, user_id, filter)
        retrieval_question = self._retrieval_question(question, conversation_history)
        candidates = self._retriever.retrieve(
            query=retrieval_question,
            top_k=resolved_k,
            filter=final_filter,
        )
        children = self._reranker.rerank(
            query=retrieval_question,
            candidates=candidates,
            top_n=resolved_n,
        )
        return self._expand_parents(children, project_id=project_id, user_id=user_id)

    def query(
        self,
        question: str,
        project_id: str = "default",
        user_id: str | None = None,
        top_k: int | None = None,
        top_n: int | None = None,
        filter: Optional[qdrant_models.Filter] = None,
        conversation_history: list | None = None,
    ) -> Dict[str, Any]:
        query_id = hashlib.sha256(question.encode("utf-8")).hexdigest()[:12]
        logger.info(f"RAG query id={query_id} chars={len(question)} [project={project_id}, user={user_id}]")

        top_chunks = self._retrieve_and_rerank(
            question, project_id, user_id, top_k, top_n, filter, conversation_history
        )
        if not top_chunks:
            logger.warning("No candidates retrieved from Qdrant.")
            return {
                "question": question,
                "answer": "No relevant documents found in the knowledge base.",
                "sources": [],
                "chunks": [],
            }

        result = self._llm.generate(
            question=question,
            context_chunks=top_chunks,
            conversation_history=conversation_history,
        )

        return {
            "question": question,
            "answer": result["answer"],
            "sources": result["sources"],
            "chunks": result.get("used_chunks", top_chunks),
        }

    def summarize_capsule(
        self,
        project_id: str,
        user_id: str,
        filter: Optional[qdrant_models.Filter] = None,
    ) -> Dict[str, Any]:
        """Summarize representative indexed evidence from one user-owned capsule."""
        top_chunks = self._retrieve_and_rerank(
            CAPSULE_SUMMARY_RETRIEVAL_QUERY,
            project_id,
            user_id,
            top_k=None,
            top_n=None,
            filter=filter,
            conversation_history=None,
        )
        if not top_chunks:
            return {"summary": "", "sources": [], "chunks": []}

        result = self._llm.summarize(top_chunks)
        return {
            "summary": result["summary"],
            "sources": result["sources"],
            "chunks": result.get("used_chunks", top_chunks),
        }

    def stream_query(
        self,
        question: str,
        project_id: str = "default",
        user_id: str | None = None,
        top_k: int | None = None,
        top_n: int | None = None,
        filter: Optional[qdrant_models.Filter] = None,
        conversation_history: list | None = None,
    ) -> Iterator[Dict[str, Any]]:
        query_id = hashlib.sha256(question.encode("utf-8")).hexdigest()[:12]
        logger.info(f"RAG stream query id={query_id} chars={len(question)} [project={project_id}, user={user_id}]")

        top_chunks = self._retrieve_and_rerank(
            question, project_id, user_id, top_k, top_n, filter, conversation_history
        )
        used_chunks, _ = self._llm.prepare_context(top_chunks)
        sources = self._llm.extract_sources(used_chunks)
        yield {
            "type": "metadata",
            "sources": sources,
            "chunks": used_chunks,
        }

        for token in self._llm.stream(question=question, context_chunks=used_chunks, conversation_history=conversation_history):
            yield {"type": "token", "content": token}
