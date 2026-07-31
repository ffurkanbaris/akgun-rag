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

from typing import Any, Dict, Iterator, List, Optional

from loguru import logger
from qdrant_client import models as qdrant_models

from src.config import Settings, get_settings
from src.generation.llm import GeminiLLM
from src.retrieval.reranker import BGEReranker
from src.retrieval.retriever import HybridRetriever


class RAGPipeline:
    """
    Full RAG pipeline: retrieve → rerank → generate.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._retriever = HybridRetriever(self._settings)
        self._reranker = BGEReranker(self._settings)
        self._llm = GeminiLLM(self._settings)

    def query(
        self,
        question: str,
        project_id: str = "default",
        top_k: int | None = None,
        top_n: int | None = None,
        filter: Optional[qdrant_models.Filter] = None,
        conversation_history: list | None = None,
    ) -> Dict[str, Any]:
        logger.info(f"RAG query: '{question[:120]}' [project={project_id}]")

        proj_filter = qdrant_models.Filter(
            must=[
                qdrant_models.FieldCondition(
                    key="project_id",
                    match=qdrant_models.MatchValue(value=project_id),
                )
            ]
        )
        if filter is not None:
            if filter.must:
                filter.must.extend(proj_filter.must)
            else:
                filter.must = proj_filter.must
            final_filter = filter
        else:
            final_filter = proj_filter

        # Step 1: Hybrid retrieval
        candidates = self._retriever.retrieve(
            query=question,
            top_k=top_k,
            filter=final_filter,
        )

        if not candidates:
            logger.warning("No candidates retrieved from Qdrant.")
            return {
                "question": question,
                "answer": "No relevant documents found in the knowledge base.",
                "sources": [],
                "chunks": [],
            }

        # Step 2: Rerank
        top_chunks = self._reranker.rerank(
            query=question,
            candidates=candidates,
            top_n=top_n,
        )

        # Step 3: Generate answer
        result = self._llm.generate(
            question=question,
            context_chunks=top_chunks,
            conversation_history=conversation_history,
        )

        return {
            "question": question,
            "answer": result["answer"],
            "sources": result["sources"],
            "chunks": top_chunks,
        }

    def stream_query(
        self,
        question: str,
        project_id: str = "default",
        top_k: int | None = None,
        top_n: int | None = None,
        filter: Optional[qdrant_models.Filter] = None,
        conversation_history: list | None = None,
    ) -> Iterator[Dict[str, Any]]:
        logger.info(f"RAG stream query: '{question[:120]}' [project={project_id}]")

        proj_filter = qdrant_models.Filter(
            must=[
                qdrant_models.FieldCondition(
                    key="project_id",
                    match=qdrant_models.MatchValue(value=project_id),
                )
            ]
        )
        if filter is not None:
            if filter.must:
                filter.must.extend(proj_filter.must)
            else:
                filter.must = proj_filter.must
            final_filter = filter
        else:
            final_filter = proj_filter

        candidates = self._retriever.retrieve(query=question, top_k=top_k, filter=final_filter)
        top_chunks = self._reranker.rerank(query=question, candidates=candidates, top_n=top_n)

        sources = self._llm._extract_sources(top_chunks)
        yield {
            "type": "metadata",
            "sources": sources,
            "chunks": top_chunks,
        }

        for token in self._llm.stream(question=question, context_chunks=top_chunks, conversation_history=conversation_history):
            yield {"type": "token", "content": token}
