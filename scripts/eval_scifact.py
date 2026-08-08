"""
SciFact Evaluation Script
==========================
Evaluates the RAG retrieval pipeline (Hybrid Search + Cross-Encoder Reranking)
on the SciFact BEIR benchmark dataset (loaded via Hugging Face mteb/scifact).

Usage:
    python scripts/eval_scifact.py
    python scripts/eval_scifact.py --max-queries 50 --reset
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from beir.retrieval.evaluation import EvaluateRetrieval
from datasets import load_dataset
from langchain_core.documents import Document
from loguru import logger
from qdrant_client import models as qdrant_models

from src.config import get_settings
from src.embeddings.bge_m3 import BGEM3Embedder
from src.ingestion.chunker import DocumentChunker
from src.retrieval.reranker import BGEReranker
from src.retrieval.retriever import HybridRetriever
from src.vectorstore.qdrant_store import QdrantStore

PROJECT_ID = "scifact"
EVAL_USER_ID = "benchmark-scifact"


def get_eval_settings():
    settings = get_settings()
    return settings.model_copy(
        update={"qdrant_collection": f"{settings.qdrant_collection}_eval_scifact"}
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate RAG pipeline on SciFact benchmark.")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Reset Qdrant collection before indexing.",
    )
    parser.add_argument(
        "--max-queries",
        type=int,
        default=None,
        help="Limit number of test queries evaluated (for fast testing).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Number of candidates retrieved via hybrid search.",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=5,
        help="Number of top candidates reranked.",
    )
    return parser.parse_args()


def load_scifact_dataset():
    """Load SciFact corpus, queries, and test qrels from HuggingFace."""
    logger.info("Loading SciFact dataset from HuggingFace (mteb/scifact)...")

    ds_corpus = load_dataset("mteb/scifact", "corpus", split="corpus")
    ds_queries = load_dataset("mteb/scifact", "queries", split="queries")
    ds_qrels = load_dataset("mteb/scifact", "default", split="test")

    corpus = {
        str(row["_id"]): {"title": row.get("title", ""), "text": row.get("text", "")}
        for row in ds_corpus
    }

    queries = {
        str(row["_id"]): row["text"]
        for row in ds_queries
    }

    qrels = {}
    for row in ds_qrels:
        q_id = str(row["query-id"])
        d_id = str(row["corpus-id"])
        score = int(row["score"])
        if q_id not in qrels:
            qrels[q_id] = {}
        qrels[q_id][d_id] = score

    logger.info(
        f"Loaded {len(corpus)} corpus documents, {len(queries)} queries, {len(qrels)} qrels entries."
    )
    return corpus, queries, qrels


def index_corpus(corpus: dict, reset: bool = False):
    """Chunk, embed, and store SciFact corpus documents in Qdrant."""
    settings = get_eval_settings()
    store = QdrantStore(settings)

    if reset:
        logger.warning(f"Resetting Qdrant collection for project '{PROJECT_ID}'...")
        store.delete_collection()

    store.ensure_collection()

    # Convert corpus dict to LangChain Documents
    documents = []
    for doc_id, doc_info in corpus.items():
        title = doc_info.get("title", "")
        text = doc_info.get("text", "")
        full_text = f"{title}\n\n{text}".strip()
        documents.append(
            Document(
                page_content=full_text,
                metadata={"source": doc_id, "doc_id": doc_id, "title": title},
            )
        )

    chunker = DocumentChunker(settings)
    embedder = BGEM3Embedder(settings)

    logger.info(f"Chunking {len(documents)} SciFact documents...")
    chunks = chunker.chunk_documents(documents)
    logger.info(f"Produced {len(chunks)} chunks.")

    texts = [c.page_content for c in chunks]
    metadatas = []
    for c in chunks:
        meta = dict(c.metadata)
        meta["project_id"] = PROJECT_ID
        meta["user_id"] = EVAL_USER_ID
        meta["embedding_model"] = settings.bge_model_name
        meta["ingestion_id"] = "scifact-benchmark"
        metadatas.append(meta)

    logger.info("Embedding chunks with BGE-M3...")
    batch_size = settings.embedding_batch_size
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]
        all_embeddings.extend(embedder.embed(batch_texts))

    logger.info("Upserting vectors into Qdrant...")
    store.upsert(texts=texts, embeddings=all_embeddings, metadatas=metadatas)
    logger.info("Corpus indexing completed!")


def evaluate_retrieval(queries: dict, qrels: dict, top_k: int = 50, top_n: int = 10, max_queries: int | None = None):
    """Run retrieval & reranking on SciFact test queries and calculate evaluation metrics."""
    settings = get_eval_settings()
    retriever = HybridRetriever(settings)
    reranker = BGEReranker(settings)

    filter_cond = qdrant_models.Filter(
        must=[
            qdrant_models.FieldCondition(
                key="project_id",
                match=qdrant_models.MatchValue(value=PROJECT_ID),
            ),
            qdrant_models.FieldCondition(
                key="user_id",
                match=qdrant_models.MatchValue(value=EVAL_USER_ID),
            ),
        ]
    )

    # Evaluate only queries that exist in qrels
    eval_queries = [(q_id, queries[q_id]) for q_id in qrels.keys() if q_id in queries]
    if max_queries:
        eval_queries = eval_queries[:max_queries]
        logger.info(f"Evaluating on {len(eval_queries)} queries (limited by --max-queries)...")
    else:
        logger.info(f"Evaluating on all {len(eval_queries)} test queries with qrels...")

    hybrid_results = {}
    rerank_results = {}

    logger.info("Running hybrid retrieval & reranking evaluation...")
    for idx, (q_id, q_text) in enumerate(eval_queries, start=1):
        if idx % 25 == 0 or idx == len(eval_queries):
            logger.info(f"Progress: {idx}/{len(eval_queries)} queries processed.")

        # Step 1: Hybrid Retrieval
        candidates = retriever.retrieve(query=q_text, top_k=top_k, filter=filter_cond)

        # Mapping for BEIR evaluator: doc_id -> score
        doc_scores_hybrid: dict[str, float] = {}
        for cand in candidates:
            doc_id = str(cand.get("doc_id") or cand.get("source"))
            score = float(cand.get("score", 0.0))
            if doc_id not in doc_scores_hybrid or score > doc_scores_hybrid[doc_id]:
                doc_scores_hybrid[doc_id] = score
        hybrid_results[q_id] = doc_scores_hybrid

        # Step 2: Cross-Encoder Reranking
        top_chunks = reranker.rerank(query=q_text, candidates=candidates, top_n=top_n)

        doc_scores_rerank: dict[str, float] = {}
        for chunk in top_chunks:
            doc_id = str(chunk.get("doc_id") or chunk.get("source"))
            score = float(chunk.get("rerank_score", 0.0))
            if doc_id not in doc_scores_rerank or score > doc_scores_rerank[doc_id]:
                doc_scores_rerank[doc_id] = score
        rerank_results[q_id] = doc_scores_rerank

    evaluator = EvaluateRetrieval()
    eval_qrels = {k: v for k, v in qrels.items() if k in hybrid_results}

    print("\n" + "=" * 60)
    print(" 📊 SCIFACT BENCHMARK EVALUATION RESULTS")
    print("=" * 60)

    # Hybrid Search Metrics
    h_ndcg, h_map, h_recall, h_prec = evaluator.evaluate(eval_qrels, hybrid_results, [1, 3, 5, 10])
    h_mrr = evaluator.evaluate_custom(eval_qrels, hybrid_results, [10], metric="mrr")

    print("\n--- 🔍 1. Hybrid Search (BGE-M3 Dense + Sparse RRF) ---")
    print(f"  NDCG@10   : {h_ndcg['NDCG@10']:.4f}")
    print(f"  Recall@10 : {h_recall['Recall@10']:.4f}")
    print(f"  MRR@10    : {h_mrr['MRR@10']:.4f}")
    print(f"  MAP@10    : {h_map['MAP@10']:.4f}")

    # Reranker Metrics
    r_ndcg, r_map, r_recall, r_prec = evaluator.evaluate(eval_qrels, rerank_results, [1, 3, 5, 10])
    r_mrr = evaluator.evaluate_custom(eval_qrels, rerank_results, [10], metric="mrr")

    print("\n--- ⚡ 2. Hybrid Search + BGE Cross-Encoder Reranker ---")
    print(f"  NDCG@10   : {r_ndcg['NDCG@10']:.4f}")
    print(f"  Recall@10 : {r_recall['Recall@10']:.4f}")
    print(f"  MRR@10    : {r_mrr['MRR@10']:.4f}")
    print(f"  MAP@10    : {r_map['MAP@10']:.4f}")
    print("=" * 60 + "\n")


def main():
    args = parse_args()
    corpus, queries, qrels = load_scifact_dataset()

    index_corpus(corpus, reset=args.reset)
    evaluate_retrieval(
        queries=queries,
        qrels=qrels,
        top_k=args.top_k,
        top_n=args.top_n,
        max_queries=args.max_queries,
    )


if __name__ == "__main__":
    main()
