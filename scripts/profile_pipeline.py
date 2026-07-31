"""
Pipeline Profiling Script
=========================
Measures latency of each RAG pipeline stage individually.
Useful for identifying bottlenecks (embedding, search, reranking, LLM).

Usage:
    python scripts/profile_pipeline.py

Requirements:
    - Qdrant must be running with at least one document already indexed.
    - .env must be configured with GOOGLE_API_KEY.
"""

import sys
import time

sys.path.insert(0, ".")

from src.config import get_settings
from src.rag_pipeline import RAGPipeline

settings = get_settings()

print("--- Step 1: Load pipeline ---")
t0 = time.time()
pipeline = RAGPipeline(settings)
print(f"Pipeline load: {time.time() - t0:.2f}s")

print()
print("--- Step 2: Query embedding ---")
t0 = time.time()
emb = pipeline._retriever._embedder.embed_query("test query")
print(f"Query embed: {time.time() - t0:.3f}s | dense={len(emb.dense)}, sparse_tokens={len(emb.sparse.indices)}")

print()
print("--- Step 3: Qdrant hybrid search ---")
t0 = time.time()
candidates = pipeline._retriever.retrieve(query="what is this document about", top_k=50)
print(f"Hybrid search top_k=50: {time.time() - t0:.3f}s | got {len(candidates)} candidates")

print()
print("--- Step 4: Reranker ---")
t0 = time.time()
top = pipeline._reranker.rerank(query="what is this document about", candidates=candidates, top_n=5)
print(f"Rerank {len(candidates)}->5: {time.time() - t0:.3f}s")

print()
print("--- Step 5: Gemini LLM ---")
t0 = time.time()
result = pipeline._llm.generate(question="what is this document about", context_chunks=top)
print(f"Gemini generate: {time.time() - t0:.3f}s")
print(f"Answer preview: {result['answer'][:120]}")
