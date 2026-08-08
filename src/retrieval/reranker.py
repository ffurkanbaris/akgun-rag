"""
Cross-Encoder Reranker
======================
Uses BAAI/bge-reranker-v2-m3 (a cross-encoder) to re-score and re-rank
the top-k candidates retrieved by the hybrid retriever.

Uses sentence-transformers CrossEncoder API (more stable than FlagReranker
across different transformers versions).
"""

from __future__ import annotations

from threading import RLock
from typing import Any, Dict, List

import torch
from loguru import logger
from sentence_transformers import CrossEncoder

from src.config import Settings, get_settings


class BGEReranker:
    """
    Reranks retrieval candidates using bge-reranker-v2-m3 via CrossEncoder.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._reranker: CrossEncoder | None = None
        self._predict_lock = RLock()

    def _load_reranker(self) -> CrossEncoder:
        if self._reranker is None:
            cfg = self._settings

            # Determine device
            if cfg.embedding_device == "cuda" and torch.cuda.is_available():
                device = "cuda"
            else:
                if cfg.embedding_device == "cuda":
                    logger.warning("CUDA requested but not available — falling back to CPU.")
                device = "cpu"

            logger.info(
                f"Loading reranker: {cfg.bge_reranker_name} "
                f"[device={device}, fp16={cfg.embedding_fp16 and device == 'cuda'}]"
            )

            self._reranker = CrossEncoder(
                model_name_or_path=cfg.bge_reranker_name,
                max_length=cfg.reranker_max_length,
                device=device,
            )

            logger.info(f"Reranker loaded successfully on {device}.")
        return self._reranker

    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        top_n: int | None = None,
    ) -> List[Dict[str, Any]]:
        n = top_n or self._settings.rerank_top_n

        if not candidates:
            logger.warning("Reranker received empty candidate list.")
            return []

        reranker = self._load_reranker()

        # Build (query, passage) pairs
        pairs = [(query, c["text"]) for c in candidates]

        logger.debug(f"Reranking {len(pairs)} candidates → top {n}")
        with self._predict_lock:
            scores = reranker.predict(
                pairs,
                batch_size=min(32, len(pairs)),
                show_progress_bar=False,
            )

        # Attach scores and sort
        scored_candidates = []
        for candidate, score in zip(candidates, scores):
            enriched = dict(candidate)
            enriched["rerank_score"] = float(score)
            if self._settings.rerank_min_score is None or enriched["rerank_score"] >= self._settings.rerank_min_score:
                scored_candidates.append(enriched)

        reranked = sorted(scored_candidates, key=lambda x: x["rerank_score"], reverse=True)
        top = reranked[:n]

        if top:
            logger.info(
                f"Reranking complete: {len(candidates)} → {len(top)} candidates "
                f"(top score: {top[0]['rerank_score']:.4f})"
            )
        else:
            logger.info("Reranking removed all candidates below the relevance threshold.")
        return top
