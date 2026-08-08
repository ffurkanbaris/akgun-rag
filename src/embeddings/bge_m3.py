"""
BGE-M3 Embedding Wrapper
========================
Wraps BAAI/bge-m3 from FlagEmbedding to produce:
  - Dense vectors  (1024-dim float)       → semantic similarity
  - Sparse vectors (token-id → weight)    → keyword/lexical matching

Both are produced in a single forward pass, making this highly efficient.
CUDA + FP16 are enabled by default for GPU acceleration.
"""

from __future__ import annotations

from dataclasses import dataclass
from threading import RLock
from typing import List

import torch
from FlagEmbedding import BGEM3FlagModel
from loguru import logger

from src.config import Settings, get_settings


@dataclass
class SparseEmbedding:
    """Holds a sparse vector as parallel lists of indices and values."""
    indices: List[int]
    values: List[float]


@dataclass
class M3Embedding:
    """Output container for a single document embedding."""
    dense: List[float]
    sparse: SparseEmbedding


class BGEM3Embedder:

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._model: BGEM3FlagModel | None = None
        self._model_lock = RLock()

    def _load_model(self) -> BGEM3FlagModel:
        if self._model is None:
            cfg = self._settings
            device = cfg.embedding_device

            # Fallback to CPU if CUDA is not available
            if device == "cuda" and not torch.cuda.is_available():
                logger.warning("CUDA requested but not available — falling back to CPU.")
                device = "cpu"

            logger.info(
                f"Loading BGE-M3 model: {cfg.bge_model_name} "
                f"[device={device}, fp16={cfg.embedding_fp16}]"
            )
            self._model = BGEM3FlagModel(
                model_name_or_path=cfg.bge_model_name,
                use_fp16=cfg.embedding_fp16 and device == "cuda",
                device=device,
            )
            logger.info("BGE-M3 model loaded successfully.")
        return self._model

    def embed(
        self,
        texts: List[str],
        batch_size: int | None = None,
        return_dense: bool = True,
        return_sparse: bool = True,
    ) -> List[M3Embedding]:
        model = self._load_model()
        bs = batch_size or self._settings.embedding_batch_size

        logger.debug(f"Embedding {len(texts)} texts (batch_size={bs})")

        if not texts:
            return []
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Embedding input must contain non-empty strings")

        # FlagEmbedding/PyTorch model calls are serialized within a process to avoid
        # concurrent CUDA allocations and model-state races under API thread pools.
        with self._model_lock:
            outputs = model.encode(
                texts,
                batch_size=bs,
                return_dense=return_dense,
                return_sparse=return_sparse,
                return_colbert_vecs=False,
            )

        results: List[M3Embedding] = []
        for i in range(len(texts)):
            dense_vec = outputs["dense_vecs"][i].tolist() if return_dense else []

            sparse_vec = SparseEmbedding(indices=[], values=[])
            if return_sparse and "lexical_weights" in outputs:
                weights: dict = outputs["lexical_weights"][i]
                ordered_weights = sorted((int(k), float(v)) for k, v in weights.items())
                sparse_vec = SparseEmbedding(
                    indices=[key for key, _ in ordered_weights],
                    values=[value for _, value in ordered_weights],
                )

            results.append(M3Embedding(dense=dense_vec, sparse=sparse_vec))

        return results

    def embed_query(self, query: str) -> M3Embedding:
        """Convenience wrapper to embed a single query string."""
        return self.embed([query])[0]

    def embed_documents(self, texts: List[str]) -> List[M3Embedding]:
        """Convenience wrapper for a list of document texts."""
        return self.embed(texts)
