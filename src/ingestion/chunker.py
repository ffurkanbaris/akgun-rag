"""Semantic child chunking and parent-passage construction.

Small child chunks are embedded and indexed.  Adjacent sentence embeddings are
used to place semantic boundaries; contiguous children are then assembled into
larger parent passages for Small-to-Big retrieval.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Iterable, List
from uuid import NAMESPACE_URL, uuid5

import numpy as np
from langchain_core.documents import Document
from loguru import logger
from transformers import AutoTokenizer

from src.config import Settings, get_settings
from src.embeddings.bge_m3 import BGEM3Embedder

_SENTENCE_RE = re.compile(r"(?<=[.!?。！？])\s+|(?<=\n)\s*(?=\S)")


def _build_token_counter(model_name: str) -> Callable[[str], int]:
    logger.info(f"Loading tokenizer for chunk size measurement: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def count_tokens(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False))

    return count_tokens


@dataclass(frozen=True)
class ParentPassage:
    """One durable, non-vector parent document."""

    parent_id: str
    document_id: str
    source: str
    text: str
    parent_index: int
    page: int | str | None
    start_index: int


@dataclass(frozen=True)
class ChunkingResult:
    children: List[Document]
    parents: List[ParentPassage]


class DocumentChunker:
    """Split documents on semantic boundaries and build larger parent passages."""

    def __init__(
        self,
        settings: Settings | None = None,
        embedder: BGEM3Embedder | None = None,
        token_counter: Callable[[str], int] | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._embedder = embedder or BGEM3Embedder(self._settings)
        self._count_tokens = token_counter or _build_token_counter(self._settings.bge_model_name)

    @staticmethod
    def _units(text: str) -> list[str]:
        """Return readable sentence/line units without manufacturing content."""
        return [unit.strip() for unit in _SENTENCE_RE.split(text) if unit.strip()]

    def _breakpoints(self, units: list[str]) -> set[int]:
        """Find unusually dissimilar adjacent sentence pairs using BGE-M3 dense vectors."""
        if len(units) < 3:
            return set()
        vectors = np.asarray([item.dense for item in self._embedder.embed(units, return_sparse=False)])
        norms = np.linalg.norm(vectors, axis=1)
        similarities = np.sum(vectors[:-1] * vectors[1:], axis=1) / np.maximum(norms[:-1] * norms[1:], 1e-12)
        distances = 1.0 - similarities
        threshold = float(np.percentile(distances, self._settings.semantic_breakpoint_percentile))
        return {index + 1 for index, distance in enumerate(distances) if float(distance) >= threshold}

    def _semantic_texts(self, text: str) -> Iterable[tuple[str, int]]:
        """Yield bounded semantic child text and its character start offset."""
        units = self._units(text)
        if not units:
            return
        boundaries = self._breakpoints(units)
        current: list[tuple[str, int, int]] = []
        current_tokens = 0
        cursor = 0
        minimum = self._settings.semantic_chunk_min_tokens
        maximum = self._settings.chunk_size

        def overlap_tail(next_unit_tokens: int) -> list[tuple[str, int, int]]:
            """Keep a contiguous 12%-configured suffix without exceeding max."""
            available = maximum - next_unit_tokens
            if available <= 0:
                return []
            selected: list[tuple[str, int, int]] = []
            selected_tokens = 0
            for item in reversed(current):
                if selected_tokens + item[2] > available:
                    break
                selected.append(item)
                selected_tokens += item[2]
                if selected_tokens >= self._settings.chunk_overlap:
                    break
            return list(reversed(selected))

        for index, unit in enumerate(units):
            unit_start = text.find(unit, cursor)
            if unit_start < 0:
                unit_start = cursor
            cursor = unit_start + len(unit)
            unit_tokens = self._count_tokens(unit)
            would_exceed = current and current_tokens + unit_tokens > maximum
            semantic_break = index in boundaries and current_tokens >= minimum
            if current and (would_exceed or semantic_break):
                yield " ".join(item[0] for item in current), current[0][1]
                current = overlap_tail(unit_tokens)
                current_tokens = sum(item[2] for item in current)

            # A single oversized sentence remains searchable; splitting it by
            # words gives a bounded fallback while retaining continuity.
            if unit_tokens > maximum:
                words = unit.split()
                part: list[str] = []
                for word in words:
                    candidate = " ".join([*part, word])
                    if part and self._count_tokens(candidate) > maximum:
                        part_text = " ".join(part)
                        yield part_text, unit_start + unit.find(part[0])
                        overlap_words: list[str] = []
                        overlap_tokens = 0
                        for previous in reversed(part):
                            overlap_words.append(previous)
                            overlap_tokens += self._count_tokens(previous)
                            if overlap_tokens >= self._settings.chunk_overlap:
                                break
                        overlap_words.reverse()
                        part = [*overlap_words, word]
                    else:
                        part.append(word)
                if part:
                    yield " ".join(part), unit_start + unit.find(part[0])
                current = []
                current_tokens = 0
                continue

            current.append((unit, unit_start, unit_tokens))
            current_tokens += unit_tokens
        if current:
            yield " ".join(item[0] for item in current), current[0][1]

    def _children_for_document(self, document: Document) -> list[Document]:
        document_id = str(document.metadata.get("document_id") or document.metadata.get("source") or "unknown")
        page = document.metadata.get("page", 0)
        children: list[Document] = []
        for text, start_index in self._semantic_texts(document.page_content):
            metadata = dict(document.metadata)
            content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
            metadata.update({
                "source": str(metadata.get("source") or "unknown"),
                "document_id": document_id,
                "page": page,
                "start_index": start_index,
                "chunk_uid": hashlib.sha256(
                    f"{document_id}:{page}:{start_index}:{content_hash}".encode("utf-8")
                ).hexdigest(),
            })
            children.append(Document(page_content=text, metadata=metadata))
        return children

    def _parents_for_document(self, children: list[Document]) -> list[ParentPassage]:
        if not children:
            return []
        parents: list[ParentPassage] = []
        parent_index = 0
        start = 0
        while start < len(children):
            texts: list[str] = []
            total = 0
            end = start
            while end < len(children):
                size = self._count_tokens(children[end].page_content)
                if texts and total + size > self._settings.parent_chunk_size:
                    break
                texts.append(children[end].page_content)
                total += size
                end += 1
            first = children[start]
            parent_text = "\n\n".join(texts)
            document_id = str(first.metadata["document_id"])
            parent_id = str(uuid5(
                NAMESPACE_URL,
                f"parent:{document_id}:{first.metadata['chunk_uid']}:{hashlib.sha256(parent_text.encode('utf-8')).hexdigest()}",
            ))
            for child in children[start:end]:
                # A child can be included in the leading overlap of a later
                # parent. Preserve its first parent mapping so every vector has
                # one stable expansion target.
                child.metadata.setdefault("parent_id", parent_id)
                child.metadata.setdefault("parent_index", parent_index)
            parents.append(ParentPassage(
                parent_id=parent_id,
                document_id=document_id,
                source=str(first.metadata.get("source") or "unknown"),
                text=parent_text,
                parent_index=parent_index,
                page=first.metadata.get("page"),
                start_index=int(first.metadata.get("start_index", 0) or 0),
            ))
            parent_index += 1
            if end == len(children):
                break
            # Start the next parent at the first child whose suffix supplies
            # the configured continuity overlap.
            overlap = 0
            next_start = end
            while next_start > start and overlap < self._settings.parent_chunk_overlap:
                next_start -= 1
                overlap += self._count_tokens(children[next_start].page_content)
            start = max(next_start, start + 1)
        return parents

    def chunk_with_parents(self, documents: List[Document]) -> ChunkingResult:
        if not documents:
            logger.warning("chunk_with_parents called with empty document list.")
            return ChunkingResult(children=[], parents=[])
        grouped: dict[str, list[Document]] = defaultdict(list)
        for document in documents:
            grouped[str(document.metadata.get("document_id") or document.metadata.get("source") or "unknown")].append(document)

        all_children: list[Document] = []
        all_parents: list[ParentPassage] = []
        for source_documents in grouped.values():
            children: list[Document] = []
            for document in source_documents:
                children.extend(self._children_for_document(document))
            children.sort(key=lambda item: (item.metadata.get("page", 0), item.metadata.get("start_index", 0)))
            for chunk_id, child in enumerate(children):
                child.metadata["chunk_id"] = chunk_id
            all_children.extend(children)
            all_parents.extend(self._parents_for_document(children))

        logger.info(
            f"Semantic chunked {len(documents)} document page(s) → {len(all_children)} children / "
            f"{len(all_parents)} parent passages (child_max={self._settings.chunk_size}, "
            f"parent_max={self._settings.parent_chunk_size})"
        )
        return ChunkingResult(children=all_children, parents=all_parents)

    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """Compatibility helper for callers that only need indexed children."""
        return self.chunk_with_parents(documents).children

    def chunk_texts(self, texts: List[str], metadata: List[dict] | None = None) -> List[Document]:
        metadata = metadata or [{} for _ in texts]
        if len(metadata) != len(texts):
            raise ValueError("texts and metadata must have the same length")
        return self.chunk_documents([Document(page_content=text, metadata=meta) for text, meta in zip(texts, metadata)])
