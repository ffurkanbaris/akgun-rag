from langchain_core.documents import Document

from src.config import Settings
from src.embeddings.bge_m3 import M3Embedding, SparseEmbedding
from src.ingestion.chunker import DocumentChunker


class FakeEmbedder:
    def embed(self, texts, **_kwargs):
        return [M3Embedding(
            dense=[0.0, 1.0] if "different" in text else [1.0, 0.0],
            sparse=SparseEmbedding([], []),
        ) for text in texts]


def test_semantic_children_link_to_one_durable_parent():
    settings = Settings(
        _env_file=None,
        chunk_size=80,
        chunk_overlap=1,
        semantic_chunk_min_tokens=32,
        semantic_breakpoint_percentile=50,
        parent_chunk_size=160,
        parent_chunk_overlap=1,
    )
    chunker = DocumentChunker(
        settings,
        embedder=FakeEmbedder(),
        token_counter=lambda text: len(text.split()),
    )

    result = chunker.chunk_with_parents([Document(
        page_content=(
            f"{'familiar ' * 32}statement. "
            f"{'related ' * 32}statement. "
            f"{'different ' * 32}topic."
        ),
        metadata={"document_id": "doc-1", "source": "notes.txt", "page": 0},
    )])

    assert len(result.children) == 2
    assert len(result.parents) == 1
    assert result.children[0].metadata["parent_id"] == result.parents[0].parent_id
    assert result.children[1].metadata["parent_id"] == result.parents[0].parent_id
    assert "related" in result.children[0].page_content
    assert "related" in result.children[1].page_content
    assert [child.metadata["chunk_id"] for child in result.children] == [0, 1]
