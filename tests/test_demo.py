from src.api.models import IngestionProgress
from src.demo import DEMO_CHUNKS, select_demo_chunks


def test_demo_corpus_returns_non_persistent_ranked_chunks():
    chunks = select_demo_chunks("Ortak çalışma saatleri ne zaman?")

    assert chunks
    assert chunks[0]["source"] == "Demo Çalışan Rehberi"
    assert chunks[0]["page"] == 2
    assert len(DEMO_CHUNKS) == 3


def test_ingestion_progress_validates_public_stage_shape():
    progress = IngestionProgress(stage="embedding", percent=65, message="Embedding oluşturuluyor")

    assert progress.model_dump() == {
        "stage": "embedding",
        "percent": 65,
        "message": "Embedding oluşturuluyor",
    }
