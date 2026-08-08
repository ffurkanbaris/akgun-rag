from pathlib import Path

import pytest

from src.ingestion.pipeline import _ingestion_outcome
from src.worker import _safe_job_directory


@pytest.mark.parametrize(
    ("points", "failed", "expected"),
    [(0, 0, "failed"), (0, 1, "failed"), (4, 1, "partial"), (4, 0, "complete")],
)
def test_ingestion_outcome(points, failed, expected):
    assert _ingestion_outcome(points_upserted=points, sources_failed=failed) == expected


def test_worker_only_accepts_job_directories_under_upload_root(tmp_path: Path):
    root = tmp_path / "uploads"
    root.mkdir()
    safe = root / "doc-rag-123"
    safe.mkdir()
    assert _safe_job_directory(str(safe), root) == safe.resolve()

    outside = tmp_path / "doc-rag-evil"
    outside.mkdir()
    with pytest.raises(ValueError, match="Unsafe"):
        _safe_job_directory(str(outside), root)
