"""Create PostgreSQL and Qdrant backups outside Docker volumes."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.vectorstore.qdrant_store import QdrantStore

ROOT = Path(__file__).resolve().parent.parent


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    destination = ROOT / "backups" / timestamp
    destination.mkdir(parents=True, exist_ok=False)

    container_dump = f"/tmp/doc_rag-{timestamp}.dump"
    subprocess.run(
        [
            "docker",
            "exec",
            "doc_rag_postgres",
            "pg_dump",
            "-U",
            "postgres",
            "-d",
            "doc_rag",
            "-Fc",
            "-f",
            container_dump,
        ],
        check=True,
    )
    postgres_dump = destination / "postgres.dump"
    subprocess.run(
        ["docker", "cp", f"doc_rag_postgres:{container_dump}", str(postgres_dump)],
        check=True,
    )

    store = QdrantStore()
    snapshot = store.client.create_snapshot(store.collection_name, wait=True)
    if snapshot is None:
        raise RuntimeError("Qdrant did not return a snapshot description")
    qdrant_snapshot = destination / snapshot.name
    subprocess.run(
        [
            "docker",
            "cp",
            f"doc_rag_qdrant:/qdrant/snapshots/{store.collection_name}/{snapshot.name}",
            str(qdrant_snapshot),
        ],
        check=True,
    )
    print(
        json.dumps(
            {
                "directory": str(destination),
                "postgres_sha256": _sha256(postgres_dump),
                "qdrant_sha256": _sha256(qdrant_snapshot),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
