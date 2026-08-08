"""Restore a Qdrant snapshot into a new collection; dry-run by default."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import get_settings
from src.vectorstore.qdrant_store import QdrantStore


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--collection", required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    snapshot = args.snapshot.resolve()
    if not snapshot.is_file():
        raise FileNotFoundError(snapshot)

    settings = get_settings()
    store = QdrantStore(settings)
    exists = store.client.collection_exists(args.collection)
    if exists:
        raise RuntimeError("Restore target already exists; use a new collection name")
    report = {
        "snapshot": str(snapshot),
        "collection": args.collection,
        "size_bytes": snapshot.stat().st_size,
        "applied": bool(args.apply),
    }
    if args.apply:
        headers = {"api-key": settings.qdrant_api_key} if settings.qdrant_api_key else {}
        with snapshot.open("rb") as source:
            response = requests.post(
                f"{settings.qdrant_url.rstrip('/')}/collections/{args.collection}/snapshots/upload",
                params={"priority": "snapshot", "wait": "true"},
                headers=headers,
                files={"snapshot": (snapshot.name, source, "application/octet-stream")},
                timeout=300,
            )
        response.raise_for_status()
        report["points"] = store.client.get_collection(args.collection).points_count
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
