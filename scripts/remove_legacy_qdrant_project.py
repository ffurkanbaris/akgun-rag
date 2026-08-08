"""Remove an isolated legacy evaluation project after a verified snapshot.

This command is dry-run by default and refuses to remove the default project.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qdrant_client import models

from src.vectorstore.qdrant_store import QdrantStore


def project_filter(project_id: str) -> models.Filter:
    return models.Filter(
        must=[
            models.FieldCondition(
                key="project_id",
                match=models.MatchValue(value=project_id),
            )
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-id", required=True)
    parser.add_argument("--expected-count", required=True, type=int)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    if args.project_id == "default":
        raise RuntimeError("The default project cannot be removed with this command")

    store = QdrantStore()
    selection = project_filter(args.project_id)
    before = store.client.count(
        collection_name=store.collection_name,
        count_filter=selection,
        exact=True,
    ).count
    if before != args.expected_count:
        raise RuntimeError(
            f"Expected {args.expected_count} points for '{args.project_id}', found {before}"
        )
    if args.apply and before:
        store.client.delete(
            collection_name=store.collection_name,
            points_selector=models.FilterSelector(filter=selection),
            wait=True,
        )
    after = store.client.count(
        collection_name=store.collection_name,
        count_filter=selection,
        exact=True,
    ).count
    if args.apply and after != 0:
        raise RuntimeError(f"Deletion was incomplete; {after} points remain")
    print(
        json.dumps(
            {
                "project_id": args.project_id,
                "points_before": before,
                "points_after": after,
                "applied": bool(args.apply),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
