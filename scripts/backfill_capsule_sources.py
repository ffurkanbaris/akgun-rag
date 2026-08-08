"""Backfill durable source records for tenant-scoped pre-Capsule vectors.

The command is read-only by default. With ``--apply`` it creates ``sources``
rows and attaches their UUID as ``source_id`` to Qdrant points that currently
have no source ID. It is idempotent and never changes points already owned by
a source.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qdrant_client import models
from sqlalchemy import select

from src.config import get_settings
from src.db.models import Project, Source
from src.db.session import AsyncSessionLocal
from src.vectorstore.qdrant_store import QdrantStore


@dataclass(frozen=True)
class BackfillReport:
    scanned_points: int
    source_groups: int
    created_sources: int
    assigned_points: int
    applied: bool


def _unassigned_document_filter(project_key: str, owner_id: str, document_id: str) -> models.Filter:
    """Select only unassigned points for one tenant document."""
    return models.Filter(
        must=[
            models.FieldCondition(key="project_id", match=models.MatchValue(value=project_key)),
            models.FieldCondition(key="user_id", match=models.MatchValue(value=owner_id)),
            models.IsEmptyCondition(is_empty=models.PayloadField(key="source_id")),
        ],
        should=[
            models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id)),
            models.FieldCondition(key="source", match=models.MatchValue(value=document_id)),
        ],
    )


def _unassigned_project_filter(project_key: str, owner_id: str) -> models.Filter:
    return models.Filter(
        must=[
            models.FieldCondition(key="project_id", match=models.MatchValue(value=project_key)),
            models.FieldCondition(key="user_id", match=models.MatchValue(value=owner_id)),
            models.IsEmptyCondition(is_empty=models.PayloadField(key="source_id")),
        ]
    )


def _display_name(document_id: str, payload: dict[str, Any]) -> str:
    source = str(payload.get("source") or document_id)
    return Path(source).name or source


async def backfill(apply: bool) -> BackfillReport:
    store = QdrantStore(get_settings())
    if not store.client.collection_exists(store.collection_name):
        return BackfillReport(0, 0, 0, 0, apply)

    scanned_points = 0
    source_groups = 0
    created_sources = 0
    assigned_points = 0

    async with AsyncSessionLocal() as db:
        projects = list((await db.execute(select(Project))).scalars())
        for project in projects:
            points, next_offset = store.client.scroll(
                collection_name=store.collection_name,
                scroll_filter=_unassigned_project_filter(project.project_key, project.owner_id),
                limit=256,
                with_payload=True,
                with_vectors=False,
            )
            while next_offset is not None:
                next_points, next_offset = store.client.scroll(
                    collection_name=store.collection_name,
                    scroll_filter=_unassigned_project_filter(project.project_key, project.owner_id),
                    offset=next_offset,
                    limit=256,
                    with_payload=True,
                    with_vectors=False,
                )
                points.extend(next_points)
            scanned_points += len(points)

            grouped: dict[str, list[Any]] = defaultdict(list)
            for point in points:
                payload = point.payload or {}
                document_id = str(payload.get("document_id") or payload.get("source") or point.id)
                grouped[document_id].append(point)

            existing = {
                source.document_id: source
                for source in (
                    await db.execute(select(Source).where(Source.capsule_id == project.id))
                ).scalars()
                if source.document_id
            }
            for document_id, document_points in grouped.items():
                source_groups += 1
                source = existing.get(document_id)
                if source is None:
                    source = Source(
                        capsule_id=project.id,
                        source_type="legacy",
                        display_name=_display_name(document_id, document_points[0].payload or {}),
                        original_uri=str((document_points[0].payload or {}).get("source") or document_id),
                        document_id=document_id,
                        status="ready",
                        chunk_count=len(document_points),
                    )
                    if apply:
                        db.add(source)
                        await db.flush()
                        existing[document_id] = source
                        created_sources += 1
                    else:
                        continue

                if apply:
                    store.client.set_payload(
                        collection_name=store.collection_name,
                        payload={"source_id": source.id},
                        points=_unassigned_document_filter(project.project_key, project.owner_id, document_id),
                        wait=True,
                    )
                    assigned_points += len(document_points)

        if apply:
            await db.commit()
        else:
            await db.rollback()

    return BackfillReport(scanned_points, source_groups, created_sources, assigned_points, apply)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Perform the idempotent backfill.")
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(asdict(asyncio.run(backfill(parse_args().apply))), indent=2))
