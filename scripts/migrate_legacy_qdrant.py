"""Safely assign legacy Qdrant points to an authenticated project owner.

The command is dry-run by default. Use --apply only after taking a Qdrant
snapshot. It is idempotent because it selects points with no user_id payload.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qdrant_client import models
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from src.config import get_settings
from src.vectorstore.qdrant_store import (
    DENSE_DIM,
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
    QdrantStore,
)


@dataclass(frozen=True)
class MigrationReport:
    owner_email: str
    owner_id: str
    project_id: str
    collection: str
    legacy_points: int
    target_points_before: int
    target_points_after: int
    applied: bool


def _legacy_filter(project_id: str) -> models.Filter:
    return models.Filter(
        must=[
            models.FieldCondition(
                key="project_id",
                match=models.MatchValue(value=project_id),
            ),
            models.IsEmptyCondition(is_empty=models.PayloadField(key="user_id")),
        ]
    )


def _tenant_filter(project_id: str, user_id: str) -> models.Filter:
    return models.Filter(
        must=[
            models.FieldCondition(
                key="project_id",
                match=models.MatchValue(value=project_id),
            ),
            models.FieldCondition(
                key="user_id",
                match=models.MatchValue(value=user_id),
            ),
        ]
    )


async def _owner_for_project(postgres_url: str, email: str, project_id: str) -> str:
    engine = create_async_engine(postgres_url, pool_pre_ping=True)
    try:
        async with engine.connect() as connection:
            result = await connection.execute(
                text(
                    "SELECT u.id FROM users u JOIN projects p ON p.owner_id = u.id "
                    "WHERE lower(u.email) = lower(:email) AND p.project_key = :project_id"
                ),
                {"email": email, "project_id": project_id},
            )
            owner_id = result.scalar_one_or_none()
    finally:
        await engine.dispose()
    if owner_id is None:
        raise RuntimeError(f"No owned project '{project_id}' exists for '{email}'")
    return str(owner_id)


async def migrate(args: argparse.Namespace) -> MigrationReport:
    settings = get_settings()
    owner_id = await _owner_for_project(
        settings.postgres_url,
        args.owner_email,
        args.project_id,
    )
    store = QdrantStore(settings)
    info = store.client.get_collection(store.collection_name)
    vectors = info.config.params.vectors
    dense = vectors.get(DENSE_VECTOR_NAME) if isinstance(vectors, dict) else None
    sparse = getattr(info.config.params, "sparse_vectors", None) or {}
    if dense is None or dense.size != DENSE_DIM or SPARSE_VECTOR_NAME not in sparse:
        raise RuntimeError("Legacy collection is not compatible with the BGE-M3 schema")

    legacy_filter = _legacy_filter(args.project_id)
    legacy_points = store.client.count(
        collection_name=store.collection_name,
        count_filter=legacy_filter,
        exact=True,
    ).count
    if args.expected_count is not None and legacy_points != args.expected_count:
        raise RuntimeError(
            f"Expected {args.expected_count} legacy points, found {legacy_points}; refusing migration"
        )
    target_filter = _tenant_filter(args.project_id, owner_id)
    target_before = store.client.count(
        collection_name=store.collection_name,
        count_filter=target_filter,
        exact=True,
    ).count

    if args.apply and legacy_points:
        store.client.set_payload(
            collection_name=store.collection_name,
            payload={
                "user_id": owner_id,
                "embedding_model": settings.bge_model_name,
                "ingestion_id": args.migration_id,
            },
            points=legacy_filter,
            wait=True,
        )

    target_after = store.client.count(
        collection_name=store.collection_name,
        count_filter=target_filter,
        exact=True,
    ).count
    if args.apply and target_after != target_before + legacy_points:
        raise RuntimeError(
            f"Post-migration count mismatch: expected {target_before + legacy_points}, found {target_after}"
        )
    return MigrationReport(
        owner_email=args.owner_email,
        owner_id=owner_id,
        project_id=args.project_id,
        collection=store.collection_name,
        legacy_points=legacy_points,
        target_points_before=target_before,
        target_points_after=target_after,
        applied=bool(args.apply),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner-email", default="furkan@furkan.com")
    parser.add_argument("--project-id", default="default")
    parser.add_argument("--migration-id", default="legacy-tenant-migration-20260806")
    parser.add_argument("--expected-count", type=int)
    parser.add_argument("--apply", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(asdict(asyncio.run(migrate(parse_args()))), indent=2))
