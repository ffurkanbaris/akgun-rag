"""PostgreSQL persistence and lookup for large parent passages."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import Any, Iterable

from sqlalchemy import delete, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.config import Settings, get_settings
from src.db.models import ParentDocument
from src.ingestion.chunker import ParentPassage


class ParentDocumentStore:
    """Synchronous facade used by the existing worker and RAG thread pools."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    @asynccontextmanager
    async def _session(self):
        """Create an engine inside the caller's event loop and dispose it there.

        Ingestion runs in ``asyncio.to_thread`` and uses ``asyncio.run`` for
        this synchronous facade. The application's shared async engine belongs
        to the API/worker loop, so reusing it here attaches asyncpg futures to
        a closed loop on the next call. A short-lived engine keeps this bridge
        loop-safe without touching request-session connections.
        """
        engine = create_async_engine(
            self._settings.postgres_url,
            echo=False,
            future=True,
            pool_pre_ping=True,
        )
        sessions = async_sessionmaker(
            bind=engine,
            class_=AsyncSession,
            expire_on_commit=False,
            autocommit=False,
            autoflush=False,
        )
        try:
            async with sessions() as session:
                yield session
        finally:
            await engine.dispose()

    @staticmethod
    def _run(coro):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(coro)
        raise RuntimeError("ParentDocumentStore synchronous methods must run outside an event loop")

    async def _upsert_async(
        self,
        parents: Iterable[ParentPassage],
        *,
        project_id: str,
        user_id: str,
        source_id: str | None,
        ingestion_id: str,
    ) -> None:
        rows = [
            {
                "parent_id": parent.parent_id,
                "user_id": user_id,
                "project_id": project_id,
                "source_id": source_id,
                "document_id": parent.document_id,
                "ingestion_id": ingestion_id,
                "parent_index": parent.parent_index,
                "source": parent.source,
                "page": str(parent.page) if parent.page is not None else None,
                "start_index": parent.start_index,
                "text": parent.text,
            }
            for parent in parents
        ]
        if not rows:
            return
        async with self._session() as session:
            statement = insert(ParentDocument).values(rows)
            statement = statement.on_conflict_do_update(
                index_elements=["parent_id"],
                set_={column: getattr(statement.excluded, column) for column in rows[0] if column != "parent_id"},
            )
            await session.execute(statement)
            await session.commit()

    def upsert(self, parents: Iterable[ParentPassage], **kwargs: Any) -> None:
        self._run(self._upsert_async(parents, **kwargs))

    async def _delete_stale_async(self, *, project_id: str, user_id: str, document_id: str, ingestion_id: str) -> None:
        async with self._session() as session:
            await session.execute(delete(ParentDocument).where(
                ParentDocument.project_id == project_id,
                ParentDocument.user_id == user_id,
                ParentDocument.document_id == document_id,
                ParentDocument.ingestion_id != ingestion_id,
            ))
            await session.commit()

    def delete_stale_document_parents(self, **kwargs: Any) -> None:
        self._run(self._delete_stale_async(**kwargs))

    async def _delete_document_async(self, *, project_id: str, user_id: str, document_id: str) -> None:
        async with self._session() as session:
            await session.execute(delete(ParentDocument).where(
                ParentDocument.project_id == project_id,
                ParentDocument.user_id == user_id,
                ParentDocument.document_id == document_id,
            ))
            await session.commit()

    def delete_by_document(self, **kwargs: Any) -> None:
        self._run(self._delete_document_async(**kwargs))

    async def _fetch_async(self, parent_ids: list[str], *, project_id: str, user_id: str) -> dict[str, dict[str, Any]]:
        if not parent_ids:
            return {}
        async with self._session() as session:
            rows = (await session.execute(select(ParentDocument).where(
                ParentDocument.parent_id.in_(parent_ids),
                ParentDocument.project_id == project_id,
                ParentDocument.user_id == user_id,
            ))).scalars()
            return {
                row.parent_id: {
                    "parent_id": row.parent_id, "text": row.text, "source": row.source,
                    "source_id": row.source_id, "document_id": row.document_id,
                    "parent_index": row.parent_index, "page": row.page,
                    "start_index": row.start_index,
                }
                for row in rows
            }

    def fetch(self, parent_ids: list[str], **kwargs: Any) -> dict[str, dict[str, Any]]:
        return self._run(self._fetch_async(parent_ids, **kwargs))
