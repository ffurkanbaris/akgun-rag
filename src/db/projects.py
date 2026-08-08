"""Project ownership operations shared by API endpoints."""

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from src.db.models import Project


async def get_owned_project(db: AsyncSession, *, owner_id: str, project_key: str) -> Project | None:
    result = await db.execute(
        select(Project).where(
            Project.owner_id == owner_id,
            Project.project_key == project_key,
            Project.deleted_at.is_(None),
        )
    )
    return result.scalar_one_or_none()


async def ensure_owned_project(
    db: AsyncSession,
    *,
    owner_id: str,
    project_key: str,
    name: str | None = None,
) -> Project:
    project = await get_owned_project(db, owner_id=owner_id, project_key=project_key)
    if project is not None:
        return project
    project = Project(owner_id=owner_id, project_key=project_key, name=name or project_key)
    db.add(project)
    try:
        await db.commit()
    except IntegrityError:
        await db.rollback()
        existing = await get_owned_project(db, owner_id=owner_id, project_key=project_key)
        if existing is None:
            raise
        return existing
    await db.refresh(project)
    return project
