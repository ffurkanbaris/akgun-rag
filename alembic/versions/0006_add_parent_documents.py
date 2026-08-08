"""Add durable parent passages for small-to-big retrieval.

Revision ID: 0006_add_parent_documents
Revises: 0005_remove_invites
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0006_add_parent_documents"
down_revision: str | None = "0005_remove_invites"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "parent_documents",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("parent_id", sa.String(length=36), nullable=False),
        sa.Column("user_id", sa.String(length=36), nullable=False),
        sa.Column("project_id", sa.String(length=255), nullable=False),
        sa.Column("source_id", sa.String(length=36), nullable=True),
        sa.Column("document_id", sa.String(length=255), nullable=False),
        sa.Column("ingestion_id", sa.String(length=36), nullable=False),
        sa.Column("parent_index", sa.Integer(), nullable=False),
        sa.Column("source", sa.String(length=512), nullable=False),
        sa.Column("page", sa.String(length=64), nullable=True),
        sa.Column("start_index", sa.Integer(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("parent_id", name="uq_parent_documents_parent_id"),
    )
    for column in ("parent_id", "user_id", "project_id", "source_id", "document_id", "ingestion_id"):
        op.create_index(f"ix_parent_documents_{column}", "parent_documents", [column], unique=False)


def downgrade() -> None:
    for column in ("ingestion_id", "document_id", "source_id", "project_id", "user_id", "parent_id"):
        op.drop_index(f"ix_parent_documents_{column}", table_name="parent_documents")
    op.drop_table("parent_documents")
