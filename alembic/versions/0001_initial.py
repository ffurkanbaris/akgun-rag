"""Create users and projects.

Revision ID: 0001_initial
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0001_initial"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    try:
        inspector = sa.inspect(op.get_bind())
        tables = set(inspector.get_table_names())
    except sa.exc.NoInspectionAvailable:
        # Offline SQL generation uses a mock connection and represents a clean install.
        inspector = None
        tables = set()
    if "users" not in tables:
        op.create_table(
            "users",
            sa.Column("id", sa.String(length=36), nullable=False),
            sa.Column("email", sa.String(length=255), nullable=False),
            sa.Column("hashed_password", sa.String(length=255), nullable=False),
            sa.Column("full_name", sa.String(length=255), nullable=True),
            sa.Column("is_active", sa.Boolean(), nullable=False),
            sa.Column("is_superuser", sa.Boolean(), nullable=False),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.PrimaryKeyConstraint("id"),
        )
        op.create_index(op.f("ix_users_email"), "users", ["email"], unique=True)
    if "projects" not in tables:
        op.create_table(
            "projects",
            sa.Column("id", sa.String(length=36), nullable=False),
            sa.Column("name", sa.String(length=255), nullable=False),
            sa.Column("project_key", sa.String(length=255), nullable=False),
            sa.Column("owner_id", sa.String(length=36), nullable=False),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.ForeignKeyConstraint(["owner_id"], ["users.id"], ondelete="CASCADE"),
            sa.PrimaryKeyConstraint("id"),
            sa.UniqueConstraint("owner_id", "project_key", name="uq_projects_owner_key"),
        )
        op.create_index(op.f("ix_projects_project_key"), "projects", ["project_key"], unique=False)
    else:
        constraint_names = {item.get("name") for item in inspector.get_unique_constraints("projects")}
        if "uq_projects_owner_key" not in constraint_names:
            op.create_unique_constraint("uq_projects_owner_key", "projects", ["owner_id", "project_key"])


def downgrade() -> None:
    op.drop_index(op.f("ix_projects_project_key"), table_name="projects")
    op.drop_table("projects")
    op.drop_index(op.f("ix_users_email"), table_name="users")
    op.drop_table("users")
