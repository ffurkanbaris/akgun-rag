import asyncio
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from src.api import app as app_module
from src.api.models import QueryRequest


def test_query_preserves_missing_project_404(monkeypatch):
    async def missing_project(*args, **kwargs):
        raise HTTPException(status_code=404, detail="Project not found")

    monkeypatch.setattr(app_module, "_require_owned_project", missing_project)

    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(
            app_module.query(
                QueryRequest(question="test", project_id="missing"),
                current_user=SimpleNamespace(id="test-user"),
                db=object(),
            )
        )

    assert exc_info.value.status_code == 404
    assert exc_info.value.detail == "Project not found"
