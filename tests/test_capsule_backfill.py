from qdrant_client import models

from scripts.backfill_capsule_sources import _unassigned_document_filter


def test_backfill_filter_is_tenant_scoped_and_never_reassigns_sources():
    result = _unassigned_document_filter("capsule-a", "user-a", "document-a")

    fields = [item for item in result.must if isinstance(item, models.FieldCondition)]
    assert {item.key for item in fields} == {"project_id", "user_id"}
    assert any(isinstance(item, models.IsEmptyCondition) for item in result.must)
    assert len(result.should) == 2
