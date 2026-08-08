from qdrant_client import models

from scripts.migrate_legacy_qdrant import _legacy_filter, _tenant_filter
from scripts.remove_legacy_qdrant_project import project_filter


def test_legacy_filter_is_project_scoped_and_requires_missing_user():
    migration_filter = _legacy_filter("default")
    assert any(isinstance(item, models.FieldCondition) for item in migration_filter.must)
    assert any(isinstance(item, models.IsEmptyCondition) for item in migration_filter.must)


def test_tenant_filter_contains_both_project_and_user():
    tenant_filter = _tenant_filter("default", "user-1")
    keys = {item.key for item in tenant_filter.must if isinstance(item, models.FieldCondition)}
    assert keys == {"project_id", "user_id"}


def test_legacy_project_cleanup_is_project_scoped():
    cleanup_filter = project_filter("scifact")
    assert len(cleanup_filter.must) == 1
    assert cleanup_filter.must[0].key == "project_id"
