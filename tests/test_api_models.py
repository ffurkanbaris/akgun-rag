import pytest
from pydantic import ValidationError

from src.api.models import IngestURLsRequest, QueryRequest, UserCreate


def test_query_rejects_blank_question_and_invalid_limits():
    with pytest.raises(ValidationError):
        QueryRequest(question="   ")
    with pytest.raises(ValidationError):
        QueryRequest(question="valid", top_k=0)


def test_query_accepts_a_capsule_and_selected_source_ids():
    request = QueryRequest(
        question="What is in this source?",
        capsule_id="capsule-123",
        selected_source_ids=["a63bb3bd-5f52-4387-a22a-ff15e6696ca3"],
    )

    assert request.capsule_id == "capsule-123"
    assert [str(source_id) for source_id in request.selected_source_ids or []] == [
        "a63bb3bd-5f52-4387-a22a-ff15e6696ca3"
    ]


def test_ingest_urls_accepts_only_http_urls():
    with pytest.raises(ValidationError):
        IngestURLsRequest(urls=["file:///etc/passwd"])


def test_password_rejects_more_than_72_utf8_bytes():
    with pytest.raises(ValidationError, match="72 UTF-8 bytes"):
        UserCreate(email="user@example.com", password="ş" * 40)
