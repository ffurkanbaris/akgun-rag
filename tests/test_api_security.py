import pytest
from fastapi import HTTPException

from src.api.app import _safe_upload_name, _validate_upload_signature


@pytest.mark.parametrize("filename", ["../secret.txt", "..\\secret.txt", "bad.exe", ""])
def test_unsafe_upload_names_are_rejected(filename):
    with pytest.raises(HTTPException):
        _safe_upload_name(filename)


def test_fake_pdf_is_rejected(tmp_path):
    path = tmp_path / "fake.pdf"
    path.write_bytes(b"not a pdf")
    with pytest.raises(HTTPException, match="valid PDF"):
        _validate_upload_signature(path)
