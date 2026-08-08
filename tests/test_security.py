from datetime import timedelta

from src.auth.security import create_access_token, decode_access_token, get_password_hash, verify_password


def test_password_hash_round_trip():
    password = "correct horse battery staple"
    hashed = get_password_hash(password)
    assert hashed != password
    assert verify_password(password, hashed)
    assert not verify_password("wrong password", hashed)


def test_access_token_round_trip():
    token = create_access_token({"sub": "user-1"}, expires_delta=timedelta(minutes=1))
    payload = decode_access_token(token)
    assert payload is not None
    assert payload["sub"] == "user-1"
    assert payload["iss"]
    assert payload["aud"]
