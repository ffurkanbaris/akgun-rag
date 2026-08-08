from starlette.responses import Response

from src.api.routers.auth import CSRF_COOKIE, REFRESH_COOKIE, _clear_session_cookies, _set_session_cookies


def test_session_cookies_make_csrf_token_available_on_homepage():
    response = Response()

    _set_session_cookies(response, "refresh-token", "csrf-token")

    cookies = response.headers.getlist("set-cookie")
    refresh = next(cookie for cookie in cookies if cookie.startswith(f"{REFRESH_COOKIE}="))
    csrf = next(
        cookie
        for cookie in cookies
        if cookie.startswith(f"{CSRF_COOKIE}=") and "max-age=0" not in cookie.lower()
    )
    assert "Path=/auth" in refresh
    assert "HttpOnly" in refresh
    assert "Path=/" in csrf
    assert "Path=/auth" not in csrf
    assert "HttpOnly" not in csrf
    assert any(
        cookie.startswith(f"{CSRF_COOKIE}=") and "Path=/auth" in cookie and "max-age=0" in cookie.lower()
        for cookie in cookies
    )


def test_logout_clears_current_and_legacy_csrf_cookie_paths():
    response = Response()

    _clear_session_cookies(response)

    cookies = response.headers.getlist("set-cookie")
    csrf_clears = [cookie for cookie in cookies if cookie.startswith(f"{CSRF_COOKIE}=")]
    assert any("Path=/" in cookie for cookie in csrf_clears)
    assert any("Path=/auth" in cookie for cookie in csrf_clears)
