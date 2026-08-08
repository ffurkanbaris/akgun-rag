from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_ui_references_external_styles_scripts_and_favicon():
    html = (ROOT / "ui.html").read_text(encoding="utf-8")

    assert 'href="/static/app.css"' in html
    assert 'src="/static/app.js" defer' in html
    assert 'href="/static/favicon.svg"' in html
    assert "<style>" not in html
    assert "const API = window.location.origin;" not in html


def test_ui_assets_exist_and_do_not_use_decorative_emojis():
    css = (ROOT / "static" / "app.css").read_text(encoding="utf-8")
    javascript = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
    favicon = (ROOT / "static" / "favicon.svg").read_text(encoding="utf-8")

    assert "@media (max-width: 900px)" in css
    assert "function syncSidebarForViewport()" in javascript
    assert "✦" not in html_text_with_assets(css, javascript)
    assert "📄" not in html_text_with_assets(css, javascript)
    assert "<svg" in favicon


def html_text_with_assets(css: str, javascript: str) -> str:
    return css + javascript + (ROOT / "ui.html").read_text(encoding="utf-8")
