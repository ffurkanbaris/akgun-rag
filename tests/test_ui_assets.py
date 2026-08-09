from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_ui_references_external_styles_scripts_and_favicon():
    html = (ROOT / "ui.html").read_text(encoding="utf-8")

    assert 'href="/static/app.css"' in html
    assert 'type="module" src="/static/app.js"' in html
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


def test_phase_one_ui_uses_accessible_modals_and_custom_confirmation():
    html = (ROOT / "ui.html").read_text(encoding="utf-8")
    javascript = (ROOT / "static" / "app.js").read_text(encoding="utf-8")

    assert 'id="trash-modal"' in html
    assert 'role="dialog"' in html
    assert 'aria-live="polite"' in html
    assert "function openModal(" in javascript
    assert "function closeAllModals()" in javascript
    assert "function openActionConfirmModal(" in javascript
    assert "confirm(" not in javascript
    assert "e.key === 'Enter' && e.ctrlKey" in javascript


def test_markdown_renderer_is_local_and_not_cdn_backed():
    html = (ROOT / "ui.html").read_text(encoding="utf-8")
    javascript = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
    markdown = (ROOT / "static" / "markdown.js").read_text(encoding="utf-8")

    assert "cdn.jsdelivr.net" not in html
    assert 'type="module" src="/static/app.js"' in html
    assert "import { renderMarkdown } from './markdown.js';" in javascript
    assert "window.marked" not in javascript
    assert "function safeLink(" in markdown
    assert "javascript:" not in markdown


def test_streaming_ui_indicates_automatic_llm_continuation():
    javascript = (ROOT / "static" / "app.js").read_text(encoding="utf-8")

    assert "data.type === 'continuation'" in javascript
    assert "showStreamingContinuation(aiMsgId);" in javascript
    assert "function showStreamingContinuation(id)" in javascript
    assert "document.getElementById('continuation-' + id)?.remove();" in javascript
    assert "data.type === 'complete' && data.finish_reason === 'MAX_TOKENS'" in javascript
    assert "function showStreamingLimitNote(id)" in javascript


def html_text_with_assets(css: str, javascript: str) -> str:
    return css + javascript + (ROOT / "ui.html").read_text(encoding="utf-8")
