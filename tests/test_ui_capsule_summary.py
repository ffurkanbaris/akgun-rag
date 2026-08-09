from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_capsule_selection_loads_a_dedicated_summary_without_creating_chat_history():
    javascript = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
    html = (ROOT / "ui.html").read_text(encoding="utf-8")

    select_project = javascript[javascript.index("function selectProject"):javascript.index("function updateActiveSourceCount")]
    load_summary = javascript[javascript.index("async function loadCapsuleSummary"):javascript.index("function updateActiveSourceCount")]

    assert 'id="capsule-summary"' in html
    assert "void loadCapsuleSummary(proj);" in select_project
    assert "/capsules/${encodeURIComponent(capsuleId)}/summary" in load_summary
    assert "pushToHistory" not in load_summary
    assert "promptEl.value" not in load_summary


def test_capsule_summary_ui_caches_results_and_rejects_stale_responses():
    javascript = (ROOT / "static" / "app.js").read_text(encoding="utf-8")

    assert "const capsuleSummaryCache = new Map();" in javascript
    assert "function capsuleSummarySignature(capsule)" in javascript
    assert "new AbortController()" in javascript
    assert "summaryRequest.controller.abort();" in javascript
    assert "requestId !== summaryRequestSequence || capsuleId !== activeProject" in javascript
    assert "data?.status === 'empty'" in javascript
    assert "renderCapsuleSummary(capsuleId, 'error');" in javascript


def test_normal_question_stream_remains_available_after_summary_loading():
    javascript = (ROOT / "static" / "app.js").read_text(encoding="utf-8")

    send_query = javascript[javascript.index("async function sendQuery"):javascript.index("function updateSendBtnUI")]
    assert "${API}/query/stream" in send_query
    assert "capsule_id: activeProject" in send_query
    assert "selected_source_ids: Array.from(selectedSourceIds)" in send_query
