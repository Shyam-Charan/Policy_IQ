"""M5: headless Streamlit smoke tests using streamlit.testing (hash embeddings, no LLM)."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from conftest import TEST_PASSWORDS

APP = str(Path(__file__).resolve().parents[2] / "app.py")


def _login(role: str) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.text_input[0].input(role)
    at.text_input[1].input(TEST_PASSWORDS[f"DEMO_{role.upper()}_PASSWORD"])
    at.button[0].click().run()
    return at


def test_login_page_renders_without_role_selector():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert [t.label for t in at.text_input] == ["Username", "Password"]
    assert len(at.selectbox) == 0  # no editable role selector


def test_bad_password_is_rejected():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.text_input[0].input("admin")
    at.text_input[1].input("wrong")
    at.button[0].click().run()
    assert any("Invalid username or password" in e.value for e in at.error)
    assert at.session_state["user"] is None


def test_employee_login_shows_tabs_and_no_restricted_documents():
    at = _login("employee")
    assert not at.exception
    assert [t.label for t in at.tabs] == ["Ask Policy", "Compare Policies", "Documents", "Audit & Feedback"]
    user = at.session_state["user"]
    assert user.role == "employee"
    labels = " ".join(str(o) for o in at.multiselect[0].options)
    assert "Audit Evidence" not in labels
    assert not any(f.label == "Policy file" for f in at.get("file_uploader"))


def test_ask_flow_shows_answer_and_logout_clears_session():
    at = _login("employee")
    at.text_area[0].input("When must travel expense claims be submitted?")
    ask = next(b for b in at.button if b.label == "Ask")
    ask.click().run()
    assert not at.exception
    response = at.session_state["last_response"]
    assert response.status == "answered" and response.citations
    logout = next(b for b in at.button if b.label == "Log out")
    logout.click().run()
    assert at.session_state["user"] is None and at.session_state["registry"] is None


def test_admin_sees_upload_form():
    at = _login("admin")
    assert any(f.label == "Policy file" for f in at.get("file_uploader"))


def test_escape_md_neutralises_markdown():
    from frontend.components import escape_md

    assert escape_md("[click](http://x) <b>") == r"\[click\]\(http://x\) \<b\>"


@pytest.mark.parametrize("status", ["answered", "conflict", "insufficient_evidence", "error"])
def test_display_answer_renders_every_status(status):
    def script(status):
        from frontend.components import display_answer
        from shared.schemas import AnswerResponse, Citation

        c = Citation(chunk_id="c", document_id="d", document_name="Doc", passage_ref="page 1", excerpt="text")
        display_answer(AnswerResponse(request_id="r", answer="a", status=status,
                                      citations=[c] if status == "answered" else [], response_time_ms=1))

    at = AppTest.from_function(script, kwargs={"status": status}).run()
    assert not at.exception
    if status == "answered":
        assert any("Sources (1)" in m.value for m in at.markdown)
