"""Streamlit pages: Ask, Compare, Documents/Upload, Audit & Feedback.

All calls go through the M4 service layer with the trusted session objects.
"""

from __future__ import annotations

import json
from datetime import date

import streamlit as st

from shared.errors import PolicyError
from shared.schemas import DocumentMeta, FeedbackInput, QuestionRequest, UploadInput, UploadMeta
from services.audit import list_audit, save_feedback
from services.policy_service import ask_policy, ingest_document, list_documents

from frontend.components import display_answer, escape_md

ROLES = ["employee", "auditor", "admin"]


def _doc_label(doc: DocumentMeta) -> str:
    version = doc.version or "?"
    when = doc.effective_date.isoformat() if doc.effective_date else "date unknown"
    return f"{doc.document_name} v{version} - {doc.approval_status}, {when}"


def _documents(user, registry) -> list[DocumentMeta]:
    try:
        return list_documents(user, registry)
    except PolicyError as exc:
        st.error(exc.message)
        return []


def _run_request(request: QuestionRequest, user, registry, slot: str) -> None:
    with st.spinner("Searching authorized policies and verifying citations..."):
        response = ask_policy(request, user, registry)
    st.session_state["last_response"] = response
    st.session_state[f"response_{slot}"] = response


def _feedback(response, user, slot: str) -> None:
    done_key = f"feedback_done_{response.request_id}"
    if st.session_state.get(done_key):
        st.success("Thank you - feedback recorded.")
        return
    with st.form(f"feedback_{slot}_{response.request_id}", border=True):
        st.markdown("**Reviewer feedback**")
        rating = st.radio("Was this answer correct and useful?", ["useful", "incorrect"], horizontal=True)
        comment = st.text_input("Comment (optional, max 500 characters)", max_chars=500)
        if st.form_submit_button("Submit feedback"):
            try:
                save_feedback(user, FeedbackInput(request_id=response.request_id, rating=rating, comment=comment))
            except PolicyError as exc:
                st.error(exc.message)
            except Exception:
                st.error("Feedback could not be saved.")
            else:
                st.session_state[done_key] = True
                st.rerun()


def _show_response(user, slot: str) -> None:
    response = st.session_state.get(f"response_{slot}")
    if response is None:
        return
    st.divider()
    display_answer(response)
    _feedback(response, user, slot)


# ---------------------------------------------------------------------------
def ask_page(user, registry) -> None:
    st.subheader("Ask a policy question")
    st.caption(
        "Answers use only the current approved version of each policy you are allowed to see, "
        "with exact source citations. Unsupported questions are declined."
    )
    docs = _documents(user, registry)
    options = {d.document_id: _doc_label(d) for d in docs}
    with st.form("ask_form"):
        question = st.text_area(
            "Question", placeholder="e.g. When must travel expense claims be submitted?", max_chars=2000
        )
        selected = st.multiselect(
            "Limit to documents (optional - leave empty to search all current policies)",
            options=list(options), format_func=options.get,
        )
        submitted = st.form_submit_button("Ask", type="primary")
    if submitted:
        try:
            request = QuestionRequest(question=question, mode="qa", document_ids=selected)
        except Exception:
            st.error("Please enter a question (1-2000 characters).")
        else:
            _run_request(request, user, registry, "qa")
    _show_response(user, "qa")


def compare_page(user, registry) -> None:
    st.subheader("Compare two policies or versions")
    st.caption("Select exactly two documents. Every stated difference must cite both documents.")
    docs = _documents(user, registry)
    if len(docs) < 2:
        st.info("At least two authorized documents are needed for a comparison.")
        return
    options = {d.document_id: _doc_label(d) for d in docs}
    ids = list(options)
    with st.form("compare_form"):
        c1, c2 = st.columns(2)
        first = c1.selectbox("Document A", ids, format_func=options.get, index=0)
        second = c2.selectbox("Document B", ids, format_func=options.get, index=min(1, len(ids) - 1))
        question = st.text_input("What should be compared?", placeholder="e.g. How many days of annual leave?")
        submitted = st.form_submit_button("Compare", type="primary")
    if submitted:
        if first == second:
            st.error("Choose two different documents.")
        else:
            try:
                request = QuestionRequest(question=question, mode="compare", document_ids=[first, second])
            except Exception:
                st.error("Please enter what to compare (1-2000 characters).")
            else:
                _run_request(request, user, registry, "compare")
    _show_response(user, "compare")


def documents_page(user, registry) -> None:
    st.subheader("Documents in your workspace")
    docs = _documents(user, registry)
    if docs:
        st.dataframe(
            [
                {
                    "Document": d.document_name,
                    "Version": d.version or "unknown",
                    "Effective date": d.effective_date.isoformat() if d.effective_date else "unknown",
                    "Approval": d.approval_status,
                    "Visible to": ", ".join(d.allowed_roles),
                    "ID": d.document_id,
                }
                for d in docs
            ],
            hide_index=True,
            width="stretch",
        )
    else:
        st.info("No documents are available to your role.")

    if user.role != "admin":
        st.caption("Only administrators can upload documents.")
        return

    st.subheader("Upload a policy (admin)")
    st.caption("PDF, DOCX or TXT, max 5 MiB. Uploads stay in this workspace only.")
    with st.form("upload_form", clear_on_submit=True):
        file = st.file_uploader("Policy file", type=["pdf", "docx", "txt"])
        c1, c2 = st.columns(2)
        name = c1.text_input("Document name *")
        key = c2.text_input("Policy key * (groups versions, e.g. travel)")
        c3, c4, c5 = st.columns(3)
        version = c3.text_input("Version")
        known_date = c4.checkbox("Effective date known")
        eff = c4.date_input("Effective date", value=date.today())
        status = c5.selectbox("Approval status", ["approved", "superseded", "unknown"], index=2)
        roles = st.multiselect("Visible to roles *", ROLES, default=["admin"])
        attest = st.checkbox("I confirm this document is public, synthetic or de-identified (no confidential data).")
        submitted = st.form_submit_button("Upload and index", type="primary")
    if not submitted:
        return
    if file is None or not attest:
        st.error("Choose a file and confirm the data attestation.")
        return
    try:
        meta = UploadMeta(
            document_name=name, policy_key=key.strip().lower(), version=version or None,
            effective_date=eff if known_date else None, approval_status=status, allowed_roles=roles,
        )
        upload = UploadInput(filename=file.name, content=file.getvalue(), metadata=meta)
    except Exception as exc:
        errors = getattr(exc, "errors", lambda: [])()
        st.error("Invalid upload: " + "; ".join(e.get("msg", "") for e in errors) if errors else "Invalid upload.")
        return
    try:
        with st.spinner("Extracting, chunking and indexing..."):
            document = ingest_document(upload, user, registry)
    except PolicyError as exc:
        st.error(exc.message)
        return
    st.success(f"Indexed {escape_md(document.document_name)} (ID `{document.document_id}`).")


def audit_page(user) -> None:
    st.subheader("Audit trail and feedback")
    st.caption(
        "Only your own records for this session's workspace are shown. Hosted storage is "
        "ephemeral: export records before logging out or before the app restarts."
    )
    try:
        records = list_audit(user)
    except PolicyError as exc:
        st.error(exc.message)
        return
    if not records:
        st.info("No questions asked in this workspace yet.")
        return
    rows = [
        {
            "Time (UTC)": r.created_at.strftime("%Y-%m-%d %H:%M:%S"),
            "Mode": r.request.mode,
            "Question": r.request.question,
            "Status": r.response.status,
            "Generation": r.response.generation_mode,
            "Citations": len(r.response.citations),
            "Latency ms": round(r.response.response_time_ms),
            "Feedback": ", ".join(f.rating for f in r.feedback) or "-",
        }
        for r in records
    ]
    st.dataframe(rows, hide_index=True, width="stretch")
    answered = sum(r.response.status == "answered" for r in records)
    m1, m2, m3 = st.columns(3)
    m1.metric("Requests", len(records))
    m2.metric("Answered", answered)
    m3.metric("Abstained / other", len(records) - answered)
    export = json.dumps([r.model_dump(mode="json") for r in records], indent=2, ensure_ascii=False)
    st.download_button(
        "Download audit export (JSON)", export, file_name=f"policyiq_audit_{user.user_id}.json",
        mime="application/json",
    )
    with st.expander("Inspect a record (question, evidence, answer, citations)"):
        choice = st.selectbox(
            "Request", [r.request_id for r in records],
            format_func=lambda rid: next(f"{r.created_at:%H:%M:%S} - {r.request.question[:60]}" for r in records if r.request_id == rid),
        )
        record = next(r for r in records if r.request_id == choice)
        st.json(record.model_dump(mode="json"), expanded=False)
