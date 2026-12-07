"""PolicyIQ - Streamlit entry point.

Run locally:   python -m streamlit run app.py
Community Cloud: main file path = app.py; secrets in App settings -> Secrets.
"""

from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="PolicyIQ - Policy Q&A", page_icon=":material/policy:", layout="wide")

try:
    from shared import config
    from ingestion.vector_store import create_registry
    from services.access_control import authenticate, configured_accounts
    from services.policy_service import bootstrap_workspace, close_workspace
    from frontend.dashboard import ask_page, audit_page, compare_page, documents_page
except Exception as exc:  # configuration errors must not leak secrets or tracebacks
    st.error("PolicyIQ could not start because of a configuration problem.")
    st.caption(type(exc).__name__ + (f": {exc}" if exc.__class__.__name__ == "ConfigError" else ""))
    st.stop()

SESSION_KEYS = ("user", "registry", "last_response")


def _init_state() -> None:
    for key in SESSION_KEYS:
        st.session_state.setdefault(key, None)


def _logout() -> None:
    user, registry = st.session_state.get("user"), st.session_state.get("registry")
    if user is not None:
        try:
            close_workspace(user, registry)
        except Exception:
            pass
    st.session_state.clear()  # also clears widget state and cached responses
    _init_state()


def login_view() -> None:
    st.title("PolicyIQ")
    st.markdown(
        "Document-grounded answers to policy questions, with exact citations, version awareness "
        "and safe abstention."
    )
    left, _ = st.columns([1, 1])
    with left, st.form("login"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Log in", type="primary")
    accounts = configured_accounts()
    if accounts:
        st.caption("Demo accounts: " + ", ".join(accounts) + ". Passwords are provided by the administrator.")
    else:
        st.warning("No demo passwords are configured. Set DEMO_*_PASSWORD in .env or Streamlit secrets.")
    if not submitted:
        return
    user = authenticate(username, password)
    if user is None:
        st.error("Invalid username or password.")
        return
    try:
        with st.spinner("Preparing your private workspace and indexing authorized sample policies..."):
            registry = create_registry(user.workspace_id)
            bootstrap_workspace(user, registry)
    except Exception as exc:
        message = getattr(exc, "message", "The workspace could not be prepared. Please try again.")
        st.error(message)
        return
    st.session_state["user"] = user
    st.session_state["registry"] = registry
    st.session_state["last_response"] = None
    st.rerun()


def sidebar(user) -> None:
    with st.sidebar:
        st.markdown("### PolicyIQ")
        st.markdown(f"Signed in as **{user.user_id}**  \nRole: **{user.role}**")
        st.caption(f"Workspace `{user.workspace_id[:8]}`")
        if st.button("Log out", width="stretch"):
            _logout()
            st.rerun()
        st.divider()
        st.caption(
            "Generation: "
            + (f"Gemini `{config.GEMINI_MODEL}`" if config.llm_configured() else "extractive only (no Gemini key)")
        )
        st.caption(f"Embeddings: `{config.EMBEDDING_BACKEND}`")
        st.caption(
            "Synthetic demo data only. Storage on hosted deployments is ephemeral; export your "
            "audit records before logging out."
        )


def main() -> None:
    _init_state()
    user, registry = st.session_state["user"], st.session_state["registry"]
    if user is None or registry is None:
        login_view()
        return
    sidebar(user)
    st.title("PolicyIQ")
    ask_tab, compare_tab, docs_tab, audit_tab = st.tabs(
        ["Ask Policy", "Compare Policies", "Documents", "Audit & Feedback"]
    )
    with ask_tab:
        ask_page(user, registry)
    with compare_tab:
        compare_page(user, registry)
    with docs_tab:
        documents_page(user, registry)
    with audit_tab:
        audit_page(user)


main()
