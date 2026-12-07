"""Reusable Streamlit rendering helpers. Document text is always escaped (no raw HTML)."""

from __future__ import annotations

import re

import streamlit as st

from shared.schemas import AnswerResponse, Citation

STATUS_STYLE = {
    "answered": ("Answered", "success", "Every statement below is backed by a cited passage."),
    "conflict": ("Conflict detected", "warning", "Sources disagree; nothing was combined."),
    "insufficient_evidence": ("Not established by the documents", "info", "PolicyIQ declined to answer."),
    "error": ("Request not completed", "error", "No policy content was shown."),
}
MODE_LABEL = {
    "llm": "Gemini (grounded generation)",
    "extractive": "Extractive - exact policy quotation",
    "mock": "MOCK - fixture output, not for evaluation",
    "none": "No generation",
}

_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|>~<])")


def escape_md(text: str) -> str:
    """Escape Markdown so document or model text renders literally (no links/HTML)."""
    return _MD_SPECIAL.sub(r"\\\1", text or "")


def citation_location(citation: Citation) -> str:
    parts = [f"version {citation.version}" if citation.version else "version unknown"]
    if citation.page_number is not None:
        parts.append(f"page {citation.page_number}")
    if citation.section:
        parts.append(citation.section)
    if citation.passage_ref and citation.passage_ref != f"page {citation.page_number}":
        parts.append(citation.passage_ref)
    return " | ".join(parts)


def display_citation(index: int, citation: Citation) -> None:
    with st.container(border=True):
        st.markdown(f"**[{index}] {escape_md(citation.document_name)}**")
        st.caption(escape_md(citation_location(citation)) + f"  \nchunk `{citation.chunk_id}`")
        st.markdown("> " + escape_md(citation.excerpt).replace("\n", "  \n> "))


def display_answer(response: AnswerResponse) -> None:
    """Render status, answer, warnings, citations, generation mode and latency."""
    label, kind, hint = STATUS_STYLE.get(response.status, STATUS_STYLE["error"])
    getattr(st, kind)(f"**{label}** - {hint}")

    if response.generation_mode == "mock":
        st.error("MOCK OUTPUT - fixture data, not a real answer.")
    st.markdown(escape_md(response.answer).replace("\n", "  \n"))

    for warning in response.warnings:
        st.warning(escape_md(warning))

    if response.citations:
        st.markdown(f"**Sources ({len(response.citations)})**")
        for i, citation in enumerate(response.citations, start=1):
            display_citation(i, citation)

    cols = st.columns(3)
    cols[0].caption(f"Mode: {MODE_LABEL.get(response.generation_mode, response.generation_mode)}")
    cols[1].caption(f"Response time: {response.response_time_ms:.0f} ms")
    cols[2].caption(f"Request ID: `{response.request_id[:12]}`")
    st.caption(
        "PolicyIQ provides document-grounded information only. It is not a binding legal or "
        "compliance decision."
    )
