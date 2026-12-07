"""Grounded Q&A generation (FR-03): LangChain prompt -> Gemini structured output -> AnswerDraft.

M2 never marks an answer verified; M1's validator does. Raw prompts, keys and provider
traces are never logged.
"""

from __future__ import annotations

import logging
from typing import Any, Callable

from pydantic import ValidationError

from shared import config
from shared.errors import PolicyError
from shared.schemas import AnswerDraft, DraftCitation, DraftClaim, RetrievedChunk

from ai_engine.extractive import extractive_claims
from ai_engine.llm import get_llm
from ai_engine.prompts import QA_PROMPT, LLMAnswer, format_evidence

logger = logging.getLogger(__name__)

NO_EVIDENCE_WARNING = "No authorized evidence was available, so no answer was generated."
FALLBACK_WARNING = (
    "The language model was unavailable; the answer below is an exact quotation from the "
    "policy text (extractive mode)."
)
NOT_CONFIGURED_WARNING = (
    "The language model is not configured; the answer below is an exact quotation from the "
    "policy text (extractive mode)."
)
FALLBACK_ABSTAIN_WARNING = (
    "The language model was unavailable and no policy sentence clearly answers the question."
)


def to_answer_draft(raw: Any) -> AnswerDraft | None:
    """Convert provider output into a shared AnswerDraft; None if malformed."""
    try:
        if isinstance(raw, dict) and "parsed" in raw:  # include_raw style output
            raw = raw.get("parsed")
        if raw is None:
            return None
        parsed = raw if isinstance(raw, LLMAnswer) else LLMAnswer.model_validate(raw)
        claims = []
        for claim in parsed.claims:
            if not claim.text.strip():
                continue
            citations = [
                DraftCitation(chunk_id=c.chunk_id, excerpt=c.excerpt)
                for c in claim.citations
                if c.chunk_id.strip() and c.excerpt.strip()
            ]
            claims.append(DraftClaim(text=claim.text, citations=citations))
        warnings = [w.strip()[:300] for w in parsed.warnings if w and w.strip()]
        return AnswerDraft(claims=claims, warnings=warnings, generation_mode="llm")
    except (ValidationError, TypeError, ValueError):
        return None


def run_structured(
    prompt, variables: dict[str, str], llm: Any, fallback: Callable[[str], AnswerDraft]
) -> AnswerDraft:
    """Invoke prompt | llm.with_structured_output(LLMAnswer); retry once if malformed."""
    try:
        chain = prompt | llm.with_structured_output(LLMAnswer)
    except Exception:
        logger.warning("Structured output could not be configured for the model.")
        return fallback(FALLBACK_WARNING)
    for _attempt in range(2):
        try:
            raw = chain.invoke(variables)
        except Exception as exc:  # timeout, quota, auth, network...
            logger.warning("LLM call failed (%s).", type(exc).__name__)
            return fallback(FALLBACK_WARNING)
        draft = to_answer_draft(raw)
        if draft is not None:
            return draft
        logger.warning("LLM returned malformed structured output.")
    return fallback(FALLBACK_WARNING)


def _resolve_llm(llm: Any | None) -> tuple[Any | None, str | None]:
    if llm is not None:
        return llm, None
    if not config.llm_configured():
        return None, NOT_CONFIGURED_WARNING
    try:
        return get_llm(), None
    except PolicyError:
        return None, FALLBACK_WARNING


def generate_answer(
    question: str, evidence: list[RetrievedChunk], llm: Any | None = None
) -> AnswerDraft:
    """Draft an answer from authorized evidence only. ``llm`` is injectable for tests."""
    if not evidence:
        return AnswerDraft(claims=[], warnings=[NO_EVIDENCE_WARNING], generation_mode="none")

    def fallback(reason: str) -> AnswerDraft:
        claims = extractive_claims(question, evidence)
        if claims:
            return AnswerDraft(claims=claims, warnings=[reason], generation_mode="extractive")
        return AnswerDraft(claims=[], warnings=[FALLBACK_ABSTAIN_WARNING], generation_mode="none")

    model, reason = _resolve_llm(llm)
    if model is None:
        return fallback(reason or FALLBACK_WARNING)
    return run_structured(
        QA_PROMPT, {"question": question, "evidence": format_evidence(evidence)}, model, fallback
    )
