"""Clause comparison between two explicitly selected documents (FR-05)."""

from __future__ import annotations

from typing import Any

from shared.schemas import AnswerDraft, RetrievedChunk

from ai_engine.extractive import extractive_comparison
from ai_engine.prompts import COMPARE_PROMPT, format_evidence
from ai_engine.rag_chain import FALLBACK_WARNING, _resolve_llm, run_structured

ONE_SIDE_WARNING = "Comparison needs relevant evidence from both selected documents."
FALLBACK_ABSTAIN_WARNING = (
    "The language model was unavailable and matching clauses could not be quoted from both "
    "documents."
)


def _group(evidence: list[RetrievedChunk]) -> list[list[RetrievedChunk]]:
    groups: dict[str, list[RetrievedChunk]] = {}
    for item in evidence:
        groups.setdefault(item.chunk.document.document_id, []).append(item)
    return list(groups.values())


def compare_policies(
    question: str, evidence: list[RetrievedChunk], llm: Any | None = None
) -> AnswerDraft:
    """Draft a comparison; every claim must cite both documents (checked again by M1)."""
    groups = _group(evidence)
    if len(groups) != 2:
        return AnswerDraft(claims=[], warnings=[ONE_SIDE_WARNING], generation_mode="none")
    side_a, side_b = groups

    def fallback(reason: str) -> AnswerDraft:
        claims = extractive_comparison(question, side_a, side_b)
        if claims:
            return AnswerDraft(claims=claims, warnings=[reason], generation_mode="extractive")
        return AnswerDraft(claims=[], warnings=[FALLBACK_ABSTAIN_WARNING], generation_mode="none")

    model, reason = _resolve_llm(llm)
    if model is None:
        return fallback(reason or FALLBACK_WARNING)
    variables = {
        "question": question,
        "evidence_a": format_evidence(side_a),
        "evidence_b": format_evidence(side_b),
    }
    return run_structured(COMPARE_PROMPT, variables, model, fallback)
