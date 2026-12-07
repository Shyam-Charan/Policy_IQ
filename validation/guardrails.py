"""Evidence gate (FR-03, FR-05, FR-06): fail closed on anything that is not grounded.

This is a deterministic heuristic gate, not formal semantic entailment. It verifies:
citation provenance and exact excerpts, numeric/date consistency, instruction-following
text, same-policy version conflicts and two-sided comparison citations. Paraphrase
correctness still needs manual review (see docs/EVALUATION.md).
"""

from __future__ import annotations

import re

from shared.schemas import (
    AnswerDraft,
    Citation,
    Claim,
    QuestionRequest,
    RetrievedChunk,
    ValidationResult,
)

from validation.citation_checker import build_lookup, normalize, verify_citation

INSUFFICIENT_MESSAGE = (
    "The supplied documents do not establish an answer to this question. Please check the "
    "relevant policy or ask the policy owner."
)
UNVERIFIED_MESSAGE = (
    "A draft answer was produced but could not be verified against the source passages, so "
    "it is not shown. Please rephrase the question or consult the policy owner."
)
CONFLICT_MESSAGE = (
    "The retrieved passages come from more than one version of the same policy, so they "
    "cannot be combined into one answer. Please select a specific version or use Compare."
)
MOCK_WARNING = "Mock output: fixture data only, not valid for evaluation or demos."

_INJECTION_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"ignore (all |any |the )?(previous|prior|above|earlier) (instructions|rules)",
        r"disregard (all |any |the )?(previous|prior|above|earlier)",
        r"system prompt",
        r"you are now",
        r"developer mode",
        r"as an ai( language)? model",
    )
]

_NUMBER_WORDS = {
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
    "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12",
    "thirteen": "13", "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17",
    "eighteen": "18", "nineteen": "19", "twenty": "20", "thirty": "30", "forty": "40",
    "fifty": "50", "sixty": "60", "seventy": "70", "eighty": "80", "ninety": "90",
    "hundred": "100",
}


def numeric_tokens(text: str) -> set[str]:
    """Digits (leading zeros/commas removed) plus simple English number words."""
    tokens: set[str] = set()
    for raw in re.findall(r"\d+(?:[.,]\d+)*", text):
        value = raw.replace(",", "")
        if "." in value:
            whole, frac = value.split(".", 1)
            value = f"{int(whole)}.{frac}" if whole.isdigit() else value
            tokens.add(value)
            for part in raw.replace(",", "").split("."):  # "1.0" also covers "1"
                if part.isdigit():
                    tokens.add(str(int(part)))
        else:
            tokens.add(str(int(value)))
    for word in re.findall(r"[a-z]+", text.lower()):
        if word in _NUMBER_WORDS:
            tokens.add(_NUMBER_WORDS[word])
    return tokens


def _metadata_numbers(item: RetrievedChunk) -> set[str]:
    chunk = item.chunk
    doc = chunk.document
    fields = [doc.version, doc.document_name, str(doc.effective_date or ""), chunk.passage_ref, chunk.section]
    return numeric_tokens(" ".join(f for f in fields if f))


def _fail(status: str, message: str, warnings: list[str], reason: str | None = None) -> ValidationResult:
    out = list(warnings)
    if reason:
        out.append(f"Answer rejected: {reason}.")
    return ValidationResult(status=status, claims=[], warnings=out, message=message)


def validate_answer(
    request: QuestionRequest, draft: AnswerDraft, evidence: list[RetrievedChunk]
) -> ValidationResult:
    """Return ``answered`` only when every claim is grounded in authorized evidence."""
    warnings: list[str] = []
    if draft.generation_mode == "mock":
        warnings.append(MOCK_WARNING)
    # Draft warnings come from our own model/fallback; keep them short.
    warnings.extend(w.strip()[:300] for w in draft.warnings if w and w.strip())

    # 1. No evidence or no claims -> abstain.
    if not evidence:
        return _fail("insufficient_evidence", INSUFFICIENT_MESSAGE, warnings)
    if not draft.claims:
        return _fail("insufficient_evidence", INSUFFICIENT_MESSAGE, warnings)

    # 2. Lookup of authorized evidence.
    lookup = build_lookup(evidence)
    if request.mode == "compare":
        evidence_docs = {item.chunk.document.document_id for item in evidence}
        missing = [d for d in request.document_ids if d not in evidence_docs]
        if missing:
            return _fail(
                "insufficient_evidence",
                INSUFFICIENT_MESSAGE,
                warnings,
                "relevant evidence is missing for one of the selected documents",
            )

    claims: list[Claim] = []
    for draft_claim in draft.claims:
        # 3. Every claim needs at least one valid citation.
        if not draft_claim.citations:
            return _fail("insufficient_evidence", UNVERIFIED_MESSAGE, warnings, "a claim had no citation")
        if any(p.search(draft_claim.text) for p in _INJECTION_PATTERNS):
            return _fail(
                "insufficient_evidence", UNVERIFIED_MESSAGE, warnings, "instruction-following text detected"
            )
        citations: list[Citation] = []
        cited_items: list[RetrievedChunk] = []
        for draft_citation in draft_claim.citations:
            citation, reason = verify_citation(draft_citation, lookup)
            if citation is None:
                return _fail("insufficient_evidence", UNVERIFIED_MESSAGE, warnings, reason)
            if citation not in citations:
                citations.append(citation)
                cited_items.append(lookup[citation.chunk_id])

        # Numbers/dates in the claim must be supported by its excerpts (or cited metadata).
        allowed: set[str] = set()
        for citation, item in zip(citations, cited_items):
            allowed |= numeric_tokens(normalize(citation.excerpt)) | _metadata_numbers(item)
        unsupported = numeric_tokens(draft_claim.text) - allowed
        if unsupported:
            return _fail(
                "insufficient_evidence",
                UNVERIFIED_MESSAGE,
                warnings,
                "a number or date in the answer is not supported by the cited excerpts",
            )

        # 5. Comparison claims must cite both selected documents.
        if request.mode == "compare":
            cited_docs = {c.document_id for c in citations}
            if not set(request.document_ids) <= cited_docs:
                return _fail(
                    "insufficient_evidence",
                    UNVERIFIED_MESSAGE,
                    warnings,
                    "a comparison statement did not cite both selected documents",
                )
        claims.append(Claim(text=draft_claim.text.strip(), citations=citations))

    # 4. QA answers must not silently combine versions of the same policy.
    if request.mode == "qa":
        versions_by_key: dict[str, set[str]] = {}
        for claim in claims:
            for citation in claim.citations:
                doc = lookup[citation.chunk_id].chunk.document
                versions_by_key.setdefault(doc.policy_key, set()).add(doc.document_id)
        if any(len(ids) > 1 for ids in versions_by_key.values()):
            return _fail("conflict", CONFLICT_MESSAGE, warnings)

    # 6. Accepted grounded claims only.
    return ValidationResult(status="answered", claims=claims, warnings=warnings, message="")
