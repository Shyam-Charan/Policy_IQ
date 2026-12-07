"""Exact extractive fallback: return a verbatim policy sentence, or abstain.

Used when the LLM is not configured, unavailable, times out or returns malformed output.
It only quotes; it never paraphrases or infers.
"""

from __future__ import annotations

import re

from shared.schemas import DraftCitation, DraftClaim, RetrievedChunk

_STOPWORDS = frozenset(
    """a an the and or but if of to in on at by for with from as is are was were be been being
    do does did can could should would may might must shall will what when where which who whom
    whose why how this that these those it its i we you they he she them our your their there
    here any all each per not no yes than then so such into about over under within up out
    policy policies document documents please tell me say says state states according""".split()
)
_COMPARE_STOPWORDS = frozenset(
    "compare comparison difference differences different differ change changed changes "
    "version versions between old new current previous".split()
)
MIN_OVERLAP = 2
MIN_COVERAGE = 0.4


def _stem(token: str) -> str:
    for suffix, replacement in (("ies", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)] + replacement
    return token


def content_terms(text: str, extra_stopwords: frozenset[str] = frozenset()) -> set[str]:
    terms = set()
    for token in re.findall(r"[a-z0-9]+", text.lower()):
        if token in _STOPWORDS or token in extra_stopwords or len(token) < 3 and not token.isdigit():
            continue
        terms.add(_stem(token))
    return terms


def _sentences(text: str) -> list[str]:
    parts: list[str] = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        parts.extend(s.strip() for s in re.split(r"(?<=[.!?])\s+", line) if s.strip())
    return parts


def _is_body_sentence(sentence: str) -> bool:
    from shared.text_utils import is_heading  # noqa: PLC0415 - tiny pure helper

    if is_heading(sentence) or "|" in sentence:
        return False
    return len(sentence.split()) >= 4


def best_sentence(
    question: str,
    evidence: list[RetrievedChunk],
    extra_stopwords: frozenset[str] = frozenset(),
) -> tuple[str, RetrievedChunk] | None:
    """Most question-relevant verbatim sentence, if it is clearly relevant."""
    q_terms = content_terms(question, extra_stopwords)
    if not q_terms:
        return None
    best: tuple[tuple[int, float, float], str, RetrievedChunk] | None = None
    for item in evidence:
        for sentence in _sentences(item.chunk.chunk_text):
            if not _is_body_sentence(sentence):
                continue
            overlap = len(q_terms & content_terms(sentence))
            coverage = overlap / len(q_terms)
            if overlap < min(MIN_OVERLAP, len(q_terms)) or coverage < MIN_COVERAGE:
                continue
            key = (overlap, coverage, item.similarity_score)
            if best is None or key > best[0]:
                best = (key, sentence, item)
    return (best[1], best[2]) if best else None


def extractive_claims(question: str, evidence: list[RetrievedChunk]) -> list[DraftClaim]:
    found = best_sentence(question, evidence)
    if not found:
        return []
    sentence, item = found
    return [
        DraftClaim(
            text=sentence,
            citations=[DraftCitation(chunk_id=item.chunk.chunk_id, excerpt=sentence)],
        )
    ]


def _label(item: RetrievedChunk) -> str:
    doc = item.chunk.document
    return f"{doc.document_name} (version {doc.version})" if doc.version else doc.document_name


def extractive_comparison(
    question: str, side_a: list[RetrievedChunk], side_b: list[RetrievedChunk]
) -> list[DraftClaim]:
    """Quote the most relevant sentence from each side; abstain unless both exist."""
    found_a = best_sentence(question, side_a, _COMPARE_STOPWORDS)
    found_b = best_sentence(question, side_b, _COMPARE_STOPWORDS)
    if not found_a or not found_b:
        return []
    (sent_a, item_a), (sent_b, item_b) = found_a, found_b
    text = f'{_label(item_a)} states: "{sent_a}" {_label(item_b)} states: "{sent_b}"'
    return [
        DraftClaim(
            text=text,
            citations=[
                DraftCitation(chunk_id=item_a.chunk.chunk_id, excerpt=sent_a),
                DraftCitation(chunk_id=item_b.chunk.chunk_id, excerpt=sent_b),
            ],
        )
    ]
