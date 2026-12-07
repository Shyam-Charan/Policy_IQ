"""Verify draft citations against authorized evidence and rebuild trusted Citation metadata.

Excerpt matching rule (documented): an excerpt matches if it is an exact substring of the
chunk text, or if it matches after both strings are normalised with Unicode NFKC, curly
quotes/dashes mapped to ASCII and all whitespace collapsed to single spaces. Nothing else
is "repaired".
"""

from __future__ import annotations

import re
import unicodedata

from shared.schemas import Citation, DraftCitation, RetrievedChunk

_CHAR_MAP = str.maketrans(
    {
        "‘": "'",
        "’": "'",
        "“": '"',
        "”": '"',
        "–": "-",
        "—": "-",
        " ": " ",
    }
)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_CHAR_MAP)
    return re.sub(r"\s+", " ", text).strip()


def build_lookup(evidence: list[RetrievedChunk]) -> dict[str, RetrievedChunk]:
    return {item.chunk.chunk_id: item for item in evidence}


def match_excerpt(excerpt: str, chunk_text: str) -> str | None:
    """Return the verified excerpt text, or None when it is not in the chunk."""
    excerpt = excerpt.strip()
    if not excerpt:
        return None
    if excerpt in chunk_text:
        return excerpt
    normalized = normalize(excerpt)
    if normalized and normalized in normalize(chunk_text):
        return normalized
    return None


def verify_citation(
    draft: DraftCitation, lookup: dict[str, RetrievedChunk]
) -> tuple[Citation | None, str | None]:
    """Return (Citation, None) when valid, else (None, safe reason)."""
    item = lookup.get(draft.chunk_id)
    if item is None:
        return None, "a citation referenced a passage that was not in the authorized evidence"
    excerpt = match_excerpt(draft.excerpt, item.chunk.chunk_text)
    if excerpt is None:
        return None, "a cited excerpt does not appear verbatim in its source passage"
    chunk = item.chunk
    doc = chunk.document
    return (
        Citation(
            chunk_id=chunk.chunk_id,
            document_id=doc.document_id,
            document_name=doc.document_name,
            version=doc.version,
            page_number=chunk.page_number,
            section=chunk.section,
            passage_ref=chunk.passage_ref,
            excerpt=excerpt,
        ),
        None,
    )
