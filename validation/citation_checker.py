import re
from typing import Optional
from shared.schemas import Citation, RetrievedChunk


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().lower()


def verify_and_rebuild_citation(
    raw_citation: Citation,
    evidence_map: dict[str, RetrievedChunk],
) -> Optional[Citation]:
    """
    Validates a single citation against retrieved authorized evidence.
    Returns a reconstructed Citation using trusted chunk metadata, or None if invalid.
    """
    matched = evidence_map.get(raw_citation.chunk_id)
    if not matched:
        return None

    chunk = matched.chunk
    excerpt = (raw_citation.excerpt or "").strip()
    if not excerpt:
        return None

    # Verify verbatim substring after whitespace normalization
    norm_excerpt = normalize_whitespace(excerpt)
    norm_chunk = normalize_whitespace(chunk.chunk_text)
    if len(norm_excerpt) < 8 or norm_excerpt not in norm_chunk:
        return None

    # Reconstruct citation purely from trusted PolicyChunk metadata
    return Citation(
        chunk_id=chunk.chunk_id,
        document_id=chunk.document.document_id,
        document_name=chunk.document.document_name,
        version=chunk.document.version,
        page_number=chunk.page_number,
        section=chunk.section,
        passage_ref=chunk.passage_ref,
        excerpt=excerpt,
    )