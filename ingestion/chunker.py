"""Split source blocks into retrieval chunks without crossing pages or sections (FR-02)."""

from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter

from shared import config
from shared.schemas import PolicyChunk

from shared.text_utils import split_sections


def _splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", "; ", " ", ""],
        keep_separator="end",
        strip_whitespace=True,
    )


def chunk_document(blocks: list[PolicyChunk]) -> list[PolicyChunk]:
    """Return chunks with deterministic IDs ``<block chunk_id>:<zero-based index>``.

    Each block is split independently, so a chunk never spans two pages, sections or
    table rows. Blocks without a known section (PDF pages) are first split at detected
    heading lines; the heading becomes the chunk's ``section``.
    """
    splitter = _splitter()
    chunks: list[PolicyChunk] = []
    seen: set[str] = set()
    for block in blocks:
        if block.section is None:
            sections = split_sections(block.chunk_text)
        else:
            sections = [(block.section, block.chunk_text)]
        index = 0
        for section, text in sections:
            for piece in splitter.split_text(text):
                piece = piece.strip()
                if not piece:
                    continue
                chunk_id = f"{block.chunk_id}:{index}"
                if chunk_id in seen:  # pragma: no cover - defensive
                    raise ValueError(f"Duplicate chunk id {chunk_id}")
                seen.add(chunk_id)
                chunks.append(
                    block.model_copy(
                        update={"chunk_id": chunk_id, "chunk_text": piece, "section": section}
                    )
                )
                index += 1
    return chunks
