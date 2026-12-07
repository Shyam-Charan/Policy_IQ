"""Extract located text blocks from PDF, DOCX and TXT policy documents (FR-01).

``load_document`` returns *source blocks* (one PolicyChunk per page / section / table
row). ``ingestion.chunker.chunk_document`` then splits each block into final chunks.
Block ``chunk_id`` values are ``<document_id>:<block token>``; the chunker appends
``:<chunk index>``.
"""

from __future__ import annotations

import io

from shared.errors import PolicyError
from shared.schemas import DocumentMeta, PolicyChunk, UploadInput

from shared.text_utils import clean_text, heading_label, is_heading

_UNREADABLE = "The file could not be read. Upload a valid, unencrypted PDF, DOCX or TXT file."
_NO_TEXT = (
    "No extractable text was found. Scanned or image-only documents are not supported."
)


def load_document(upload: UploadInput, document: DocumentMeta) -> list[PolicyChunk]:
    """Read ``upload.content`` and return located text blocks for ``document``."""
    if not upload.content:
        raise PolicyError("invalid_input", "The uploaded file is empty.")
    extension = upload.extension
    if extension == ".pdf":
        blocks = _load_pdf(upload.content, document)
    elif extension == ".docx":
        blocks = _load_docx(upload.content, document)
    elif extension == ".txt":
        blocks = _load_txt(upload.content, document)
    else:  # pragma: no cover - UploadInput already restricts extensions
        raise PolicyError("invalid_input", "Unsupported file type.")
    if not blocks:
        raise PolicyError("invalid_input", _NO_TEXT)
    return blocks


# ---------------------------------------------------------------------------
# PDF: one block per non-empty page, page_number 1-based, passage_ref "page N".
# ---------------------------------------------------------------------------
def _load_pdf(content: bytes, document: DocumentMeta) -> list[PolicyChunk]:
    try:
        from pypdf import PdfReader  # noqa: PLC0415

        reader = PdfReader(io.BytesIO(content))
        if reader.is_encrypted:
            try:
                ok = reader.decrypt("")
            except Exception as exc:
                raise PolicyError("invalid_input", "Encrypted PDFs are not supported.") from exc
            if not ok:
                raise PolicyError("invalid_input", "Encrypted PDFs are not supported.")
        pages = [page.extract_text() or "" for page in reader.pages]
    except PolicyError:
        raise
    except Exception as exc:
        raise PolicyError("invalid_input", _UNREADABLE) from exc

    blocks: list[PolicyChunk] = []
    for number, raw in enumerate(pages, start=1):
        text = clean_text(raw)
        if not text:
            continue
        blocks.append(
            PolicyChunk(
                chunk_id=f"{document.document_id}:p{number}",
                document=document,
                chunk_text=text,
                page_number=number,
                section=None,  # the chunker detects headings inside the page
                passage_ref=f"page {number}",
            )
        )
    return blocks


# ---------------------------------------------------------------------------
# DOCX: paragraphs grouped by heading ("paragraphs N-M"), tables per row.
# DOCX page layout is unknown, so page_number stays None.
# ---------------------------------------------------------------------------
def _is_docx_heading(paragraph, text: str) -> bool:
    style = (getattr(paragraph.style, "name", "") or "").lower()
    return style.startswith("heading") or style == "title" or is_heading(text)


def _paragraph_range(first: int, last: int) -> str:
    return f"paragraph {first}" if first == last else f"paragraphs {first}-{last}"


def _load_docx(content: bytes, document: DocumentMeta) -> list[PolicyChunk]:
    try:
        from docx import Document  # noqa: PLC0415
        from docx.table import Table  # noqa: PLC0415

        doc = Document(io.BytesIO(content))
        items = list(doc.iter_inner_content())
    except Exception as exc:
        raise PolicyError("invalid_input", _UNREADABLE) from exc

    blocks: list[PolicyChunk] = []
    section: str | None = None
    lines: list[str] = []
    first_para = last_para = 0
    para_no = 0
    table_no = 0
    section_no = 0

    def flush() -> None:
        nonlocal lines, section_no
        text = clean_text("\n".join(lines))
        if text:
            section_no += 1
            blocks.append(
                PolicyChunk(
                    chunk_id=f"{document.document_id}:s{section_no}",
                    document=document,
                    chunk_text=text,
                    page_number=None,
                    section=section,
                    passage_ref=_paragraph_range(first_para, last_para),
                )
            )
        lines = []

    for item in items:
        if isinstance(item, Table):
            flush()
            table_no += 1
            for row_no, row in enumerate(item.rows, start=1):
                cells: list[str] = []
                for cell in row.cells:
                    value = clean_text(cell.text)
                    if value and (not cells or cells[-1] != value):  # merged cells repeat
                        cells.append(value)
                if not cells:
                    continue
                blocks.append(
                    PolicyChunk(
                        chunk_id=f"{document.document_id}:t{table_no}r{row_no}",
                        document=document,
                        chunk_text=" | ".join(cells),
                        page_number=None,
                        section=section,
                        passage_ref=f"table {table_no} row {row_no}",
                    )
                )
            continue

        text = clean_text(item.text)
        if not text:
            continue
        para_no += 1
        if _is_docx_heading(item, text):
            flush()
            section = heading_label(text)
            first_para = last_para = para_no
            lines = [text]
            continue
        if not lines:
            first_para = para_no
        last_para = para_no
        lines.append(text)
    flush()
    return blocks


# ---------------------------------------------------------------------------
# TXT: UTF-8 (BOM tolerated); blocks per detected section with "lines A-B".
# ---------------------------------------------------------------------------
def _load_txt(content: bytes, document: DocumentMeta) -> list[PolicyChunk]:
    try:
        decoded = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise PolicyError("invalid_input", "Text files must be UTF-8 encoded.") from exc
    raw_lines = decoded.replace("\r\n", "\n").replace("\r", "\n").split("\n")

    blocks: list[PolicyChunk] = []
    section: str | None = None
    current: list[tuple[int, str]] = []
    section_no = 0

    def flush() -> None:
        nonlocal current, section_no
        numbered = [(n, line) for n, line in current if line.strip()]
        if numbered:
            text = clean_text("\n".join(line for _, line in current))
            if text:
                section_no += 1
                first, last = numbered[0][0], numbered[-1][0]
                ref = f"line {first}" if first == last else f"lines {first}-{last}"
                blocks.append(
                    PolicyChunk(
                        chunk_id=f"{document.document_id}:s{section_no}",
                        document=document,
                        chunk_text=text,
                        page_number=None,
                        section=section,
                        passage_ref=ref,
                    )
                )
        current = []

    for number, line in enumerate(raw_lines, start=1):
        if is_heading(line):
            flush()
            section = heading_label(line)
        current.append((number, line))
    flush()
    return blocks
