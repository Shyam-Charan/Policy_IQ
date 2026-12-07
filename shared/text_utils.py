"""Text helpers shared by the loader and chunker (no external dependencies)."""

from __future__ import annotations

import re

# "Section 4: Claims", "SECTION 4 - Claims", "4. Claims submission", "4.2 Receipts", "# Claims"
_HEADING_PATTERNS = (
    re.compile(r"^#{1,6}\s+\S.*$"),
    re.compile(r"^(section|clause|article|part)\s+\d+[a-z]?(\.\d+)*\b.*$", re.IGNORECASE),
    re.compile(r"^\d+(\.\d+)*[.)]?\s+[A-Z][^.!?]*$"),
)
_MAX_HEADING_CHARS = 90


def normalize_ws(text: str) -> str:
    """Collapse all whitespace runs to a single space and strip."""
    return re.sub(r"\s+", " ", text).strip()


def clean_text(text: str) -> str:
    """Normalize line endings, drop NUL/control chars, trim trailing spaces per line."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = re.sub(r"[\x01-\x08\x0b\x0c\x0e-\x1f]", "", text)
    lines = [line.rstrip() for line in text.split("\n")]
    return "\n".join(lines).strip()


def is_heading(line: str) -> bool:
    """Heuristic heading detector for policy documents. Never invents sections."""
    line = line.strip()
    if not line or len(line) > _MAX_HEADING_CHARS:
        return False
    if any(p.match(line) for p in _HEADING_PATTERNS):
        return True
    # Short ALL-CAPS line with at least two letters, e.g. "ANNUAL LEAVE"
    letters = [c for c in line if c.isalpha()]
    return len(letters) >= 4 and line.upper() == line and not line.endswith(".")


def heading_label(line: str) -> str:
    """Readable section label from a heading line."""
    return line.strip().lstrip("#").strip().rstrip(":").strip()


def split_sections(text: str) -> list[tuple[str | None, str]]:
    """Split text into (section_label, section_text) pairs at heading lines.

    The heading line stays inside its section text so chunks keep their context.
    Text before the first heading has section ``None``.
    """
    sections: list[tuple[str | None, list[str]]] = []
    current_label: str | None = None
    current_lines: list[str] = []
    for line in text.split("\n"):
        if is_heading(line):
            if any(part.strip() for part in current_lines):
                sections.append((current_label, current_lines))
            current_label = heading_label(line)
            current_lines = [line]
        else:
            current_lines.append(line)
    if any(part.strip() for part in current_lines):
        sections.append((current_label, current_lines))
    return [(label, "\n".join(lines).strip()) for label, lines in sections]
