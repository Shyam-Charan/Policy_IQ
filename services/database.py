"""SQLite storage for document metadata, audit records and feedback (FR-08).

Short-lived connections (never shared across Streamlit threads), parameterised SQL only,
foreign keys on, UTC ISO-8601 timestamps.
"""

from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from shared import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    workspace_id  TEXT NOT NULL,
    document_id   TEXT NOT NULL,
    user_id       TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    created_at    TEXT NOT NULL,
    PRIMARY KEY (workspace_id, document_id)
);
CREATE TABLE IF NOT EXISTS audit (
    request_id    TEXT PRIMARY KEY,
    workspace_id  TEXT NOT NULL,
    user_id       TEXT NOT NULL,
    role          TEXT NOT NULL,
    request_json  TEXT NOT NULL,
    evidence_json TEXT NOT NULL,
    response_json TEXT NOT NULL,
    model_id      TEXT,
    created_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_audit_owner ON audit (user_id, workspace_id, created_at);
CREATE TABLE IF NOT EXISTS feedback (
    feedback_id   TEXT PRIMARY KEY,
    request_id    TEXT NOT NULL REFERENCES audit (request_id) ON DELETE CASCADE,
    workspace_id  TEXT NOT NULL,
    user_id       TEXT NOT NULL,
    rating        TEXT NOT NULL CHECK (rating IN ('useful', 'incorrect')),
    comment       TEXT,
    created_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_feedback_request ON feedback (request_id);
"""

_initialized: set[str] = set()
_init_lock = threading.Lock()


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def utc_now_iso() -> str:
    return utc_now().isoformat()


def _db_path() -> Path:
    path = Path(config.AUDIT_DB)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def init_db() -> None:
    """Create tables if needed (idempotent)."""
    path = _db_path()
    key = str(path.resolve())
    with _init_lock:
        if key in _initialized and path.exists():
            return
        conn = sqlite3.connect(path, timeout=10)
        try:
            conn.executescript(SCHEMA)
            conn.commit()
        finally:
            conn.close()
        _initialized.add(key)


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    """Open a short-lived connection; commits on success, rolls back on error."""
    init_db()
    conn = sqlite3.connect(_db_path(), timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
