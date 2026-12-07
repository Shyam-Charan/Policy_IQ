"""Scoped audit trail and reviewer feedback (FR-08).

Every read and write is filtered by user_id AND workspace_id.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime

from shared.errors import PolicyError
from shared.schemas import (
    AnswerResponse,
    AuditRecord,
    DocumentMeta,
    FeedbackInput,
    QuestionRequest,
    RetrievedChunk,
    UserContext,
)

from services.database import connect, utc_now_iso

AUDIT_LIST_LIMIT = 100


def _dump(model) -> str:
    return json.dumps(model.model_dump(mode="json"), ensure_ascii=False)


def save_audit(
    user: UserContext,
    request: QuestionRequest,
    evidence: list[RetrievedChunk],
    response: AnswerResponse,
    model_id: str | None = None,
) -> None:
    """Persist one request with the evidence actually used. Raises PolicyError(storage_error)."""
    try:
        with connect() as conn:
            conn.execute(
                "INSERT INTO audit (request_id, workspace_id, user_id, role, request_json, "
                "evidence_json, response_json, model_id, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    response.request_id,
                    user.workspace_id,
                    user.user_id,
                    user.role,
                    _dump(request),
                    json.dumps([e.model_dump(mode="json") for e in evidence], ensure_ascii=False),
                    _dump(response),
                    model_id,
                    utc_now_iso(),
                ),
            )
    except Exception as exc:
        raise PolicyError("storage_error", "The audit record could not be saved.") from exc


def save_feedback(user: UserContext, feedback: FeedbackInput) -> None:
    """Attach reviewer feedback to one of the user's own audit records."""
    try:
        with connect() as conn:
            owner = conn.execute(
                "SELECT 1 FROM audit WHERE request_id = ? AND user_id = ? AND workspace_id = ?",
                (feedback.request_id, user.user_id, user.workspace_id),
            ).fetchone()
            if owner is None:
                raise PolicyError("invalid_input", "Feedback could not be recorded for this request.")
            conn.execute(
                "INSERT INTO feedback (feedback_id, request_id, workspace_id, user_id, rating, "
                "comment, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    uuid.uuid4().hex,
                    feedback.request_id,
                    user.workspace_id,
                    user.user_id,
                    feedback.rating,
                    feedback.comment,
                    utc_now_iso(),
                ),
            )
    except PolicyError:
        raise
    except Exception as exc:
        raise PolicyError("storage_error", "Feedback could not be saved.") from exc


def list_audit(user: UserContext) -> list[AuditRecord]:
    """The user's own records in the current workspace, newest first (max 100)."""
    try:
        with connect() as conn:
            rows = conn.execute(
                "SELECT * FROM audit WHERE user_id = ? AND workspace_id = ? "
                "ORDER BY created_at DESC LIMIT ?",
                (user.user_id, user.workspace_id, AUDIT_LIST_LIMIT),
            ).fetchall()
            feedback_rows = conn.execute(
                "SELECT request_id, rating, comment FROM feedback "
                "WHERE user_id = ? AND workspace_id = ? ORDER BY created_at",
                (user.user_id, user.workspace_id),
            ).fetchall()
    except Exception as exc:
        raise PolicyError("storage_error", "Audit records could not be loaded.") from exc

    feedback_by_request: dict[str, list[FeedbackInput]] = {}
    for row in feedback_rows:
        feedback_by_request.setdefault(row["request_id"], []).append(
            FeedbackInput(request_id=row["request_id"], rating=row["rating"], comment=row["comment"])
        )
    records: list[AuditRecord] = []
    for row in rows:
        records.append(
            AuditRecord(
                request_id=row["request_id"],
                user_id=row["user_id"],
                workspace_id=row["workspace_id"],
                role=row["role"],
                request=QuestionRequest.model_validate(json.loads(row["request_json"])),
                evidence=[RetrievedChunk.model_validate(e) for e in json.loads(row["evidence_json"])],
                response=AnswerResponse.model_validate(json.loads(row["response_json"])),
                model_id=row["model_id"],
                created_at=datetime.fromisoformat(row["created_at"]),
                feedback=feedback_by_request.get(row["request_id"], []),
            )
        )
    return records


def register_document(user: UserContext, document: DocumentMeta) -> None:
    """Mirror successfully indexed document metadata for this workspace."""
    try:
        with connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO documents (workspace_id, document_id, user_id, "
                "metadata_json, created_at) VALUES (?, ?, ?, ?, ?)",
                (user.workspace_id, document.document_id, user.user_id, _dump(document), utc_now_iso()),
            )
    except Exception as exc:
        raise PolicyError("storage_error", "Document metadata could not be saved.") from exc
