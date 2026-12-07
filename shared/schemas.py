"""PolicyIQ shared contract (Contract v1.1).

Single source of truth for every typed object exchanged between modules.
This module must stay independent of Streamlit, ChromaDB and Gemini.
"""

from __future__ import annotations

from datetime import date, datetime
from pathlib import PurePath
from typing import Annotated, Literal

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

CONTRACT_VERSION = "1.1"

# ---------------------------------------------------------------------------
# Aliases
# ---------------------------------------------------------------------------
Role = Literal["employee", "auditor", "admin"]
Status = Literal["answered", "conflict", "insufficient_evidence", "error"]
GenerationMode = Literal["llm", "extractive", "mock", "none"]
ApprovalStatus = Literal["approved", "superseded", "unknown"]
QuestionMode = Literal["qa", "compare"]
Rating = Literal["useful", "incorrect"]

NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

ALLOWED_EXTENSIONS = (".pdf", ".docx", ".txt")
MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MiB
MAX_DOCUMENTS_PER_WORKSPACE = 20
MAX_QUESTION_CHARS = 2000
MAX_COMMENT_CHARS = 500


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# Identity and retrieval (section 3)
# ---------------------------------------------------------------------------
class UserContext(_Model):
    """Server-created after credential validation. Never built from user-supplied role."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    user_id: NonEmptyStr
    role: Role
    workspace_id: NonEmptyStr


class UploadMeta(_Model):
    document_name: NonEmptyStr
    policy_key: NonEmptyStr
    version: str | None = None
    effective_date: date | None = None
    approval_status: ApprovalStatus = "unknown"
    allowed_roles: list[Role] = Field(default_factory=list)

    @field_validator("version")
    @classmethod
    def _blank_version_is_none(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        return value or None

    @field_validator("allowed_roles")
    @classmethod
    def _dedupe_roles(cls, value: list[Role]) -> list[Role]:
        return list(dict.fromkeys(value))


class DocumentMeta(UploadMeta):
    document_id: NonEmptyStr


class UploadInput(_Model):
    filename: NonEmptyStr
    content: bytes
    metadata: UploadMeta

    @field_validator("filename")
    @classmethod
    def _check_extension(cls, value: str) -> str:
        name = PurePath(value).name
        if not name.lower().endswith(ALLOWED_EXTENSIONS):
            raise ValueError("Only .pdf, .docx and .txt files are accepted.")
        return name

    @field_validator("content")
    @classmethod
    def _check_size(cls, value: bytes) -> bytes:
        if len(value) > MAX_UPLOAD_BYTES:
            raise ValueError("File exceeds the 5 MiB limit.")
        return value

    @property
    def extension(self) -> str:
        return PurePath(self.filename).suffix.lower()


class PolicyChunk(_Model):
    chunk_id: NonEmptyStr
    document: DocumentMeta
    chunk_text: NonEmptyStr
    page_number: int | None = Field(default=None, ge=1)
    section: str | None = None
    passage_ref: NonEmptyStr


class RetrievedChunk(_Model):
    chunk: PolicyChunk
    similarity_score: float = Field(ge=-1.0, le=1.0)


class QuestionRequest(_Model):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    mode: QuestionMode = "qa"
    document_ids: list[NonEmptyStr] = Field(default_factory=list)

    @field_validator("question", mode="before")
    @classmethod
    def _strip_question(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value

    @model_validator(mode="after")
    def _check_mode(self) -> "QuestionRequest":
        if self.mode == "compare":
            if len(self.document_ids) != 2 or len(set(self.document_ids)) != 2:
                raise ValueError("Compare mode requires exactly two distinct document IDs.")
        return self


# ---------------------------------------------------------------------------
# Generation and audit (section 4)
# ---------------------------------------------------------------------------
class DraftCitation(_Model):
    chunk_id: NonEmptyStr
    excerpt: NonEmptyStr


class DraftClaim(_Model):
    text: NonEmptyStr
    citations: list[DraftCitation] = Field(default_factory=list)


class AnswerDraft(_Model):
    claims: list[DraftClaim] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    generation_mode: GenerationMode = "none"


class Citation(_Model):
    chunk_id: NonEmptyStr
    document_id: NonEmptyStr
    document_name: NonEmptyStr
    version: str | None = None
    page_number: int | None = None
    section: str | None = None
    passage_ref: NonEmptyStr
    excerpt: NonEmptyStr


class Claim(_Model):
    text: NonEmptyStr
    citations: list[Citation] = Field(min_length=1)


class ValidationResult(_Model):
    status: Status
    claims: list[Claim] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    message: str = ""


class AnswerResponse(_Model):
    request_id: NonEmptyStr
    answer: str
    status: Status
    citations: list[Citation] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    generation_mode: GenerationMode = "none"
    response_time_ms: float = Field(ge=0)


class FeedbackInput(_Model):
    request_id: NonEmptyStr
    rating: Rating
    comment: str | None = Field(default=None, max_length=MAX_COMMENT_CHARS)

    @field_validator("comment", mode="before")
    @classmethod
    def _blank_comment_is_none(cls, value: object) -> object:
        if isinstance(value, str):
            value = value.strip()
            return value or None
        return value


class AuditRecord(_Model):
    request_id: NonEmptyStr
    user_id: NonEmptyStr
    workspace_id: NonEmptyStr
    role: Role
    request: QuestionRequest
    evidence: list[RetrievedChunk] = Field(default_factory=list)
    response: AnswerResponse
    model_id: str | None = None
    created_at: AwareDatetime
    feedback: list[FeedbackInput] = Field(default_factory=list)


__all__ = [
    "ALLOWED_EXTENSIONS",
    "AnswerDraft",
    "AnswerResponse",
    "ApprovalStatus",
    "AuditRecord",
    "CONTRACT_VERSION",
    "Citation",
    "Claim",
    "DocumentMeta",
    "DraftCitation",
    "DraftClaim",
    "FeedbackInput",
    "GenerationMode",
    "MAX_DOCUMENTS_PER_WORKSPACE",
    "MAX_UPLOAD_BYTES",
    "PolicyChunk",
    "QuestionRequest",
    "RetrievedChunk",
    "Role",
    "Status",
    "UploadInput",
    "UploadMeta",
    "UserContext",
    "ValidationResult",
    "date",
    "datetime",
]
