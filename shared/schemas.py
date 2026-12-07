from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Literal, Optional
from pydantic import BaseModel, Field


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class UserContext(BaseModel):
    user_id: str
    role: str  # Trusted server-side identity; never a free-form UI selection


class DocumentMeta(BaseModel):
    document_id: str
    document_name: str
    policy_key: str
    version: Optional[str] = None
    effective_date: Optional[date] = None
    approval_status: Literal["approved", "superseded", "unknown"] = "unknown"
    allowed_roles: list[str] = Field(default_factory=list)  # empty = deny


class UploadInput(BaseModel):
    filename: str
    content: bytes
    metadata: DocumentMeta


class PolicyChunk(BaseModel):
    chunk_id: str
    document: DocumentMeta
    chunk_text: str
    page_number: Optional[int] = None
    section: Optional[str] = None
    passage_ref: str  # Nonempty location (e.g. "Page 2, Para 3")


class RetrievedChunk(BaseModel):
    chunk: PolicyChunk
    similarity_score: float = Field(..., ge=-1.0, le=1.0)


class QuestionRequest(BaseModel):
    question: str = Field(..., min_length=1)
    mode: Literal["qa", "compare"] = "qa"
    document_ids: list[str] = Field(default_factory=list)


class Citation(BaseModel):
    chunk_id: str
    document_id: str
    document_name: str
    version: Optional[str] = None
    page_number: Optional[int] = None
    section: Optional[str] = None
    passage_ref: str
    excerpt: str


class Claim(BaseModel):
    text: str
    citations: list[Citation] = Field(default_factory=list)


class AnswerDraft(BaseModel):
    claims: list[Claim] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    generation_mode: Literal["llm", "extractive", "mock", "none"] = "llm"


class ValidationResult(BaseModel):
    status: Literal["answered", "conflict", "insufficient_evidence", "error"]
    claims: list[Claim] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class AnswerResponse(BaseModel):
    request_id: str
    answer: str
    status: Literal["answered", "conflict", "insufficient_evidence", "error"]
    citations: list[Citation] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    generation_mode: Literal["llm", "extractive", "mock", "none"] = "llm"
    response_time_ms: float = 0.0


class FeedbackInput(BaseModel):
    request_id: str
    rating: Literal["useful", "incorrect"]
    comment: Optional[str] = None