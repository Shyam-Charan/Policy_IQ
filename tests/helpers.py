"""Fixture builders shared by all test packages (synthetic data only)."""

from __future__ import annotations

from datetime import date

from shared.schemas import DocumentMeta, PolicyChunk, RetrievedChunk, UploadMeta

ALL_ROLES = ["employee", "auditor", "admin"]


def make_doc(document_id: str = "travel_v2", **overrides) -> DocumentMeta:
    data = dict(
        document_id=document_id,
        document_name="Travel Policy",
        policy_key="travel",
        version="2",
        effective_date=date(2025, 1, 1),
        approval_status="approved",
        allowed_roles=list(ALL_ROLES),
    )
    data.update(overrides)
    return DocumentMeta(**data)


def make_meta(**overrides) -> UploadMeta:
    data = make_doc().model_dump()
    data.pop("document_id")
    data.update(overrides)
    return UploadMeta(**data)


def make_chunk(
    chunk_id: str = "travel_v2:p1:0",
    text: str = "Section 4: Claims\nClaims must be submitted within 15 days of trip completion.",
    document: DocumentMeta | None = None,
    score: float = 0.8,
    page: int | None = 1,
    section: str | None = "Section 4: Claims",
    passage_ref: str = "page 1",
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=PolicyChunk(
            chunk_id=chunk_id,
            document=document or make_doc(),
            chunk_text=text,
            page_number=page,
            section=section,
            passage_ref=passage_ref,
        ),
        similarity_score=score,
    )


def leave_docs() -> tuple[DocumentMeta, DocumentMeta]:
    v1 = make_doc(
        "leave_v1", document_name="Leave Policy", policy_key="leave", version="1",
        effective_date=date(2023, 4, 1), approval_status="superseded",
    )
    v2 = make_doc(
        "leave_v2", document_name="Leave Policy", policy_key="leave", version="2",
        effective_date=date(2025, 4, 1),
    )
    return v1, v2


def leave_evidence() -> list[RetrievedChunk]:
    v1, v2 = leave_docs()
    return [
        make_chunk(
            "leave_v1:s2:0",
            "Section 1: Annual Leave\nFull-time employees are entitled to 18 days of paid annual leave per calendar year.",
            v1, 0.7, None, "Section 1: Annual Leave", "paragraphs 3-5",
        ),
        make_chunk(
            "leave_v2:s2:0",
            "Section 1: Annual Leave\nFull-time employees are entitled to 24 days of paid annual leave per calendar year.",
            v2, 0.72, None, "Section 1: Annual Leave", "paragraphs 3-5",
        ),
    ]
