"""Orchestration service: workspace bootstrap, ingestion, version selection, Q&A, compare.

Call order for a question: authorize -> select versions -> retrieve (M3) -> evidence
threshold -> generate (M2) -> validate (M1) -> audit (M4). The model is never called on
empty or weak evidence, and unauthorized documents never reach retrieval, the LLM or logs.
"""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from time import perf_counter

from shared import config
from shared.errors import PolicyError
from shared.schemas import (
    MAX_DOCUMENTS_PER_WORKSPACE,
    AnswerResponse,
    Citation,
    DocumentMeta,
    QuestionRequest,
    RetrievedChunk,
    UploadInput,
    UploadMeta,
    UserContext,
)

from ai_engine.comparison import compare_policies
from ai_engine.llm import model_id as llm_model_id
from ai_engine.rag_chain import generate_answer
from ingestion.chunker import chunk_document
from ingestion.document_loader import load_document
from ingestion.vector_store import IndexRegistry, index_document, list_indexed_documents, retrieve_chunks
from services.access_control import authorized_documents
from services.audit import register_document, save_audit
from validation.guardrails import INSUFFICIENT_MESSAGE, validate_answer

logger = logging.getLogger(__name__)

# A non-current document "competes" with current evidence when its best score is within
# this margin of the best current score (heuristic, tuned on the sample set).
VERSION_MARGIN = 0.05
GENERIC_ERROR = "The request could not be completed. Please try again or contact the administrator."
FORBIDDEN_MESSAGE = "One or more selected documents are not available to you."
AUDIT_FAILED_WARNING = "This answer could not be saved to the audit log."

_ERROR_STATUS = {
    "invalid_input": "error",
    "forbidden": "error",
    "conflict": "conflict",
    "no_evidence": "insufficient_evidence",
    "provider_error": "error",
    "storage_error": "error",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def utc_today() -> date:
    return datetime.now(timezone.utc).date()


def _check_workspace(user: UserContext, registry: IndexRegistry) -> None:
    if registry is None or registry.workspace_id != user.workspace_id:
        raise PolicyError("forbidden", "This session's workspace is invalid. Please log in again.")


def _label(doc: DocumentMeta) -> str:
    version = f"version {doc.version}" if doc.version else "version unknown"
    return f"{doc.document_name} ({version})"


def _status_label(doc: DocumentMeta) -> str:
    when = doc.effective_date.isoformat() if doc.effective_date else "unknown"
    return f"{_label(doc)}: approval status {doc.approval_status}, effective date {when}"


def _filter(evidence: list[RetrievedChunk]) -> list[RetrievedChunk]:
    return [e for e in evidence if e.similarity_score >= config.MIN_SIMILARITY]


# ---------------------------------------------------------------------------
# Version planning (FR-04)
# ---------------------------------------------------------------------------
@dataclass
class VersionPlan:
    """Per-document state: current | older | superseded | future | unknown | conflict."""

    state: dict[str, str] = field(default_factory=dict)
    current_by_key: dict[str, str] = field(default_factory=dict)
    conflicts_by_key: dict[str, list[str]] = field(default_factory=dict)


def plan_versions(documents: list[DocumentMeta], as_of: date) -> VersionPlan:
    """Pick at most one current approved version per policy_key; never guess on ties."""
    plan = VersionPlan()
    groups: dict[str, list[DocumentMeta]] = {}
    for doc in documents:
        groups.setdefault(doc.policy_key, []).append(doc)

    for key, docs in groups.items():
        eligible = [
            d for d in docs
            if d.approval_status == "approved" and d.effective_date and d.effective_date <= as_of
        ]
        undated_approved = [d for d in docs if d.approval_status == "approved" and d.effective_date is None]
        conflicted: list[DocumentMeta] = []
        current: DocumentMeta | None = None
        if eligible:
            latest = max(d.effective_date for d in eligible)
            top = [d for d in eligible if d.effective_date == latest]
            if len(top) > 1 or undated_approved:
                conflicted = top + undated_approved
            else:
                current = top[0]
        for d in docs:
            if current is not None and d.document_id == current.document_id:
                state = "current"
            elif d in conflicted:
                state = "conflict"
            elif d.approval_status == "superseded":
                state = "superseded"
            elif d.approval_status == "approved" and d.effective_date and d.effective_date > as_of:
                state = "future"
            elif d.approval_status == "approved" and d.effective_date:
                state = "older"
            else:
                state = "unknown"
            plan.state[d.document_id] = state
        if current is not None:
            plan.current_by_key[key] = current.document_id
        if conflicted:
            plan.conflicts_by_key[key] = [d.document_id for d in conflicted]
    return plan


def _authorize_ids(request: QuestionRequest, authorized: list[DocumentMeta]) -> dict[str, DocumentMeta]:
    by_id = {d.document_id: d for d in authorized}
    if any(doc_id not in by_id for doc_id in request.document_ids):
        raise PolicyError("forbidden", FORBIDDEN_MESSAGE)
    return by_id


def select_documents(
    request: QuestionRequest, authorized: list[DocumentMeta], as_of: date
) -> list[DocumentMeta]:
    """Documents to search for this request.

    Compare: exactly the two selected authorized documents (no substitution, superseded
    allowed). QA: the current approved version of each policy in scope. Raises
    PolicyError(forbidden | conflict | no_evidence).
    """
    by_id = _authorize_ids(request, authorized)
    if request.mode == "compare":
        return [by_id[d] for d in request.document_ids]
    plan = plan_versions(authorized, as_of)
    scope = [by_id[d] for d in request.document_ids] if request.document_ids else authorized
    if request.document_ids and any(plan.state[d.document_id] == "conflict" for d in scope):
        raise PolicyError(
            "conflict", "The selected documents include conflicting current versions of a policy."
        )
    current = [d for d in scope if plan.state[d.document_id] == "current"]
    if not current:
        raise PolicyError("no_evidence", "No current approved version is available for the selected documents.")
    return current


# ---------------------------------------------------------------------------
# Workspace and ingestion
# ---------------------------------------------------------------------------
def _ingest(upload: UploadInput, document: DocumentMeta, user: UserContext, registry: IndexRegistry) -> None:
    blocks = load_document(upload, document)
    chunks = chunk_document(blocks)
    if not chunks:
        raise PolicyError("invalid_input", "No extractable text was found in the document.")
    index_document(chunks, registry)
    register_document(user, document)


def bootstrap_workspace(user: UserContext, registry: IndexRegistry) -> None:
    """Index the trusted seed manifest records this user's role may see.

    Unauthorized records are skipped before any file is read or embedded.
    """
    _check_workspace(user, registry)
    manifest_path = Path(config.SAMPLE_POLICIES_DIR) / "manifest.json"
    try:
        records = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise PolicyError("storage_error", "The sample policy manifest could not be read.") from exc

    already = {d.document_id for d in list_indexed_documents(registry)}
    failures = 0
    for record in records:
        try:
            meta = UploadMeta.model_validate(record["metadata"])
            if user.role not in meta.allowed_roles:
                continue  # never load, embed or log unauthorized seed documents
            document = DocumentMeta(document_id=record["document_id"], **meta.model_dump())
            if document.document_id in already:
                continue
            path = (Path(config.SAMPLE_POLICIES_DIR) / record["filename"]).resolve()
            if Path(config.SAMPLE_POLICIES_DIR).resolve() not in path.parents:
                raise PolicyError("invalid_input", "Manifest path outside sample_policies.")
            upload = UploadInput(filename=path.name, content=path.read_bytes(), metadata=meta)
            _ingest(upload, document, user, registry)
        except Exception as exc:
            failures += 1
            root = exc
            while root.__cause__ is not None:
                root = root.__cause__
            # Type names only: never log document text, secrets or provider payloads.
            logger.warning(
                "Seed document could not be indexed (record skipped): %s / %s",
                type(exc).__name__, type(root).__name__,
            )
    if failures and not list_indexed_documents(registry):
        raise PolicyError("storage_error", "The sample policies could not be indexed.")


def list_documents(user: UserContext, registry: IndexRegistry) -> list[DocumentMeta]:
    _check_workspace(user, registry)
    return authorized_documents(user, list_indexed_documents(registry))


def ingest_document(upload: UploadInput, user: UserContext, registry: IndexRegistry) -> DocumentMeta:
    """Admin-only upload into the admin's own workspace."""
    _check_workspace(user, registry)
    if user.role != "admin":
        raise PolicyError("forbidden", "Only administrators can upload documents.")
    if not upload.metadata.allowed_roles:
        raise PolicyError("invalid_input", "Select at least one role that may view this document.")
    if len(list_indexed_documents(registry)) >= MAX_DOCUMENTS_PER_WORKSPACE:
        raise PolicyError("invalid_input", "This workspace has reached the 20 document limit.")
    document = DocumentMeta(document_id=f"upload_{uuid.uuid4().hex[:12]}", **upload.metadata.model_dump())
    try:
        _ingest(upload, document, user, registry)
    except PolicyError:
        raise
    except Exception as exc:
        raise PolicyError("storage_error", "The document could not be indexed.") from exc
    return document


# ---------------------------------------------------------------------------
# Questions
# ---------------------------------------------------------------------------
@dataclass
class _Outcome:
    status: str = "error"
    answer: str = GENERIC_ERROR
    citations: list[Citation] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    generation_mode: str = "none"
    evidence: list[RetrievedChunk] = field(default_factory=list)


def _finish_from_validation(out: _Outcome, request, draft, evidence) -> None:
    validated = validate_answer(request, draft, evidence)
    out.generation_mode = draft.generation_mode
    out.status = validated.status
    out.warnings.extend(validated.warnings)
    if validated.status == "answered":
        texts = [c.text for c in validated.claims]
        out.answer = texts[0] if len(texts) == 1 else "\n".join(f"- {t}" for t in texts)
        seen: set[tuple[str, str]] = set()
        for claim in validated.claims:
            for citation in claim.citations:
                key = (citation.chunk_id, citation.excerpt)
                if key not in seen:
                    seen.add(key)
                    out.citations.append(citation)
    else:
        out.answer = validated.message or INSUFFICIENT_MESSAGE


def _ask_qa(request: QuestionRequest, authorized: list[DocumentMeta], registry: IndexRegistry, out: _Outcome) -> None:
    by_id = _authorize_ids(request, authorized)
    plan = plan_versions(authorized, utc_today())
    scope = [by_id[d] for d in request.document_ids] if request.document_ids else authorized
    current = [d for d in scope if plan.state[d.document_id] == "current"]
    flagged = [d for d in scope if plan.state[d.document_id] != "current"]

    if request.document_ids:
        for doc in flagged:
            out.warnings.append(
                f"The selected document {_label(doc)} is not the current approved version "
                f"({plan.state[doc.document_id]}); it is not used for current-policy answers. "
                "Use Compare to review older versions."
            )

    current_ev = _filter(retrieve_chunks(request.question, [d.document_id for d in current], registry, config.TOP_K))
    flagged_ev = _filter(retrieve_chunks(request.question, [d.document_id for d in flagged], registry, config.TOP_K))
    out.evidence = current_ev + flagged_ev  # audited if no model call happens
    best_current = max((e.similarity_score for e in current_ev), default=None)
    current_ids = {e.chunk.document.document_id for e in current_ev}

    def competitive(item: RetrievedChunk) -> bool:
        return best_current is None or item.similarity_score >= best_current - VERSION_MARGIN

    # Conflicting current versions that match the question -> conflict, no generation.
    for item in flagged_ev:
        doc = item.chunk.document
        if plan.state[doc.document_id] == "conflict" and competitive(item):
            names = ", ".join(_status_label(by_id[d]) for d in plan.conflicts_by_key.get(doc.policy_key, []) if d in by_id)
            out.status = "conflict"
            out.answer = (
                "More than one approved version of this policy appears to be current, so PolicyIQ "
                "will not combine or choose between them. Please ask the policy owner which version applies."
            )
            out.warnings.append(f"Conflicting versions: {names}.")
            return

    # Best matches come only from documents without a current approved version.
    for item in flagged_ev:
        doc = item.chunk.document
        has_current = doc.policy_key in plan.current_by_key and plan.current_by_key[doc.policy_key] in by_id
        if competitive(item) and not has_current:
            out.status = "insufficient_evidence"
            out.answer = (
                "The closest matching document has no current approved version, so it cannot be used "
                "as current policy. Please check with the policy owner."
            )
            out.warnings.append(f"Matched document without current approval: {_status_label(doc)}.")
            return

    # Superseded/older versions that also matched: note which version was used.
    noted: set[str] = set()
    for item in flagged_ev:
        doc = item.chunk.document
        current_id = plan.current_by_key.get(doc.policy_key)
        if doc.document_id in noted or not competitive(item):
            continue
        noted.add(doc.document_id)
        if current_id in current_ids:
            out.warnings.append(
                f"A non-current version also matched ({_status_label(doc)}); the answer uses the "
                f"current approved version {_label(by_id[current_id])}."
            )

    if not current_ev:
        out.status = "insufficient_evidence"
        out.answer = INSUFFICIENT_MESSAGE
        if not current:
            out.warnings.append("No current approved version is available in the selected scope.")
        else:
            out.warnings.append("No sufficiently relevant passage was found in the current approved policies.")
        return

    draft = generate_answer(request.question, current_ev)
    out.evidence = current_ev  # evidence actually passed to generation
    _finish_from_validation(out, request, draft, current_ev)


def _ask_compare(request: QuestionRequest, authorized: list[DocumentMeta], registry: IndexRegistry, out: _Outcome) -> None:
    docs = select_documents(request, authorized, utc_today())
    plan = plan_versions(authorized, utc_today())
    sides: list[list[RetrievedChunk]] = []
    for doc in docs:
        out.warnings.append(f"{_status_label(doc)} ({plan.state.get(doc.document_id, 'unknown')}).")
        side = _filter(retrieve_chunks(request.question, [doc.document_id], registry, config.TOP_K))
        sides.append(side)
    out.evidence = sides[0] + sides[1]
    missing = [docs[i] for i, side in enumerate(sides) if not side]
    if missing:
        out.status = "insufficient_evidence"
        out.answer = (
            "A comparison needs relevant passages from both documents, but none were found in "
            + " and ".join(_label(d) for d in missing)
            + ". Try a more specific question."
        )
        return
    draft = compare_policies(request.question, out.evidence)
    _finish_from_validation(out, request, draft, out.evidence)


def ask_policy(request: QuestionRequest, user: UserContext, registry: IndexRegistry) -> AnswerResponse:
    """Answer a QA or compare request with verified citations, then audit it."""
    start = perf_counter()
    request_id = uuid.uuid4().hex
    out = _Outcome()
    denied = False
    try:
        _check_workspace(user, registry)
        authorized = authorized_documents(user, list_indexed_documents(registry))
        if request.mode == "compare":
            _ask_compare(request, authorized, registry, out)
        else:
            _ask_qa(request, authorized, registry, out)
    except PolicyError as exc:
        denied = exc.code == "forbidden"
        out.status = _ERROR_STATUS.get(exc.code, "error")
        out.answer = exc.message
        out.citations = []
        if denied:
            out.evidence = []
    except Exception:
        logger.exception("Unexpected error while answering (details withheld from user).")
        out = _Outcome(status="error", answer=GENERIC_ERROR)

    if out.status != "answered":
        out.citations = []
    response = AnswerResponse(
        request_id=request_id,
        answer=out.answer,
        status=out.status,
        citations=out.citations,
        warnings=list(dict.fromkeys(out.warnings)),
        generation_mode=out.generation_mode,
        response_time_ms=round((perf_counter() - start) * 1000.0, 1),
    )

    # Denied requests are audited with sanitized metadata only (no question, no IDs).
    audit_request = (
        QuestionRequest(question="[redacted: access denied]", mode="qa") if denied else request
    )
    audit_evidence = [] if denied else out.evidence
    try:
        save_audit(
            user,
            audit_request,
            audit_evidence,
            response,
            model_id=llm_model_id() if response.generation_mode == "llm" else None,
        )
    except PolicyError:
        response = response.model_copy(update={"warnings": response.warnings + [AUDIT_FAILED_WARNING]})
    return response


def close_workspace(user: UserContext, registry: IndexRegistry | None) -> None:
    """Discard the workspace index on logout (audit rows stay in SQLite, scoped)."""
    if registry is not None and registry.workspace_id == user.workspace_id:
        registry.destroy()
