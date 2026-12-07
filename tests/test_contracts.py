"""Contract v1.1: shared models, errors, config and public signatures."""

from __future__ import annotations

import inspect
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from shared import config
from shared.errors import PolicyError
from shared.schemas import (
    AnswerResponse,
    AuditRecord,
    Claim,
    FeedbackInput,
    QuestionRequest,
    UploadInput,
    UserContext,
)
from tests.helpers import make_chunk, make_meta


def test_question_is_stripped_and_bounded():
    assert QuestionRequest(question="  hi  ").question == "hi"
    with pytest.raises(ValidationError):
        QuestionRequest(question="   ")
    with pytest.raises(ValidationError):
        QuestionRequest(question="x" * 2001)


def test_compare_requires_two_distinct_ids():
    QuestionRequest(question="q", mode="compare", document_ids=["a", "b"])
    for ids in ([], ["a"], ["a", "a"], ["a", "b", "c"]):
        with pytest.raises(ValidationError):
            QuestionRequest(question="q", mode="compare", document_ids=ids)


def test_upload_extension_and_size_limits():
    meta = make_meta()
    assert UploadInput(filename="dir/policy.PDF", content=b"x", metadata=meta).filename == "policy.PDF"
    with pytest.raises(ValidationError):
        UploadInput(filename="policy.exe", content=b"x", metadata=meta)
    with pytest.raises(ValidationError):
        UploadInput(filename="policy.txt", content=b"x" * (5 * 1024 * 1024 + 1), metadata=meta)


def test_user_context_rejects_unknown_role_and_is_frozen():
    with pytest.raises(ValidationError):
        UserContext(user_id="u", role="superuser", workspace_id="w")
    user = UserContext(user_id="u", role="employee", workspace_id="w")
    with pytest.raises(ValidationError):
        user.role = "admin"


def test_claim_requires_citation_and_feedback_limits():
    with pytest.raises(ValidationError):
        Claim(text="x", citations=[])
    with pytest.raises(ValidationError):
        FeedbackInput(request_id="r", rating="great")
    with pytest.raises(ValidationError):
        FeedbackInput(request_id="r", rating="useful", comment="x" * 501)
    assert FeedbackInput(request_id="r", rating="useful", comment="  ").comment is None


def test_similarity_score_bounds():
    with pytest.raises(ValidationError):
        make_chunk(score=1.5)


def test_audit_record_round_trip_json():
    response = AnswerResponse(request_id="r1", answer="a", status="answered", response_time_ms=1.0)
    record = AuditRecord(
        request_id="r1", user_id="u", workspace_id="w", role="employee",
        request=QuestionRequest(question="q"), evidence=[make_chunk()], response=response,
        created_at=datetime.now(timezone.utc),
    )
    dumped = record.model_dump(mode="json")
    assert AuditRecord.model_validate(dumped) == record
    with pytest.raises(ValidationError):  # naive datetimes are rejected
        AuditRecord(**{**record.model_dump(), "created_at": datetime.now()})


def test_policy_error_codes():
    err = PolicyError("forbidden", "nope")
    assert (err.code, err.message) == ("forbidden", "nope")
    with pytest.raises(ValueError):
        PolicyError("oops", "x")


def test_config_defaults_and_validation(monkeypatch):
    assert config.CHUNK_OVERLAP < config.CHUNK_SIZE
    monkeypatch.setattr(config, "CHUNK_OVERLAP", 900)
    with pytest.raises(Exception):
        config.validate()


def test_public_signatures_match_contract():
    from ai_engine import comparison, rag_chain
    from frontend import components
    from ingestion import chunker, document_loader, vector_store
    from services import access_control, audit, policy_service
    from validation import guardrails

    expected = {
        vector_store.create_registry: ["workspace_id"],
        vector_store.list_indexed_documents: ["registry"],
        document_loader.load_document: ["upload", "document"],
        chunker.chunk_document: ["blocks"],
        vector_store.index_document: ["chunks", "registry"],
        vector_store.retrieve_chunks: ["question", "document_ids", "registry", "top_k"],
        rag_chain.generate_answer: ["question", "evidence"],
        comparison.compare_policies: ["question", "evidence"],
        guardrails.validate_answer: ["request", "draft", "evidence"],
        access_control.authenticate: ["username", "password"],
        access_control.authorized_documents: ["user", "documents"],
        policy_service.bootstrap_workspace: ["user", "registry"],
        policy_service.list_documents: ["user", "registry"],
        policy_service.select_documents: ["request", "authorized", "as_of"],
        policy_service.ingest_document: ["upload", "user", "registry"],
        policy_service.ask_policy: ["request", "user", "registry"],
        audit.save_audit: ["user", "request", "evidence", "response"],
        audit.save_feedback: ["user", "feedback"],
        audit.list_audit: ["user"],
        components.display_answer: ["response"],
    }
    for func, params in expected.items():
        names = list(inspect.signature(func).parameters)
        assert names[: len(params)] == params, func.__name__
    assert inspect.signature(vector_store.retrieve_chunks).parameters["top_k"].default == 5
