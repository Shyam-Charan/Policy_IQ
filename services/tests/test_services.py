"""M4: authentication, authorization, version selection, orchestration, audit, feedback."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from shared import config
from shared.errors import PolicyError
from shared.schemas import FeedbackInput, QuestionRequest, UploadInput

from ingestion.vector_store import create_registry, list_indexed_documents
from services import audit, policy_service
from services.access_control import authenticate, authorized_documents
from services.policy_service import (
    ask_policy,
    ingest_document,
    list_documents,
    plan_versions,
    select_documents,
)
from tests.helpers import make_doc, make_meta

TODAY = date(2026, 1, 15)


# -- authentication ---------------------------------------------------------
def test_authenticate_success_creates_fresh_workspaces():
    a = authenticate("employee", "employee-test-pw")
    b = authenticate("employee", "employee-test-pw")
    assert a.role == "employee" and a.workspace_id != b.workspace_id


@pytest.mark.parametrize(
    "username,password",
    [("employee", "wrong"), ("employee", ""), ("root", "employee-test-pw"), ("", ""), ("admin", "employee-test-pw")],
)
def test_authenticate_failures(username, password):
    assert authenticate(username, password) is None


def test_unset_password_fails_closed(monkeypatch):
    monkeypatch.setattr(config, "DEMO_ADMIN_PASSWORD", "")
    assert authenticate("admin", "") is None
    assert authenticate("admin", "anything") is None


def test_authorized_documents_has_no_admin_wildcard(admin):
    docs = [make_doc("a", allowed_roles=["employee"]), make_doc("b", allowed_roles=[]), make_doc("c")]
    assert [d.document_id for d in authorized_documents(admin, docs)] == ["c"]


# -- version planning ---------------------------------------------------------
def test_plan_prefers_latest_current_approved():
    docs = [
        make_doc("v1", version="1", effective_date=date(2023, 1, 1), approval_status="superseded"),
        make_doc("v2", version="2", effective_date=date(2025, 1, 1)),
        make_doc("v3", version="3", effective_date=date(2027, 1, 1)),  # future
        make_doc("d", policy_key="remote", approval_status="unknown", effective_date=None),
    ]
    plan = plan_versions(docs, TODAY)
    assert plan.state == {"v1": "superseded", "v2": "current", "v3": "future", "d": "unknown"}


def test_plan_flags_ties_and_undated_approvals_as_conflict():
    tie = [make_doc("a"), make_doc("b")]
    assert set(plan_versions(tie, TODAY).state.values()) == {"conflict"}
    undated = [make_doc("a"), make_doc("b", effective_date=None)]
    assert set(plan_versions(undated, TODAY).state.values()) == {"conflict"}


def test_select_documents_rules():
    docs = [make_doc("v1", version="1", effective_date=date(2023, 1, 1), approval_status="superseded"), make_doc("v2")]
    assert [d.document_id for d in select_documents(QuestionRequest(question="q"), docs, TODAY)] == ["v2"]
    compare = QuestionRequest(question="q", mode="compare", document_ids=["v2", "v1"])
    assert [d.document_id for d in select_documents(compare, docs, TODAY)] == ["v2", "v1"]
    with pytest.raises(PolicyError) as info:
        select_documents(QuestionRequest(question="q", document_ids=["secret"]), docs, TODAY)
    assert info.value.code == "forbidden"
    with pytest.raises(PolicyError) as info:
        select_documents(QuestionRequest(question="q", document_ids=["v1"]), docs, TODAY)
    assert info.value.code == "no_evidence"
    with pytest.raises(PolicyError) as info:
        select_documents(QuestionRequest(question="q", document_ids=["a"]), [make_doc("a"), make_doc("b")], TODAY)
    assert info.value.code == "conflict"


# -- workspace bootstrap and access -------------------------------------------
def test_employee_workspace_never_contains_restricted_seed(seeded):
    user, registry = seeded("employee")
    ids = {d.document_id for d in list_indexed_documents(registry)}
    assert "audit_evidence_sop" not in ids and "travel_v2" in ids
    auditor_user, auditor_registry = seeded("auditor")
    assert "audit_evidence_sop" in {d.document_id for d in list_documents(auditor_user, auditor_registry)}


def test_restricted_document_id_is_denied_and_audit_sanitized(seeded):
    user, registry = seeded("employee")
    response = ask_policy(
        QuestionRequest(question="How long is audit evidence retained?", document_ids=["audit_evidence_sop"]),
        user, registry,
    )
    assert response.status == "error" and response.citations == []
    record = audit.list_audit(user)[0]
    assert record.request.question == "[redacted: access denied]"
    assert record.request.document_ids == [] and record.evidence == []
    assert "audit_evidence_sop" not in record.model_dump_json()


def test_wrong_registry_is_rejected(seeded):
    user, _ = seeded("employee")
    other = create_registry("someone-else")
    response = ask_policy(QuestionRequest(question="q"), user, other)
    assert response.status == "error"
    with pytest.raises(PolicyError):
        list_documents(user, other)


# -- question flows (hash embeddings, extractive generation) --------------------
def test_direct_question_answers_from_current_version(seeded):
    user, registry = seeded("employee")
    response = ask_policy(QuestionRequest(question="When must travel expense claims be submitted?"), user, registry)
    assert response.status == "answered", response
    assert response.generation_mode == "extractive"
    assert "15 days" in response.answer
    assert {c.document_id for c in response.citations} == {"travel_v2"}
    assert response.response_time_ms >= 0


def test_explicit_superseded_selection_gives_warning_not_answer(seeded):
    user, registry = seeded("employee")
    response = ask_policy(
        QuestionRequest(question="When must travel expense claims be submitted?", document_ids=["travel_v1"]),
        user, registry,
    )
    assert response.status == "insufficient_evidence"
    assert any("not the current approved version" in w for w in response.warnings)
    assert response.citations == []


def test_compare_versions_cites_both(seeded):
    user, registry = seeded("employee")
    response = ask_policy(
        QuestionRequest(question="How many days of paid annual leave?", mode="compare", document_ids=["leave_v1", "leave_v2"]),
        user, registry,
    )
    assert response.status == "answered", response
    assert {c.document_id for c in response.citations} == {"leave_v1", "leave_v2"}
    assert "18 days" in response.answer and "24 days" in response.answer


def test_weak_evidence_never_calls_model(seeded, monkeypatch):
    user, registry = seeded("employee")
    called = []
    monkeypatch.setattr(policy_service, "generate_answer", lambda *a, **k: called.append(1))
    monkeypatch.setattr(config, "MIN_SIMILARITY", 0.99)
    response = ask_policy(QuestionRequest(question="zebra quantum harmonica"), user, registry)
    assert response.status == "insufficient_evidence" and not called


def test_conflicting_current_versions_return_conflict(admin):
    registry = create_registry(admin.workspace_id)
    for version in ("A", "B"):
        meta = make_meta(document_name=f"Expense Policy {version}", policy_key="expense", version=version,
                         effective_date=date(2025, 1, 1))
        text = f"Section 1: Meals\nThe meal limit is {40 if version == 'A' else 55} USD per day for expense claims."
        ingest_document(UploadInput(filename=f"exp_{version}.txt", content=text.encode(), metadata=meta), admin, registry)
    response = ask_policy(QuestionRequest(question="What is the meal limit per day for expense claims?"), admin, registry)
    assert response.status == "conflict"
    assert response.citations == []


def test_unknown_status_document_is_flagged(seeded):
    user, registry = seeded("employee")
    response = ask_policy(QuestionRequest(question="How many days per week may employees work remotely?"), user, registry)
    assert response.status == "insufficient_evidence"
    assert any("without current approval" in w for w in response.warnings)


def test_provider_failure_returns_safe_error(seeded, monkeypatch):
    user, registry = seeded("employee")

    def boom(*args, **kwargs):
        raise RuntimeError("secret-key-123 traceback")

    monkeypatch.setattr(policy_service, "generate_answer", boom)
    response = ask_policy(QuestionRequest(question="When must travel expense claims be submitted?"), user, registry)
    assert response.status == "error" and "secret-key-123" not in response.answer


def test_audit_failure_is_reported(seeded, monkeypatch):
    user, registry = seeded("employee")

    def fail(*args, **kwargs):
        raise PolicyError("storage_error", "x")

    monkeypatch.setattr(policy_service, "save_audit", fail)
    response = ask_policy(QuestionRequest(question="When must travel expense claims be submitted?"), user, registry)
    assert policy_service.AUDIT_FAILED_WARNING in response.warnings


# -- ingestion permissions ------------------------------------------------------
def test_only_admin_can_upload(seeded, employee):
    registry = create_registry(employee.workspace_id)
    upload = UploadInput(filename="p.txt", content=b"Section 1: Test\nA policy sentence here.", metadata=make_meta())
    with pytest.raises(PolicyError) as info:
        ingest_document(upload, employee, registry)
    assert info.value.code == "forbidden"


def test_admin_upload_requires_roles_and_text(admin):
    registry = create_registry(admin.workspace_id)
    no_roles = UploadInput(filename="p.txt", content=b"Some text here.", metadata=make_meta(allowed_roles=[]))
    with pytest.raises(PolicyError):
        ingest_document(no_roles, admin, registry)
    empty = UploadInput(filename="p.txt", content=b"", metadata=make_meta())
    with pytest.raises(PolicyError):
        ingest_document(empty, admin, registry)
    good = UploadInput(filename="p.txt", content=b"Section 1: Gifts\nGifts above 50 USD must be declared.", metadata=make_meta(policy_key="gifts"))
    document = ingest_document(good, admin, registry)
    assert document.document_id.startswith("upload_")
    assert document.document_id in {d.document_id for d in list_documents(admin, registry)}


# -- audit and feedback ---------------------------------------------------------
def test_audit_and_feedback_are_scoped(seeded):
    user, registry = seeded("employee")
    response = ask_policy(QuestionRequest(question="When must travel expense claims be submitted?"), user, registry)
    records = audit.list_audit(user)
    assert [r.request_id for r in records] == [response.request_id]
    assert records[0].evidence and records[0].response == response

    audit.save_feedback(user, FeedbackInput(request_id=response.request_id, rating="useful", comment="good"))
    assert audit.list_audit(user)[0].feedback[0].rating == "useful"

    other, _ = seeded("employee")  # same username, new workspace
    assert audit.list_audit(other) == []
    with pytest.raises(PolicyError):
        audit.save_feedback(other, FeedbackInput(request_id=response.request_id, rating="incorrect"))
    with pytest.raises(PolicyError):
        audit.save_feedback(user, FeedbackInput(request_id="unknown", rating="useful"))


def test_sample_manifest_is_valid():
    import json

    records = json.loads((Path(config.SAMPLE_POLICIES_DIR) / "manifest.json").read_text())
    for record in records:
        make_meta(**record["metadata"])
        assert (Path(config.SAMPLE_POLICIES_DIR) / record["filename"]).exists()
