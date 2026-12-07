"""M1: the evidence gate fails closed on ungrounded drafts."""

from __future__ import annotations

from shared.schemas import AnswerDraft, DraftCitation, DraftClaim, QuestionRequest

from tests.helpers import leave_evidence, make_chunk, make_doc
from validation.citation_checker import match_excerpt
from validation.guardrails import numeric_tokens, validate_answer

QA = QuestionRequest(question="When must travel claims be submitted?")
EXCERPT = "Claims must be submitted within 15 days of trip completion."


def draft(text, chunk_id="travel_v2:p1:0", excerpt=EXCERPT, mode="llm"):
    citations = [DraftCitation(chunk_id=chunk_id, excerpt=excerpt)] if chunk_id else []
    return AnswerDraft(claims=[DraftClaim(text=text, citations=citations)], generation_mode=mode)


def test_valid_claim_is_answered_with_reconstructed_metadata():
    result = validate_answer(QA, draft("Within 15 days of trip completion."), [make_chunk()])
    assert result.status == "answered"
    citation = result.claims[0].citations[0]
    assert citation.document_name == "Travel Policy" and citation.version == "2"
    assert citation.page_number == 1 and citation.passage_ref == "page 1"
    assert citation.section == "Section 4: Claims"


def test_fabricated_chunk_id_is_rejected():
    result = validate_answer(QA, draft("Within 15 days.", chunk_id="travel_v9:p1:0"), [make_chunk()])
    assert result.status == "insufficient_evidence" and result.claims == []


def test_non_verbatim_excerpt_is_rejected():
    result = validate_answer(QA, draft("Within 15 days.", excerpt="Claims are due in 15 days."), [make_chunk()])
    assert result.status == "insufficient_evidence"


def test_whitespace_normalised_excerpt_is_accepted():
    assert match_excerpt("Claims  must be\nsubmitted", "Claims must be submitted within") is not None
    assert match_excerpt("“quoted”", 'said "quoted" here') == '"quoted"'


def test_wrong_number_is_rejected():
    assert validate_answer(QA, draft("Within 30 days of trip completion."), [make_chunk()]).status == "insufficient_evidence"
    assert validate_answer(QA, draft("Within thirty days."), [make_chunk()]).status == "insufficient_evidence"
    assert validate_answer(QA, draft("Within fifteen days."), [make_chunk()]).status == "answered"


def test_missing_citation_empty_claims_and_empty_evidence():
    assert validate_answer(QA, draft("Within 15 days.", chunk_id=None), [make_chunk()]).status == "insufficient_evidence"
    assert validate_answer(QA, AnswerDraft(), [make_chunk()]).status == "insufficient_evidence"
    assert validate_answer(QA, draft("Within 15 days."), []).status == "insufficient_evidence"


def test_model_self_reference_text_is_rejected():
    result = validate_answer(QA, draft("As an AI model I can confirm 15 days."), [make_chunk()])
    assert result.status == "insufficient_evidence"


def test_qa_mixing_versions_of_one_policy_is_conflict():
    mixed = AnswerDraft(
        claims=[
            DraftClaim(text="18 days.", citations=[DraftCitation(chunk_id="leave_v1:s2:0", excerpt="18 days of paid annual leave")]),
            DraftClaim(text="24 days.", citations=[DraftCitation(chunk_id="leave_v2:s2:0", excerpt="24 days of paid annual leave")]),
        ],
        generation_mode="llm",
    )
    assert validate_answer(QuestionRequest(question="leave?"), mixed, leave_evidence()).status == "conflict"


def test_compare_claim_must_cite_both_documents():
    request = QuestionRequest(question="leave days", mode="compare", document_ids=["leave_v1", "leave_v2"])
    evidence = leave_evidence()
    one_sided = AnswerDraft(
        claims=[DraftClaim(text="Version 2 grants 24 days.", citations=[DraftCitation(chunk_id="leave_v2:s2:0", excerpt="24 days")])],
        generation_mode="llm",
    )
    assert validate_answer(request, one_sided, evidence).status == "insufficient_evidence"
    both = AnswerDraft(
        claims=[
            DraftClaim(
                text="Version 1 grants 18 days while version 2 grants 24 days.",
                citations=[
                    DraftCitation(chunk_id="leave_v1:s2:0", excerpt="18 days"),
                    DraftCitation(chunk_id="leave_v2:s2:0", excerpt="24 days"),
                ],
            )
        ],
        generation_mode="llm",
    )
    result = validate_answer(request, both, evidence)
    assert result.status == "answered" and len(result.claims[0].citations) == 2
    assert validate_answer(request, both, evidence[:1]).status == "insufficient_evidence"


def test_mock_mode_is_labelled():
    result = validate_answer(QA, draft("Within 15 days.", mode="mock"), [make_chunk()])
    assert result.status == "answered" and any("Mock" in w for w in result.warnings)


def test_numeric_tokens():
    assert numeric_tokens("Version 1.0, 2025-01-01, 1,500 USD and fifteen") >= {"1.0", "1", "2025", "1500", "15"}


def test_version_numbers_from_metadata_are_allowed():
    doc = make_doc(version="2")
    result = validate_answer(QA, draft("Travel Policy v2 requires claims within 15 days."), [make_chunk(document=doc)])
    assert result.status == "answered"
