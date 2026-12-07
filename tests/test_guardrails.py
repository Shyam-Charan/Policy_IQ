from datetime import date
from shared.schemas import (
    AnswerDraft,
    Citation,
    Claim,
    DocumentMeta,
    PolicyChunk,
    QuestionRequest,
    RetrievedChunk,
)
from validation.guardrails import validate_answer


def _sample_evidence() -> list[RetrievedChunk]:
    doc = DocumentMeta(
        document_id="doc-travel-v2",
        document_name="Travel Policy",
        policy_key="travel",
        version="v2",
        effective_date=date(2026, 1, 1),
        approval_status="approved",
        allowed_roles=["employee", "auditor"],
    )
    chunk = PolicyChunk(
        chunk_id="chunk-001",
        document=doc,
        chunk_text="Section 4: Expense claims must be submitted within 15 days of trip completion.",
        page_number=3,
        section="Section 4",
        passage_ref="Page 3, Section 4",
    )
    return [RetrievedChunk(chunk=chunk, similarity_score=0.82)]


def test_valid_claim_rebuilds_trusted_metadata():
    evidence = _sample_evidence()
    req = QuestionRequest(question="When must travel claims be submitted?")
    # LLM hallucinates wrong doc name & page, but chunk_id and excerpt are real
    fake_meta_cit = Citation(
        chunk_id="chunk-001",
        document_id="wrong-id",
        document_name="Fake Policy",
        version="v99",
        page_number=99,
        section="Wrong",
        passage_ref="Wrong Ref",
        excerpt="claims must be submitted within 15 days of trip completion.",
    )
    draft = AnswerDraft(
        claims=[Claim(text="Submit claims within 15 days.", citations=[fake_meta_cit])]
    )

    result = validate_answer(req, draft, evidence)
    assert result.status == "answered"
    assert len(result.claims) == 1
    assert result.claims[0].citations[0].document_name == "Travel Policy"
    assert result.claims[0].citations[0].page_number == 3


def test_fake_chunk_id_triggers_abstention():
    evidence = _sample_evidence()
    req = QuestionRequest(question="Are exceptions automatically approved?")
    bad_cit = Citation(
        chunk_id="non-existent-chunk",
        document_id="doc-travel-v2",
        document_name="Travel Policy",
        passage_ref="Page 3",
        excerpt="Exceptions are automatically approved.",
    )
    draft = AnswerDraft(
        claims=[Claim(text="Exceptions are auto-approved.", citations=[bad_cit])]
    )

    result = validate_answer(req, draft, evidence)
    assert result.status == "insufficient_evidence"
    assert result.claims == []