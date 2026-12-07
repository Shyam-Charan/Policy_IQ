from shared.config import MIN_SIMILARITY
from shared.schemas import (
    AnswerDraft,
    Claim,
    QuestionRequest,
    RetrievedChunk,
    ValidationResult,
)
from validation.citation_checker import verify_and_rebuild_citation


def validate_answer(
    request: QuestionRequest,
    draft: AnswerDraft,
    evidence: list[RetrievedChunk],
) -> ValidationResult:
    warnings = list(draft.warnings)

    # 1. Check if we have valid evidence above similarity threshold
    valid_evidence = [
        item for item in evidence if item.similarity_score >= MIN_SIMILARITY
    ]
    if not valid_evidence:
        warnings.append("Insufficient supporting policy evidence retrieved.")
        return ValidationResult(
            status="insufficient_evidence",
            claims=[],
            warnings=warnings,
        )

    # 2. In compare mode, ensure evidence exists for both requested documents
    if request.mode == "compare":
        distinct_ids = set(request.document_ids)
        if len(distinct_ids) != 2:
            return ValidationResult(
                status="error",
                claims=[],
                warnings=["Comparison mode requires exactly two distinct document IDs."],
            )
        retrieved_doc_ids = {item.chunk.document.document_id for item in valid_evidence}
        missing_docs = distinct_ids - retrieved_doc_ids
        if missing_docs:
            warnings.append(
                f"Missing sufficient evidence for document(s): {', '.join(sorted(missing_docs))}."
            )
            return ValidationResult(
                status="insufficient_evidence",
                claims=[],
                warnings=warnings,
            )

    # 3. Map chunk_id -> RetrievedChunk and flag unknown approval statuses
    evidence_map = {item.chunk.chunk_id: item for item in valid_evidence}
    has_unknown_status = any(
        item.chunk.document.approval_status == "unknown" for item in valid_evidence
    )
    if has_unknown_status:
        warnings.append(
            "One or more cited documents have an 'unknown' approval status; verify before relying."
        )

    # 4. Validate each claim and rebuild trusted citations
    validated_claims: list[Claim] = []
    for claim in draft.claims:
        if not claim.text.strip():
            continue
        verified_citations = []
        for raw_cit in claim.citations:
            rebuilt = verify_and_rebuild_citation(raw_cit, evidence_map)
            if rebuilt is not None:
                verified_citations.append(rebuilt)

        if verified_citations:
            validated_claims.append(
                Claim(text=claim.text.strip(), citations=verified_citations)
            )
        else:
            warnings.append(f"Removed unsupported claim: '{claim.text[:60]}...'")

    # 5. Abstain if no claims survived validation
    if not validated_claims:
        warnings.append("No claims could be verified against authorized source passages.")
        return ValidationResult(
            status="insufficient_evidence",
            claims=[],
            warnings=warnings,
        )

    # 6. Check if conflict was flagged in warnings or across conflicting versions
    conflict_detected = any("conflict" in w.lower() or "contradict" in w.lower() for w in warnings)
    status = "conflict" if conflict_detected else "answered"

    return ValidationResult(
        status=status,
        claims=validated_claims,
        warnings=warnings,
    )