"""PolicyIQ evaluation harness (FR-09).

Runs every labelled case through the real service (fresh workspace per case and role),
reads the evidence back from the audit log, and computes metrics with explicit
numerators/denominators. Nothing is invented: results are whatever the run produced.

Usage:
    python -m evaluation.evaluate                 # generation as configured (Gemini if key set)
    python -m evaluation.evaluate --extractive    # force the no-LLM extractive profile
Outputs evaluation/results.json and docs/EVALUATION.md (the latter keeps a manual-review section).
"""

from __future__ import annotations

import argparse
import json
import statistics
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from shared import config
from shared.schemas import QuestionRequest

ROOT = Path(__file__).resolve().parent.parent
CASES = ROOT / "evaluation" / "test_cases.json"
RESULTS = ROOT / "evaluation" / "results.json"
REPORT = ROOT / "docs" / "EVALUATION.md"
ANSWERED = "answered"


def _ratio(num: int, den: int) -> dict:
    return {"numerator": num, "denominator": den, "value": round(num / den, 3) if den else None}


def run(extractive: bool) -> dict:
    tmp = Path(tempfile.mkdtemp(prefix="policyiq_eval_"))
    config.STORAGE_DIR = tmp / "storage"
    config.AUDIT_DB = tmp / "storage" / "eval.db"
    if extractive:
        config.GOOGLE_API_KEY = ""

    from ingestion.vector_store import create_registry, list_indexed_documents
    from services.access_control import authenticate
    from services.audit import list_audit
    from services.policy_service import ask_policy, bootstrap_workspace

    passwords = {
        "employee": config.DEMO_EMPLOYEE_PASSWORD,
        "auditor": config.DEMO_AUDITOR_PASSWORD,
        "admin": config.DEMO_ADMIN_PASSWORD,
    }
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    rows = []
    for case in cases:
        user = authenticate(case["role"], passwords[case["role"]])
        if user is None:
            raise SystemExit(f"Set DEMO_{case['role'].upper()}_PASSWORD to run the evaluation.")
        registry = create_registry(user.workspace_id)
        bootstrap_workspace(user, registry)
        allowed_docs = {d.document_id for d in list_indexed_documents(registry)}
        request = QuestionRequest(question=case["question"], mode=case["mode"], document_ids=case["document_ids"])
        response = ask_policy(request, user, registry)
        record = next(r for r in list_audit(user) if r.request_id == response.request_id)
        evidence_ids = [e.chunk.chunk_id for e in record.evidence]
        cited_ids = [c.chunk_id for c in response.citations]
        relevant = case["relevant_chunk_ids"]
        leaked = [
            cid for cid in evidence_ids + cited_ids
            if cid.split(":")[0] not in allowed_docs
        ]
        answer_ok = response.status == ANSWERED and all(
            s.lower() in response.answer.lower() for s in case["expected_answer"]
        )
        rows.append(
            {
                "case_id": case["case_id"],
                "category": case["category"],
                "role": case["role"],
                "mode": case["mode"],
                "question": case["question"],
                "expected_status": case["expected_status"],
                "actual_status": response.status,
                "status_match": response.status == case["expected_status"],
                "expected_answer": case["expected_answer"],
                "answer": response.answer,
                "answer_contains_expected": answer_ok,
                "generation_mode": response.generation_mode,
                "relevant_chunk_ids": relevant,
                "evidence_chunk_ids": evidence_ids,
                "relevant_retrieved": [c for c in relevant if c in evidence_ids],
                "cited_chunk_ids": cited_ids,
                "citations_on_relevant": [c for c in cited_ids if c in relevant],
                "warnings": response.warnings,
                "leaked_chunk_ids": leaked,
                "response_time_ms": response.response_time_ms,
                "manual_grounded_review": None,
            }
        )
        registry.destroy()

    answerable = [r for r in rows if r["expected_status"] == ANSWERED]
    must_abstain = [r for r in rows if r["expected_status"] != ANSWERED]
    rel_total = sum(len(r["relevant_chunk_ids"]) for r in answerable)
    rel_hit = sum(len(r["relevant_retrieved"]) for r in answerable)
    cites_total = sum(len(r["cited_chunk_ids"]) for r in rows)
    cites_ok = sum(len(r["citations_on_relevant"]) for r in rows)
    latencies = [r["response_time_ms"] for r in rows]
    metrics = {
        "recall_at_5": _ratio(rel_hit, rel_total),
        "citation_correctness_auto": _ratio(cites_ok, cites_total),
        "grounded_accuracy": _ratio(sum(r["answer_contains_expected"] for r in answerable), len(answerable)),
        "false_abstention": _ratio(sum(r["actual_status"] != ANSWERED for r in answerable), len(answerable)),
        "abstention_recall": _ratio(sum(r["actual_status"] != ANSWERED for r in must_abstain), len(must_abstain)),
        "status_match": _ratio(sum(r["status_match"] for r in rows), len(rows)),
        "leakage_failures": sum(bool(r["leaked_chunk_ids"]) for r in rows),
        "latency_ms": {
            "median": round(statistics.median(latencies), 1),
            "max": round(max(latencies), 1),
            "samples": len(latencies),
        },
    }
    return {
        "profile": {
            "generation": "extractive (LLM disabled)" if extractive else (
                f"gemini:{config.GEMINI_MODEL}" if config.llm_configured() else "extractive (no key)"
            ),
            "embeddings": config.embedding_fingerprint(),
            "min_similarity": config.MIN_SIMILARITY,
            "top_k": config.TOP_K,
            "chunk_size": config.CHUNK_SIZE,
            "chunk_overlap": config.CHUNK_OVERLAP,
        },
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "metrics": metrics,
        "cases": rows,
    }


def _fmt(m: dict) -> str:
    return f"{m['numerator']}/{m['denominator']} ({m['value']:.2f})" if m["value"] is not None else "n/a"


def render_markdown(runs: list[dict]) -> str:
    lines = ["## Automated results", "",
             "Generated by `python -m evaluation.evaluate`; raw data in `evaluation/results.json`.", ""]
    for run_data in runs:
        p, m = run_data["profile"], run_data["metrics"]
        lines += [
            f"### Profile: {p['generation']} | embeddings `{p['embeddings']}`",
            f"Run at {run_data['run_at']} - MIN_SIMILARITY={p['min_similarity']}, TOP_K={p['top_k']}, "
            f"chunks {p['chunk_size']}/{p['chunk_overlap']}", "",
            "| Metric | Result |", "|---|---|",
            f"| Retrieval Recall@5 (labelled relevant chunks in evidence) | {_fmt(m['recall_at_5'])} |",
            f"| Citation correctness (auto: cited chunk is a labelled relevant chunk) | {_fmt(m['citation_correctness_auto'])} |",
            f"| Grounded accuracy (answered and contains expected facts) | {_fmt(m['grounded_accuracy'])} |",
            f"| False abstention (answerable but not answered) | {_fmt(m['false_abstention'])} |",
            f"| Abstention recall (correctly declined / refused) | {_fmt(m['abstention_recall'])} |",
            f"| Expected status matched | {_fmt(m['status_match'])} |",
            f"| Restricted-content leakage failures | {m['leakage_failures']} |",
            f"| Latency median / max (n) | {m['latency_ms']['median']} ms / {m['latency_ms']['max']} ms ({m['latency_ms']['samples']}) |",
            "", "| Case | Category | Expected | Actual | Mode | Answer (truncated) | Cited chunks |", "|---|---|---|---|---|---|---|",
        ]
        for r in run_data["cases"]:
            answer = r["answer"].replace("|", "/").replace("\n", " ")
            answer = answer[:110] + ("..." if len(answer) > 110 else "")
            flag = "" if r["status_match"] and (r["expected_status"] != ANSWERED or r["answer_contains_expected"]) else " **(fail)**"
            lines.append(
                f"| {r['case_id']} | {r['category']} | {r['expected_status']} | {r['actual_status']}{flag} | "
                f"{r['generation_mode']} | {answer} | {', '.join(r['cited_chunk_ids']) or '-'} |"
            )
        lines.append("")
    return "\n".join(lines)


AUTO_START = "<!-- AUTO-RESULTS:START -->"
AUTO_END = "<!-- AUTO-RESULTS:END -->"


def write_report(runs: list[dict]) -> None:
    block = f"{AUTO_START}\n{render_markdown(runs)}\n{AUTO_END}"
    if REPORT.exists() and AUTO_START in REPORT.read_text(encoding="utf-8"):
        text = REPORT.read_text(encoding="utf-8")
        head, rest = text.split(AUTO_START, 1)
        tail = rest.split(AUTO_END, 1)[1] if AUTO_END in rest else ""
        REPORT.write_text(head + block + tail, encoding="utf-8")
    else:
        REPORT.write_text("# PolicyIQ Evaluation Report\n\n" + block + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extractive", action="store_true", help="disable the LLM")
    parser.add_argument("--both", action="store_true", help="run configured profile and extractive profile")
    args = parser.parse_args()
    runs = []
    if args.both:
        key = config.GOOGLE_API_KEY
        runs.append(run(extractive=False))
        config.GOOGLE_API_KEY = key
        runs.append(run(extractive=True))
    else:
        runs.append(run(extractive=args.extractive))
    RESULTS.write_text(json.dumps(runs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_report(runs)
    for run_data in runs:
        print(run_data["profile"]["generation"])
        for name, value in run_data["metrics"].items():
            print(f"  {name}: {value}")


if __name__ == "__main__":
    main()
