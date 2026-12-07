"""Generate the synthetic sample policy set and manifest (development-time only).

All content is fictional test data, not real corporate policy.
Run:  python scripts/make_sample_policies.py   (needs requirements-dev.txt for reportlab)
"""

from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "sample_policies"

ALL = ["employee", "auditor", "admin"]
RESTRICTED = ["auditor", "admin"]

# Each page is a list of lines; lines are written exactly as given (no auto-wrapping),
# so headings and body text extract predictably.
TRAVEL_V2_PAGES = [
    [
        "TRAVEL AND EXPENSE POLICY",
        "Version 2 | Effective date: 2025-01-01 | Owner: Finance Department | Status: Approved",
        "",
        "Section 1: Purpose",
        "This policy sets the rules for business travel and the reimbursement of travel expenses.",
        "",
        "Section 2: Scope",
        "This policy applies to all employees and contractors travelling on company business.",
        "",
        "Section 3: Booking",
        "Air travel must be booked in economy class through the approved travel portal.",
        "Flights should be booked at least 14 days before departure where possible.",
        "Hotel costs must not exceed the nightly limit of 150 USD in standard locations.",
        "",
        "Section 4: Claims",
        "Claims must be submitted within 15 days of trip completion.",
        "Each claim must include itemised receipts for every expense above 25 USD.",
    ],
    [
        "Section 5: Approvals",
        "All travel requests must be approved by the line manager before booking.",
        "International travel also requires approval from the department head.",
        "",
        "Section 6: Meals and Per Diem",
        "The daily meal allowance is 60 USD for domestic travel and 90 USD for international travel.",
        "Alcohol is not reimbursable.",
        "",
        "Section 7: Late Claims",
        "Claims submitted after the deadline are reviewed by the Finance Department and may be rejected.",
    ],
]

AUDIT_SOP_PAGES = [
    [
        "INTERNAL AUDIT EVIDENCE RETENTION SOP",
        "Version 3 | Effective date: 2024-10-01 | Owner: Internal Audit | Status: Approved",
        "Classification: Restricted to Internal Audit and administrators",
        "",
        "Section 1: Retention Period",
        "Audit working papers and supporting evidence must be retained for 7 years",
        "from the date of the final audit report.",
        "",
        "Section 2: Access",
        "Access to audit evidence is restricted to the Internal Audit team.",
        "",
        "Section 3: Escalation",
        "Evidence of a control failure must be escalated to the Audit Committee within 5 business days.",
    ]
]

TRAVEL_V1_TXT = """TRAVEL AND EXPENSE POLICY
Version 1 | Effective date: 2023-01-01 | Status: Superseded by Version 2

Section 3: Booking
Air travel must be booked in economy class.
Hotel costs must not exceed the nightly limit of 120 USD in standard locations.

Section 4: Claims
Claims must be submitted within 30 days of trip completion.
Each claim must include receipts for every expense above 50 USD.

Section 6: Meals and Per Diem
The daily meal allowance is 50 USD for all travel.
"""

REMOTE_WORK_TXT = """REMOTE WORK POLICY (DRAFT)
Version 0.9 draft | Effective date: not yet set | Status: Under review

Section 1: Eligibility
Employees may work remotely up to 3 days per week with line manager approval.

Section 2: Equipment
The company provides a laptop; home office furniture is not reimbursed.
"""

LEAVE_V1 = {
    "title": "LEAVE POLICY",
    "meta": "Version 1 | Effective date: 2023-04-01 | Status: Superseded by Version 2",
    "sections": [
        ("Section 1: Annual Leave", [
            "Full-time employees are entitled to 18 days of paid annual leave per calendar year.",
            "Up to 5 unused days may be carried over to the next calendar year.",
        ]),
        ("Section 2: Requesting Leave", [
            "Annual leave requests must be submitted at least 7 days in advance.",
        ]),
    ],
    "table": None,
}

LEAVE_V2 = {
    "title": "LEAVE POLICY",
    "meta": "Version 2 | Effective date: 2025-04-01 | Status: Approved",
    "sections": [
        ("Section 1: Annual Leave", [
            "Full-time employees are entitled to 24 days of paid annual leave per calendar year.",
            "Up to 10 unused days may be carried over to the next calendar year.",
        ]),
        ("Section 2: Requesting Leave", [
            "Annual leave requests must be submitted at least 10 working days in advance.",
        ]),
        ("Section 3: Other Leave Types", [
            "The following entitlements apply per calendar year.",
        ]),
    ],
    "table": [("Leave type", "Days per year"), ("Sick leave", "12"), ("Bereavement leave", "5")],
}

INFOSEC_V1 = {
    "title": "INFORMATION SECURITY POLICY",
    "meta": "Version 1.0 | Effective date: 2024-06-01 | Status: Approved",
    "sections": [
        ("Section 1: Passwords", [
            "Passwords must be at least 12 characters long.",
            "Multi-factor authentication is mandatory for all remote access.",
        ]),
        ("Section 2: Incident Reporting", [
            "Suspected security incidents must be reported to the IT Service Desk within 24 hours.",
        ]),
        ("Section 3: Data Handling", [
            "Confidential data must not be stored on personal devices.",
        ]),
    ],
    "table": None,
}

MANIFEST = [
    {
        "filename": "travel_v2.pdf",
        "document_id": "travel_v2",
        "metadata": {
            "document_name": "Travel Policy",
            "policy_key": "travel",
            "version": "2",
            "effective_date": "2025-01-01",
            "approval_status": "approved",
            "allowed_roles": ALL,
        },
    },
    {
        "filename": "travel_v1.txt",
        "document_id": "travel_v1",
        "metadata": {
            "document_name": "Travel Policy",
            "policy_key": "travel",
            "version": "1",
            "effective_date": "2023-01-01",
            "approval_status": "superseded",
            "allowed_roles": ALL,
        },
    },
    {
        "filename": "leave_v1.docx",
        "document_id": "leave_v1",
        "metadata": {
            "document_name": "Leave Policy",
            "policy_key": "leave",
            "version": "1",
            "effective_date": "2023-04-01",
            "approval_status": "superseded",
            "allowed_roles": ALL,
        },
    },
    {
        "filename": "leave_v2.docx",
        "document_id": "leave_v2",
        "metadata": {
            "document_name": "Leave Policy",
            "policy_key": "leave",
            "version": "2",
            "effective_date": "2025-04-01",
            "approval_status": "approved",
            "allowed_roles": ALL,
        },
    },
    {
        "filename": "infosec_v1.docx",
        "document_id": "infosec_v1",
        "metadata": {
            "document_name": "Information Security Policy",
            "policy_key": "infosec",
            "version": "1.0",
            "effective_date": "2024-06-01",
            "approval_status": "approved",
            "allowed_roles": ALL,
        },
    },
    {
        "filename": "remote_work_draft.txt",
        "document_id": "remote_work_draft",
        "metadata": {
            "document_name": "Remote Work Policy",
            "policy_key": "remote_work",
            "version": "0.9-draft",
            "effective_date": None,
            "approval_status": "unknown",
            "allowed_roles": ALL,
        },
    },
    {
        "filename": "audit_evidence_sop.pdf",
        "document_id": "audit_evidence_sop",
        "metadata": {
            "document_name": "Internal Audit Evidence Retention SOP",
            "policy_key": "audit_evidence",
            "version": "3",
            "effective_date": "2024-10-01",
            "approval_status": "approved",
            "allowed_roles": RESTRICTED,
        },
    },
]


def write_pdf(path: Path, pages: list[list[str]]) -> None:
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    pdf = canvas.Canvas(str(path), pagesize=A4)
    pdf.setTitle(path.stem)
    width, height = A4
    for lines in pages:
        y = height - 60
        for line in lines:
            pdf.setFont("Helvetica-Bold" if line.isupper() or line.startswith("Section") else "Helvetica", 10)
            pdf.drawString(50, y, line)
            y -= 16
        pdf.showPage()
    pdf.save()


def write_docx(path: Path, spec: dict) -> None:
    from docx import Document

    doc = Document()
    doc.add_heading(spec["title"], level=0)
    doc.add_paragraph(spec["meta"])
    for heading, paragraphs in spec["sections"]:
        doc.add_heading(heading, level=1)
        for text in paragraphs:
            doc.add_paragraph(text)
    if spec["table"]:
        rows = spec["table"]
        table = doc.add_table(rows=len(rows), cols=len(rows[0]))
        for r, row in enumerate(rows):
            for c, value in enumerate(row):
                table.cell(r, c).text = value
    doc.core_properties.title = spec["title"]
    doc.save(str(path))


def main() -> None:
    OUT.mkdir(exist_ok=True)
    write_pdf(OUT / "travel_v2.pdf", TRAVEL_V2_PAGES)
    write_pdf(OUT / "audit_evidence_sop.pdf", AUDIT_SOP_PAGES)
    (OUT / "travel_v1.txt").write_text(TRAVEL_V1_TXT, encoding="utf-8")
    (OUT / "remote_work_draft.txt").write_text(REMOTE_WORK_TXT, encoding="utf-8")
    write_docx(OUT / "leave_v1.docx", LEAVE_V1)
    write_docx(OUT / "leave_v2.docx", LEAVE_V2)
    write_docx(OUT / "infosec_v1.docx", INFOSEC_V1)
    (OUT / "manifest.json").write_text(json.dumps(MANIFEST, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(MANIFEST)} synthetic policies to {OUT}")


if __name__ == "__main__":
    main()
