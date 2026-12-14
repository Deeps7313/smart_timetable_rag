"""Generate synthetic college policy PDFs used for RAG development and tests.

Why synthetic documents
-----------------------
Official college policy PDFs must not be pushed to a public repository or to
an external LLM without institutional permission. These generated files let
the ingestion, retrieval and answer-generation stages be developed and tested
end to end while remaining clearly non-official.

Every page carries the banner:

    SYNTHETIC SAMPLE POLICY - NOT AN OFFICIAL COLLEGE POLICY.

The text is deliberately realistic (real-looking rules, numbers, department
sections) so retrieval quality and citation accuracy can be evaluated. When
official PDFs arrive, they are uploaded through the normal API and these files
are simply removed - the RAG architecture does not change.

Usage
-----
    python scripts/generate_sample_pdfs.py            # write missing files
    python scripts/generate_sample_pdfs.py --force    # overwrite

Output: data/sample_documents/*.pdf
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    PageTemplate,
    Paragraph,
    Spacer,
)

MODULE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = MODULE_ROOT / "data" / "sample_documents"

BANNER = "SYNTHETIC SAMPLE POLICY - NOT AN OFFICIAL COLLEGE POLICY."

# ---------------------------------------------------------------------------
# Document definitions
# Each document: metadata + list of pages. Each page: list of content items.
# A content item is ("title" | "h" | "p" | "li", text).
# ---------------------------------------------------------------------------

DOCUMENTS: list[dict] = [
    {
        "file_name": "Faculty_Leave_Policy.pdf",
        "doc_id": "SAMPLE-FLP-001",
        "version": "1.0",
        "department": "Institutional",
        "title": "Faculty Leave Policy",
        "pages": [
            [
                ("title", "Faculty Leave Policy"),
                ("meta", "Document ID: SAMPLE-FLP-001  |  Version 1.0  |  Effective: 01 June 2025"),
                ("meta", "Applies to: all teaching faculty of the institution"),
                ("h", "1. Purpose and scope"),
                ("p",
                 "This policy defines the leave entitlements available to teaching faculty, the "
                 "procedure for applying for leave, the responsibilities of the Head of Department "
                 "(HOD) and the Principal, and the department specific restrictions that apply to "
                 "simultaneous faculty absence. It covers casual leave, sick leave, earned leave, "
                 "maternity leave, duty leave and leave without pay."),
                ("p",
                 "This policy does not describe how classes are reallocated during an absence. "
                 "Class adjustment and faculty substitution are governed by the Faculty "
                 "Substitution Guidelines."),
                ("h", "2. Guiding principles"),
                ("li", "Student contact hours must not be lost because of faculty absence."),
                ("li", "Leave is a right, but it is granted subject to academic continuity."),
                ("li", "All leave must be recorded in the departmental leave register."),
                ("p",
                 "The Head of Department is the recommending authority for every leave request. "
                 "The Principal is the sanctioning authority. No leave is valid until it is "
                 "sanctioned in writing."),
            ],
            [
                ("h", "3. Types of leave and annual entitlement"),
                ("p",
                 "The following entitlements apply to a full academic year, which runs from "
                 "01 June to 31 May. Entitlements are prorated for faculty who join during the "
                 "year."),
                ("li",
                 "Casual Leave (CL): 12 working days per academic year. Casual leave is intended "
                 "for short, unforeseen personal matters. It may not be combined with earned "
                 "leave and may not be prefixed or suffixed to a vacation period. Unused casual "
                 "leave lapses at the end of the academic year and is not encashable."),
                ("li",
                 "Sick Leave (SL): 10 working days per academic year, on medical grounds. An "
                 "absence of more than three consecutive working days requires a medical "
                 "certificate from a registered practitioner."),
                ("li",
                 "Earned Leave (EL): 15 working days per academic year, credited in advance at "
                 "the rate of one day for every 11 days of duty. Earned leave may accumulate up "
                 "to a maximum of 45 days and is the only leave type that may be encashed at the "
                 "time of retirement."),
                ("li",
                 "Maternity Leave: 180 calendar days, which may be availed in not more than two "
                 "spells. Paternity Leave: 10 working days, to be availed within 90 days of the "
                 "birth of the child."),
                ("li",
                 "Duty Leave: granted for official representation of the institution, "
                 "examination duties assigned by the Controller of Examinations, refresher "
                 "courses, paper presentation at recognised conferences and approved research "
                 "work. Duty leave does not reduce any annual entitlement."),
                ("li",
                 "Leave Without Pay (LWP): granted only in exceptional circumstances with the "
                 "written approval of the Principal, when no other leave balance is available."),
                ("p",
                 "Casual leave and sick leave are counted in working days. Saturdays, Sundays, "
                 "declared holidays and vacation periods are not counted as leave days."),
            ],
            [
                ("h", "4. Procedure for applying for leave"),
                ("p",
                 "The procedure below is mandatory for all leave types except emergency medical "
                 "leave, which is covered in Section 5."),
                ("li",
                 "Step 1 - Application. The faculty member submits Form L-1 through the "
                 "department office. Planned leave must be applied for at least seven working "
                 "days in advance. Casual leave of two days or less may be applied for with 24 "
                 "hours notice."),
                ("li",
                 "Step 2 - Class continuity check. Before recommending the request, the HOD "
                 "verifies that every scheduled class during the absence is covered, either by "
                 "class adjustment or by a nominated substitute faculty member."),
                ("li",
                 "Step 3 - Recommendation. The HOD records a recommendation with reasons on "
                 "Form L-1 and forwards it to the Principal within two working days."),
                ("li",
                 "Step 4 - Sanction. The Principal sanctions or rejects the request in writing."),
                ("li",
                 "Step 5 - Recording. The department office enters the sanctioned leave in the "
                 "leave register and updates the faculty availability record used for "
                 "timetabling."),
                ("p",
                 "A faculty member remains responsible for the classes scheduled during an "
                 "absence until a substitute has been nominated and approved. Leaving a class "
                 "unattended is treated as a breach of duty, not as leave."),
            ],
            [
                ("h", "5. Emergency and medical leave"),
                ("p",
                 "In a medical emergency or an unforeseen personal emergency, the faculty member "
                 "informs the HOD by telephone or email within 24 hours of the start of the "
                 "absence. Form L-2, together with a medical certificate where applicable, must "
                 "be submitted within three working days of resuming duty. The HOD arranges "
                 "immediate class coverage and reports the arrangement to the Principal."),
                ("h", "6. Department specific restrictions"),
                ("p",
                 "The following department specific limits apply in addition to the general "
                 "rules above. Where a department specific rule conflicts with a general rule, "
                 "the department specific rule applies to that department only."),
                ("li",
                 "Computer Science and Engineering: not more than three faculty members of the "
                 "department may be on leave on the same working day."),
                ("li",
                 "Electronics and Communication Engineering: no casual leave is granted during "
                 "the laboratory examination week announced by the Controller of Examinations."),
                ("li",
                 "Mechanical Engineering: casual leave is not granted on days scheduled for "
                 "workshop assessment."),
                ("li",
                 "Basic Sciences and Humanities: leave must be planned so that it does not "
                 "overlap an examination invigilation duty already assigned."),
                ("h", "7. Custodian and review"),
                ("p",
                 "The Dean of Academic Affairs is the custodian of this policy. The policy is "
                 "reviewed annually by the Academic Council. Questions on interpretation are "
                 "referred to the Dean of Academic Affairs through the Head of Department."),
            ],
        ],
    },
    {
        "file_name": "Faculty_Workload_Policy.pdf",
        "doc_id": "SAMPLE-FWP-001",
        "version": "1.0",
        "department": "Institutional",
        "title": "Faculty Workload Policy",
        "pages": [
            [
                ("title", "Faculty Workload Policy"),
                ("meta", "Document ID: SAMPLE-FWP-001  |  Version 1.0  |  Effective: 01 June 2025"),
                ("meta", "Applies to: all teaching faculty of the institution"),
                ("h", "1. Purpose"),
                ("p",
                 "This policy defines how the weekly teaching workload of a faculty member is "
                 "calculated, the maximum and minimum workload permitted for each designation, "
                 "and the approval required to exceed the prescribed limits. The workload "
                 "figures defined here are the figures used when the timetable is generated and "
                 "when a substitute faculty member is nominated."),
                ("h", "2. Definitions"),
                ("li",
                 "Contact hour: one scheduled clock hour of instruction in the approved "
                 "timetable."),
                ("li",
                 "Workload hour: the value assigned to an activity for workload purposes. One "
                 "theory lecture hour equals one workload hour. One practical or laboratory "
                 "hour equals one workload hour. One tutorial hour equals one workload hour."),
                ("li",
                 "Weekly teaching workload: the sum of the workload hours a faculty member is "
                 "scheduled to teach in a week, including substitution hours."),
                ("li",
                 "Additional academic duty: project guidance, seminar coordination, mentoring "
                 "and similar activities that carry a defined workload credit."),
            ],
            [
                ("h", "3. Prescribed workload limits"),
                ("p",
                 "The following weekly teaching workload limits apply to a normal teaching "
                 "week. A normal teaching week contains five working days."),
                ("li",
                 "Assistant Professor: maximum 18 workload hours per week, minimum 12 workload "
                 "hours per week."),
                ("li",
                 "Associate Professor: maximum 16 workload hours per week, minimum 10 workload "
                 "hours per week."),
                ("li",
                 "Professor: maximum 14 workload hours per week, minimum 8 workload hours per "
                 "week."),
                ("li",
                 "Head of Department: maximum 8 workload hours per week of teaching, in addition "
                 "to administrative duties which carry a separate workload credit of 8 hours."),
                ("li",
                 "Faculty appointed exclusively for laboratory instruction: maximum 20 workload "
                 "hours per week."),
                ("p",
                 "In no case may the weekly teaching workload of any faculty member exceed 22 "
                 "workload hours, including substitution hours, except under a written "
                 "emergency arrangement approved by the Principal for a period not exceeding "
                 "two weeks."),
                ("p",
                 "A faculty member whose weekly teaching workload is below the prescribed "
                 "minimum may be assigned additional academic duties, or additional teaching in "
                 "another department with the consent of both Heads of Department."),
            ],
            [
                ("h", "4. Additional academic duty credits"),
                ("li",
                 "Project or dissertation guidance: one workload hour per week for every four "
                 "students guided, subject to a maximum of three workload hours per week."),
                ("li",
                 "Class advisor or mentor: two workload hours per week per assigned class."),
                ("li",
                 "Departmental examination coordinator: three workload hours per week during "
                 "the examination period only."),
                ("h", "5. Illustration of a workload calculation"),
                ("p",
                 "An Assistant Professor teaching four theory courses of four hours each week, "
                 "one laboratory of two hours per week and one tutorial hour has a weekly "
                 "teaching workload of 16 plus 2 plus 1, that is 19 workload hours. This "
                 "exceeds the limit of 18 workload hours for the designation, so the timetable "
                 "must be revised or an excess workload approval obtained from the Principal "
                 "before the semester begins."),
                ("h", "6. Excess workload approval"),
                ("p",
                 "Excess workload is approved only when no other eligible faculty member is "
                 "available. The HOD submits Form W-1 with the revised workload statement to the "
                 "Principal. Approval is valid for one semester and must be renewed. Excess "
                 "workload approval does not create an entitlement to additional remuneration "
                 "unless a separate scheme provides for it."),
                ("h", "7. Records and review"),
                ("p",
                 "The department maintains a workload statement for every faculty member, "
                 "updated at the start of each semester and after every substitution. The Dean "
                 "of Academic Affairs audits workload statements once per semester. This policy "
                 "is reviewed by the Academic Council every two years."),
            ],
        ],
    },
    {
        "file_name": "Faculty_Substitution_Guidelines.pdf",
        "doc_id": "SAMPLE-FSG-001",
        "version": "1.0",
        "department": "Institutional",
        "title": "Faculty Substitution Guidelines",
        "pages": [
            [
                ("title", "Faculty Substitution Guidelines"),
                ("meta", "Document ID: SAMPLE-FSG-001  |  Version 1.0  |  Effective: 01 June 2025"),
                ("meta", "Applies to: all teaching departments"),
                ("h", "1. Purpose"),
                ("p",
                 "These guidelines define when a substitute faculty member is required, the "
                 "eligibility criteria a substitute must satisfy, the approval process and the "
                 "records that must be maintained. They are read together with the Faculty "
                 "Leave Policy and the Faculty Workload Policy."),
                ("h", "2. When substitution is required"),
                ("li",
                 "A substitute is required whenever a scheduled class would otherwise be "
                 "unattended because of planned leave, casual leave, sick leave, duty leave, "
                 "official deputation or an unplanned absence."),
                ("li",
                 "A substitute is required for a laboratory session only if that session cannot "
                 "be rescheduled within the same week with the approval of the HOD."),
                ("li",
                 "Absence of up to three working days is normally managed by class adjustment "
                 "within the department. Absence exceeding three working days requires a "
                 "formal substitution arrangement for the whole period."),
                ("h", "3. Authority and responsibility"),
                ("p",
                 "The Head of Department is responsible for nominating a substitute. The "
                 "Principal approves substitutions that continue beyond three working days. "
                 "The academic office records the arrangement and informs the students "
                 "concerned."),
                ("p",
                 "Determination of a faculty member's eligibility, actual timetable "
                 "availability and current workload is performed by the institutional timetable "
                 "and substitution system using the criteria stated in these guidelines. These "
                 "guidelines state the criteria; they are not themselves an availability or "
                 "workload calculation."),
            ],
            [
                ("h", "4. Eligibility criteria for a substitute"),
                ("p",
                 "A faculty member may be nominated as a substitute only if all of the "
                 "following conditions are satisfied."),
                ("li",
                 "(a) Department: the substitute belongs to the same department as the subject, "
                 "unless the HOD of the originating department certifies in writing that no "
                 "eligible faculty member is available within the department."),
                ("li",
                 "(b) Subject competence: the substitute has taught the subject, or an "
                 "equivalent subject in the same subject board, within the preceding two "
                 "academic years."),
                ("li",
                 "(c) Workload headroom: the substitution does not take the substitute's weekly "
                 "teaching workload above the limit prescribed for the designation in the "
                 "Faculty Workload Policy."),
                ("li",
                 "(d) Timetable availability: the substitute has no other scheduled class, "
                 "laboratory, invigilation duty or approved leave during the class period to be "
                 "covered."),
                ("li",
                 "(e) No self-substitution: a faculty member may not substitute for a class "
                 "that they are already scheduled to teach in the same period."),
                ("p",
                 "Where more than one faculty member satisfies the criteria, preference is "
                 "given in this order: faculty with the lowest current weekly teaching "
                 "workload; then faculty who taught the subject most recently; then the faculty "
                 "member with the greatest seniority."),
            ],
            [
                ("h", "5. Procedure"),
                ("li",
                 "Step 1 - Nomination. The HOD identifies an eligible substitute and records "
                 "the nomination on Form S-1, stating the classes covered, the dates and the "
                 "reason for the substitution."),
                ("li",
                 "Step 2 - Consent. The nominated faculty member confirms acceptance in writing "
                 "or by authenticated system action before the substitution takes effect."),
                ("li",
                 "Step 3 - Approval. Substitutions of up to three working days are approved by "
                 "the HOD. Substitutions extending beyond three working days require the "
                 "approval of the Principal."),
                ("li",
                 "Step 4 - Notification. The department office notifies the affected class "
                 "representatives and updates the published timetable notice board and the "
                 "institutional timetable record."),
                ("li",
                 "Step 5 - Delivery. The substitute conducts the session and signs the class "
                 "register. The session is recorded against the substitute, not the absent "
                 "faculty member."),
                ("h", "6. Limits on substitution"),
                ("li",
                 "A faculty member may not substitute more than six workload hours per week."),
                ("li",
                 "Substitution may not be used to cover an absence that has not been recorded "
                 "as leave or deputation."),
                ("li",
                 "A probationary faculty member in the first semester of service may not act as "
                 "a substitute for a laboratory examination session."),
            ],
            [
                ("h", "7. Records and audit"),
                ("p",
                 "Every substitution is recorded in the departmental substitution register with "
                 "the document reference, the substitute, the absent faculty member, the "
                 "subject, the class period and the approval reference. The register is "
                 "reconciled with the attendance register at the end of every month. The Dean "
                 "of Academic Affairs audits substitution records once per semester."),
                ("h", "8. Department specific substitution guidelines"),
                ("p",
                 "The following department specific guidelines apply in addition to the general "
                 "criteria in Section 4. They apply only within the named department."),
                ("li",
                 "Computer Science and Engineering: a laboratory session may be substituted "
                 "only by faculty holding competence in that laboratory environment; a theory "
                 "session may be substituted by any eligible faculty member of the department "
                 "who has taught the subject."),
                ("li",
                 "Electronics and Communication Engineering: substitution is permitted only "
                 "within the same specialisation stream, for example communication systems or "
                 "VLSI design."),
                ("li",
                 "Mechanical Engineering: workshop and machine shop sessions may be substituted "
                 "only by faculty trained in workshop safety supervision."),
                ("li",
                 "Basic Sciences and Humanities: a substitute must belong to the same subject "
                 "board, for example mathematics, physics or English."),
                ("h", "9. Non-compliance"),
                ("p",
                 "A class conducted without an approved substitution arrangement is treated as "
                 "an unattended class and is reported to the Principal by the Dean of Academic "
                 "Affairs. Repeated non-compliance is addressed through the institutional "
                 "disciplinary procedure for faculty."),
            ],
        ],
    },
]


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "PolicyTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=17,
            leading=21,
            spaceAfter=10,
        ),
        "meta": ParagraphStyle(
            "PolicyMeta",
            parent=base["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=8.5,
            leading=11.5,
            textColor="#333333",
        ),
        "h": ParagraphStyle(
            "PolicyHeading",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=11,
            leading=14,
            spaceBefore=9,
            spaceAfter=4,
        ),
        "p": ParagraphStyle(
            "PolicyBody",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=13.5,
            alignment=TA_JUSTIFY,
            spaceAfter=6,
        ),
        "li": ParagraphStyle(
            "PolicyBullet",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=13.5,
            leftIndent=12,
            bulletIndent=2,
            alignment=TA_JUSTIFY,
            spaceAfter=4,
        ),
    }


def _escape(text: str) -> str:
    """Escape characters that ReportLab's mini-HTML parser would consume."""
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _page_decorator(canvas, doc) -> None:  # noqa: ANN001 - ReportLab callback
    """Draw the synthetic banner and page number on every page."""
    canvas.saveState()
    width, height = A4
    canvas.setFont("Helvetica-Bold", 7.5)
    canvas.setFillColorRGB(0.7, 0.0, 0.0)
    canvas.drawCentredString(width / 2.0, height - 12 * mm, BANNER)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColorRGB(0.25, 0.25, 0.25)
    canvas.drawRightString(width - 18 * mm, 12 * mm, f"Page {doc.page}")
    canvas.drawString(
        18 * mm,
        12 * mm,
        f"{doc.sample_doc_id} v{doc.sample_version} (synthetic sample)",
    )
    canvas.setStrokeColorRGB(0.8, 0.8, 0.8)
    canvas.line(18 * mm, 15 * mm, width - 18 * mm, 15 * mm)
    canvas.restoreState()


def build_pdf(document: dict, output_path: Path) -> Path:
    """Render one synthetic policy document to ``output_path``."""
    styles = _styles()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    doc = BaseDocTemplate(
        str(output_path),
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=22 * mm,
        bottomMargin=20 * mm,
        title=document["title"],
        author="Synthetic sample generator",
        subject=BANNER,
        creator="rag_policy_assistant/scripts/generate_sample_pdfs.py",
    )
    # Metadata consumed by the page decorator.
    doc.sample_doc_id = document["doc_id"]
    doc.sample_version = document["version"]

    frame = Frame(
        doc.leftMargin,
        doc.bottomMargin,
        doc.width,
        doc.height,
        id="policy-frame",
    )
    doc.addPageTemplates(
        [PageTemplate(id="policy", frames=[frame], onPage=_page_decorator)]
    )

    story: list = []
    # The banner is also placed in the body so text extraction from page 1
    # always contains the synthetic marker.
    story.append(Paragraph(_escape(BANNER), styles["meta"]))
    story.append(Spacer(1, 6))

    for page_number, items in enumerate(document["pages"], start=1):
        if page_number > 1:
            story.append(Spacer(1, 1))
        for kind, text in items:
            safe = _escape(text)
            if kind == "title":
                story.append(Paragraph(safe, styles["title"]))
            elif kind == "meta":
                story.append(Paragraph(safe, styles["meta"]))
            elif kind == "h":
                story.append(Paragraph(safe, styles["h"]))
            elif kind == "li":
                story.append(Paragraph(safe, styles["li"], bulletText="\u2022"))
            else:
                story.append(Paragraph(safe, styles["p"]))
        # Force one PDF page per logical page so page citations stay stable.
        if page_number < len(document["pages"]):
            from reportlab.platypus import PageBreak

            story.append(PageBreak())

    doc.build(story)
    return output_path


def verify_pdf(path: Path) -> tuple[int, int]:
    """Read the PDF back with pypdf: return (page_count, extracted_chars)."""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    chars = 0
    for page in reader.pages:
        chars += len((page.extract_text() or "").strip())
    return len(reader.pages), chars


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for generated PDFs (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing files instead of skipping them",
    )
    args = parser.parse_args(argv)

    written: list[Path] = []
    for document in DOCUMENTS:
        target = args.output_dir / document["file_name"]
        if target.exists() and not args.force:
            print(f"SKIP   {target.name} (already exists, use --force)")
            continue
        build_pdf(document, target)
        pages, chars = verify_pdf(target)
        print(f"WROTE  {target.name}: {pages} pages, {chars} extractable characters")
        if pages == 0 or chars == 0:
            print(f"ERROR  {target.name} has no extractable text", file=sys.stderr)
            return 1
        written.append(target)

    if not written:
        print("Nothing to do (all sample documents already present).")
    else:
        print(f"\nGenerated {len(written)} synthetic policy PDF(s) in {args.output_dir}")
        print(f"Reminder: {BANNER}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
