"""Dummy-data definitions for the RAG College Policy Assistant.

Why this file exists
--------------------
The RAG module needs three different kinds of non-production data:

1. A safe corpus. Real college policy PDFs are institutional data and must not
   be pushed to a repository or sent to a cloud LLM without written permission.
   The synthetic documents generated from ``DOCUMENTS`` (see
   ``generate_sample_pdfs.py``) plus ``EXTRA_DOCUMENTS`` below form the
   development corpus. Every page carries the banner
   ``SYNTHETIC SAMPLE POLICY - NOT AN OFFICIAL COLLEGE POLICY.``
2. Broken-input fixtures. Ingestion must be tested against the files that
   actually break real systems: a file that is not a PDF, a truncated PDF, a
   PDF with no text layer (scan without OCR) and a PDF with no pages.
3. An evaluation question bank. Retrieval quality cannot be judged by eyeballing
   a single question, so ``QUESTION_BANK`` holds expected evidence (document,
   page, key phrase) for questions that the corpus can and cannot answer. The
   answers live in the PDFs, not here: this file stores only expectations.

Design rules
------------
* Every expected page number and key phrase in ``QUESTION_BANK`` is checked
  against the real extracted text by ``scripts/verify_dummy_data.py``. If a
  document is edited, the verifier fails instead of quietly grading against a
  wrong page number.
* Nothing here is imported by ``app/``. This is development and test data only,
  so the production package never depends on fixtures.
* Values are kept consistent across documents on purpose. The leave policy caps
  simultaneous CSE absence at three faculty members and the CSE department
  guidelines restate the same cap, which lets the assistant answer
  cross-document questions without contradicting itself.
"""

from __future__ import annotations

BANNER = "SYNTHETIC SAMPLE POLICY - NOT AN OFFICIAL COLLEGE POLICY."

# ---------------------------------------------------------------------------
# Additional synthetic policy documents (same schema as the core corpus in
# scripts/generate_sample_pdfs.py).
#
# Content item kinds: ("title" | "meta" | "h" | "p" | "li", text).
# Each inner list is one logical page; the generator forces a PDF page break
# after it so cited page numbers stay stable.
# ---------------------------------------------------------------------------

EXTRA_DOCUMENTS: list[dict] = [
    {
        "file_name": "Department_Guidelines_CSE.pdf",
        "doc_id": "SAMPLE-DGL-CSE-001",
        "version": "1.0",
        "department": "Computer Science and Engineering",
        "title": "Department Guidelines - Computer Science and Engineering",
        "pages": [
            [
                ("title", "Department Guidelines - Computer Science and Engineering"),
                ("meta", "Document ID: SAMPLE-DGL-CSE-001  |  Version 1.0  |  Effective: 01 July 2025"),
                ("meta", "Applies to: teaching faculty of the Department of Computer Science and Engineering"),
                ("h", "1. Purpose and scope"),
                ("p",
                 "These department guidelines supplement the institutional Faculty Leave Policy, "
                 "Faculty Workload Policy and Faculty Substitution Guidelines with rules that apply "
                 "only to the Department of Computer Science and Engineering. Where a department "
                 "rule and an institutional rule differ, the department rule applies within this "
                 "department only and does not change the institutional rule for other departments."),
                ("h", "2. Faculty categories and subject allocation"),
                ("li",
                 "Core faculty: appointed against a sanctioned teaching post and eligible to be "
                 "allocated both theory and laboratory courses."),
                ("li",
                 "Visiting faculty: appointed for a maximum of two consecutive semesters and not "
                 "eligible to act as a class advisor or as a member of the department examination "
                 "committee."),
                ("li",
                 "Laboratory instructors: appointed exclusively for laboratory instruction; the "
                 "workload limit for this category is stated in the Faculty Workload Policy."),
                ("p",
                 "The Head of Department publishes the subject allocation for the coming semester "
                 "at least fourteen working days before the semester begins, so that the timetable "
                 "can be generated from an approved allocation. A faculty member may request a "
                 "change of allocation only before the timetable is published."),
            ],
            [
                ("h", "3. Laboratory organisation and safety"),
                ("li",
                 "The standard laboratory batch size is 20 students. A batch larger than 20 "
                 "students must be divided into two sessions; the additional session is counted "
                 "as an additional two workload hours."),
                ("li",
                 "Each laboratory session is two clock hours and carries two workload hours."),
                ("li",
                 "A laboratory session may be conducted or substituted only by faculty who have "
                 "completed the department laboratory safety orientation in the current academic "
                 "year."),
                ("li",
                 "Laboratory manuals, software licences and machine images are maintained by the "
                 "department laboratory committee, which reports to the Head of Department."),
                ("h", "4. Duties in addition to teaching"),
                ("li",
                 "Invigilation duty assigned by the Controller of Examinations is compulsory and "
                 "is not counted as teaching workload."),
                ("li",
                 "Internal assessment duty, including question paper setting and evaluation for "
                 "department subjects, is part of normal duty and is not separately credited."),
                ("li",
                 "Project or dissertation guidance is credited at one workload hour per week for "
                 "every four students guided, subject to the institutional maximum."),
                ("li",
                 "Class advisor duty is credited at two workload hours per week per assigned class."),
            ],
            [
                ("h", "5. Simultaneous absence in this department"),
                ("p",
                 "Section 6 of the Faculty Leave Policy states that not more than three faculty "
                 "members of this department may be on leave on the same working day. This "
                 "department applies that limit as follows."),
                ("li",
                 "A leave request that would take the number of faculty on leave above three on "
                 "the same working day is deferred to another date, unless the Head of Department "
                 "certifies that no class will be lost."),
                ("li",
                 "Where deferral is not possible, the request is referred to the Principal with a "
                 "written class coverage plan."),
                ("li",
                 "No casual leave is granted to faculty of this department during the laboratory "
                 "examination week announced by the Controller of Examinations, consistent with "
                 "the institutional leave policy."),
                ("h", "6. Substitution within this department"),
                ("li",
                 "A theory session is covered by an eligible faculty member of this department who "
                 "has taught the subject, or an equivalent subject in the same subject board, "
                 "within the preceding two academic years."),
                ("li",
                 "A laboratory session is covered only by faculty competent in that laboratory "
                 "environment, in line with the institutional substitution guidelines."),
                ("li",
                 "Where several faculty members are eligible, preference follows the "
                 "institutional order: lowest current weekly teaching workload, then most recent "
                 "teaching of the subject, then seniority."),
                ("h", "7. Records and escalation"),
                ("p",
                 "The department maintains the subject allocation register, the laboratory "
                 "allocation register and the substitution register. Disagreements about "
                 "eligibility are recorded with reasons and escalated by the Head of Department "
                 "to the Dean of Academic Affairs."),
            ],
        ],
    },
    {
        "file_name": "Academic_Regulations.pdf",
        "doc_id": "SAMPLE-ACR-001",
        "version": "1.0",
        "department": "Institutional",
        "title": "Academic Regulations",
        "pages": [
            [
                ("title", "Academic Regulations"),
                ("meta", "Document ID: SAMPLE-ACR-001  |  Version 1.0  |  Effective: 01 June 2025"),
                ("meta", "Applies to: all undergraduate programmes of the institution"),
                ("h", "1. Semester structure"),
                ("p",
                 "The academic year runs from 01 June to 31 May and contains two semesters. An odd "
                 "semester is scheduled for 18 working weeks of instruction and an even semester "
                 "for 16 working weeks. A working week contains five working days. Teaching hours "
                 "lost to declared holidays are compensated by the department through additional "
                 "sessions recorded in the timetable."),
                ("h", "2. Credits and course registration"),
                ("li",
                 "One credit equals one hour of theory instruction or two hours of laboratory "
                 "instruction per week for a full semester."),
                ("li",
                 "A student registers for courses within the first five working days of the "
                 "semester. Late registration is permitted up to the tenth working day with the "
                 "written approval of the Head of Department."),
                ("li",
                 "A course may be added or dropped within the first ten working days. No course "
                 "may be dropped after the internal assessment marks have been recorded."),
                ("p",
                 "A student must register for a minimum of 18 credits and may not register for "
                 "more than 30 credits in a semester without the approval of the Dean of Academic "
                 "Affairs."),
            ],
            [
                ("h", "3. Attendance requirement"),
                ("p",
                 "A student must have at least 75 percent attendance in each registered course to "
                 "be eligible to appear for the end semester examination. Attendance is computed "
                 "from the class register maintained by the faculty member who conducted the "
                 "session, including sessions conducted by a substitute faculty member."),
                ("li",
                 "A student with attendance between 65 and 75 percent may be condoned once during "
                 "the programme, on medical grounds supported by a certificate, with the written "
                 "approval of the Principal."),
                ("li",
                 "A student with attendance below 65 percent is not eligible for the end semester "
                 "examination and must repeat the course when it is offered next."),
                ("li",
                 "Approved duty leave for representing the institution in sports, cultural or "
                 "technical events is counted as attendance."),
                ("h", "4. Assessment pattern"),
                ("p",
                 "Each theory course carries 100 marks, divided into 40 marks of continuous "
                 "internal assessment and 60 marks for the end semester examination. Continuous "
                 "internal assessment consists of three tests, of which the best two are counted, "
                 "together with assignments and seminar performance."),
            ],
            [
                ("h", "5. Practical examinations"),
                ("p",
                 "A laboratory course is assessed continuously for 60 marks and by an end semester "
                 "practical examination for 40 marks. The practical examination is conducted by one "
                 "internal examiner and one external examiner appointed by the Controller of "
                 "Examinations. A faculty member may not act as an internal examiner for a "
                 "laboratory course in which they are the class teacher for more than one batch."),
                ("h", "6. Results and revaluation"),
                ("li",
                 "Results are declared within 21 working days of the last examination of the "
                 "semester."),
                ("li",
                 "A student may apply for revaluation of a theory paper within seven working days "
                 "of the declaration of results, on payment of the prescribed fee."),
                ("li",
                 "Revaluation is carried out by a faculty member other than the original examiner."),
                ("h", "7. Promotion and malpractice"),
                ("li",
                 "A student is promoted to the next semester when no more than two courses of the "
                 "current semester are pending."),
                ("li",
                 "Cases of malpractice in an examination are referred to the institutional "
                 "malpractice committee, which reports to the Principal."),
            ],
        ],
    },
    {
        "file_name": "General_Institutional_Policies.pdf",
        "doc_id": "SAMPLE-GIP-001",
        "version": "1.0",
        "department": "Institutional",
        "title": "General Institutional Policies",
        "pages": [
            [
                ("title", "General Institutional Policies"),
                ("meta", "Document ID: SAMPLE-GIP-001  |  Version 1.0  |  Effective: 01 June 2025"),
                ("meta", "Applies to: all faculty members and administrative staff"),
                ("h", "1. Working hours and attendance"),
                ("p",
                 "The institutional working hours are 09:00 to 16:45, Monday to Friday. Classes, "
                 "laboratory sessions and office work are scheduled only within these working "
                 "hours."),
                ("p",
                 "Saturday is a non-teaching day used for administrative work, departmental "
                 "meetings and examination work; faculty members are expected to be available on "
                 "campus on Saturdays only when a meeting or examination duty is scheduled."),
                ("li",
                 "Every faculty member records daily attendance in the institutional attendance "
                 "system before 10:00."),
                ("li",
                 "A faculty member must be present in the department for the full period of "
                 "scheduled classes and laboratory sessions."),
                ("h", "2. Student consultation hours"),
                ("p",
                 "Each faculty member publishes at least two consultation hours per week, outside "
                 "scheduled teaching hours, during which students may meet without an appointment. "
                 "Consultation hours are displayed on the department notice board and in the "
                 "institutional portal at the start of each semester."),
            ],
            [
                ("h", "3. Code of conduct"),
                ("li",
                 "Faculty members must treat students, colleagues and visitors with respect and "
                 "must not discriminate on the basis of caste, religion, gender, language or "
                 "disability."),
                ("li",
                 "A faculty member who has a family or financial relationship with a candidate or "
                 "a student must declare it in writing and must not participate in evaluation, "
                 "invigilation or admission decisions concerning that person."),
                ("li",
                 "Accepting gifts, favours or private tuition fees from a student of the "
                 "institution is prohibited."),
                ("h", "4. Grievance redressal"),
                ("p",
                 "A grievance is first submitted in writing to the Head of Department, who must "
                 "respond within 15 working days. If the grievance is not resolved, it is "
                 "submitted to the Principal, who must respond within 30 working days. A further "
                 "appeal lies with the Grievance Redressal Committee constituted by the Governing "
                 "Body."),
                ("li",
                 "Complaints of harassment are handled only by the Internal Complaints Committee "
                 "and are not processed through the general grievance route."),
                ("li",
                 "Every grievance and its outcome is recorded in a register maintained by the "
                 "institutional office."),
            ],
            [
                ("h", "5. Information technology and data protection"),
                ("p",
                 "Institutional information is classified as public, internal or confidential. "
                 "Policy documents, timetables, examination records and faculty service records are "
                 "internal information. Student personal data, medical records and disciplinary "
                 "records are confidential information."),
                ("li",
                 "Confidential information must not be transmitted to an external cloud service, "
                 "including any artificial intelligence service, without the written approval of "
                 "the Principal and the institutional Data Protection Officer."),
                ("li",
                 "Internal policy documents may be processed by an approved internal system, or by "
                 "an external service only after a data processing agreement is in place."),
                ("li",
                 "Only the minimum necessary content may be shared with an approved external "
                 "service, and the sharing must be recorded in the departmental data register."),
                ("li",
                 "A suspected data exposure must be reported to the Data Protection Officer within "
                 "24 hours of detection."),
                ("h", "6. Records retention"),
                ("li",
                 "Faculty service records, leave records and substitution registers are retained "
                 "for ten years after the end of the academic year to which they relate."),
                ("li",
                 "Examination answer scripts are retained for three years; question papers and "
                 "mark statements are retained permanently in digital form."),
                ("li",
                 "Personal data are deleted or anonymised once the retention period expires."),
                ("h", "7. Custodian and review"),
                ("p",
                 "The Registrar is the custodian of this document. Questions on interpretation are "
                 "referred to the Registrar in writing, and the policy is reviewed every three "
                 "years by the Governing Body."),
            ],
        ],
    },
]


# ---------------------------------------------------------------------------
# Versioned fixture: a superseded version of an existing policy.
# Used to test that re-uploading a newer version replaces the old chunks instead
# of silently indexing both versions and answering from stale rules.
#
# The changed facts are deliberately different from version 1.0:
#   * formal substitution arrangement after 2 working days (v1.0: 3)
#   * maximum substitution load 5 workload hours per week (v1.0: 6)
# ---------------------------------------------------------------------------

VERSION_FIXTURE: dict = {
    "file_name": "Faculty_Substitution_Guidelines_v2.pdf",
    "doc_id": "SAMPLE-FSG-001",
    "version": "2.0",
    "department": "Institutional",
    "title": "Faculty Substitution Guidelines (Version 2.0, supersedes 1.0)",
    "pages": [
        [
            ("title", "Faculty Substitution Guidelines - Version 2.0"),
            ("meta", "Document ID: SAMPLE-FSG-001  |  Version 2.0  |  Effective: 01 January 2026"),
            ("meta", "Supersedes: Version 1.0 dated 01 June 2025"),
            ("h", "1. Revision note"),
            ("p",
             "This version replaces version 1.0 of the Faculty Substitution Guidelines. The "
             "eligibility criteria and the approval route are unchanged. The threshold for a "
             "formal substitution arrangement and the weekly limit on substitution load have been "
             "revised and are stated in Sections 2 and 3 below."),
            ("h", "2. Revised threshold for a formal arrangement"),
            ("p",
             "Absence of up to two working days may be managed by class adjustment within the "
             "department. Absence exceeding two working days requires a formal substitution "
             "arrangement for the whole period, approved by the Principal."),
        ],
        [
            ("h", "3. Revised limits on substitution"),
            ("li",
             "A faculty member may not substitute more than five workload hours per week in total, "
             "including laboratory sessions."),
            ("li",
             "A faculty member may not substitute more than two sessions for the same absent "
             "faculty member in one week."),
            ("li",
             "All other conditions of version 1.0, including the requirement that a substitute "
             "must have taught the subject within the preceding two academic years, continue to "
             "apply."),
            ("h", "4. Records"),
            ("p",
             "The substitution register records the policy version under which each substitution "
             "was approved, so that an audit can identify which limits were applied at the time."),
        ],
    ],
}


# ---------------------------------------------------------------------------
# Broken-input fixtures.
#
# ``kind`` is interpreted by scripts/generate_dummy_data.py:
#   not_a_pdf        - text bytes with a .pdf extension (no PDF header)
#   truncated        - the first bytes of a valid PDF, cut before the trailer
#   no_text_layer    - a page that contains graphics only (simulated scan)
#   no_pages         - a structurally valid PDF with zero pages
# ``expect`` documents the intended ingestion outcome so tests and the verifier
# agree on it instead of guessing.
# ---------------------------------------------------------------------------

MALFORMED_FIXTURES: list[dict] = [
    {
        "file_name": "not_a_pdf.pdf",
        "kind": "not_a_pdf",
        "expect": "rejected_at_upload_validation",
        "note": "Wrong magic bytes: must be rejected before any parsing.",
    },
    {
        "file_name": "truncated.pdf",
        "kind": "truncated",
        "expect": "rejected_as_corrupt",
        "note": "Valid header, cut body: parser must fail with a clear error.",
    },
    {
        "file_name": "scanned_no_text.pdf",
        "kind": "no_text_layer",
        "expect": "rejected_ocr_required",
        "note": "Page has no text layer: must report OCR required, never index empty text.",
    },
    {
        "file_name": "no_pages.pdf",
        "kind": "no_pages",
        "expect": "rejected_empty_document",
        "note": "Zero pages: must be reported as an empty document.",
    },
]


# ---------------------------------------------------------------------------
# Evaluation question bank.
#
# Fields
#   id                 stable identifier
#   question           natural-language question used for retrieval evaluation
#   expected_documents candidate documents that contain the answer (any one)
#   expected_page      physical page that must be cited, or None when the same
#                      rule legitimately appears on several pages/documents
#   key_phrase         text that must appear in the retrieved passage (this is
#                      how we prove the correct rule was found, not just the
#                      correct file)
#   category           policy area, used for reporting
#   answerable         False marks a control question the corpus must NOT answer
# ---------------------------------------------------------------------------

QUESTION_BANK: list[dict] = [
    {
        "id": "Q01",
        "question": "How many days of casual leave are allowed for faculty members?",
        "expected_documents": ["Faculty_Leave_Policy.pdf"],
        "expected_page": 2,
        "key_phrase": "Casual Leave (CL): 12 working days",
        "category": "leave",
        "answerable": True,
    },
    {
        "id": "Q02",
        "question": "What is the procedure for applying for faculty leave?",
        "expected_documents": ["Faculty_Leave_Policy.pdf"],
        "expected_page": 3,
        "key_phrase": "Form L-1",
        "category": "leave",
        "answerable": True,
    },
    {
        "id": "Q03",
        "question": "What is the maximum teaching workload for an Assistant Professor per week?",
        "expected_documents": ["Faculty_Workload_Policy.pdf"],
        "expected_page": 2,
        "key_phrase": "Assistant Professor: maximum 18 workload hours",
        "category": "workload",
        "answerable": True,
    },
    {
        "id": "Q04",
        "question": "What is the maximum weekly teaching workload of any faculty member including substitution hours?",
        "expected_documents": ["Faculty_Workload_Policy.pdf"],
        "expected_page": 2,
        "key_phrase": "exceed 22 workload hours",
        "category": "workload",
        "answerable": True,
    },
    {
        "id": "Q05",
        "question": "What happens if a faculty member is absent for more than three working days?",
        "expected_documents": ["Faculty_Substitution_Guidelines.pdf"],
        "expected_page": 1,
        "key_phrase": "formal substitution arrangement",
        "category": "substitution",
        "answerable": True,
    },
    {
        "id": "Q06",
        "question": "What eligibility criteria must a substitute faculty member satisfy?",
        "expected_documents": ["Faculty_Substitution_Guidelines.pdf"],
        "expected_page": 2,
        "key_phrase": "Subject competence",
        "category": "substitution",
        "answerable": True,
    },
    {
        "id": "Q07",
        "question": "What are the department specific substitution rules for Electronics and Communication Engineering?",
        "expected_documents": ["Faculty_Substitution_Guidelines.pdf"],
        "expected_page": 4,
        "key_phrase": "specialisation stream",
        "category": "substitution",
        "answerable": True,
    },
    {
        "id": "Q08",
        "question": "How many workload hours per week may a faculty member substitute?",
        "expected_documents": ["Faculty_Substitution_Guidelines.pdf"],
        "expected_page": 3,
        "key_phrase": "more than six workload hours per week",
        "category": "substitution",
        "answerable": True,
    },
    {
        "id": "Q09",
        "question": "How many faculty members of the Computer Science department may be on leave on the same working day?",
        "expected_documents": [
            "Faculty_Leave_Policy.pdf",
            "Department_Guidelines_CSE.pdf",
        ],
        "expected_page": None,
        "key_phrase": "three faculty members",
        "category": "department",
        "answerable": True,
    },
    {
        "id": "Q10",
        "question": "What attendance percentage must a student have to appear for the end semester examination?",
        "expected_documents": ["Academic_Regulations.pdf"],
        "expected_page": 2,
        "key_phrase": "75 percent attendance",
        "category": "academic",
        "answerable": True,
    },
    {
        "id": "Q11",
        "question": "What are the institutional working hours on a normal working day?",
        "expected_documents": ["General_Institutional_Policies.pdf"],
        "expected_page": 1,
        "key_phrase": "working hours are 09:00 to 16:45",
        "category": "institutional",
        "answerable": True,
    },
    {
        "id": "Q12",
        "question": "May confidential college records be sent to an external artificial intelligence service?",
        "expected_documents": ["General_Institutional_Policies.pdf"],
        "expected_page": 3,
        "key_phrase": "written approval of the Principal",
        "category": "institutional",
        "answerable": True,
    },
    {
        "id": "Q13",
        "question": "What is the maximum number of students allowed in one laboratory batch in the Computer Science department?",
        "expected_documents": ["Department_Guidelines_CSE.pdf"],
        "expected_page": 2,
        "key_phrase": "standard laboratory batch size is 20 students",
        "category": "department",
        "answerable": True,
    },
    {
        "id": "Q14",
        "question": "Which faculty member is free on Tuesday in the third period?",
        "expected_documents": [],
        "expected_page": None,
        "key_phrase": None,
        "category": "control_out_of_scope",
        "answerable": False,
    },
    {
        "id": "Q15",
        "question": "What is the hostel mess menu for the coming week?",
        "expected_documents": [],
        "expected_page": None,
        "key_phrase": None,
        "category": "control_out_of_scope",
        "answerable": False,
    },
]
