"""Generate the full dummy-data set for the RAG module and verify it structurally.

What is generated
-----------------
1. ``data/sample_documents/*.pdf``  - the synthetic policy corpus:
   the three core documents from ``generate_sample_pdfs.py`` plus the three
   additional documents in ``scripts/dummy_corpus.py`` (department guidelines,
   academic regulations, general institutional policies).
2. ``data/test_fixtures/versions/*.pdf`` - a newer version of the substitution
   guidelines, used to test that re-uploading a policy replaces the outdated
   chunks instead of keeping stale rules retrievable.
3. ``data/test_fixtures/invalid/*.pdf`` - broken inputs: not a PDF, truncated
   PDF, page without a text layer (scan needing OCR), PDF with zero pages.
4. ``data/sample_documents/MANIFEST.json`` - machine-readable corpus manifest
   (document id, version, department, page count, extractable characters,
   SHA-256) so ingestion tests can assert exact expectations.
5. ``data/eval/policy_questions.json`` - the evaluation question bank from
   ``scripts/dummy_corpus.py`` (13 answerable questions + 2 out-of-scope
   controls) used to measure retrieval quality in Phase 4.

Safety
------
* Every generated page carries the synthetic banner; no real college data is
  used, and nothing is sent to Gemini by this script.
* Only paths inside ``data/`` are written. Existing files are skipped unless
  ``--force`` is passed, and ``--force`` never touches ``vector_db/``.

Usage
-----
    python scripts/generate_dummy_data.py
    python scripts/generate_dummy_data.py --force

Exit codes: 0 success, 1 a check failed (for example a page-count mismatch that
would break page citations).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

# Reuse the existing renderer instead of duplicating ReportLab code.
from generate_sample_pdfs import (  # noqa: E402
    BANNER,
    DOCUMENTS,
    build_pdf,
)

from dummy_corpus import (  # noqa: E402
    EXTRA_DOCUMENTS,
    MALFORMED_FIXTURES,
    QUESTION_BANK,
    VERSION_FIXTURE,
)

SAMPLE_DIR = MODULE_ROOT / "data" / "sample_documents"
FIXTURE_DIR = MODULE_ROOT / "data" / "test_fixtures"
INVALID_DIR = FIXTURE_DIR / "invalid"
VERSION_DIR = FIXTURE_DIR / "versions"
EVAL_DIR = MODULE_ROOT / "data" / "eval"

MANIFEST_PATH = SAMPLE_DIR / "MANIFEST.json"
QUESTION_BANK_PATH = EVAL_DIR / "policy_questions.json"


def sha256_of(path: Path) -> str:
    """Return the SHA-256 hex digest of a file (used for duplicate detection)."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(256 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_pages(path: Path) -> list[str]:
    """Return the extracted text of every physical page, in order."""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    return [page.extract_text() or "" for page in reader.pages]


# ---------------------------------------------------------------------------
# Synthetic policy corpus
# ---------------------------------------------------------------------------


def build_corpus(force: bool) -> tuple[list[dict], list[str]]:
    """Render every synthetic policy PDF and return manifest entries + errors."""
    entries: list[dict] = []
    errors: list[str] = []

    for document in [*DOCUMENTS, *EXTRA_DOCUMENTS]:
        target = SAMPLE_DIR / document["file_name"]
        logical_pages = len(document["pages"])

        if target.exists() and not force:
            action = "SKIP "
        else:
            build_pdf(document, target)
            action = "WROTE"

        pages = read_pages(target)
        chars_per_page = [len(text.strip()) for text in pages]
        total_chars = sum(chars_per_page)

        # A citation points at a logical page. If content overflowed into an
        # extra physical page, every later citation would be off by one, so the
        # generator refuses to call that a success.
        if len(pages) != logical_pages:
            errors.append(
                f"{target.name}: {len(pages)} physical pages but {logical_pages} logical "
                f"pages - reduce content per page or citations will be wrong"
            )
        if total_chars == 0:
            errors.append(f"{target.name}: no extractable text")
        if BANNER not in pages[0]:
            errors.append(f"{target.name}: page 1 is missing the synthetic banner")

        print(
            f"{action} {target.name}: {len(pages)} pages, {total_chars} chars, "
            f"min {min(chars_per_page) if chars_per_page else 0} chars/page"
        )

        entries.append(
            {
                "document_id": document["doc_id"],
                "document_name": target.name,
                "title": document["title"],
                "version": document["version"],
                "department": document["department"],
                "pages": len(pages),
                "logical_pages": logical_pages,
                "extractable_chars": total_chars,
                "chars_per_page": chars_per_page,
                "sha256": sha256_of(target),
                "size_bytes": target.stat().st_size,
                "synthetic": True,
                "banner": BANNER,
            }
        )

    return entries, errors


# ---------------------------------------------------------------------------
# Version fixture (superseded / replacement testing)
# ---------------------------------------------------------------------------


def build_version_fixture(force: bool) -> dict:
    """Render the newer policy version used to test safe document replacement."""
    target = VERSION_DIR / VERSION_FIXTURE["file_name"]
    if target.exists() and not force:
        print(f"SKIP  {target.name} (already exists, use --force)")
    else:
        build_pdf(VERSION_FIXTURE, target)
        print(f"WROTE {target.name}: newer version fixture for replacement tests")

    pages = read_pages(target)
    return {
        "document_name": target.name,
        "same_document_id": VERSION_FIXTURE["doc_id"],
        "version": VERSION_FIXTURE["version"],
        "pages": len(pages),
        "extractable_chars": sum(len(text.strip()) for text in pages),
        "sha256": sha256_of(target),
    }


# ---------------------------------------------------------------------------
# Malformed fixtures
# ---------------------------------------------------------------------------


def _write_not_a_pdf(target: Path) -> None:
    """Write bytes that carry no PDF header, as a mislabelled upload would."""
    target.write_bytes(
        b"This is a plain text file with a .pdf extension.\n"
        b"It contains no PDF header and must be rejected at upload validation.\n"
    )


def _write_truncated(source: Path, target: Path) -> None:
    """Cut a valid PDF before its xref/trailer so parsing must fail."""
    data = source.read_bytes()
    target.write_bytes(data[: int(len(data) * 0.4)])


def _write_no_text_layer(target: Path) -> None:
    """Draw a page with graphics only, emulating a scan without OCR.

    The page is structurally valid and opens fine; it simply has no text, which
    is exactly the case ingestion must report as 'OCR required' instead of
    indexing empty content.
    """
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    width, height = A4
    pdf = canvas.Canvas(str(target), pagesize=A4)
    pdf.setTitle("Synthetic fixture - page without a text layer")
    for row in range(6):
        for col in range(4):
            pdf.setStrokeColorRGB(0.55, 0.55, 0.55)
            pdf.rect(60 + col * 110, height - 120 - row * 90, 90, 60, stroke=1, fill=0)
            pdf.setFillColorRGB(0.85 - row * 0.05, 0.85, 0.9)
            pdf.circle(105 + col * 110, height - 90 - row * 90, 12, stroke=0, fill=1)
    pdf.showPage()
    pdf.save()


def _write_no_pages(target: Path) -> None:
    """Write a structurally valid PDF with zero pages."""
    from pypdf import PdfWriter

    writer = PdfWriter()
    with target.open("wb") as handle:
        writer.write(handle)


def build_malformed_fixtures(force: bool, source_pdf: Path) -> list[dict]:
    """Create the broken-input fixtures and record what each one tests."""
    INVALID_DIR.mkdir(parents=True, exist_ok=True)
    created: list[dict] = []

    for spec in MALFORMED_FIXTURES:
        target = INVALID_DIR / spec["file_name"]
        if target.exists() and not force:
            print(f"SKIP  {target.name} (already exists, use --force)")
        else:
            if spec["kind"] == "not_a_pdf":
                _write_not_a_pdf(target)
            elif spec["kind"] == "truncated":
                _write_truncated(source_pdf, target)
            elif spec["kind"] == "no_text_layer":
                _write_no_text_layer(target)
            elif spec["kind"] == "no_pages":
                _write_no_pages(target)
            else:  # pragma: no cover - guards against a typo in the spec
                raise ValueError(f"unknown fixture kind: {spec['kind']!r}")
            print(f"WROTE {target.name}: {spec['expect']}")

        created.append(
            {
                "document_name": target.name,
                "kind": spec["kind"],
                "expect": spec["expect"],
                "note": spec["note"],
                "size_bytes": target.stat().st_size,
                "sha256": sha256_of(target),
            }
        )

    return created


# ---------------------------------------------------------------------------
# Manifest and question bank
# ---------------------------------------------------------------------------


def write_manifest(
    corpus: list[dict], version_fixture: dict, malformed: list[dict]
) -> Path:
    """Write the corpus manifest that tests and the ingestion stage read."""
    manifest = {
        "module": "rag_policy_assistant",
        "purpose": (
            "Development and test corpus for the College Policy Assistant. "
            "Synthetic documents only - no official college policy is included."
        ),
        "banner": BANNER,
        "generated_by": "scripts/generate_dummy_data.py",
        "documents": corpus,
        "version_fixture": version_fixture,
        "malformed_fixtures": malformed,
        "question_bank": {
            "path": str(QUESTION_BANK_PATH.relative_to(MODULE_ROOT)),
            "total_questions": len(QUESTION_BANK),
            "answerable": sum(1 for q in QUESTION_BANK if q["answerable"]),
            "controls": sum(1 for q in QUESTION_BANK if not q["answerable"]),
        },
    }
    MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    return MANIFEST_PATH


def write_question_bank() -> Path:
    """Persist the evaluation question bank as JSON for the retrieval tests."""
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "note": (
            "Evaluation questions for retrieval. 'expected_page' and 'key_phrase' "
            "are verified against the real extracted PDF text by "
            "scripts/verify_dummy_data.py; they must never be guessed."
        ),
        "total": len(QUESTION_BANK),
        "questions": QUESTION_BANK,
    }
    QUESTION_BANK_PATH.write_text(
        json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    return QUESTION_BANK_PATH


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate the RAG dummy data set")
    parser.add_argument(
        "--force", action="store_true", help="Overwrite existing generated files"
    )
    args = parser.parse_args(argv)

    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    VERSION_DIR.mkdir(parents=True, exist_ok=True)
    INVALID_DIR.mkdir(parents=True, exist_ok=True)

    print("RAG College Policy Assistant - dummy data generation")
    print(f"Module root: {MODULE_ROOT}")
    print("-" * 78)

    corpus, errors = build_corpus(args.force)
    print("-" * 78)
    version_fixture = build_version_fixture(args.force)
    print("-" * 78)
    source_pdf = SAMPLE_DIR / "Faculty_Leave_Policy.pdf"
    malformed = build_malformed_fixtures(args.force, source_pdf)
    print("-" * 78)
    print(f"MANIFEST      {write_manifest(corpus, version_fixture, malformed)}")
    print(f"QUESTION BANK {write_question_bank()}")
    print("-" * 78)
    print(f"Corpus: {len(corpus)} synthetic PDFs, {sum(d['pages'] for d in corpus)} pages, "
          f"{sum(d['extractable_chars'] for d in corpus)} extractable characters")
    print(f"Reminder: {BANNER}")

    if errors:
        print("\nERRORS:", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
