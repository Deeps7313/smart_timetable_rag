"""Tests for the Phase 2 ingestion pipeline.

Coverage map (from the project specification)
---------------------------------------------
* valid PDF upload                  -> test_ingest_corpus_document, test_upload_persists_valid_pdf
* invalid PDF                       -> test_rejects_non_pdf_content, test_rejects_truncated_pdf
* empty PDF                         -> test_rejects_zero_page_pdf
* metadata extraction               -> test_document_metadata_carries_version_and_department
* page number preservation          -> test_chunks_keep_page_numbers, test_chunk_text_belongs_to_its_page
* duplicate document handling       -> test_chunk_ids_are_deterministic (Phase 3 relies on this)

Security boundaries
-------------------
* traversal filenames               -> test_sanitize_filename_blocks_traversal
* upload containment                -> test_upload_stays_inside_upload_dir
* size limit                        -> test_size_limit_enforced_without_partial_file
* scanned document (OCR required)   -> test_scanned_pdf_requires_ocr
* encrypted document                -> test_encrypted_pdf_rejected

Design notes
------------
* These tests are local only: no network, no Gemini key, no embedding model, no
  vector store. ``test_ingestion_is_local_only`` asserts that last point, because
  a stray ``import chromadb`` here would silently couple Phase 2 to Phase 3.
* Only the six tracked synthetic PDFs and the four committed broken fixtures are
  used, so the suite runs on a fresh clone with no generation step.
"""

from __future__ import annotations

import io
import json
import re
import sys
from pathlib import Path

import pytest

MODULE_ROOT = Path(__file__).resolve().parent.parent
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from app.config import Settings  # noqa: E402
from app.ingestion import (  # noqa: E402
    EmptyPDFError,
    EncryptedPDFError,
    IngestionError,
    InvalidPDFError,
    OCRRequiredError,
    PDFTooLargeError,
    TooManyPagesError,
    chunk_pages,
    compute_chunk_id,
    derive_document_id,
    extract_pages,
    find_boilerplate_lines,
    ingest_pdf,
    sanitize_filename,
    save_upload,
    strip_boilerplate,
    validate_pdf_bytes,
)

SAMPLE_DIR = MODULE_ROOT / "data" / "sample_documents"
INVALID_DIR = MODULE_ROOT / "data" / "test_fixtures" / "invalid"
QUESTION_BANK = MODULE_ROOT / "data" / "eval" / "policy_questions.json"

CORPUS = (
    "Academic_Regulations.pdf",
    "Department_Guidelines_CSE.pdf",
    "Faculty_Leave_Policy.pdf",
    "Faculty_Substitution_Guidelines.pdf",
    "Faculty_Workload_Policy.pdf",
    "General_Institutional_Policies.pdf",
)

BANNER = "SYNTHETIC SAMPLE POLICY"
PAGE_FURNITURE = re.compile(r"^\s*Page\s+\d+", re.IGNORECASE)


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    """Isolated settings: uploads go to a temp dir, defaults otherwise.

    ``_env_file=None`` bypasses any developer ``.env`` so the test asserts the
    shipped defaults rather than local overrides.
    """
    return Settings(
        _env_file=None,
        upload_dir=tmp_path / "documents",
        vector_db_dir=tmp_path / "vector_db",
        max_upload_mb=1,
    )


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------


def test_ingest_corpus_document() -> None:
    """A real corpus PDF yields chunks with complete citation metadata."""
    result = ingest_pdf(SAMPLE_DIR / "Faculty_Leave_Policy.pdf")

    assert result.document.page_count == 4
    assert result.chunk_count > 0
    assert result.document.synthetic is True

    for chunk in result.chunks:
        assert chunk.document_name == "Faculty_Leave_Policy.pdf"
        assert chunk.version == "1.0"
        assert chunk.text.strip()
        assert chunk.source_sha256 == result.document.sha256
        # No ``None`` values: ChromaDB metadata rejects them.
        assert None not in chunk.as_metadata().values()


@pytest.mark.parametrize("name", CORPUS)
def test_every_corpus_document_ingests(name: str) -> None:
    result = ingest_pdf(SAMPLE_DIR / name)
    assert result.chunk_count >= 5
    assert {chunk.page for chunk in result.chunks} == set(
        range(1, result.document.page_count + 1)
    )


def test_chunks_keep_page_numbers() -> None:
    """Every chunk maps to a real 1-based page of its own document."""
    result = ingest_pdf(SAMPLE_DIR / "Faculty_Substitution_Guidelines.pdf")

    for chunk in result.chunks:
        assert 1 <= chunk.page <= result.document.page_count
        assert chunk.char_start >= 0
        assert chunk.char_end > chunk.char_start


def test_chunk_text_belongs_to_its_page() -> None:
    """A chunk must be a slice of the page it claims, not of another page.

    This is the property that makes a cited page number trustworthy.
    """
    result = ingest_pdf(SAMPLE_DIR / "Faculty_Workload_Policy.pdf")
    cleaned, _ = strip_boilerplate(result.pages)

    for chunk in result.chunks:
        page_text = cleaned[chunk.page - 1]
        assert chunk.text in page_text, (
            f"chunk {chunk.chunk_id} not found on page {chunk.page}"
        )


def test_chunk_size_and_overlap_respected() -> None:
    result = ingest_pdf(SAMPLE_DIR / "Faculty_Leave_Policy.pdf")

    assert all(len(chunk.text) <= 500 for chunk in result.chunks)
    # Overlap must actually happen, otherwise context is cut mid-sentence.
    pages: dict[int, list[str]] = {}
    for chunk in result.chunks:
        pages.setdefault(chunk.page, []).append(chunk.text)
    shared = 0
    for texts in pages.values():
        for previous, current in zip(texts, texts[1:]):
            if current[:20] and current[:20] in previous[-120:]:
                shared += 1
    assert shared > 0


def test_ingestion_summary_excludes_document_text() -> None:
    """``summary()`` is the loggable surface, so it must not carry body text."""
    result = ingest_pdf(SAMPLE_DIR / "General_Institutional_Policies.pdf")
    summary = result.summary()

    assert summary["chunks"] == result.chunk_count
    serialized = json.dumps(summary)
    assert "Casual Leave" not in serialized
    assert str(result.chunks[0].text)[:40] not in serialized


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------


def test_document_metadata_carries_version_and_department() -> None:
    result = ingest_pdf(
        SAMPLE_DIR / "Department_Guidelines_CSE.pdf",
        document_id="DGL-CSE-001",
        version="2.1",
        department="CSE",
    )

    assert result.document.document_id == "DGL-CSE-001"
    assert result.document.version == "2.1"
    assert result.document.department == "CSE"
    assert None not in result.document.as_metadata().values()

    for chunk in result.chunks:
        assert chunk.document_id == "DGL-CSE-001"
        assert chunk.version == "2.1"
        assert chunk.department == "CSE"
        assert chunk.as_metadata()["department"] == "CSE"


def test_document_without_department_omits_the_key() -> None:
    """Absent scope must be absent, not an empty string a filter could match."""
    result = ingest_pdf(SAMPLE_DIR / "Academic_Regulations.pdf")

    assert "department" not in result.document.as_metadata()
    assert "department" not in result.chunks[0].as_metadata()


def test_derive_document_id_is_stable_and_slugged() -> None:
    assert derive_document_id("Faculty_Leave_Policy.pdf") == "faculty-leave-policy"
    assert derive_document_id("../../Faculty Leave Policy.pdf") == "faculty-leave-policy"
    assert derive_document_id("...pdf") == "document"


def test_chunk_ids_are_deterministic() -> None:
    """Re-ingesting must reproduce ids, otherwise Phase 3 would duplicate rows."""
    first = ingest_pdf(SAMPLE_DIR / "Faculty_Leave_Policy.pdf")
    second = ingest_pdf(SAMPLE_DIR / "Faculty_Leave_Policy.pdf")

    assert [chunk.chunk_id for chunk in first.chunks] == [
        chunk.chunk_id for chunk in second.chunks
    ]
    assert len({chunk.chunk_id for chunk in first.chunks}) == first.chunk_count


def test_chunk_id_changes_when_content_changes() -> None:
    """An edited clause must not keep the old id (it is different evidence)."""
    base = compute_chunk_id("doc", "1.0", 1, 0, "Casual leave is 12 days.")
    edited = compute_chunk_id("doc", "1.0", 1, 0, "Casual leave is 15 days.")
    moved_page = compute_chunk_id("doc", "1.0", 2, 0, "Casual leave is 12 days.")
    new_version = compute_chunk_id("doc", "2.0", 1, 0, "Casual leave is 12 days.")

    assert base != edited
    assert base != moved_page
    assert base != new_version


# ---------------------------------------------------------------------------
# Page furniture
# ---------------------------------------------------------------------------


def test_banner_and_letterhead_are_removed() -> None:
    """Repeated furniture is stripped before chunking."""
    pages, skipped = extract_pages(SAMPLE_DIR / "Faculty_Leave_Policy.pdf")
    assert skipped == []
    cleaned, removed = strip_boilerplate(pages)

    assert any(BANNER in line for line in removed)
    for text in cleaned:
        assert BANNER not in text
        assert "SAMPLE-FLP-001 v1.0 (synthetic sample)" not in text


def test_no_chunk_contains_page_furniture() -> None:
    """Embedded text must contain policy content only."""
    result = ingest_pdf(SAMPLE_DIR / "Faculty_Leave_Policy.pdf")

    for chunk in result.chunks:
        for line in chunk.text.splitlines():
            assert not PAGE_FURNITURE.match(line), f"footer retained: {line!r}"
        assert BANNER not in chunk.text


def test_boilerplate_detection_ignores_page_varying_numbers() -> None:
    """A letterhead fused with the page number must still be detected."""
    pages = [
        "Page 1SAMPLE-X-001 v1.0\nPolicy body one.",
        "Page 2SAMPLE-X-001 v1.0\nPolicy body two.",
        "Page 3SAMPLE-X-001 v1.0\nPolicy body three.",
    ]

    assert "SAMPLE-X-001 v1.0" in find_boilerplate_lines(pages)
    cleaned, _ = strip_boilerplate(pages)
    assert all("SAMPLE-X-001" not in text for text in cleaned)


def test_repeated_policy_clause_is_not_stripped() -> None:
    """Only short furniture is removed; a repeated long clause is evidence."""
    clause = (
        "Leave must be recorded in the departmental leave register and reported to the "
        "Head of Department on the same working day as the absence."
    )
    pages = [f"Page {index}\n{clause}\nBody {index}." for index in range(1, 5)]

    cleaned, removed = strip_boilerplate(pages)

    assert clause not in removed
    assert all(clause in text for text in cleaned)


def test_ocr_guard_single_page_document() -> None:
    """With fewer than two pages no repetition exists; content must survive."""
    cleaned, removed = strip_boilerplate(["Casual leave is 12 working days."])

    assert removed == []
    assert cleaned == ["Casual leave is 12 working days."]


def test_answerable_key_phrases_survive_stripping() -> None:
    """Anti-over-stripping: stripping must not delete answerable evidence.

    Every ``key_phrase`` the evaluation bank expects to be answerable must still
    be present after page furniture is removed. This is the automated form of the
    manual measurement that justified adding the stripping step.
    """
    bank = json.loads(QUESTION_BANK.read_text(encoding="utf-8"))["questions"]
    corpus_text: dict[str, str] = {}
    for name in CORPUS:
        pages, _ = extract_pages(SAMPLE_DIR / name)
        cleaned, _ = strip_boilerplate(pages)
        corpus_text[name] = normalize(" ".join(cleaned))

    missing: list[str] = []
    for item in bank:
        if not item["answerable"] or not item["key_phrase"]:
            continue
        for document in item["expected_documents"]:
            if normalize(item["key_phrase"]) in corpus_text[document]:
                break
        else:
            missing.append(f"{item['id']}: {item['key_phrase']!r}")

    assert not missing, f"stripping removed required evidence: {missing}"


# ---------------------------------------------------------------------------
# Broken documents
# ---------------------------------------------------------------------------


def test_rejects_non_pdf_content() -> None:
    with pytest.raises(InvalidPDFError):
        validate_pdf_bytes(b"this is not a pdf")


def test_rejects_empty_bytes() -> None:
    with pytest.raises(InvalidPDFError):
        validate_pdf_bytes(b"")


def test_rejects_renamed_image(tmp_path: Path) -> None:
    """A .pdf extension on PNG bytes must be rejected on content, not name."""
    payload = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64
    with pytest.raises(InvalidPDFError):
        validate_pdf_bytes(payload)


def test_rejects_not_a_pdf_fixture() -> None:
    with pytest.raises(InvalidPDFError):
        ingest_pdf(INVALID_DIR / "not_a_pdf.pdf")


def test_rejects_truncated_pdf() -> None:
    with pytest.raises(InvalidPDFError):
        ingest_pdf(INVALID_DIR / "truncated.pdf")


def test_rejects_zero_page_pdf() -> None:
    with pytest.raises(EmptyPDFError):
        ingest_pdf(INVALID_DIR / "no_pages.pdf")


def test_scanned_pdf_requires_ocr() -> None:
    """A scan must fail loudly instead of indexing an empty document."""
    with pytest.raises(OCRRequiredError) as excinfo:
        ingest_pdf(INVALID_DIR / "scanned_no_text.pdf")

    assert "OCR" in str(excinfo.value)


def test_encrypted_pdf_rejected(tmp_path: Path) -> None:
    """A password-protected PDF is reported, not silently skipped."""
    from pypdf import PdfReader, PdfWriter

    reader = PdfReader(str(SAMPLE_DIR / "Faculty_Leave_Policy.pdf"))
    writer = PdfWriter()
    writer.add_page(reader.pages[0])
    writer.encrypt("secret-password")

    encrypted = tmp_path / "encrypted.pdf"
    with encrypted.open("wb") as handle:
        writer.write(handle)

    with pytest.raises(EncryptedPDFError):
        ingest_pdf(encrypted)


def test_missing_file_is_typed_error(tmp_path: Path) -> None:
    with pytest.raises(IngestionError):
        ingest_pdf(tmp_path / "absent.pdf")


def test_all_ingestion_errors_share_a_base_class() -> None:
    """Callers catch ``IngestionError`` and never a bare ``Exception``."""
    for error in (
        InvalidPDFError,
        PDFTooLargeError,
        TooManyPagesError,
        EmptyPDFError,
        OCRRequiredError,
        EncryptedPDFError,
    ):
        assert issubclass(error, IngestionError)


def test_page_cap_enforced(tmp_path: Path) -> None:
    strict = Settings(_env_file=None, max_pdf_pages=2)
    with pytest.raises(IngestionError) as excinfo:
        extract_pages(SAMPLE_DIR / "Faculty_Leave_Policy.pdf", settings=strict)

    assert "page limit" in str(excinfo.value)


# ---------------------------------------------------------------------------
# Upload handling and path safety
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "hostile",
    [
        "../../etc/passwd",
        "..\\..\\windows\\system32\\config",
        "/etc/shadow",
        "policy.pdf\x00.png",
        "....//....//evil.pdf",
        "a" * 400 + ".pdf",
        "   .pdf   ",
        "",
    ],
)
def test_sanitize_filename_blocks_traversal(hostile: str) -> None:
    """The result must be a bare ``*.pdf`` basename with no traversal."""
    result = sanitize_filename(hostile)

    assert result.endswith(".pdf")
    assert "/" not in result and "\\" not in result
    assert ".." not in result
    assert not result.startswith(".")
    assert "\x00" not in result
    assert len(result) <= 120
    # Nothing may resolve outside the directory it is joined to.
    assert Path("/safe/upload/dir", result).resolve().parent == Path("/safe/upload/dir").resolve()


def test_upload_stays_inside_upload_dir(settings: Settings, tmp_path: Path) -> None:
    data = (SAMPLE_DIR / "Academic_Regulations.pdf").read_bytes()

    path = save_upload(io.BytesIO(data), "../../../evil.pdf", settings=settings)

    assert path.is_file()
    assert path.parent == settings.upload_dir.resolve()
    assert path.name == "evil.pdf"


def test_upload_persists_valid_pdf(settings: Settings) -> None:
    data = (SAMPLE_DIR / "Academic_Regulations.pdf").read_bytes()

    path = save_upload(io.BytesIO(data), "Academic_Regulations.pdf", settings=settings)

    assert path.read_bytes() == data


def test_upload_rejects_non_pdf_content(settings: Settings) -> None:
    with pytest.raises(InvalidPDFError):
        save_upload(io.BytesIO(b"<html>not a pdf</html>"), "policy.pdf", settings=settings)


def test_size_limit_enforced_without_partial_file(settings: Settings, tmp_path: Path) -> None:
    """Oversized uploads are rejected and leave nothing indexable behind."""
    oversized = b"%PDF-1.4\n" + b"A" * (2 * 1024 * 1024)

    with pytest.raises(PDFTooLargeError):
        save_upload(io.BytesIO(oversized), "big.pdf", settings=settings)

    leftovers = list(settings.upload_dir.glob("*")) if settings.upload_dir.exists() else []
    assert leftovers == [], f"partial upload left behind: {leftovers}"


def test_upload_accepts_streaming_source(settings: Settings) -> None:
    """An UploadFile-style stream is consumed in blocks, not all at once."""
    data = (SAMPLE_DIR / "Academic_Regulations.pdf").read_bytes()
    reads: list[int] = []

    class Stream:
        def __init__(self) -> None:
            self._buffer = io.BytesIO(data)

        def read(self, size: int = -1) -> bytes:
            reads.append(size)
            return self._buffer.read(size)

    path = save_upload(Stream(), "streamed.pdf", settings=settings)

    assert path.is_file()
    assert reads and all(size > 0 for size in reads), "expected block-wise reads"


# ---------------------------------------------------------------------------
# Isolation from later phases
# ---------------------------------------------------------------------------


def test_ingestion_is_local_only() -> None:
    """Phase 2 must not pull in the vector store or the LLM SDK.

    If ingestion started importing ChromaDB, every unit test here would pay for
    it, and the pipeline boundary would silently erode.
    """
    ingest_pdf(SAMPLE_DIR / "Academic_Regulations.pdf")

    assert "chromadb" not in sys.modules
    assert "google.genai" not in sys.modules


def test_chunk_pages_skips_blank_pages() -> None:
    """Blank pages produce no chunk, so no citation can point at nothing."""
    from app.ingestion import DocumentMeta

    document = DocumentMeta(
        document_id="doc",
        document_name="doc.pdf",
        version="1.0",
        department=None,
        sha256="0" * 64,
        page_count=2,
    )
    chunks = chunk_pages(["   \n\n  ", "Policy text on page two."], document)

    assert [chunk.page for chunk in chunks] == [2]
