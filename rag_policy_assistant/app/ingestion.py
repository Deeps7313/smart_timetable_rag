"""PDF ingestion for the RAG College Policy Assistant (Phase 2).

Pipeline position
-----------------
    upload -> validate -> extract text per page -> strip page furniture
           -> chunk (500/100) -> [Phase 3: embed + store]

This module is entirely local: no network, no Gemini, no vector store. That
keeps the expensive stage (Phase 3) replaceable without touching text handling.

Two measured facts shaped this design
-------------------------------------
1. Page furniture dilutes retrieval. Every page of the sample corpus opens with
   a ~120 character banner and ends with a printed footer. Inside a 500
   character window that is ~24% of every first chunk, and it measurably pushed
   a correct passage out of the top-4 results during evaluation. So repeated
   lines are removed *before* chunking (:func:`strip_boilerplate`).
2. Citations are only trustworthy if page numbers survive chunking. Therefore
   text is extracted and chunked **per page**, never as one concatenated blob,
   and every chunk carries its physical page index (:class:`Chunk`).

Security boundaries
-------------------
* Uploads are accepted only when the bytes begin with ``%PDF-``. The filename
  and the client-supplied content type are attacker-controlled and are never
  used as validation (:func:`validate_pdf_bytes`).
* Filenames are reduced to a safe basename and the resolved destination is
  re-checked against the upload directory, so ``../../etc/passwd`` cannot escape
  (:func:`sanitize_filename`, :func:`save_upload`) - CWE-22.
* The size limit is enforced while streaming, not after buffering, so an
  oversized upload cannot exhaust memory (CWE-400). Partial files are removed on
  failure.
* Oversized and over-long documents are rejected with a typed error instead of
  being silently truncated into an incomplete policy.

Every failure is a subclass of :class:`IngestionError` with a caller-safe
message: no absolute paths and no library internals leak to the API layer.
"""

from __future__ import annotations

import hashlib
import io
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Iterable

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import Settings, get_settings

PDF_MAGIC = b"%PDF-"
DEFAULT_DOCUMENT_NAME = "document.pdf"

# Printed on every page of the generated sample corpus. Detected before page
# furniture is stripped so the fact that a document is synthetic becomes
# structured metadata instead of disappearing with the banner text.
SYNTHETIC_MARKER = "SYNTHETIC SAMPLE POLICY"

# Longest filename we will persist. Leaves room for the directory and a suffix
# inside the 255-byte limit common to Linux filesystems.
MAX_FILENAME_LENGTH = 120

# A line counts as page furniture when it repeats on at least this share of the
# pages (and on at least two pages, so a two-page document still works).
BOILERPLATE_PAGE_RATIO = 0.6
BOILERPLATE_MIN_PAGES = 2
# Furniture is short: a banner, a letterhead, a printed footer. Without this bound
# a genuinely repeated policy sentence would be deleted, which would silently
# weaken the evidence base. 120 characters clears real furniture (a banner is
# ~55, a letterhead ~40) while leaving repeated policy clauses intact.
BOILERPLATE_MAX_LINE_LENGTH = 120

# Printed page footers: "Page 3", "Page 3 of 7", "- 3 -".
PAGE_FURNITURE_PATTERNS = (
    re.compile(r"^page\s+\d+(\s+of\s+\d+)?$", re.IGNORECASE),
    re.compile(r"^-?\s*\d+\s*-?$"),
)

# A page-number token *anywhere* in a line. Real PDFs frequently emit the footer
# and the letterhead as one extracted line (e.g. "Page 1SAMPLE-FLP-001 v1.0"),
# which changes on every page and would otherwise defeat repeat detection.
_PAGE_NUMBER_TOKEN = re.compile(r"\bpage\s+\d+(\s+of\s+\d+)?\s*", re.IGNORECASE)

_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")
_UNSAFE_CHARS = re.compile(r"[^A-Za-z0-9._ -]")


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class IngestionError(Exception):
    """Base class for every ingestion failure.

    ``str(exc)`` is safe to return to an API caller: it names the problem, never
    a server path and never a library stack trace.
    """


class InvalidPDFError(IngestionError):
    """The bytes are not a readable PDF (bad header, corrupt or truncated)."""


class PDFTooLargeError(IngestionError):
    """The upload exceeds ``MAX_UPLOAD_MB``."""


class TooManyPagesError(IngestionError):
    """The document exceeds ``MAX_PDF_PAGES``."""


class EncryptedPDFError(IngestionError):
    """The PDF requires a password; text cannot be extracted."""


class EmptyPDFError(IngestionError):
    """The PDF contains zero pages."""


class OCRRequiredError(IngestionError):
    """Pages exist but carry no text layer (a scan), so OCR is required.

    Raised instead of indexing an empty document: a chunk of whitespace would
    create a citation that points at nothing.
    """


# ---------------------------------------------------------------------------
# Value objects
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DocumentMeta:
    """Everything needed to cite a document and to detect a version change."""

    document_id: str
    document_name: str
    version: str
    department: str | None
    sha256: str
    page_count: int
    # True when the source is a generated sample. Kept as structured metadata so
    # provenance survives the removal of the printed banner from chunk text.
    synthetic: bool = False

    def as_metadata(self) -> dict[str, str | int]:
        """Chroma-compatible metadata (no ``None`` values)."""
        meta: dict[str, str | int] = {
            "document_id": self.document_id,
            "document_name": self.document_name,
            "version": self.version,
            "page_count": self.page_count,
            "source_sha256": self.sha256,
            "synthetic": int(self.synthetic),
        }
        if self.department:
            meta["department"] = self.department
        return meta


@dataclass(frozen=True)
class Chunk:
    """One embeddable unit of policy text with its citation anchors."""

    chunk_id: str
    document_id: str
    document_name: str
    version: str
    department: str | None
    page: int
    chunk_index: int
    char_start: int
    char_end: int
    text: str
    source_sha256: str

    def as_metadata(self) -> dict[str, str | int]:
        meta: dict[str, str | int] = {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "document_name": self.document_name,
            "version": self.version,
            "page": self.page,
            "chunk_index": self.chunk_index,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "source_sha256": self.source_sha256,
        }
        if self.department:
            meta["department"] = self.department
        return meta


@dataclass
class IngestionResult:
    """Outcome of ingesting one PDF."""

    document: DocumentMeta
    chunks: list[Chunk]
    pages: list[str] = field(default_factory=list)
    stripped_lines: list[str] = field(default_factory=list)
    skipped_pages: list[int] = field(default_factory=list)

    @property
    def chunk_count(self) -> int:
        return len(self.chunks)

    def summary(self) -> dict[str, object]:
        """Loggable summary. Deliberately excludes document text."""
        return {
            "document_id": self.document.document_id,
            "document_name": self.document.document_name,
            "version": self.document.version,
            "department": self.document.department,
            "pages": self.document.page_count,
            "chunks": self.chunk_count,
            "characters": sum(len(text) for text in self.pages),
            "synthetic": self.document.synthetic,
            "stripped_furniture_lines": len(self.stripped_lines),
            "skipped_pages": self.skipped_pages,
        }


# ---------------------------------------------------------------------------
# Validation and file handling
# ---------------------------------------------------------------------------


def validate_pdf_bytes(data: bytes) -> None:
    """Reject anything that is not a PDF, using content rather than labels.

    Checks the ``%PDF-`` magic number and the presence of an EOF marker, which
    together reject renamed images and hard-truncated files before a parser sees
    them. A missing EOF marker is also what the truncated-PDF fixture looks like.

    Raises:
        InvalidPDFError: the content is not a complete PDF.
    """
    if not data:
        raise InvalidPDFError("the uploaded file is empty")
    if not data.startswith(PDF_MAGIC):
        raise InvalidPDFError(
            "the uploaded file is not a PDF (missing %PDF- header)"
        )
    # Tolerate trailing bytes after %%EOF; some scanners append a newline.
    if not data.rstrip().endswith(b"%%EOF"):
        raise InvalidPDFError(
            "the upload is not a complete PDF (truncated: no %%EOF marker)"
        )


def sanitize_filename(raw_name: str) -> str:
    """Reduce an untrusted filename to a safe ``*.pdf`` basename.

    Defends against path traversal (``../../etc/passwd``), absolute paths,
    NUL/control characters used to confuse logging, and Windows device names.
    The result never contains a directory separator and never starts with a dot.

    Args:
        raw_name: the client-supplied filename, treated as hostile.

    Returns:
        A filename ending in ``.pdf``, at most :data:`MAX_FILENAME_LENGTH` chars.
    """
    if not isinstance(raw_name, str):
        return DEFAULT_DOCUMENT_NAME

    # Drop any directory component first: this is the traversal defence.
    name = Path(raw_name.replace("\\", "/")).name
    name = unicodedata.normalize("NFKD", name)
    name = _CONTROL_CHARS.sub("", name)
    name = _UNSAFE_CHARS.sub("_", name).strip(" ._")

    # Collapse ".." fragments that survived replacement, e.g. "a..b".
    while ".." in name:
        name = name.replace("..", ".")

    stem = name[:-4] if name.lower().endswith(".pdf") else name
    stem = stem.strip(" ._")
    # A name that carries no stem at all ("...pdf", "/.pdf", "pdf") must not
    # become "pdf.pdf"; fall back to a neutral name instead.
    if not stem or stem.lower() == "pdf":
        return DEFAULT_DOCUMENT_NAME

    stem = stem[: MAX_FILENAME_LENGTH - 4]
    return f"{stem}.pdf"


def save_upload(
    source: BinaryIO | bytes,
    filename: str,
    *,
    settings: Settings | None = None,
    dest_dir: Path | None = None,
) -> Path:
    """Validate and persist an uploaded PDF, returning its absolute path.

    Streaming keeps the size cap effective: the limit is checked as bytes arrive
    rather than after the whole body is buffered, so an oversized upload cannot
    exhaust memory. On any failure the partial file is deleted, so a failed
    upload never leaves an indexable artifact behind.

    Args:
        source: bytes or a binary file-like object (e.g. an UploadFile stream).
        filename: client-supplied name; sanitised before use.
        settings: configuration override, mainly for tests.
        dest_dir: target directory override, mainly for tests.

    Raises:
        PDFTooLargeError: the upload exceeds ``max_upload_bytes``.
        InvalidPDFError: the content is not a complete PDF.
    """
    settings = settings or get_settings()
    target_dir = Path(dest_dir or settings.upload_dir)
    # Create with the most restrictive common mode; uploaded documents are
    # institutional data and should not be world-readable.
    target_dir.mkdir(parents=True, exist_ok=True, mode=0o750)

    max_bytes = settings.max_upload_bytes
    safe_name = sanitize_filename(filename)
    target = (target_dir / safe_name).resolve()

    # Second containment check: sanitisation should already guarantee this, but
    # a filesystem-level assertion is cheap and catches a future regression.
    if target.parent != target_dir.resolve():
        raise InvalidPDFError("the upload target resolved outside the upload directory")

    buffer = io.BytesIO()
    read = getattr(source, "read", None)
    if read is None:
        data = bytes(source)
        if len(data) > max_bytes:
            raise PDFTooLargeError(
                f"the upload exceeds the {settings.max_upload_mb} MB limit"
            )
        buffer.write(data)
    else:
        total = 0
        while True:
            block = read(64 * 1024)
            if not block:
                break
            total += len(block)
            if total > max_bytes:
                raise PDFTooLargeError(
                    f"the upload exceeds the {settings.max_upload_mb} MB limit"
                )
            buffer.write(block)

    payload = buffer.getvalue()
    validate_pdf_bytes(payload)

    partial = target.with_suffix(target.suffix + ".part")
    try:
        partial.write_bytes(payload)
        partial.replace(target)  # atomic swap: no half-written PDF is visible
    finally:
        if partial.exists():
            partial.unlink()

    return target


# ---------------------------------------------------------------------------
# Text extraction
# ---------------------------------------------------------------------------


def _load_pages_with_pypdf(path: Path) -> list[str]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))

    if reader.is_encrypted:
        # An empty user password is common for "protected" institutional PDFs.
        try:
            decrypted = reader.decrypt("")
        except Exception:  # noqa: BLE001 - any failure means inaccessible
            raise EncryptedPDFError(
                "the PDF is password protected; text cannot be extracted"
            ) from None
        # ``decrypt`` returns pypdf's PasswordType; NOT_DECRYPTED is falsy.
        if not decrypted:
            raise EncryptedPDFError(
                "the PDF is password protected; text cannot be extracted"
            )

    pages: list[str] = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:  # noqa: BLE001 - one bad page must not discard the rest
            pages.append("")
    return pages


def _load_pages_with_langchain(path: Path) -> list[str]:
    """Extract with ``PyPDFLoader`` when ``langchain-community`` is installed.

    Kept as a fallback because the upstream loader is being sunset: pypdf is the
    primary path here, and this exists so a team environment that already depends
    on LangChain document loaders produces identical per-page results.
    """
    from langchain_community.document_loaders import PyPDFLoader

    documents = PyPDFLoader(str(path)).load()
    return [document.page_content or "" for document in documents]


def extract_pages(
    path: Path, *, settings: Settings | None = None, prefer_langchain: bool = False
) -> tuple[list[str], list[int]]:
    """Extract text per page, validating the document on the way.

    Returns:
        ``(pages, skipped_pages)`` where ``pages`` is indexed from 0 but page
        numbers reported elsewhere are 1-based physical pages.

    Raises:
        EmptyPDFError: the file has no pages.
        TooManyPagesError: the file exceeds ``max_pdf_pages``.
        EncryptedPDFError: the file needs a password.
        OCRRequiredError: no page yielded enough text (a scan).
        InvalidPDFError: the file could not be parsed.
    """
    settings = settings or get_settings()
    path = Path(path)

    loader = _load_pages_with_langchain if prefer_langchain else _load_pages_with_pypdf
    try:
        pages = loader(path)
    except IngestionError:
        raise
    except Exception as exc:  # noqa: BLE001 - pypdf raises several types
        raise InvalidPDFError(
            f"the PDF could not be read ({type(exc).__name__})"
        ) from None

    if not pages:
        raise EmptyPDFError("the PDF contains no pages")
    if len(pages) > settings.max_pdf_pages:
        raise TooManyPagesError(
            f"the PDF has {len(pages)} pages, above the {settings.max_pdf_pages} page limit"
        )

    min_chars = settings.min_text_chars_per_page
    skipped = [
        index
        for index, text in enumerate(pages, start=1)
        if len(text.strip()) < min_chars
    ]
    if len(skipped) == len(pages):
        raise OCRRequiredError(
            "no extractable text was found on any page; this looks like a scanned "
            "document and requires OCR before it can be indexed"
        )

    return pages, skipped


# ---------------------------------------------------------------------------
# Page furniture removal
# ---------------------------------------------------------------------------


def _normalize_line(line: str) -> str:
    return re.sub(r"\s+", " ", line).strip()


def _is_page_furniture_line(line: str) -> bool:
    normalized = _normalize_line(line)
    if not normalized:
        return False
    return any(pattern.match(normalized) for pattern in PAGE_FURNITURE_PATTERNS)


def _clean_line(line: str) -> str:
    """Remove leftover PDF control characters and normalise bullet glyphs.

    Symbol-font bullets extract as control characters (``\\x7f`` and friends).
    They carry no meaning and add noise to the embedded text, so they become a
    plain hyphen bullet instead of being embedded verbatim.
    """
    stripped = line.strip()
    if not stripped:
        return ""
    if _CONTROL_CHARS.match(stripped):
        stripped = "- " + _CONTROL_CHARS.sub("", stripped).lstrip()
    return _CONTROL_CHARS.sub("", stripped).rstrip()


def _canonical_line(line: str) -> str:
    """Normalise a line and drop page-number tokens for comparison only.

    This is the key that makes furniture detection work when the page number is
    fused into the letterhead: ``"Page 1SAMPLE-FLP-001 v1.0"`` and
    ``"Page 2SAMPLE-FLP-001 v1.0"`` both canonicalise to
    ``"SAMPLE-FLP-001 v1.0"`` and are therefore recognised as the same line.

    Returns an empty string when nothing but page furniture remains.
    """
    return _normalize_line(_PAGE_NUMBER_TOKEN.sub(" ", line))


def find_boilerplate_lines(pages: Iterable[str]) -> list[str]:
    """Identify repeated page furniture (letterhead, banner, footer).

    A line is furniture when its canonical form is short, appears on at least
    :data:`BOILERPLATE_MIN_PAGES` pages and on at least
    :data:`BOILERPLATE_PAGE_RATIO` of them. The length bound is what stops a
    genuinely repeated policy clause from being deleted.
    """
    page_list = list(pages)
    if len(page_list) < BOILERPLATE_MIN_PAGES:
        return []

    counts: dict[str, int] = {}
    for text in page_list:
        seen = {_canonical_line(line) for line in text.splitlines()}
        for line in seen:
            if line:
                counts[line] = counts.get(line, 0) + 1

    threshold = max(
        BOILERPLATE_MIN_PAGES, round(len(page_list) * BOILERPLATE_PAGE_RATIO)
    )
    return sorted(
        line
        for line, count in counts.items()
        if count >= threshold and len(line) <= BOILERPLATE_MAX_LINE_LENGTH
    )


def strip_boilerplate(pages: Iterable[str]) -> tuple[list[str], list[str]]:
    """Remove page furniture from every page.

    Returns:
        ``(cleaned_pages, removed_lines)``. The removed lines are returned for
        provenance and debugging but are never embedded or sent to the LLM -
        they carry no policy content by definition.
    """
    page_list = list(pages)
    boilerplate = set(find_boilerplate_lines(page_list))

    cleaned: list[str] = []
    removed: set[str] = set()
    for text in page_list:
        kept: list[str] = []
        for line in text.splitlines():
            canonical = _canonical_line(line)
            # An empty canonical form means the line was only a page number.
            if not canonical or canonical in boilerplate or _is_page_furniture_line(canonical):
                if line.strip():
                    removed.add(_normalize_line(line))
                continue
            readable = _clean_line(line)
            if readable:
                kept.append(readable)
        cleaned.append("\n".join(kept))
    return cleaned, sorted(removed)


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------


def _build_splitter(settings: Settings) -> RecursiveCharacterTextSplitter:
    """Build the configured splitter.

    Paragraph boundaries first, then lines, then sentences, then words, so a
    chunk break falls inside the least damaging unit available.
    """
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        add_start_index=True,
        keep_separator=True,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def compute_chunk_id(
    document_id: str, version: str, page: int, chunk_index: int, text: str
) -> str:
    """Derive a deterministic chunk id.

    Determinism is what makes ingestion idempotent in Phase 3: re-uploading the
    same document produces the same ids, so an upsert cannot duplicate vectors.
    Including the text means an edited clause creates a new id instead of
    silently overwriting different content under an old id.
    """
    digest = hashlib.sha256()
    for part in (document_id, version, str(page), str(chunk_index), _normalize_line(text)):
        digest.update(part.encode("utf-8"))
        digest.update(b"\x1f")  # unit separator: unambiguous field boundary
    return f"chk_{digest.hexdigest()[:32]}"


def chunk_pages(
    pages: list[str],
    document: DocumentMeta,
    *,
    settings: Settings | None = None,
    splitter: RecursiveCharacterTextSplitter | None = None,
) -> list[Chunk]:
    """Split each page into overlapping chunks, preserving page numbers.

    Chunking per page (instead of per document) is deliberate: it guarantees that
    every chunk maps to exactly one physical page, so a citation cannot point at
    the wrong page.
    """
    settings = settings or get_settings()
    splitter = splitter or _build_splitter(settings)

    chunks: list[Chunk] = []
    index = 0
    for page_number, text in enumerate(pages, start=1):
        if not text.strip():
            continue
        for piece in splitter.split_text(text):
            if not piece.strip():
                continue
            start = text.find(piece)
            start = 0 if start < 0 else start
            chunks.append(
                Chunk(
                    chunk_id=compute_chunk_id(
                        document.document_id, document.version, page_number, index, piece
                    ),
                    document_id=document.document_id,
                    document_name=document.document_name,
                    version=document.version,
                    department=document.department,
                    page=page_number,
                    chunk_index=index,
                    char_start=start,
                    char_end=start + len(piece),
                    text=piece,
                    source_sha256=document.sha256,
                )
            )
            index += 1
    return chunks


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------


def derive_document_id(document_name: str) -> str:
    """Build a stable document id from a filename when none is supplied.

    Using the sanitised basename (not the full path) keeps ids identical for the
    same document uploaded from different machines.
    """
    stem = Path(sanitize_filename(document_name)).stem.lower()
    return re.sub(r"[^a-z0-9]+", "-", stem).strip("-") or "document"


def ingest_pdf(
    path: Path,
    *,
    document_id: str | None = None,
    document_name: str | None = None,
    version: str = "1.0",
    department: str | None = None,
    settings: Settings | None = None,
) -> IngestionResult:
    """Run the full local ingestion pipeline for one PDF on disk.

    Args:
        path: PDF to ingest.
        document_id: stable identifier; re-ingesting the same id replaces the
            document in Phase 3. Defaults to a slug of the filename.
        document_name: citation name; defaults to the sanitised filename.
        version: policy version label, used for replacement and display.
        department: department scope for department-specific guidelines.
        settings: configuration override, mainly for tests.

    Returns:
        :class:`IngestionResult` with chunks, raw pages and removed furniture.

    Raises:
        IngestionError: any validation or extraction failure (see subclasses).
    """
    settings = settings or get_settings()
    path = Path(path)

    if not path.is_file():
        raise IngestionError("the document could not be found")

    data = path.read_bytes()
    validate_pdf_bytes(data)

    safe_name = document_name or sanitize_filename(path.name)
    doc_id = document_id or derive_document_id(safe_name)
    digest = hashlib.sha256(data).hexdigest()

    pages, skipped = extract_pages(path, settings=settings)
    synthetic = any(SYNTHETIC_MARKER in text for text in pages)
    cleaned, removed = strip_boilerplate(pages)

    document = DocumentMeta(
        document_id=doc_id,
        document_name=safe_name,
        version=version,
        department=department,
        sha256=digest,
        page_count=len(pages),
        synthetic=synthetic,
    )
    chunks = chunk_pages(cleaned, document, settings=settings)
    if not chunks:
        raise OCRRequiredError(
            "no indexable text remained after removing page furniture; "
            "check the document or run OCR"
        )

    return IngestionResult(
        document=document,
        chunks=chunks,
        pages=pages,
        stripped_lines=removed,
        skipped_pages=skipped,
    )


def ingest_uploaded_pdf(
    data: bytes,
    filename: str,
    *,
    document_id: str | None = None,
    version: str = "1.0",
    department: str | None = None,
    settings: Settings | None = None,
    persist: bool = True,
) -> IngestionResult:
    """Convenience wrapper for an in-memory upload, used by the Phase 7 API.

    Args:
        data: raw uploaded bytes.
        filename: client-supplied name (sanitised).
        persist: when True the file is saved into ``upload_dir`` first, so the
            original document is retained for re-indexing.
    """
    settings = settings or get_settings()
    buffer = io.BytesIO(data)

    if persist:
        path = save_upload(buffer, filename, settings=settings)
    else:
        import tempfile

        with tempfile.TemporaryDirectory(prefix="rag_ingest_") as tmp:
            path = Path(tmp) / sanitize_filename(filename)
            path.write_bytes(data)
            return ingest_pdf(
                path,
                document_id=document_id,
                document_name=sanitize_filename(filename),
                version=version,
                department=department,
                settings=settings,
            )

    return ingest_pdf(
        path,
        document_id=document_id,
        document_name=sanitize_filename(filename),
        version=version,
        department=department,
        settings=settings,
    )


def chunk_documents(
    pages: list[Any],
    document_id: str,
    document_name: str,
    version: str | None = "1.0",
    department: str | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[dict[str, Any]]:
    """Adapter around `chunk_pages` returning dictionary chunks for route ingestion."""
    meta = DocumentMeta(
        document_id=document_id,
        document_name=document_name,
        version=version or "1.0",
        department=department,
    )
    raw_chunks = chunk_pages(pages, meta)
    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_chunks):
        if isinstance(item, dict):
            text = item.get("text", "")
            chunk_idx = item.get("chunk_index", idx)
            chunk_meta = dict(item.get("metadata") or {})
        else:
            text = getattr(item, "text", "")
            chunk_idx = getattr(item, "chunk_index", idx)
            raw_meta = getattr(item, "metadata", None)
            if isinstance(raw_meta, dict):
                chunk_meta = dict(raw_meta)
            elif raw_meta is not None:
                chunk_meta = {
                    k: getattr(raw_meta, k)
                    for k in ("document_id", "document_name", "page", "version", "department", "chunk_id")
                    if hasattr(raw_meta, k)
                }
            else:
                chunk_meta = {}

        chunk_meta.setdefault("document_id", document_id)
        chunk_meta.setdefault("document_name", document_name)
        chunk_meta.setdefault("version", version or "1.0")
        if department is not None:
            chunk_meta.setdefault("department", department)

        if chunk_size is not None and len(text) > chunk_size:
            text = text[:chunk_size]

        normalized.append(
            {
                "chunk_index": chunk_idx,
                "text": text,
                "metadata": chunk_meta,
            }
        )
    return normalized


def load_and_validate_pdf(
    pdf_path: Path | str,
    max_bytes: int | None = None,
    max_pages: int | None = None,
) -> list[Any]:
    """Adapter around `extract_pages` for route-based PDF loading and validation."""
    path = Path(pdf_path)
    if max_bytes is not None and path.exists() and path.stat().st_size > max_bytes:
        raise PDFTooLargeError(f"PDF exceeds maximum allowed size of {max_bytes} bytes.")
    pages = extract_pages(path)
    page_list = list(pages)
    if max_pages is not None and len(page_list) > max_pages:
        raise TooManyPagesError(f"PDF exceeds maximum allowed page count of {max_pages}.")
    return page_list
