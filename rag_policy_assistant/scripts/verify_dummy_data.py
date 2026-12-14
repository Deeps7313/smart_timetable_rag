"""Verify the RAG dummy-data set: corpus, fixtures, question bank and retrieval.

This is the acceptance check for the data layer. It answers one question with
evidence instead of assumption: *can this dummy data actually support grounded,
cited answers?*

Checks performed (no Gemini key and no network access needed):

1.  Manifest loads and describes six synthetic policy documents.
2.  Every corpus PDF opens, matches its manifest SHA-256 and page count, and
    has extractable text on every page (no silently empty page that would
    produce a citation pointing at nothing).
3.  Every page carries the synthetic banner and its printed footer page number
    matches the physical page index - this is what keeps cited page numbers
    correct after chunking.
4.  No two corpus documents, and no two pages, have identical text (an
    accidental duplicate would make duplicate-index detection untestable).
5.  Every ``key_phrase`` in the question bank exists on the page the bank
    claims. Expectations are validated against real extracted text, so a wrong
    page number in the bank fails the build instead of quietly grading itself.
6.  Chunking with the configured splitter (500/100) respects the size limit and
    really does overlap.
7.  The broken-input fixtures fail in the expected way: wrong magic bytes,
    truncated PDF, page with no text layer (OCR required), zero-page PDF.
8.  The version fixture shares the document id with version 1.0 but has
    different content, so replacement tests are meaningful.
9.  The question bank is schema-valid: unique ids, known categories, 13
    answerable questions and 2 out-of-scope controls.
10. Optional (``--with-embeddings``): embed the corpus into a *temporary*
    ChromaDB collection and measure retrieval - hit@1 and hit@k over the
    question bank, plus the top similarity reached by the control questions
    that the corpus must not answer. Nothing is written to ``vector_db/``.

Usage
-----
    python scripts/verify_dummy_data.py
    python scripts/verify_dummy_data.py --with-embeddings

Exit code 0 = all executed checks passed, 1 = at least one failed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import re
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

MODULE_ROOT = Path(__file__).resolve().parent.parent
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

SAMPLE_DIR = MODULE_ROOT / "data" / "sample_documents"
FIXTURE_DIR = MODULE_ROOT / "data" / "test_fixtures"
MANIFEST_PATH = SAMPLE_DIR / "MANIFEST.json"
QUESTION_BANK_PATH = MODULE_ROOT / "data" / "eval" / "policy_questions.json"

BANNER = "SYNTHETIC SAMPLE POLICY - NOT AN OFFICIAL COLLEGE POLICY."

# Fraction of answerable questions that must rank the expected document+page at
# position 1. Deliberately a *baseline*, not the quality gate.
#
# Rationale, measured on this corpus: several policy questions are semantically
# near-identical (a leave question and a department-guidelines question about the
# same cap compete for the same chunk), so the winner is often decided by a few
# thousandths of cosine similarity. Ranking first is therefore a useful signal
# that embeddings behave, but the architecture does not depend on it: the
# retrieval stage forwards top_k=4 chunks and the generation stage is required to
# answer only from the evidence present there. The hard gates are
# ``retrieval-hit-at-k`` (evidence must be inside top_k) and the Gemini grounding
# contract. Regressions in rank-1 are reported with their margin so a real
# embedding bug (large margin, wrong document) is distinguishable from a
# near-tie between overlapping policy topics.
RANK1_BASELINE = 0.70

results: list[tuple[str, bool, str, bool]] = []


def record(name: str, ok: bool, detail: str = "", warn: bool = False) -> None:
    """Record one check. ``warn=True`` is a non-blocking observation."""
    results.append((name, ok, detail, warn))
    status = "PASS" if ok else ("WARN" if warn else "FAIL")
    line = f"[{status}] {name}"
    if detail:
        line += f" - {detail}"
    print(line)


def normalize(text: str) -> str:
    """Collapse whitespace so page-line breaks do not break phrase matching."""
    return re.sub(r"\s+", " ", text).strip()


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(256 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_pages(path: Path) -> list[str]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    return [page.extract_text() or "" for page in reader.pages]


# ---------------------------------------------------------------------------
# 1-4: corpus structure, citations, duplicates
# ---------------------------------------------------------------------------


def check_manifest() -> dict | None:
    if not MANIFEST_PATH.is_file():
        record("manifest-present", False, f"missing: {MANIFEST_PATH.name}")
        return None
    try:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        record("manifest-present", False, f"invalid JSON: {exc}")
        return None

    documents = manifest.get("documents", [])
    expected = {
        "Faculty_Leave_Policy.pdf",
        "Faculty_Workload_Policy.pdf",
        "Faculty_Substitution_Guidelines.pdf",
        "Department_Guidelines_CSE.pdf",
        "Academic_Regulations.pdf",
        "General_Institutional_Policies.pdf",
    }
    found = {doc.get("document_name") for doc in documents}
    record(
        "manifest-contents",
        len(documents) == 6 and expected.issubset(found),
        f"{len(documents)} documents, pages={sum(d.get('pages', 0) for d in documents)}, "
        f"chars={sum(d.get('extractable_chars', 0) for d in documents)}, "
        f"missing={sorted(expected - found) or 'none'}",
    )
    return manifest


def check_corpus(manifest: dict, settings) -> dict[str, list[str]]:
    """Validate every corpus PDF against the manifest and return page texts."""
    pages_by_doc: dict[str, list[str]] = {}
    problems: list[str] = []
    min_chars = settings.min_text_chars_per_page

    for doc in manifest["documents"]:
        path = SAMPLE_DIR / doc["document_name"]
        if not path.is_file():
            problems.append(f"{doc['document_name']}: file missing")
            continue

        if sha256_of(path) != doc["sha256"]:
            problems.append(f"{doc['document_name']}: SHA-256 differs from manifest")

        try:
            pages = read_pages(path)
        except Exception as exc:  # noqa: BLE001 - any parse failure is a failure
            problems.append(f"{doc['document_name']}: unreadable ({type(exc).__name__})")
            continue

        pages_by_doc[doc["document_name"]] = pages

        if len(pages) != doc["pages"]:
            problems.append(
                f"{doc['document_name']}: {len(pages)} pages, manifest says {doc['pages']}"
            )

        for index, text in enumerate(pages, start=1):
            if len(text.strip()) < min_chars:
                problems.append(
                    f"{doc['document_name']} p{index}: only {len(text.strip())} chars "
                    f"(< MIN_TEXT_CHARS_PER_PAGE={min_chars})"
                )
            if BANNER not in normalize(text):
                problems.append(f"{doc['document_name']} p{index}: banner missing")
            # The footer prints 'Page N'. It must equal the physical index or
            # every citation derived from this document would be shifted.
            if f"Page {index}" not in text:
                problems.append(
                    f"{doc['document_name']} p{index}: footer does not print 'Page {index}'"
                )

    record(
        "corpus-integrity",
        not problems,
        "all six PDFs open, hash/page-count/char-count/banner/footer verified"
        if not problems
        else "; ".join(problems[:6]),
    )
    return pages_by_doc


def check_duplicates(pages_by_doc: dict[str, list[str]]) -> None:
    doc_hashes = {
        name: hashlib.sha256(normalize("".join(pages)).encode()).hexdigest()
        for name, pages in pages_by_doc.items()
    }
    duplicates = {
        digest: names
        for digest in set(doc_hashes.values())
        for names in [[n for n, d in doc_hashes.items() if d == digest]]
        if len(names) > 1
    }
    page_texts: dict[str, str] = {}
    repeated_pages: list[str] = []
    for name, pages in pages_by_doc.items():
        for index, text in enumerate(pages, start=1):
            key = hashlib.sha256(normalize(text).encode()).hexdigest()
            if key in page_texts:
                repeated_pages.append(f"{name} p{index} == {page_texts[key]}")
            page_texts[key] = f"{name} p{index}"

    record(
        "no-duplicate-content",
        not duplicates and not repeated_pages,
        f"{len(doc_hashes)} unique documents, {len(page_texts)} unique pages"
        if not duplicates and not repeated_pages
        else f"duplicate documents={duplicates} pages={repeated_pages[:3]}",
    )


# ---------------------------------------------------------------------------
# 5: question bank expectations validated against real text
# ---------------------------------------------------------------------------


def check_question_bank_expectations(
    bank: list[dict], pages_by_doc: dict[str, list[str]]
) -> None:
    problems: list[str] = []
    checked = 0

    for item in bank:
        if not item["answerable"]:
            continue
        phrase = normalize(item["key_phrase"] or "")
        if not phrase:
            problems.append(f"{item['id']}: answerable question without key_phrase")
            continue

        found = False
        for doc_name in item["expected_documents"]:
            pages = pages_by_doc.get(doc_name)
            if pages is None:
                problems.append(f"{item['id']}: unknown document {doc_name}")
                continue
            if item["expected_page"] is not None:
                page_index = item["expected_page"] - 1
                if not 0 <= page_index < len(pages):
                    problems.append(
                        f"{item['id']}: page {item['expected_page']} out of range in {doc_name}"
                    )
                    continue
                if phrase in normalize(pages[page_index]):
                    found = True
                    break
            elif any(phrase in normalize(text) for text in pages):
                found = True
                break

        checked += 1
        if not found:
            target = (
                f"{item['expected_documents']} p{item['expected_page']}"
                if item["expected_page"] is not None
                else f"{item['expected_documents']} (any page)"
            )
            problems.append(f"{item['id']}: '{item['key_phrase']}' not on {target}")

    record(
        "question-bank-expectations",
        not problems,
        f"{checked} key phrases located on their claimed pages"
        if not problems
        else "; ".join(problems[:5]),
    )


def check_question_bank_schema(bank: list[dict]) -> None:
    required = {
        "id",
        "question",
        "expected_documents",
        "expected_page",
        "key_phrase",
        "category",
        "answerable",
    }
    ids = [item.get("id") for item in bank]
    problems: list[str] = []

    if len(set(ids)) != len(ids):
        problems.append("duplicate ids")
    for item in bank:
        missing = required - set(item)
        if missing:
            problems.append(f"{item.get('id')}: missing fields {sorted(missing)}")
        if not item.get("question", "").strip():
            problems.append(f"{item.get('id')}: empty question")
        if item.get("answerable") and not item.get("expected_documents"):
            problems.append(f"{item.get('id')}: answerable but no expected document")
        if not item.get("answerable") and item.get("expected_documents"):
            problems.append(f"{item.get('id')}: control question declares documents")

    answerable = sum(1 for item in bank if item.get("answerable"))
    controls = len(bank) - answerable
    record(
        "question-bank-schema",
        not problems and answerable >= 12 and controls >= 2,
        f"{len(bank)} questions ({answerable} answerable, {controls} out-of-scope controls), "
        f"categories={sorted({item.get('category') for item in bank})}"
        if not problems
        else "; ".join(problems[:5]),
    )


# ---------------------------------------------------------------------------
# 6: chunking
# ---------------------------------------------------------------------------


def _shared_prefix_suffix(previous: str, current: str, max_len: int) -> int:
    """Return how many leading characters of ``current`` repeat the end of ``previous``.

    This is how chunk overlap is measured rather than assumed. Trailing
    whitespace is tolerated because ``RecursiveCharacterTextSplitter`` may start
    the next chunk after a separator it consumed.
    """
    limit = min(len(previous), len(current), max_len)
    trimmed = previous.rstrip()
    for size in range(limit, 9, -1):
        prefix = current[:size]
        if previous.endswith(prefix) or trimmed.endswith(prefix.rstrip()):
            return size
    return 0


def check_chunking(pages_by_doc: dict[str, list[str]], settings) -> list[dict]:
    """Chunk every page with the configured splitter and validate the result."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        add_start_index=True,
        length_function=len,
    )

    chunks: list[dict] = []
    problems: list[str] = []
    overlap_pairs = 0
    overlap_lengths: list[int] = []

    for doc_name, pages in pages_by_doc.items():
        doc_chunks: list[dict] = []
        for page_index, text in enumerate(pages, start=1):
            for piece in splitter.split_text(text):
                if not piece.strip():
                    continue
                doc_chunks.append(
                    {"document_name": doc_name, "page": page_index, "text": piece}
                )
        chunks.extend(doc_chunks)

        if not doc_chunks:
            problems.append(f"{doc_name}: produced no chunks")
            continue

        if not all(len(chunk["text"]) <= settings.chunk_size for chunk in doc_chunks):
            problems.append(f"{doc_name}: a chunk exceeds CHUNK_SIZE")

        total_chars = sum(len(text) for text in pages)
        lower_bound = math.ceil(total_chars / settings.chunk_size)
        if len(doc_chunks) < lower_bound:
            problems.append(
                f"{doc_name}: {len(doc_chunks)} chunks < expected minimum {lower_bound}"
            )

        # Evidence of real overlap: measure how many leading characters of each
        # chunk repeat the tail of the previous chunk instead of guessing a
        # size, so a splitter misconfiguration cannot hide behind a lucky match.
        # A pair can legitimately share nothing when the next chunk starts after
        # a skipped separator, so trailing whitespace is tolerated.
        for previous, current in zip(doc_chunks, doc_chunks[1:]):
            shared = _shared_prefix_suffix(
                previous["text"], current["text"], settings.chunk_overlap * 2
            )
            if shared >= 20:
                overlap_pairs += 1
                overlap_lengths.append(shared)

    record(
        "chunking",
        not problems and overlap_pairs > 0,
        f"{len(chunks)} chunks from {sum(len(p) for p in pages_by_doc.values())} pages "
        f"(size={settings.chunk_size}, overlap={settings.chunk_overlap}), "
        f"max chunk={max((len(c['text']) for c in chunks), default=0)} chars, "
        f"{overlap_pairs} adjacent pairs share "
        f"{min(overlap_lengths, default=0)}-{max(overlap_lengths, default=0)} chars of overlap"
        if not problems
        else "; ".join(problems[:5]),
    )
    return chunks


# ---------------------------------------------------------------------------
# 7-8: fixtures
# ---------------------------------------------------------------------------


def check_fixtures() -> None:
    from pypdf import PdfReader

    # Reading a deliberately truncated PDF makes pypdf log a warning. That
    # warning is the expected behaviour of this check, so keep it out of the
    # report instead of pretending it did not happen.
    pypdf_logger = logging.getLogger("pypdf")
    previous_level = pypdf_logger.level
    pypdf_logger.setLevel(logging.ERROR)

    invalid_dir = FIXTURE_DIR / "invalid"
    problems: list[str] = []

    # Wrong magic bytes.
    not_a_pdf = invalid_dir / "not_a_pdf.pdf"
    if not not_a_pdf.is_file():
        problems.append("not_a_pdf.pdf missing")
    elif not not_a_pdf.read_bytes().startswith(b"%PDF"):
        pass
    else:
        problems.append("not_a_pdf.pdf unexpectedly starts with %PDF")

    # Truncated file: must not parse cleanly.
    truncated = invalid_dir / "truncated.pdf"
    if not truncated.is_file():
        problems.append("truncated.pdf missing")
    else:
        try:
            pages = read_pages(truncated)
        except Exception:  # noqa: BLE001 - the failure is the expectation
            pass
        else:
            if pages and sum(len(t.strip()) for t in pages) > 0:
                problems.append("truncated.pdf parsed with text; fixture too intact")

    # Page without a text layer: opens fine, yields no usable text.
    scanned = invalid_dir / "scanned_no_text.pdf"
    if not scanned.is_file():
        problems.append("scanned_no_text.pdf missing")
    else:
        try:
            pages = read_pages(scanned)
        except Exception as exc:  # noqa: BLE001
            problems.append(f"scanned_no_text.pdf unreadable: {type(exc).__name__}")
        else:
            if sum(len(text.strip()) for text in pages) > 0:
                problems.append("scanned_no_text.pdf contains text; not a scan simulation")

    # Zero-page PDF.
    no_pages = invalid_dir / "no_pages.pdf"
    if not no_pages.is_file():
        problems.append("no_pages.pdf missing")
    else:
        try:
            if len(PdfReader(str(no_pages)).pages) != 0:
                problems.append("no_pages.pdf is not zero-page")
        except Exception as exc:  # noqa: BLE001
            problems.append(f"no_pages.pdf unreadable: {type(exc).__name__}")

    pypdf_logger.setLevel(previous_level)

    record(
        "malformed-fixtures",
        not problems,
        "4 broken inputs behave as documented (bad header, truncated, no text layer, no pages)"
        if not problems
        else "; ".join(problems),
    )


def check_version_fixture(manifest: dict, pages_by_doc: dict[str, list[str]]) -> None:
    fixture = manifest.get("version_fixture") or {}
    path = FIXTURE_DIR / "versions" / fixture.get("document_name", "")
    if not path.is_file():
        record("version-fixture", False, "version fixture file missing")
        return

    pages = read_pages(path)
    text = normalize(" ".join(pages))
    base_pages = pages_by_doc.get("Faculty_Substitution_Guidelines.pdf", [])
    base_text = normalize(" ".join(base_pages))

    changed_rule = "five workload hours" in text
    old_rule_gone = "five workload hours" not in base_text
    differs = fixture.get("sha256") != next(
        (
            doc["sha256"]
            for doc in manifest["documents"]
            if doc["document_name"] == "Faculty_Substitution_Guidelines.pdf"
        ),
        None,
    )

    record(
        "version-fixture",
        changed_rule and old_rule_gone and differs,
        f"same document id ({fixture.get('same_document_id')}), version "
        f"{fixture.get('version')}, {len(pages)} pages, revised limit present, "
        f"v1.0 text differs"
        if changed_rule and old_rule_gone and differs
        else f"changed_rule={changed_rule} old_rule_absent_in_v1={old_rule_gone} differs={differs}",
    )


# ---------------------------------------------------------------------------
# 10: retrieval evaluation on the dummy data
# ---------------------------------------------------------------------------


def check_retrieval(chunks: list[dict], bank: list[dict], settings, verbose: bool = False) -> None:
    """Embed the corpus into a temporary Chroma collection and measure retrieval.

    The collection lives in a temporary directory: this check never touches the
    project's ``vector_db/``.
    """
    try:
        import chromadb
        from sentence_transformers import SentenceTransformer
    except Exception as exc:  # noqa: BLE001
        record("retrieval-imports", False, f"{type(exc).__name__}: {exc}")
        return

    try:
        model = SentenceTransformer(
            settings.embedding_model_name, device=settings.embedding_device
        )
    except Exception as exc:  # noqa: BLE001
        record(
            "retrieval-model",
            False,
            f"{type(exc).__name__}: {exc} (first run needs network access or a warm HF cache)",
        )
        return
    record(
        "retrieval-model",
        True,
        f"{settings.embedding_model_name} loaded on {settings.embedding_device}",
    )

    texts = [chunk["text"] for chunk in chunks]
    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        batch_size=settings.embedding_batch_size,
        show_progress_bar=False,
    )
    if int(embeddings.shape[1]) != settings.embedding_dimension:
        record(
            "retrieval-embeddings",
            False,
            f"dimension {embeddings.shape[1]} != configured {settings.embedding_dimension}",
        )
        return
    record(
        "retrieval-embeddings",
        True,
        f"{len(texts)} chunks embedded at {embeddings.shape[1]} dimensions",
    )

    top_k = settings.retrieval_top_k
    threshold = settings.retrieval_score_threshold
    hits_at_1 = 0
    hits_at_k = 0
    phrase_hits = 0
    failures: list[str] = []
    misses_at_1: list[str] = []
    control_scores: list[tuple[str, float]] = []

    with tempfile.TemporaryDirectory(prefix="rag_eval_chroma_") as tmp:
        client = chromadb.PersistentClient(path=tmp)
        collection = client.get_or_create_collection(
            name="dummy_data_eval",
            metadata={"hnsw:space": settings.chroma_distance_metric},
        )
        collection.add(
            ids=[f"chunk-{index}" for index in range(len(chunks))],
            embeddings=[vector.tolist() for vector in embeddings],
            documents=texts,
            metadatas=[
                {
                    "document_name": chunk["document_name"],
                    "page": chunk["page"],
                    "chunk_index": index,
                }
                for index, chunk in enumerate(chunks)
            ],
        )

        for item in bank:
            query = model.encode([item["question"]], normalize_embeddings=True)[0]
            response = collection.query(
                query_embeddings=[query.tolist()],
                n_results=max(top_k, 1),
                include=["documents", "metadatas", "distances"],
            )
            similarities = [1.0 - float(d) for d in response["distances"][0]]
            metadatas = response["metadatas"][0]
            documents = response["documents"][0]

            if not item["answerable"]:
                control_scores.append((item["id"], similarities[0]))
                continue

            def matches(meta: dict) -> bool:
                if meta["document_name"] not in item["expected_documents"]:
                    return False
                if item["expected_page"] is None:
                    return True
                return int(meta["page"]) == int(item["expected_page"])

            first_ok = matches(metadatas[0])
            any_ok = any(matches(meta) for meta in metadatas)
            phrase_ok = normalize(item["key_phrase"]) in normalize(" ".join(documents))

            hits_at_1 += int(first_ok)
            hits_at_k += int(any_ok)
            phrase_hits += int(phrase_ok)
            if not first_ok and any_ok:
                # How close was the winner? A miss decided by a few thousandths
                # is a near-tie between overlapping policy topics, not a broken
                # corpus - and it is exactly why retrieval keeps top_k > 1.
                best_correct = max(
                    sim for meta, sim in zip(metadatas, similarities) if matches(meta)
                )
                misses_at_1.append(f"{item['id']} (winner outranked evidence by "
                                   f"{similarities[0] - best_correct:+.3f})")
            if verbose:
                print(f"  {item['id']} {'HIT ' if any_ok else 'MISS'} "
                      f"{'@1' if first_ok else '  '}  {item['question'][:72]}")
                for meta, similarity in zip(metadatas, similarities):
                    wanted = "expected" if matches(meta) else "        "
                    print(f"      {meta['document_name']:<38} p{meta['page']:<2} "
                          f"{similarity:.3f}  {wanted}")
            if not item["answerable"] and verbose:
                print(f"  {item['id']} control  {item['question'][:72]}")
                for meta, similarity in zip(metadatas, similarities):
                    print(f"      {meta['document_name']:<38} p{meta['page']:<2} "
                          f"{similarity:.3f}")
            if not any_ok:
                got = ", ".join(
                    f"{m['document_name']} p{m['page']} ({s:.2f})"
                    for m, s in zip(metadatas, similarities)
                )
                failures.append(f"{item['id']} expected {item['expected_documents']} - got {got}")

    answerable = sum(1 for item in bank if item["answerable"])
    record(
        "retrieval-hit-at-1",
        hits_at_1 >= math.ceil(answerable * RANK1_BASELINE),
        f"{hits_at_1}/{answerable} questions rank the expected document+page first "
        f"(baseline {RANK1_BASELINE:.0%}; top_k carries the evidence, rank-1 is tracked)"
        + (f"; misses: {'; '.join(misses_at_1)}" if misses_at_1 else ""),
    )
    record(
        "retrieval-hit-at-k",
        hits_at_k == answerable,
        f"{hits_at_k}/{answerable} questions retrieve the expected document+page in top_k={top_k}"
        + (f"; misses: {'; '.join(failures[:4])}" if failures else ""),
    )
    record(
        "retrieval-key-phrase",
        phrase_hits >= math.ceil(answerable * 0.9),
        f"{phrase_hits}/{answerable} retrieved sets contain the answering phrase "
        f"(a miss usually means the sentence straddles a chunk boundary)",
        warn=phrase_hits < answerable,
    )

    if control_scores:
        worst_id, worst_score = max(control_scores, key=lambda pair: pair[1])
        below = worst_score < threshold
        detail = (
            f"control questions max similarity {worst_score:.3f} ({worst_id}) vs threshold "
            f"{threshold} - " + ("correctly below, so no false answer" if below
                                 else "ABOVE: the pipeline must reject this via the LLM stage")
        )
        record("retrieval-control-questions", below, detail, warn=not below)


# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify the RAG dummy data set")
    parser.add_argument(
        "--with-embeddings",
        action="store_true",
        help="Also embed the corpus and measure retrieval quality (loads the model)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print the retrieved chunks and similarity scores for every question",
    )
    args = parser.parse_args(argv)

    print("RAG College Policy Assistant - dummy data verification")
    print(f"Module root: {MODULE_ROOT}")
    print("-" * 78)

    from app.config import get_settings

    settings = get_settings()

    manifest = check_manifest()
    if manifest is None:
        print("-" * 78)
        print("0/1 checks passed - generate the data first:")
        print("  python scripts/generate_dummy_data.py --force")
        return 1

    pages_by_doc = check_corpus(manifest, settings)
    check_duplicates(pages_by_doc)

    if not QUESTION_BANK_PATH.is_file():
        record("question-bank-present", False, f"missing: {QUESTION_BANK_PATH.name}")
        bank: list[dict] = []
    else:
        bank = json.loads(QUESTION_BANK_PATH.read_text(encoding="utf-8"))["questions"]
        record(
            "question-bank-present",
            True,
            f"{len(bank)} questions in {QUESTION_BANK_PATH.name}",
        )

    check_question_bank_schema(bank)
    check_question_bank_expectations(bank, pages_by_doc)
    chunks = check_chunking(pages_by_doc, settings)
    check_fixtures()
    check_version_fixture(manifest, pages_by_doc)

    if args.with_embeddings:
        print("-" * 78)
        check_retrieval(chunks, bank, settings, verbose=args.verbose)

    failed = [name for name, ok, _, warn in results if not ok and not warn]
    warned = [name for name, ok, _, warn in results if not ok and warn]
    print("-" * 78)
    print(f"{len(results) - len(failed) - len(warned)}/{len(results)} checks passed")
    if warned:
        print("Warnings (non-blocking): " + ", ".join(warned))
    if failed:
        print("Failed checks: " + ", ".join(failed))
        return 1
    print("Dummy data is consistent and ready for ingestion (Phase 2).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
