"""Pytest wrapper around the dummy-data acceptance checks (Phase 1 debt item P2).

Why this file exists
--------------------
``scripts/verify_dummy_data.py`` holds nine acceptance checks for the synthetic
corpus, the malformed fixtures and the evaluation question bank. Until now those
checks only ran when a developer remembered to invoke the script, so a broken
corpus could reach ``main`` with ``pytest`` still green. This module imports the
verifier and asserts each recorded check individually, so CI fails at the exact
check that broke instead of printing one opaque script failure.

Design
------
* The structural pipeline runs **once** per session (module-scoped fixture) and
  its recorded results are asserted piecewise.
* No network, no Gemini key, no embedding model: this file stays fast and runs
  on any machine. The embedding-based retrieval evaluation is an opt-in script
  mode (``--with-embeddings``) because it loads torch.
* One test shells out to the documented command to prove the exact invocation in
  ``README.md`` still exits 0, so the doc and the code cannot drift apart.

Every assertion below is a claim about the real files in ``data/``. Nothing here
is mocked, because the point is to detect a changed or missing file.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

MODULE_ROOT = Path(__file__).resolve().parent.parent
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from app.config import get_settings  # noqa: E402

VERIFIER_PATH = MODULE_ROOT / "scripts" / "verify_dummy_data.py"
SAMPLE_DIR = MODULE_ROOT / "data" / "sample_documents"
FIXTURE_DIR = MODULE_ROOT / "data" / "test_fixtures"
QUESTION_BANK = MODULE_ROOT / "data" / "eval" / "policy_questions.json"

# The synthetic corpus is fixed by the generator. Listing it here means a file
# silently renamed, regenerated with different content, or replaced by a real
# college policy fails the build instead of being absorbed as "some PDF".
CORPUS_DOCUMENTS = (
    "Academic_Regulations.pdf",
    "Department_Guidelines_CSE.pdf",
    "Faculty_Leave_Policy.pdf",
    "Faculty_Substitution_Guidelines.pdf",
    "Faculty_Workload_Policy.pdf",
    "General_Institutional_Policies.pdf",
)

# Every check the verifier is expected to record in structural mode. A missing
# name means a check was skipped, which must not be mistaken for a pass.
EXPECTED_CHECKS = (
    "manifest-contents",
    "corpus-integrity",
    "no-duplicate-content",
    "question-bank-present",
    "question-bank-schema",
    "question-bank-expectations",
    "chunking",
    "malformed-fixtures",
    "version-fixture",
)


def _load_verifier():
    """Import ``scripts/verify_dummy_data.py`` under a private module name."""
    spec = importlib.util.spec_from_file_location(
        "verify_dummy_data_under_test", VERIFIER_PATH
    )
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise RuntimeError(f"cannot load verifier at {VERIFIER_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def verifier():
    return _load_verifier()


@pytest.fixture(scope="module")
def report(verifier) -> dict:
    """Run the structural pipeline once and return everything later tests need.

    ``verifier.results`` is module-level state, so it is cleared first: a stale
    entry from a previous import must never be able to satisfy an assertion.
    """
    verifier.results.clear()
    settings = get_settings()

    manifest = verifier.check_manifest()
    if manifest is None:
        pytest.fail("MANIFEST.json is missing or invalid; run generate_dummy_data.py")

    pages_by_doc = verifier.check_corpus(manifest, settings)
    verifier.check_duplicates(pages_by_doc)

    bank: list[dict] = []
    if QUESTION_BANK.is_file():
        bank = json.loads(QUESTION_BANK.read_text(encoding="utf-8"))["questions"]
        verifier.record(
            "question-bank-present", True, f"{len(bank)} questions"
        )
    else:
        verifier.record("question-bank-present", False, "missing")

    verifier.check_question_bank_schema(bank)
    verifier.check_question_bank_expectations(bank, pages_by_doc)
    chunks = verifier.check_chunking(pages_by_doc, settings)
    verifier.check_fixtures()
    verifier.check_version_fixture(manifest, pages_by_doc)

    return {
        "results": list(verifier.results),
        "chunks": chunks,
        "bank": bank,
        "manifest": manifest,
        "pages_by_doc": pages_by_doc,
    }


def _outcome(report: dict, name: str) -> tuple[bool, str]:
    """Return ``(ok, detail)`` for one recorded check, failing if it never ran."""
    for recorded_name, ok, detail, _warn in report["results"]:
        if recorded_name == name:
            return ok, detail
    pytest.fail(f"check {name!r} was never recorded - a check was skipped")


# ---------------------------------------------------------------------------
# Per-check assertions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", EXPECTED_CHECKS)
def test_data_check_passes(report: dict, name: str) -> None:
    """Each acceptance check must pass on its own, with its reason reported."""
    ok, detail = _outcome(report, name)
    assert ok, f"{name} failed: {detail}"


def test_all_expected_checks_ran(report: dict) -> None:
    """A silently skipped check must not look like a pass."""
    recorded = {name for name, *_ in report["results"]}
    assert set(EXPECTED_CHECKS) <= recorded, (
        f"missing checks: {sorted(set(EXPECTED_CHECKS) - recorded)}"
    )


def test_no_blocking_failures(report: dict) -> None:
    """Aggregate guard: no non-warning failure across the whole pipeline."""
    failures = [
        name for name, ok, _detail, warn in report["results"] if not ok and not warn
    ]
    assert not failures, f"failed checks: {failures}"


# ---------------------------------------------------------------------------
# Corpus composition and separation from official documents
# ---------------------------------------------------------------------------


def test_corpus_is_exactly_the_synthetic_set() -> None:
    """Only generated documents may live in ``data/sample_documents``.

    This is a separation control, not a tidiness rule: the whole point of the
    synthetic corpus is that no official college PDF is ever copied into the
    shareable directory (and from there into a Git remote or a cloud LLM). An
    unexpected PDF fails here so it is reviewed rather than shipped.
    """
    present = sorted(path.name for path in SAMPLE_DIR.glob("*.pdf"))
    assert tuple(present) == tuple(sorted(CORPUS_DOCUMENTS)), (
        "unexpected document(s) in data/sample_documents: "
        f"{sorted(set(present) - set(CORPUS_DOCUMENTS))}; "
        f"missing: {sorted(set(CORPUS_DOCUMENTS) - set(present))}"
    )


def test_fixtures_stay_out_of_the_corpus_directory() -> None:
    """Broken fixtures must never be indexable as policy content."""
    fixture_pdfs = {path.name for path in FIXTURE_DIR.rglob("*.pdf")}
    corpus_pdfs = {path.name for path in SAMPLE_DIR.glob("*.pdf")}
    assert fixture_pdfs, "no fixture PDFs found - the malformed-input tests lost data"
    assert not fixture_pdfs & corpus_pdfs, (
        f"fixture/corpus name collision: {sorted(fixture_pdfs & corpus_pdfs)}"
    )


def test_every_corpus_page_is_banner_marked_synthetic(verifier, report: dict) -> None:
    """Every page must carry the synthetic banner.

    Guarantees that a retrieved chunk can never be mistaken for a real official
    policy statement, including when it is forwarded to Gemini.
    """
    for document_name, pages in report["pages_by_doc"].items():
        for index, text in enumerate(pages, start=1):
            assert verifier.BANNER in verifier.normalize(text), (
                f"{document_name} p{index} is missing the synthetic banner"
            )


# ---------------------------------------------------------------------------
# Chunking guarantees the ingestion stage (Phase 2) depends on
# ---------------------------------------------------------------------------


def test_chunks_respect_configured_size(report: dict) -> None:
    settings = get_settings()
    over = [chunk for chunk in report["chunks"] if len(chunk["text"]) > settings.chunk_size]
    assert not over, f"{len(over)} chunk(s) exceed CHUNK_SIZE={settings.chunk_size}"


def test_every_chunk_keeps_page_and_document_metadata(report: dict) -> None:
    """Citations are built from these two fields, so they may never be lost."""
    for chunk in report["chunks"]:
        assert chunk["document_name"] in CORPUS_DOCUMENTS, chunk["document_name"]
        page = chunk["page"]
        assert isinstance(page, int) and page >= 1, f"bad page number: {page!r}"
        assert chunk["text"].strip(), "empty chunk would index nothing"


def test_chunk_page_numbers_exist_in_their_document(report: dict) -> None:
    """A chunk may not claim a page its own document does not have."""
    for chunk in report["chunks"]:
        pages = report["pages_by_doc"][chunk["document_name"]]
        assert 1 <= chunk["page"] <= len(pages), (
            f"{chunk['document_name']} has {len(pages)} pages, "
            f"chunk claims page {chunk['page']}"
        )


# ---------------------------------------------------------------------------
# Question bank shape (the evaluation baseline)
# ---------------------------------------------------------------------------


def test_question_bank_has_answerable_and_control_questions(report: dict) -> None:
    """Control questions are what prove the assistant can say 'not found'."""
    bank = report["bank"]
    answerable = [item for item in bank if item["answerable"]]
    controls = [item for item in bank if not item["answerable"]]
    assert len(bank) == 15, f"expected 15 questions, found {len(bank)}"
    assert len(answerable) == 13, f"expected 13 answerable, found {len(answerable)}"
    assert len(controls) == 2, f"expected 2 controls, found {len(controls)}"
    for item in controls:
        assert not item["expected_documents"], (
            f"{item['id']}: a control question must not claim source documents"
        )


# ---------------------------------------------------------------------------
# The documented command must keep working
# ---------------------------------------------------------------------------


def test_documented_verifier_command_exits_zero() -> None:
    """Run the exact command from README.md as a subprocess.

    Guards the doc/code contract: if the verifier starts failing or its output
    stops claiming a full pass, this test fails even though every individual
    check above still passes in-process.
    """
    completed = subprocess.run(
        [sys.executable, str(VERIFIER_PATH)],
        cwd=str(MODULE_ROOT),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert completed.returncode == 0, (
        f"verifier exited {completed.returncode}\n"
        f"stdout:\n{completed.stdout[-2000:]}\n"
        f"stderr:\n{completed.stderr[-2000:]}"
    )
    assert "9/9 checks passed" in completed.stdout, completed.stdout[-2000:]
