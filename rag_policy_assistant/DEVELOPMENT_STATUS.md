# Development Status - RAG College Policy Assistant

Module: RAG and College Policy Assistant
Parent project: Smart College Timetable Generator and Faculty Substitution Management System
Scope of this module: policy document ingestion, retrieval and source-grounded
question answering only. No timetable generation, no substitution engine, no
frontend.

Last updated: 2026-12-14

---

## Phase tracker

| Phase | Description | Status |
| ----- | ----------- | ------ |
| 1 | Environment and project setup | COMPLETE (verified) |
| 2 | Document ingestion (PDF -> page metadata -> chunks) | Not started - awaiting approval |
| 3 | Embeddings and vector storage | Not started |
| 4 | Retrieval | Not started |
| 5 | Gemini integration and grounded prompting | Not started |
| 6 | Complete RAG pipeline | Not started |
| 7 | FastAPI endpoints | Not started |
| 8 | Integration interfaces and documentation | Not started |

---

## Phase 1 - Environment and project setup (COMPLETE)

### What was implemented

1. Workspace inspection. The workspace was empty (no existing backend, no
   Python virtual environment, no database configuration, no FastAPI app).
   There was therefore no shared configuration to reuse and no risk of
   duplicating or modifying another team member's module. The RAG module was
   created as a self-contained directory, `rag_policy_assistant/`, which can
   later be mounted into the main FastAPI application without moving files.
2. A project-local virtual environment at `rag_policy_assistant/.venv`
   (CPython 3.11.2). The sandbox Python had no `pip`/`ensurepip`, so pip was
   bootstrapped with the official `get-pip.py` before installing packages.
3. Pinned dependency set (`requirements.txt`) + dev set
   (`requirements-dev.txt`), using the CPU-only PyTorch wheel to keep the
   install light (~200 MB instead of ~2 GB).
4. Typed configuration layer `app/config.py` (pydantic-settings) with
   validation, path resolution and a secret-free `public_summary()`.
5. Configuration templates: `.env.example` (committed) and `.env` (local,
   git-ignored).
6. `.gitignore` covering secrets, virtual environments, vector database and
   runtime documents.
7. Synthetic sample policy PDFs (generator script + generated files):
   Faculty Leave Policy, Faculty Workload Policy, Faculty Substitution
   Guidelines. Every page carries the banner
   `SYNTHETIC SAMPLE POLICY - NOT AN OFFICIAL COLLEGE POLICY.`
8. `scripts/verify_setup.py` - a 29-check environment and compatibility
   verifier (Python version, imports/versions, torch CPU build, settings
   validation, directories, sample documents, model load, embedding geometry,
   ChromaDB round-trip, Gemini SDK surface).
9. `tests/test_config.py` - 15 configuration tests.
10. `pytest.ini`, `README.md`, this status file.

### Files created

```
rag_policy_assistant/
├── .env                      (local, git-ignored - copied from .env.example)
├── .env.example
├── .gitignore
├── pytest.ini
├── requirements.txt
├── requirements-dev.txt
├── README.md
├── DEVELOPMENT_STATUS.md
├── app/
│   ├── __init__.py           module docstring, version, responsibility boundary
│   └── config.py             typed settings
├── data/
│   ├── documents/            runtime upload target (empty, git-ignored)
│   └── sample_documents/
│       ├── Faculty_Leave_Policy.pdf
│       ├── Faculty_Workload_Policy.pdf
│       └── Faculty_Substitution_Guidelines.pdf
├── scripts/
│   ├── generate_sample_pdfs.py
│   └── verify_setup.py
├── tests/
│   └── test_config.py
└── vector_db/                ChromaDB persistence directory (empty, git-ignored)
```

Nothing outside `rag_policy_assistant/` was created or modified.

### Commands executed

```bash
python3 --version                                # 3.11.2
python3 -m venv --without-pip .venv              # sandbox had no ensurepip
python /tmp/get-pip.py                           # bootstrap pip into .venv
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -r requirements.txt
pip install -r requirements-dev.txt
python scripts/generate_sample_pdfs.py --force
python -m pytest -v
python scripts/verify_setup.py
```

### Test results (actually executed)

1. `python scripts/generate_sample_pdfs.py --force`

```
WROTE  Faculty_Leave_Policy.pdf: 4 pages, 5892 extractable characters
WROTE  Faculty_Workload_Policy.pdf: 3 pages, 4088 extractable characters
WROTE  Faculty_Substitution_Guidelines.pdf: 4 pages, 6031 extractable characters
```

2. Extraction re-read of the generated PDFs with `PyPDFLoader` (Phase 2
   smoke check, not a finished ingestion stage): page counts 4 / 4 / 3 as
   designed, per-page extractable characters 1235-1806, and `PyPDFLoader`
   exposes `page`, `page_label`, `total_pages`, `source` metadata.
3. `python -m pytest -v` -> `15 passed in 0.04s`.
4. `python scripts/verify_setup.py` -> `29/29 checks passed`, exit code 0.

Key verified facts from that run:

```
[PASS] python-version - 3.11.2
[PASS] import:fastapi - 0.168.0          [PASS] import:pydantic - 2.14.4
[PASS] import:chromadb - 1.5.9           [PASS] import:google.genai - 3.9.0
[PASS] import:sentence_transformers - 6.3.0
[PASS] import:langchain_text_splitters - 1.2.0
[PASS] import:langchain_community - 0.4.2
[PASS] import:torch - 2.15.0+cpu         [PASS] torch-cpu-build - cuda False
[PASS] settings-reject-bad-chunking - CHUNK_OVERLAP >= CHUNK_SIZE rejected
[PASS] embedding-dimension - 384 (configured 384)
[PASS] embedding-similarity-sanity - related=0.721 unrelated=0.170
[PASS] chromadb-roundtrip - cosine space, nearest page=4, distance=0.0014,
                            delete-by-metadata ok
[PASS] gemini-sdk-import - google-genai Client/GenerateContentConfig
[PASS] gemini-live-call - skipped (no key in this environment)
```

`settings-gemini-key` reports WARN when no key is present. That is expected:
the ingestion, embedding and retrieval stages are fully local. Only
`/policy/ask` depends on Gemini.

### Design decisions recorded in Phase 1

1. Module root and path resolution. Configuration resolves relative paths
   against the module root, not the process working directory, so importing
   the module from the main backend cannot silently redirect the vector
   database.
2. `GEMINI_API_KEY` is optional at import time. Missing credentials must fail
   at the LLM stage with an explicit message (planned: HTTP 503), never crash
   the whole service and never be faked.
3. `Embedding_DIMENSION` is configuration. MiniLM produces 384 dimensions;
   the value is verified at startup so a model swap fails fast instead of
   writing incompatible vectors into an existing collection.
4. Similarity semantics measured, not assumed. Chroma returns cosine
   *distance*; similarity is `1 - distance`. The measured related/unrelated
   gap (0.72 vs 0.17) justifies the default `RETRIEVAL_SCORE_THRESHOLD=0.25`
   for Phase 4 relevance filtering.
5. One PDF page per logical policy page. The generator forces a page break per
   section page so citation page numbers stay stable and testable.
6. Synthetic documents are generated, not committed as binaries
   (`data/sample_documents/*.pdf` is git-ignored), so the repository stays
   small and every sample is reproducible from its script.

### Known issues / risks

1. `langchain-community` (source of `PyPDFLoader`) emits a deprecation warning:
   the package is being sunset upstream. Phase 2 will use `PyPDFLoader` as the
   primary loader with a `pypdf`-based fallback path so a future removal does
   not break ingestion. `pypdf` is already a direct dependency and was used to
   re-read the generated PDFs successfully.
2. `PyPDFLoader` reports a zero-based `page` index. Ingestion must convert it
   to a one-based human page number for citations; this is a Phase 2 task and
   is called out so citations are never off by one.
3. The embedding model is downloaded from Hugging Face on first use (cached
   afterwards in the Hugging Face cache). The first run in an offline or
   firewalled environment will fail; `scripts/verify_setup.py --skip-model`
   and a pre-populated cache are the documented workarounds.
4. OCR is not implemented. Scanned PDFs without a text layer will be detected
   and reported as requiring OCR (Phase 2), not silently indexed as empty
   content.
5. No live Gemini call has been made in this environment: no API key is
   configured. Answer generation will be validated in Phase 5/6 with a real
   key, and mocked in automated tests.

### How to run the module (current state)

```bash
cd rag_policy_assistant
. .venv/bin/activate
python scripts/verify_setup.py          # environment self-check
pytest                                  # configuration tests
```

There is no API server yet. `app/main.py` and the `/policy/*` routes arrive in
Phase 7, which is why the folder structure currently contains only `config.py`
and the package initialiser.

---

## Shareable snapshot (Phase 1 handover)

`scripts/package_share.py` produces `rag_policy_assistant_share.zip` (module
source + synthetic corpus + fixtures + question bank, roughly 100 KB).

Deliberately excluded: `.venv/`, `.env` and all `.env.*` except `.env.example`,
`__pycache__/`, `.pytest_cache/`, `vector_db/*` runtime state.

The builder scans every included text file for Google API key patterns and for
non-placeholder secret assignments, and aborts instead of writing the archive if
one is found. It then re-opens the archive, runs `testzip()`, and fails if
`.env`, `.venv/` or `__pycache__` are present. A `.sha256` sidecar is written,
and `HOW_TO_RUN.txt` is embedded at the archive root.

Verified by extracting the archive into an empty directory and running the
checks from that copy only:

```
verify_dummy_data.py   9/9 checks passed
pytest                 15 passed
forbidden entries      none (.env absent, .env.example present)
archive SHA256         see the generated .sha256 sidecar
```

The digest is not hardcoded here because the archive is rebuilt whenever
documentation changes; the sidecar next to the ZIP is the authoritative value.

Known limitation: the archive is built at the workspace root, outside the module
directory; it is produced on demand and is not committed (`.gitignore` excludes
`/*.zip`).

## Open question for the user before Phase 2

1. Confirm the synthetic sample set is acceptable as the test corpus for
   Phases 2-6, or supply redacted official policy PDFs to develop against.

## Next phase

Phase 2 - Document ingestion: validated PDF loading (`PyPDFLoader` with a
`pypdf` fallback), page-level metadata (`document_id`, `document_name`,
`page`, `version`, `department`), empty/scanned/corrupted PDF handling,
`RecursiveCharacterTextSplitter` chunking (500/100, configurable), duplicate
detection by content hash, and the corresponding tests.
