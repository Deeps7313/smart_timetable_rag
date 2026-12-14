# RAG-based College Policy Assistant

Subsystem of the **Smart College Timetable Generator and Faculty Substitution
Management System**.

Ask a natural-language question about college policy and get an answer that is
grounded in the uploaded policy PDFs, with the document name and page number
for every source. If the answer is not in the documents, the assistant says so
instead of inventing a rule.

**Status: Phase 1 complete (environment and setup). Phases 2-8 in progress.**
See `DEVELOPMENT_STATUS.md` for the live phase tracker, executed commands and
real test output.

---

## 1. Scope and responsibility boundary

> **Teammates integrating this module:** read `INTEGRATION.md`. It states which
> files exist today, the exact service and HTTP contract this module commits
> to, the question-routing rule (which questions must go to the Python rule
> engine instead of here), and the single-writer rule for ChromaDB.

This module owns exactly one thing: the policy knowledge path.

```
PDF -> text extraction -> chunking -> local embeddings -> ChromaDB
    -> similarity retrieval -> Gemini grounded generation -> cited answer
```

It does **not** own and must never be treated as the authority for:

| Concern | Correct owner |
| ------- | ------------- |
| Faculty, timetable, subject, leave and substitution records | Main project PostgreSQL |
| Faculty eligibility, availability, workload computation | Main project Python rule engine |
| Final substitution or leave decisions | HOD / Principal (administrative) |
| Timetable generation | Team member's timetable module |

Any question that needs live structured data ("who is free on Tuesday period
3?") is out of scope for RAG and must be answered by an authorised
main-project API. The policy assistant only explains documented policy.

---

## 2. Architecture (hybrid: local knowledge, cloud generation)

| Stage | Where | Technology |
| ----- | ----- | ---------- |
| PDF text extraction | Local | `PyPDFLoader` (LangChain) with `pypdf` fallback |
| Chunking | Local | `RecursiveCharacterTextSplitter` (500 chars / 100 overlap) |
| Embeddings | Local | `sentence-transformers/all-MiniLM-L6-v2` (384-dim) |
| Vector storage | Local | ChromaDB, persistent, collection `faculty_college_policies` |
| Answer generation | Cloud | Google Gemini via the `google-genai` SDK |
| Serving | Local | FastAPI (`/policy/*`) |

No Ollama, no local LLM inference. Only the minimum retrieved passages are sent
to Gemini.

### How embeddings and similarity work (why this retrieves the right policy)

`all-MiniLM-L6-v2` is a bi-encoder: it maps a piece of text to a 384-dimensional
vector such that texts with similar *meaning* land close together, even when the
words differ. "How many casual leave days do I get?" and "Casual Leave
entitlement is 12 working days" end up near each other although they share
almost no vocabulary.

The pipeline stores one vector per chunk. A question is embedded with the same
model, producing a vector in the same space. Similarity is the cosine of the
angle between the two vectors:

```
similarity = (A . B) / (||A|| * ||B||)        range -1..1, higher = closer
```

Vectors are L2-normalised at embedding time, so cosine similarity reduces to a
dot product, and ChromaDB reports cosine **distance** (`1 - similarity`). The
retrieval stage converts distance back to similarity before applying
`RETRIEVAL_SCORE_THRESHOLD`, so a chunk is only passed to Gemini when it is
actually relevant.

This is *semantic* retrieval, not keyword search: it also matches paraphrases
and synonyms (leave / absence / vacation entitlement), which is what makes
natural-language policy questions work.

---

## 3. Folder structure

```
rag_policy_assistant/
├── app/
│   ├── __init__.py            package metadata and scope statement
│   └── config.py              typed settings (Phase 1)
│   # Phase 2+: ingestion.py, embeddings.py, vector_store.py, retrieval.py,
│   #           llm.py, rag_pipeline.py, schemas.py, routes.py, main.py
├── data/
│   ├── documents/             uploaded policy PDFs (git-ignored, runtime)
│   ├── sample_documents/      six synthetic policy PDFs + MANIFEST.json (committed)
│   ├── test_fixtures/
│   │   ├── invalid/           4 malformed PDFs for error-handling tests (committed)
│   │   └── versions/          v2 substitution policy for replacement tests (committed)
│   └── eval/
│       └── policy_questions.json   15-question retrieval evaluation bank (committed)
├── scripts/
│   ├── dummy_corpus.py        canonical text of the whole synthetic corpus
│   ├── generate_dummy_data.py writes corpus PDFs, fixtures, manifest, question bank
│   ├── verify_dummy_data.py   data acceptance check (9 structural + retrieval metrics)
│   ├── generate_sample_pdfs.py legacy generator for the original three PDFs
│   ├── verify_setup.py        environment / compatibility check
│   └── package_share.py       curated ZIP for handover
├── tests/
│   └── test_config.py
├── vector_db/                 ChromaDB persistence (git-ignored, runtime)
├── .env                       local secrets (git-ignored)
├── .env.example               configuration template
├── pytest.ini
├── requirements.txt
├── requirements-dev.txt
├── README.md
└── DEVELOPMENT_STATUS.md
```

---

## 4. Installation

Prerequisites: Python 3.11, network access for the first package install and
for the one-time embedding model download (~90 MB).

```bash
cd rag_policy_assistant

# 1. Virtual environment
python3.11 -m venv .venv
. .venv/bin/activate            # Windows: .venv\Scripts\activate

# 2. CPU-only PyTorch first (avoids a ~2 GB CUDA download)
pip install --index-url https://download.pytorch.org/whl/cpu torch

# 3. Dependencies
pip install -r requirements.txt
pip install -r requirements-dev.txt   # pytest + reportlab (sample PDFs)

# 4. Configuration
cp .env.example .env
# then edit .env and set GEMINI_API_KEY

# 5. Verify the environment
python scripts/verify_setup.py
pytest
```

Expected: `29/29 checks passed` and `15 passed`. If `GEMINI_API_KEY` is empty,
one check reports WARN and the exit code stays 0 - only `/policy/ask` depends on
Gemini.

### Bootstrap a fresh clone (teammates: read this)

The six synthetic policy PDFs, the malformed fixtures and the version fixture
are **committed**, so a clone needs no generation step. After step 4 above:

```bash
python scripts/verify_dummy_data.py          # expect: 9/9 checks passed, exit 0
pytest                                       # expect: all tests pass, exit 0
```

That is the whole bootstrap. `scripts/verify_dummy_data.py` validates the corpus
it finds on disk (hash, page count, character count, banner, footer, question-bank
expectations, chunking behaviour, and the four malformed fixtures), so a green
run means the data layer is intact.

Optional, only if you want to regenerate the corpus from source:

```bash
python scripts/generate_dummy_data.py --force   # rewrites PDFs, fixtures, manifest, question bank
python scripts/verify_dummy_data.py             # re-verify afterwards
```

Regeneration is deterministic, so the resulting PDFs and `MANIFEST.json` are
byte-stable for a given `scripts/dummy_corpus.py`.

If `verify_dummy_data.py` reports missing corpus files, the PDFs were deleted
locally (`data/sample_documents/*.pdf` is committed, but an old checkout made
before they were tracked will not have them). Fix it with the regeneration
command above - do not hand-create files in `data/`.

The retrieval metrics check needs the embedding model and is opt-in:

```bash
python scripts/verify_dummy_data.py --with-embeddings
```

It uses a temporary ChromaDB collection and writes nothing to `vector_db/`.

Get a Gemini key at <https://aistudio.google.com/app/apikey> and put it in
`.env`. Never commit `.env`; never paste the key into source, tests or logs.

Offline / no model download: `python scripts/verify_setup.py --skip-model`.
One live Gemini call: `python scripts/verify_setup.py --check-gemini` (uses
quota).

---

## 5. Configuration reference (`.env`)

| Variable | Default | Purpose |
| -------- | ------- | ------- |
| `GEMINI_API_KEY` | *(empty)* | Cloud generation credential. Empty is allowed; `/policy/ask` then fails explicitly. |
| `GEMINI_MODEL` | `gemini-2.0-flash` | Generation model. |
| `GEMINI_TIMEOUT_SECONDS` | `60` | Per-request timeout. |
| `GEMINI_MAX_RETRIES` | `2` | Retries for transient 5xx / rate-limit errors. |
| `EMBEDDING_MODEL_NAME` | `sentence-transformers/all-MiniLM-L6-v2` | Local embedding model. |
| `EMBEDDING_DIMENSION` | `384` | Startup sanity check; mismatch fails fast. |
| `EMBEDDING_DEVICE` | `cpu` | `cpu` keeps the module light. |
| `EMBEDDING_BATCH_SIZE` | `32` | Embedding batch size. |
| `CHROMA_COLLECTION_NAME` | `faculty_college_policies` | Required collection name. |
| `CHROMA_DISTANCE_METRIC` | `cosine` | Correct metric for normalised MiniLM vectors. |
| `VECTOR_DB_DIR` | `vector_db` | Persistent ChromaDB path. |
| `CHUNK_SIZE` | `500` | Characters per chunk. |
| `CHUNK_OVERLAP` | `100` | Overlap between chunks; must be < `CHUNK_SIZE`. |
| `RETRIEVAL_TOP_K` | `4` | Chunks retrieved per question. |
| `RETRIEVAL_SCORE_THRESHOLD` | `0.25` | Minimum similarity; below this a chunk is rejected, not passed to Gemini. |
| `DATA_DIR` / `UPLOAD_DIR` | `data` / `data/documents` | Storage locations. |
| `MAX_UPLOAD_MB` | `20` | Upload size limit. |
| `MAX_PDF_PAGES` | `500` | Per-document page cap. |
| `MIN_TEXT_CHARS_PER_PAGE` | `20` | Below this a page is treated as scanned (OCR required). |
| `MAX_CONTEXT_CHARS` | `6000` | Cap on retrieved text sent to Gemini. |
| `LOG_LEVEL` | `INFO` | Log verbosity. |
| `POLICY_API_KEY` | *(empty)* | Optional shared secret for `/policy/*` when mounted in the main backend. |

Relative paths resolve against the module root, not the current working
directory. Invalid combinations (for example `CHUNK_OVERLAP >= CHUNK_SIZE`)
are rejected at startup with a clear message.

---

## 6. Synthetic sample policies

`scripts/generate_dummy_data.py` writes six multi-page PDFs into
`data/sample_documents/`, plus `MANIFEST.json` (per-document sha256, page count,
extractable characters, version, department). Total: **6 documents, 20 pages,
28,374 extractable characters**.

| File | Document ID | Pages | Character area |
| ---- | ----------- | ----- | -------------- |
| `Faculty_Leave_Policy.pdf` | `SAMPLE-FLP-001` | 4 | Leave types and entitlements, application procedure, emergency leave, department restrictions |
| `Faculty_Workload_Policy.pdf` | `SAMPLE-FWP-001` | 3 | Workload computation, per-designation limits, excess workload approval |
| `Faculty_Substitution_Guidelines.pdf` | `SAMPLE-FSG-001` | 4 | When substitution is required, eligibility criteria, procedure, limits, department-specific rules |
| `Department_Guidelines_CSE.pdf` | `SAMPLE-DGL-CSE-001` | 3 | CSE department rules that refine the institutional policies above |
| `Academic_Regulations.pdf` | `SAMPLE-ACR-001` | 3 | Academic regulations relevant to faculty duties |
| `General_Institutional_Policies.pdf` | `SAMPLE-GIP-001` | 3 | General institutional policy |

Every page carries the banner
`SYNTHETIC SAMPLE POLICY - NOT AN OFFICIAL COLLEGE POLICY.`

The corpus is deliberately internally consistent across documents (for example
the CSE daily leave cap appears in both the leave policy and the department
guidelines), so cross-document questions have one correct answer rather than two
contradicting ones.

These are development fixtures, designed with real policy structure (numbered
clauses, numbers, department sections) so retrieval quality and citation
accuracy can be judged before official documents exist. When official PDFs are
approved by the institution, they are uploaded through the normal API and these
files are removed - no architectural change. Do **not** upload official college
documents to an external LLM API without institutional permission.

### Test fixtures and evaluation bank (all committed)

| Path | Purpose |
| ---- | ------- |
| `data/test_fixtures/invalid/not_a_pdf.pdf` | Wrong magic bytes; must be rejected by upload validation |
| `data/test_fixtures/invalid/truncated.pdf` | Truncated file; parser must fail cleanly |
| `data/test_fixtures/invalid/scanned_no_text.pdf` | Image-only pages; must be reported as OCR-required, never silently indexed as empty |
| `data/test_fixtures/invalid/no_pages.pdf` | Zero-page document; must be rejected |
| `data/test_fixtures/versions/Faculty_Substitution_Guidelines_v2.pdf` | Same document ID as `SAMPLE-FSG-001`, version 2.0, one rule revised (five substitution hours instead of six); used to prove replacement removes the stale rule |
| `data/eval/policy_questions.json` | 15 questions: 13 answerable with expected document, page and key phrase, plus 2 out-of-scope controls that must not be answered |

The out-of-scope controls matter: one of them scores *higher* cosine similarity
against the corpus than several genuinely answerable questions, which is why a
similarity threshold alone is not sufficient and the grounded-generation stage
must be able to refuse.

---

## 7. Security and privacy

1. Secrets live only in `.env`, which is git-ignored; `.env.example` documents
   the variables. API keys are never hardcoded, logged or returned by any
   endpoint (`Settings.public_summary()` reports only whether a key is
   configured).
2. Uploads are validated: extension check, `%PDF` magic-byte check, size limit
   (`MAX_UPLOAD_MB`), page cap (`MAX_PDF_PAGES`), and sanitised/stored
   filenames so a malicious `../` name cannot escape `UPLOAD_DIR`.
3. Internal server paths are never returned to clients; errors are mapped to
   meaningful HTTP status codes without stack traces.
4. Only the minimum retrieved passages (`MAX_CONTEXT_CHARS`) are sent to
   Gemini, and the prompt instructs the model to answer from that context only.
5. Document contents are not logged. Logs record identifiers, counts and
   timings.
6. `/policy/*` must be protected by authentication when mounted in the main
   backend (`POLICY_API_KEY` placeholder, replaced by the project's real auth).
7. ChromaDB and uploaded documents remain local; nothing is sent to a vector
   service.

---

## 8. Planned API (Phase 7)

| Method | Path | Purpose |
| ------ | ---- | ------- |
| POST | `/policy/documents/upload` | Validate, ingest and index one policy PDF |
| GET | `/policy/documents` | List indexed documents with metadata |
| DELETE | `/policy/documents/{document_id}` | Delete a document and all of its chunks |
| POST | `/policy/documents/{document_id}/reindex` | Re-chunk and re-embed a document |
| POST | `/policy/ask` | Ask a policy question, receive a cited answer |

Planned response shape for `/policy/ask`:

```json
{
  "answer": "According to the uploaded leave policy, ...",
  "sources": [
    { "document": "Faculty_Leave_Policy.pdf", "page": 3 }
  ]
}
```

Document management endpoints are local-only operations and work without a
Gemini key; `/policy/ask` requires one.

---

## 9. Testing

```bash
pytest                                   # full suite
pytest tests/test_config.py -v           # one module
python scripts/verify_setup.py           # environment / compatibility
```

Automated tests must run without network access, without a Gemini key and
without API charges: Gemini calls will be mocked. Test results reported in
`DEVELOPMENT_STATUS.md` are only those that were actually executed.

---

## 10. Shareable archive for review or handover

`scripts/package_share.py` builds a curated ZIP of the module. It is a
whitelist-plus-denylist packaging step, not a plain `zip -r`, because the module
directory contains artefacts that must never leave the machine.

```bash
python scripts/package_share.py --list-only   # dry run: shows exactly what ships
python scripts/package_share.py               # writes ../rag_policy_assistant_share.zip
```

Excluded on purpose:

| Excluded | Reason |
| -------- | ------ |
| `.venv/` | ~2 GB of local packages; rebuilt with `pip install -r requirements.txt` |
| `.env` and any `.env.*` except `.env.example` | local configuration and API key slot |
| `__pycache__/`, `*.pyc` | machine-specific bytecode |
| `.pytest_cache/` | local test cache |
| `vector_db/*` | local ChromaDB state; regenerable by ingestion |

Safety behaviour:

1. Every text file selected for the archive is scanned for Google key patterns
   (`AIza` + 35 chars) and for non-placeholder values of secret-like variables.
   If anything is found the archive is **not** written and the offending
   `file:line` is printed.
2. Symbolic links are refused rather than followed.
3. The finished archive is re-opened and `testzip()`-verified, and the build
   fails if `.env`, `.venv/` or `__pycache__` slipped in.
4. A `.sha256` sidecar is written next to the archive.
5. `HOW_TO_RUN.txt` is added at the archive root with setup steps, and a note
   that `GEMINI_API_KEY` is intentionally absent.

The archive contains source plus the synthetic corpus. It never contains a real
college policy document or a credential.

## 11. Development roadmap

| Phase | Content |
| ----- | ------- |
| 1 | Environment, structure, config, sample PDFs - **done** |
| 2 | Ingestion: extraction, page metadata, chunking, empty/scanned/corrupt handling |
| 3 | Embeddings and ChromaDB storage, safe delete/replace, duplicate prevention |
| 4 | Retrieval with configurable `top_k` and relevance filtering |
| 5 | Gemini grounded prompting, insufficient-context handling, citations |
| 6 | Full pipeline service (`ask_policy_question`) |
| 7 | FastAPI endpoints with validation and error mapping |
| 8 | Integration interfaces for the main backend, final docs and tests |
