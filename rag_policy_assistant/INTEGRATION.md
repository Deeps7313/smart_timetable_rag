# Integration guide for the main project

Audience: the teammates building the **Smart College Timetable Generator and
Faculty Substitution Management System** who will mount this module inside the
main FastAPI backend.

Read this together with `README.md` (setup) and `DEVELOPMENT_STATUS.md` (live
phase tracker). This document is the *contract*: what you may call, what you
may not, and which parts already exist.

---

## 1. Honest status: what you can consume today

| Area | File | Status |
| ---- | ---- | ------ |
| Configuration layer | `app/config.py` | **Implemented and tested** (15 tests) |
| Synthetic corpus + fixtures + eval bank | `data/` | **Committed and verified** |
| Acceptance tooling | `scripts/verify_dummy_data.py` | **Implemented** (9 checks) |
| PDF ingestion | `app/ingestion.py` | Not yet written (Phase 2) |
| Embeddings | `app/embeddings.py` | Not yet written (Phase 3) |
| Vector store | `app/vector_store.py` | Not yet written (Phase 3) |
| Retrieval | `app/retrieval.py` | Not yet written (Phase 4) |
| Gemini generation | `app/llm.py` | Not yet written (Phase 5) |
| Pipeline service | `app/rag_pipeline.py` | Not yet written (Phase 6) |
| HTTP routes + schemas | `app/routes.py`, `app/schemas.py`, `app/main.py` | Not yet written (Phase 7) |

**Consequence, stated plainly:** there are no working `/policy/*` endpoints in
this commit. Section 5 below is the interface we are committing to, so you can
write your call sites now, but you cannot exercise them yet. Do not stub a fake
policy answer in the main backend in the meantime: a wrong policy answer shown
to an administrator is worse than an unavailable feature.

What you *can* do today is in section 3.

---

## 2. The responsibility boundary (non-negotiable)

This module answers **"what do the documents say?"**. It never answers
**"what should we do?"**.

| Concern | Owner | This module's role |
| ------- | ----- | ------------------ |
| Faculty, subject, timetable records | PostgreSQL | none |
| Faculty availability, leave records | PostgreSQL | none |
| Substitution assignments | PostgreSQL | none |
| Policy text, semantic search | ChromaDB (this module) | owner |
| Explaining a documented rule | RAG + Gemini | owner |
| Leave **approval** | Rule engine | explain the rule only |
| Substitute **assignment** | Rule engine | explain eligibility rules only |
| Live availability check | Rule engine + PostgreSQL | none |
| Official workload arithmetic | Rule engine | explain the formula only |

Gemini output is **never** authoritative. It is a natural-language rendering of
retrieved passages. Every answer must be traceable to a document and page
number, and the caller must keep those citations visible to the user.

### Routing rules for your question box

| User question | Where it goes |
| ------------- | ------------- |
| "What is the faculty leave procedure?" | RAG |
| "How many casual leave days are allowed?" | RAG |
| "What are the rules for substitution?" | RAG |
| "What is the maximum teaching workload?" | RAG |
| "Who can substitute for Prof. A on Tuesday, period 3?" | **Rule engine** (live data) |
| "Is Prof. B free on Friday?" | **Rule engine** (live data) |
| "Approve my leave application" | **Rule engine / workflow**, never RAG |
| "What is Prof. C's current workload this semester?" | **Rule engine** |

A simple classifier is enough: if the question needs a *decision* or a *live
record*, route it away from RAG. If it needs a *documented rule*, route it here.

---

## 3. What you can integrate today

### 3.1 Reuse the configuration layer instead of re-inventing it

```python
from rag_policy_assistant.app.config import get_settings

settings = get_settings()
settings.chroma_collection_name      # "faculty_college_policies"
settings.embedding_model_name        # "sentence-transformers/all-MiniLM-L6-v2"
settings.retrieval_top_k             # 4
settings.has_gemini_key              # bool, never the key itself
settings.public_summary()            # log-safe dict, no secrets
```

Notes that matter for a shared backend:

- Values are env-driven; nothing operational is hardcoded.
- Relative paths resolve against the **module root**, not your CWD, so importing
  from the main app with a different working directory still works.
- The module reads its own `.env` at `rag_policy_assistant/.env`. If the main
  backend also uses `.env`, keep one file for the whole deployment or set real
  environment variables; do not maintain two divergent copies of
  `GEMINI_API_KEY`.
- `public_summary()` is the only safe thing to log. Do not log
  `settings.gemini_api_key`.

**Env var names are unprefixed** (`GEMINI_MODEL`, `CHUNK_SIZE`, `RETRIEVAL_TOP_K`,
...). If the main project already uses any of these names for a different
purpose, rename yours or ask me to add a prefix before Phase 2. `extra="ignore"`
means an accidental collision fails silently, which is the dangerous case.

### 3.2 Use the synthetic corpus as your test data

Everything in `data/` is synthetic and banner-marked
`SYNTHETIC SAMPLE POLICY - NOT AN OFFICIAL COLLEGE POLICY.` It is safe to push,
safe to send to Gemini, and safe to show in a demo. Never place real college
policy PDFs in this repository.

### 3.3 Use the verifier as a pre-merge gate

```bash
cd rag_policy_assistant
python scripts/verify_dummy_data.py     # 9 structural checks, no model, no key
pytest                                  # config tests, no network
```

Both pass on a fresh clone of the current commit. Wire this into CI before you
merge: it catches a corrupted or swapped corpus immediately.

---

## 4. Isolation rules for the shared backend

1. **ChromaDB is single-writer.** A persistent local Chroma store must not be
   opened by multiple `uvicorn` workers or by two processes at once. Run the
   API with one worker, or point `VECTOR_DB_DIR` at a store owned by one
   ingestion process. Do not run `uvicorn --workers 4` against a shared
   `vector_db/` directory.
2. **Never commit `vector_db/`.** It is ignored. It holds embeddings and chunk
   text and is regenerable by re-indexing.
3. **Ingestion is not a hot path.** Upload/re-index are admin operations and may
   take seconds. Do not call them inside a request that also needs to answer a
   question.
4. **Do not delete the collection on startup.** Outdated versions are replaced
   per document id, not by dropping the collection. A blanket reset would make
   every concurrent question silently unanswerable.
5. **Keep the module separable.** Import it; do not copy its files into the main
   backend. When the module directory is renamed or nested (for example
   `services/policy_rag`), only the import path changes. The config layer and
   tests already tolerate this.

---

## 5. The interface we commit to (Phases 6-7)

These signatures are the contract. They will be implemented as written; ask
before assuming anything beyond them.

### 5.1 Service layer (for internal calls, no HTTP)

```python
from app.rag_pipeline import PolicyAssistant

assistant = PolicyAssistant(settings)

# Ingest / manage documents
result = assistant.ingest_pdf(
    path="/tmp/Faculty_Leave_Policy.pdf",   # already validated by your layer
    document_id="LEAVE-001",
    document_version="1.0",
    department=None,                        # or "CSE"
)
# -> IngestionResult(document_id, chunks_indexed, pages, replaced_existing, warnings)

assistant.list_documents()        # -> list[DocumentInfo]
assistant.delete_document("LEAVE-001")
assistant.reindex_document("LEAVE-001")

# Ask a question
answer = assistant.ask("What is the faculty leave procedure?")
# -> PolicyAnswer(
#        answer=str,
#        sources=[Source(document="Faculty_Leave_Policy.pdf", page=4)],
#        evidence=[RetrievedChunk(text=..., score=..., document=..., page=...)],
#        grounded=bool,          # False when evidence was insufficient
#        status=str              # "answered" | "insufficient_evidence"
#    )
```

Rules the service guarantees:

- Empty or whitespace-only question raises a validation error, never returns an
  empty answer.
- Missing Gemini key raises an explicit configuration error. It does **not**
  fall back to returning raw chunks as if they were an answer.
- If retrieval finds nothing above threshold, `grounded=False` and the answer is
  exactly:
  `I could not find sufficient information about this in the uploaded college policy documents.`
- Every `Source` comes from stored metadata. Page numbers are never inferred.
- `asked` questions and answers are not used as evidence for later questions.
  Conversation history, if added later, stays outside the retrieval corpus.

### 5.2 HTTP layer

Mounted under `/policy`:

| Method | Path | Success | Failure codes |
| ------ | ---- | ------- | ------------- |
| POST | `/policy/documents/upload` | 201 | 400 invalid PDF, 409 duplicate with different content, 413 too large, 415 not a PDF |
| GET | `/policy/documents` | 200 | 500 vector store error |
| DELETE | `/policy/documents/{id}` | 200 | 404 unknown id, 500 store error |
| POST | `/policy/documents/{id}/reindex` | 200 | 404 unknown id, 500 store error |
| POST | `/policy/ask` | 200 | 400 empty question, 422 schema, 503 Gemini unavailable or key missing |

Response shape for `/policy/ask`:

```json
{
  "answer": "Faculty members submit leave requests through the documented institutional procedure.",
  "sources": [{ "document": "Faculty_Leave_Policy.pdf", "page": 4 }],
  "evidence": [{ "document": "Faculty_Leave_Policy.pdf", "page": 4, "score": 0.62, "text": "..." }],
  "grounded": true,
  "status": "answered"
}
```

`503` for a missing key is deliberate: it is an operator problem, not a client
problem, and the client must not be told the policy answer failed for its own
request. Errors never include stack traces, filesystem paths or the key.

### 5.3 Mounting into the main app

```python
# main.py of the main project
from rag_policy_assistant.app.routes import router as policy_router

app.include_router(policy_router, prefix="/policy", tags=["policy"])
```

Authentication belongs to the main project. Set `POLICY_API_KEY` to protect the
routes while the module is developed standalone; when mounted, put these paths
behind your existing admin/faculty auth and leave `POLICY_API_KEY` empty so you
do not maintain two auth schemes. Upload, delete and re-index must be
admin-only. `/policy/ask` may be open to authenticated faculty.

---

## 6. Data and versioning rules you will rely on

- A document's identity is `document_id`, not its filename. Re-uploading the
  same `document_id` with the same content is a no-op (no duplicate chunks).
- Re-uploading the same `document_id` with different content **replaces** its
  chunks. That is how an outdated policy version is retired without dropping
  the collection.
- Store `document_version` and optional `department` with every chunk so an
  answer can distinguish general rules from department-specific ones.
- Deleting a document removes all of its chunks and its metadata, and nothing
  else.

---

## 7. What to send to Gemini (privacy)

Only the retrieved passages (bounded by `MAX_CONTEXT_CHARS`, default 6000) plus
the question are sent. Never the whole corpus, never PostgreSQL records, never
faculty personal data. If your institution requires approval before sending any
policy text to a third-party API, get that approval before pointing this module
at real documents, and use the synthetic corpus until then.

---

## 8. Integration checklist

Today:

- [ ] Clone this repository, create a venv, install CPU torch then
      `requirements.txt` (see `README.md` section 4).
- [ ] `python scripts/verify_dummy_data.py` -> 9/9 and `pytest` -> 15 passed.
- [ ] Decide the question-routing rule with your team (section 2 table).
- [ ] Confirm there is no env var name collision (section 3.1).
- [ ] Decide who stores the Gemini key and how it reaches the deployment.

Per phase, when I deliver:

- [ ] Phase 2-3: run ingestion against the synthetic corpus, check
      `list_documents()` metadata and `vector_db/` size.
- [ ] Phase 4: assert an unrelated question returns no confident evidence.
- [ ] Phase 5-6: verify `grounded=False` path and that citations match the PDFs.
- [ ] Phase 7: mount the router, put admin-only auth on the management routes,
      and confirm no secret appears in logs or error bodies.

---

## 9. Open questions I need from you

1. Will you import this as a package (recommended) or vendor the files?
2. Do we need an env var prefix (`RAG_`) to avoid collisions in the shared
   deployment?
3. Should `/policy/ask` be reachable by students, faculty only, or admin only?
4. Who owns the Gemini API key and its billing/quota limits?
5. Is a per-answer audit log required (question, sources, timestamp, user) for
   institutional accountability? That affects the schema in Phase 7.
