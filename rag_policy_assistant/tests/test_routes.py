"""FastAPI endpoint tests for Phase 7 routes."""

from fastapi.testclient import TestClient

from app.embeddings import DeterministicHashEmbeddings
from app.llm import StubPolicyGenerator
from app.main import create_app
from app.rag_pipeline import PolicyRAGPipeline
from app.retrieval import PolicyRetriever
from app.vector_store import PolicyVectorStore
from tests.test_vector_store import _InMemoryClient


def _build_test_app(tmp_path):
    store = PolicyVectorStore(
        embedding_provider=DeterministicHashEmbeddings(dim=128),
        client=_InMemoryClient(),
    )
    store.upsert_document_chunks(
        document_id="DOC-WORKLOAD",
        chunks=[
            {
                "chunk_index": 0,
                "text": "Maximum teaching load for assistant professors is 16 hours per week.",
                "metadata": {"document_name": "Workload_Policy.pdf", "page": 2, "version": "1.0"},
            }
        ],
    )
    pipeline = PolicyRAGPipeline(
        retriever=PolicyRetriever(vector_store=store, top_k=4, score_threshold=0.05),
        generator=StubPolicyGenerator(
            canned_response="Maximum teaching load is 16 hours per week (Workload_Policy.pdf, Page 2)."
        ),
    )
    return create_app(pipeline=pipeline, upload_dir=tmp_path)


def test_health_list_ask_and_delete(tmp_path):
    app = _build_test_app(tmp_path)
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        docs = client.get("/policy/documents")
        assert docs.status_code == 200
        assert docs.json()["count"] == 1

        ask = client.post("/policy/ask", json={"question": "What is the maximum teaching load?"})
        assert ask.status_code == 200
        body = ask.json()
        assert body["grounded"] is True
        assert body["sources"][0]["document"] == "Workload_Policy.pdf"

        deleted = client.delete("/policy/documents/DOC-WORKLOAD")
        assert deleted.status_code == 200
        assert deleted.json()["chunks_removed"] == 1

        missing = client.delete("/policy/documents/DOC-WORKLOAD")
        assert missing.status_code == 404


def test_ask_validation_error_on_empty_question(tmp_path):
    app = _build_test_app(tmp_path)
    with TestClient(app) as client:
        resp = client.post("/policy/ask", json={"question": "   "})
        assert resp.status_code == 422
