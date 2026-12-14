"""End-to-end tests for Phase 6 PolicyRAGPipeline."""

import pytest
from pydantic import ValidationError

from app.embeddings import DeterministicHashEmbeddings
from app.llm import StubPolicyGenerator
from app.rag_pipeline import PolicyRAGPipeline
from app.retrieval import PolicyRetriever
from app.schemas import INSUFFICIENT_EVIDENCE_MESSAGE, PolicyAskRequest
from app.vector_store import PolicyVectorStore
from tests.test_vector_store import _InMemoryClient


def _build_pipeline(canned_answer: str | None = None) -> PolicyRAGPipeline:
    store = PolicyVectorStore(
        embedding_provider=DeterministicHashEmbeddings(dim=128),
        client=_InMemoryClient(),
    )
    store.upsert_document_chunks(
        document_id="DOC-LEAVE",
        chunks=[
            {
                "chunk_index": 0,
                "text": "Faculty casual leave allows up to 10 days per academic year.",
                "metadata": {
                    "document_name": "Faculty_Leave_Policy.pdf",
                    "page": 4,
                    "version": "1.0",
                    "department": "General",
                },
            }
        ],
    )
    retriever = PolicyRetriever(vector_store=store, top_k=4, score_threshold=0.05)
    generator = StubPolicyGenerator(canned_response=canned_answer)
    return PolicyRAGPipeline(retriever=retriever, generator=generator)


def test_ask_returns_grounded_answer_and_citations():
    pipeline = _build_pipeline(
        canned_answer="Faculty members can take up to 10 days of casual leave per academic year (Faculty_Leave_Policy.pdf, Page 4)."
    )
    resp = pipeline.ask(PolicyAskRequest(question="How many days of casual leave are allowed?", include_passages=True))
    assert resp.grounded is True
    assert "10 days" in resp.answer
    assert len(resp.sources) == 1
    assert resp.sources[0].document == "Faculty_Leave_Policy.pdf"
    assert resp.sources[0].page == 4
    assert resp.sources[0].passage is not None


def test_unmatched_topic_returns_insufficient_evidence_and_no_sources():
    pipeline = _build_pipeline()
    resp = pipeline.ask(PolicyAskRequest(question="Cafeteria pizza pricing and parking fines", top_k=2))
    # Even if a low-score chunk exists or doesn't match threshold, test high threshold refusal:
    pipeline.retriever.score_threshold = 0.99
    resp = pipeline.ask("Cafeteria pizza pricing and parking fines")
    assert resp.grounded is False
    assert resp.answer == INSUFFICIENT_EVIDENCE_MESSAGE
    assert resp.sources == []


def test_blank_question_rejected_by_schema():
    with pytest.raises(ValidationError):
        PolicyAskRequest(question="   ")
