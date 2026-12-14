"""Tests for Phase 4 PolicyRetriever."""

from app.embeddings import DeterministicHashEmbeddings
from app.retrieval import PolicyRetriever
from app.vector_store import PolicyVectorStore
from tests.test_vector_store import _InMemoryClient


def _make_retriever() -> PolicyRetriever:
    store = PolicyVectorStore(
        embedding_provider=DeterministicHashEmbeddings(dim=128),
        client=_InMemoryClient(),
    )
    store.upsert_document_chunks(
        document_id="DOC-SUB",
        chunks=[
            {
                "chunk_index": 0,
                "text": "Substitution requests must be logged before the scheduled lecture.",
                "metadata": {"document_name": "Substitution_Guidelines.pdf", "page": 3, "version": "1.0"},
            },
            {
                "chunk_index": 1,
                "text": "Substitution requests must be logged before the scheduled lecture.",
                "metadata": {"document_name": "Substitution_Guidelines.pdf", "page": 3, "version": "1.0"},
            },
            {
                "chunk_index": 2,
                "text": "Departmental seminars are held every second Friday.",
                "metadata": {"document_name": "Dept_Guidelines.pdf", "page": 1, "version": "1.0"},
            },
        ],
    )
    return PolicyRetriever(vector_store=store, top_k=4, score_threshold=0.05)


def test_top_k_filtering_deduplication_and_metadata():
    retriever = _make_retriever()
    out = retriever.retrieve("substitution requests before scheduled lecture")
    assert len(out.chunks) >= 1
    texts = [c.text for c in out.chunks]
    assert len(texts) == len(set(texts))
    assert out.chunks[0].document_name == "Substitution_Guidelines.pdf"
    assert out.chunks[0].page == 3
    assert "Substitution_Guidelines.pdf" in out.context


def test_high_threshold_filters_out_low_score_chunks():
    retriever = _make_retriever()
    out = retriever.retrieve("completely unrelated topic xyz", score_threshold=0.99)
    assert out.chunks == []
    assert out.low_confidence is True
    assert out.context == ""


def test_empty_question_returns_low_confidence():
    retriever = _make_retriever()
    out = retriever.retrieve("")
    assert out.chunks == []
    assert out.low_confidence is True
