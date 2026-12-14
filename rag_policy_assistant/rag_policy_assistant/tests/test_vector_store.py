"""Tests for Phase 3 PolicyVectorStore using an in-memory Chroma fake."""

from dataclasses import dataclass, field
from typing import Any

import pytest

from app.embeddings import DeterministicHashEmbeddings
from app.vector_store import POLICY_COLLECTION_NAME, PolicyVectorStore


@dataclass
class _InMemoryCollection:
    name: str
    metadata: dict[str, Any] = field(default_factory=dict)
    items: dict[str, dict[str, Any]] = field(default_factory=dict)

    def upsert(self, ids, documents, embeddings, metadatas):
        for cid, doc, emb, meta in zip(ids, documents, embeddings, metadatas):
            self.items[cid] = {
                "id": cid,
                "document": doc,
                "embedding": emb,
                "metadata": dict(meta),
            }

    def get(self, where=None, include=None):
        rows = list(self.items.values())
        if where:
            for k, v in where.items():
                rows = [r for r in rows if r["metadata"].get(k) == v]
        return {
            "ids": [r["id"] for r in rows],
            "documents": [r["document"] for r in rows],
            "metadatas": [dict(r["metadata"]) for r in rows],
        }

    def delete(self, ids):
        for cid in ids:
            self.items.pop(cid, None)

    def count(self):
        return len(self.items)

    def query(self, query_embeddings, n_results=4, where=None, include=None):
        q = query_embeddings[0]
        rows = list(self.items.values())
        if where:
            for k, v in where.items():
                rows = [r for r in rows if r["metadata"].get(k) == v]

        scored = []
        for r in rows:
            sim = sum(a * b for a, b in zip(q, r["embedding"]))
            dist = max(0.0, min(2.0, 1.0 - sim))
            scored.append((dist, r))

        scored.sort(key=lambda pair: pair[0])
        top = scored[:n_results]
        return {
            "ids": [[r["id"] for _, r in top]],
            "documents": [[r["document"] for _, r in top]],
            "metadatas": [[dict(r["metadata"]) for _, r in top]],
            "distances": [[d for d, _ in top]],
        }


class _InMemoryClient:
    def __init__(self):
        self.cols: dict[str, _InMemoryCollection] = {}

    def get_or_create_collection(self, name: str, metadata=None):
        if name not in self.cols:
            self.cols[name] = _InMemoryCollection(name=name, metadata=metadata or {})
        return self.cols[name]


def test_upsert_replace_list_and_delete():
    client = _InMemoryClient()
    store = PolicyVectorStore(
        embedding_provider=DeterministicHashEmbeddings(dim=128),
        client=client,
    )
    assert store.collection_name == POLICY_COLLECTION_NAME

    store.upsert_document_chunks(
        document_id="DOC-LEAVE",
        chunks=[
            {
                "chunk_index": 0,
                "text": "Casual leave v1 allows 8 days per academic year.",
                "metadata": {"document_name": "Leave_Policy.pdf", "page": 1, "version": "1.0"},
            }
        ],
    )
    store.upsert_document_chunks(
        document_id="DOC-WORKLOAD",
        chunks=[
            {
                "chunk_index": 0,
                "text": "Maximum teaching load is 16 hours per week.",
                "metadata": {"document_name": "Workload_Policy.pdf", "page": 2, "version": "1.0"},
            }
        ],
    )
    assert store.chunk_count() == 2

    # Replacing DOC-LEAVE must not remove DOC-WORKLOAD
    store.upsert_document_chunks(
        document_id="DOC-LEAVE",
        chunks=[
            {
                "chunk_index": 0,
                "text": "Casual leave v2 allows 10 days per academic year.",
                "metadata": {"document_name": "Leave_Policy.pdf", "page": 1, "version": "2.0"},
            }
        ],
        replace_existing=True,
    )
    assert store.chunk_count() == 2
    docs = {d["document_id"]: d for d in store.list_documents()}
    assert docs["DOC-LEAVE"]["version"] == "2.0"

    hits = store.search("casual leave days per year", top_k=2)
    assert len(hits) == 2
    assert 0.0 <= hits[0]["score"] <= 1.0

    removed = store.delete_document("DOC-LEAVE")
    assert removed == 1
    assert store.chunk_count() == 1


def test_empty_or_invalid_inputs():
    store = PolicyVectorStore(
        embedding_provider=DeterministicHashEmbeddings(dim=64),
        client=_InMemoryClient(),
    )
    assert store.search("", top_k=4) == []
    assert store.search("leave policy", top_k=0) == []
    with pytest.raises(ValueError):
        store.delete_document("   ")
