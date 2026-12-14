"""Unit tests for embedding providers."""

import math
import pytest

from app.embeddings import DeterministicHashEmbeddings, build_embedding_provider


def test_embedding_dimension_and_normalization():
    provider = DeterministicHashEmbeddings(dim=384)
    assert provider.dimension == 384

    vecs = provider.embed_documents([
        "Faculty casual leave policy and approval steps.",
        "Substitution rules for scheduled classes.",
    ])
    assert len(vecs) == 2
    for v in vecs:
        assert len(v) == 384
        norm = math.sqrt(sum(x * x for x in v))
        assert norm == pytest.approx(1.0, abs=1e-5)


def test_similarity_ranking():
    provider = DeterministicHashEmbeddings(dim=384)
    q = provider.embed_query("maximum teaching workload hours per week")
    rel = provider.embed_documents(["Maximum teaching workload hours per week for faculty"])[0]
    unrel = provider.embed_documents(["Cafeteria menu and dining hall timings"])[0]

    assert sum(a * b for a, b in zip(q, rel)) > sum(a * b for a, b in zip(q, unrel))


def test_empty_inputs():
    provider = DeterministicHashEmbeddings(dim=64)
    assert provider.embed_documents([]) == []
    assert len(provider.embed_query("")) == 64


def test_factory_hash_provider():
    provider = build_embedding_provider(provider="hash", dimension=128)
    assert provider.dimension == 128
