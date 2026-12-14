"""Sentence Transformer embedding wrapper for rag_policy_assistant (Phase 3)."""

from __future__ import annotations

import hashlib
import math
import os
import re
from dataclasses import dataclass
from typing import Protocol, runtime_checkable


DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_EMBEDDING_DIM = 384


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Protocol for embedding models producing dense float vectors."""

    @property
    def dimension(self) -> int:
        """Return embedding vector dimension."""
        ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of document chunks."""
        ...

    def embed_query(self, query: str) -> list[float]:
        """Embed a single search query."""
        ...


def _normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm <= 0.0:
        return vec
    return [x / norm for x in vec]


@dataclass
class DeterministicHashEmbeddings:
    """Offline fallback/test embedding provider using hashed tokens and bigrams."""

    dim: int = DEFAULT_EMBEDDING_DIM
    model_name: str = "deterministic-hash-v1"

    def __post_init__(self) -> None:
        if self.dim <= 0:
            raise ValueError("Embedding dimension must be positive.")

    @property
    def dimension(self) -> int:
        return self.dim

    def _encode(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = re.findall(r"[a-z0-9_]+", (text or "").lower())
        if not tokens:
            return vec

        for idx, tok in enumerate(tokens):
            digest = hashlib.sha256(f"tok:{tok}".encode("utf-8")).digest()
            slot = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[slot] += sign * (1.0 + 0.05 / (1 + (idx % 5)))

        for i in range(len(tokens) - 1):
            bigram = f"{tokens[i]}_{tokens[i + 1]}"
            digest = hashlib.sha256(f"bi:{bigram}".encode("utf-8")).digest()
            slot = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[slot] += 0.5 * sign

        return _normalize(vec)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return [self._encode(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._encode(query)


class SentenceTransformerEmbeddings:
    """Local SentenceTransformer wrapper for policy chunks and queries."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        device: str | None = None,
        batch_size: int = 32,
        normalize_embeddings: bool = True,
    ) -> None:
        self.model_name = model_name
        self.device = device or os.getenv("EMBEDDING_DEVICE", "cpu")
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings
        self._model = None
        self._dim: int | None = None

    def _get_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(
                    "Failed to load sentence-transformers. Install sentence-transformers to use local embeddings."
                ) from exc
            try:
                self._model = SentenceTransformer(self.model_name, device=self.device)
                model_dim = self._model.get_sentence_embedding_dimension()
                self._dim = int(model_dim) if model_dim is not None else DEFAULT_EMBEDDING_DIM
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to initialize embedding model '{self.model_name}': {exc}"
                ) from exc
        return self._model

    @property
    def dimension(self) -> int:
        if self._dim is None:
            self._get_model()
        return self._dim or DEFAULT_EMBEDDING_DIM

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_model()
        prepared = [t if (t and t.strip()) else " " for t in texts]
        vectors = model.encode(
            prepared,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [row.tolist() for row in vectors]

    def embed_query(self, query: str) -> list[float]:
        prepared = query if (query and query.strip()) else " "
        return self.embed_documents([prepared])[0]


def build_embedding_provider(
    provider: str | None = None,
    model_name: str | None = None,
    dimension: int = DEFAULT_EMBEDDING_DIM,
) -> EmbeddingProvider:
    """Build an embedding provider from arguments or environment variables."""
    mode = (provider or os.getenv("EMBEDDING_PROVIDER", "sentence_transformer")).strip().lower()
    if mode in {"hash", "deterministic", "fake", "mock"}:
        return DeterministicHashEmbeddings(dim=dimension)
    return SentenceTransformerEmbeddings(
        model_name=model_name or os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    )
