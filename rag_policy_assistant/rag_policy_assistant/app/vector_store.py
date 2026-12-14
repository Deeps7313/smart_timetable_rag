"""Persistent ChromaDB vector store for college policy documents (Phase 3)."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from typing import Any

from app.embeddings import EmbeddingProvider


POLICY_COLLECTION_NAME = "faculty_college_policies"


def build_chunk_id(document_id: str, chunk_index: int, version: str | None = None) -> str:
    """Create a deterministic ID so re-ingesting a document or version upserts cleanly."""
    payload = f"{document_id}::v={version or 'unversioned'}::idx={chunk_index}"
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    return f"{document_id}:{chunk_index}:{digest}"


def _clean_metadata(meta: dict[str, Any] | None) -> dict[str, str | int | float | bool]:
    """Ensure metadata values match ChromaDB's allowed scalar types."""
    cleaned: dict[str, str | int | float | bool] = {}
    if not meta:
        return cleaned
    for key, val in meta.items():
        if val is None:
            continue
        if isinstance(val, (str, int, float, bool)):
            cleaned[key] = val
        else:
            cleaned[key] = str(val)
    return cleaned


@dataclass
class PolicyVectorStore:
    """ChromaDB wrapper for storing, updating, querying, and deleting policy chunks."""

    embedding_provider: EmbeddingProvider
    persist_directory: str = "./vector_db"
    collection_name: str = POLICY_COLLECTION_NAME
    client: Any = None
    collection: Any = None

    def __post_init__(self) -> None:
        if len(self.collection_name) < 3:
            raise ValueError("ChromaDB collection_name must be at least 3 characters.")

        if self.client is None:
            os.makedirs(self.persist_directory, exist_ok=True)
            try:
                import chromadb
            except ImportError as exc:
                raise RuntimeError("chromadb is required for PolicyVectorStore.") from exc
            try:
                self.client = chromadb.PersistentClient(path=self.persist_directory)
            except Exception as exc:
                raise RuntimeError(f"Failed to open ChromaDB at '{self.persist_directory}': {exc}") from exc

        if self.collection is None:
            try:
                self.collection = self.client.get_or_create_collection(
                    name=self.collection_name,
                    metadata={"hnsw:space": "cosine"},
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to get or create ChromaDB collection '{self.collection_name}': {exc}"
                ) from exc

    def delete_document(self, document_id: str) -> int:
        """Delete chunks belonging to a single document_id without touching other docs."""
        if not document_id or not document_id.strip():
            raise ValueError("document_id must be a non-empty string.")
        existing = self.collection.get(where={"document_id": document_id}, include=[])
        ids = existing.get("ids") or []
        if ids:
            self.collection.delete(ids=ids)
        return len(ids)

    def upsert_document_chunks(
        self,
        document_id: str,
        chunks: list[dict[str, Any]],
        replace_existing: bool = True,
    ) -> int:
        """Store or replace chunks for `document_id` without wiping the entire collection."""
        if not document_id or not document_id.strip():
            raise ValueError("document_id must be a non-empty string.")

        if replace_existing:
            self.delete_document(document_id)

        if not chunks:
            return 0

        ids: list[str] = []
        texts: list[str] = []
        metadatas: list[dict[str, str | int | float | bool]] = []

        for idx, chunk in enumerate(chunks):
            text = (chunk.get("text") or chunk.get("page_content") or "").strip()
            if not text:
                continue
            chunk_idx = int(chunk.get("chunk_index", idx))
            meta = dict(chunk.get("metadata") or {})
            meta["document_id"] = document_id
            meta["chunk_index"] = chunk_idx
            if "page" in chunk and "page" not in meta:
                meta["page"] = chunk["page"]

            version = meta.get("version")
            chunk_id = chunk.get("id") or build_chunk_id(document_id, chunk_idx, version)

            ids.append(str(chunk_id))
            texts.append(text)
            metadatas.append(_clean_metadata(meta))

        if not texts:
            return 0

        vectors = self.embedding_provider.embed_documents(texts)
        self.collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=vectors,
            metadatas=metadatas,
        )
        return len(texts)

    def search(
        self,
        query: str,
        top_k: int = 4,
        where: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Run semantic search and return chunks with similarity scores in [0.0, 1.0]."""
        if not query or not query.strip() or top_k <= 0:
            return []

        total = int(self.collection.count())
        if total == 0:
            return []

        query_vec = self.embedding_provider.embed_query(query)
        kwargs: dict[str, Any] = {
            "query_embeddings": [query_vec],
            "n_results": min(top_k, total),
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        res = self.collection.query(**kwargs)
        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]

        results: list[dict[str, Any]] = []
        for cid, doc, meta, dist in zip(ids, docs, metas, dists):
            d_val = float(dist) if dist is not None else 1.0
            similarity = max(0.0, min(1.0, 1.0 - d_val))
            results.append(
                {
                    "id": cid,
                    "text": doc or "",
                    "metadata": dict(meta or {}),
                    "distance": d_val,
                    "score": similarity,
                }
            )
        return results

    def list_documents(self) -> list[dict[str, Any]]:
        """Return metadata summary per indexed document_id."""
        data = self.collection.get(include=["metadatas"])
        metas = data.get("metadatas") or []
        by_doc: dict[str, dict[str, Any]] = {}

        for meta in metas:
            if not meta:
                continue
            doc_id = str(meta.get("document_id") or "unknown")
            rec = by_doc.setdefault(
                doc_id,
                {
                    "document_id": doc_id,
                    "document_name": meta.get("document_name") or meta.get("title") or doc_id,
                    "version": meta.get("version"),
                    "department": meta.get("department"),
                    "chunk_count": 0,
                },
            )
            rec["chunk_count"] += 1
            for field_name in ("document_name", "title", "version", "department"):
                if meta.get(field_name) is not None:
                    if field_name == "title" and not rec.get("document_name"):
                        rec["document_name"] = meta[field_name]
                    elif field_name != "title":
                        rec[field_name] = meta[field_name]

        return sorted(by_doc.values(), key=lambda item: item["document_id"])

    def chunk_count(self) -> int:
        """Total number of chunks currently stored in the collection."""
        return int(self.collection.count())
