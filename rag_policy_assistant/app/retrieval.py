"""Semantic retrieval, filtering, deduplication, and context builder (Phase 4)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.vector_store import PolicyVectorStore


@dataclass
class RetrievedPolicyChunk:
    """Retrieved policy chunk with provenance and similarity score."""

    chunk_id: str
    text: str
    score: float
    document_id: str
    document_name: str
    page: int | None
    version: str | None
    department: str | None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PolicyRetrievalOutput:
    """Result returned by PolicyRetriever.retrieve."""

    query: str
    chunks: list[RetrievedPolicyChunk]
    low_confidence: bool
    context: str


@dataclass
class PolicyRetriever:
    """Retrieves top-k policy chunks with relevance filtering and deduplication."""

    vector_store: PolicyVectorStore
    top_k: int = 4
    score_threshold: float = 0.25
    low_confidence_threshold: float = 0.35
    max_context_chars: int = 6000

    def retrieve(
        self,
        question: str,
        top_k: int | None = None,
        score_threshold: float | None = None,
        document_id: str | None = None,
        department: str | None = None,
    ) -> PolicyRetrievalOutput:
        cleaned = (question or "").strip()
        if not cleaned:
            return PolicyRetrievalOutput(
                query=question or "",
                chunks=[],
                low_confidence=True,
                context="",
            )

        k = top_k if top_k is not None else self.top_k
        min_score = score_threshold if score_threshold is not None else self.score_threshold

        where_filter: dict[str, Any] | None = None
        if document_id and department:
            where_filter = {"$and": [{"document_id": document_id}, {"department": department}]}
        elif document_id:
            where_filter = {"document_id": document_id}
        elif department:
            where_filter = {"department": department}

        raw_hits = self.vector_store.search(
            query=cleaned,
            top_k=max(k * 2, k),
            where=where_filter,
        )

        chosen: list[RetrievedPolicyChunk] = []
        seen_normalized_texts: set[str] = set()
        chars_used = 0

        for hit in raw_hits:
            score = float(hit.get("score", 0.0))
            text = (hit.get("text") or "").strip()
            if not text or score < min_score:
                continue

            norm_key = " ".join(text.lower().split())
            if norm_key in seen_normalized_texts:
                continue
            seen_normalized_texts.add(norm_key)

            meta = dict(hit.get("metadata") or {})
            doc_id = str(meta.get("document_id") or "unknown_document")
            doc_name = str(meta.get("document_name") or meta.get("title") or doc_id)
            raw_page = meta.get("page")
            page_num = int(raw_page) if isinstance(raw_page, (int, float)) else None
            version = str(meta["version"]) if meta.get("version") is not None else None
            dept = str(meta["department"]) if meta.get("department") is not None else None

            item = RetrievedPolicyChunk(
                chunk_id=str(hit.get("id") or f"{doc_id}:{len(chosen)}"),
                text=text,
                score=score,
                document_id=doc_id,
                document_name=doc_name,
                page=page_num,
                version=version,
                department=dept,
                metadata=meta,
            )

            block_len = len(text) + 80
            if chosen and (chars_used + block_len) > self.max_context_chars:
                break

            chosen.append(item)
            chars_used += block_len
            if len(chosen) >= k:
                break

        best_score = max((c.score for c in chosen), default=0.0)
        low_confidence = (len(chosen) == 0) or (best_score < self.low_confidence_threshold)

        return PolicyRetrievalOutput(
            query=cleaned,
            chunks=chosen,
            low_confidence=low_confidence,
            context=self._build_context(chosen),
        )

    @staticmethod
    def _build_context(chunks: list[RetrievedPolicyChunk]) -> str:
        if not chunks:
            return ""
        sections: list[str] = []
        for idx, ch in enumerate(chunks, start=1):
            page_str = f"Page {ch.page}" if ch.page is not None else "Page N/A"
            ver_str = f", Version {ch.version}" if ch.version else ""
            dept_str = f", Dept {ch.department}" if ch.department else ""
            header = f"[{idx}] Document: {ch.document_name} ({page_str}{ver_str}{dept_str}) [relevance={ch.score:.2f}]"
            sections.append(f"{header}\n{ch.text}")
        return "\n\n".join(sections)
