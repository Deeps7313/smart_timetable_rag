"""End-to-end policy RAG pipeline connecting retrieval, citations, and Gemini (Phase 6)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.llm import LLMGenerationError, PolicyGenerator
from app.retrieval import PolicyRetriever, RetrievedPolicyChunk
from app.schemas import (
    INSUFFICIENT_EVIDENCE_MESSAGE,
    PolicyAskRequest,
    PolicyAskResponse,
    PolicySourceCitation,
)


def _build_citations(
    chunks: list[RetrievedPolicyChunk],
    include_passages: bool = False,
) -> list[PolicySourceCitation]:
    citations: list[PolicySourceCitation] = []
    seen_keys: set[tuple[str, int | None, str | None]] = set()

    for ch in chunks:
        key = (ch.document_name, ch.page, ch.version)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        citations.append(
            PolicySourceCitation(
                document=ch.document_name,
                document_id=ch.document_id,
                page=ch.page,
                version=ch.version,
                department=ch.department,
                score=round(float(ch.score), 4),
                passage=ch.text if include_passages else None,
            )
        )
    return citations


@dataclass
class PolicyRAGPipeline:
    """Coordinates semantic retrieval and grounded answer generation."""

    retriever: PolicyRetriever
    generator: PolicyGenerator
    refuse_on_low_confidence: bool = False

    def ask(
        self,
        request: PolicyAskRequest | str,
        top_k: int | None = None,
        document_id: str | None = None,
        department: str | None = None,
        include_passages: bool = False,
    ) -> PolicyAskResponse:
        if isinstance(request, str):
            req = PolicyAskRequest(
                question=request,
                top_k=top_k,
                document_id=document_id,
                department=department,
                include_passages=include_passages,
            )
        else:
            req = request

        retrieval_out = self.retriever.retrieve(
            question=req.question,
            top_k=req.top_k,
            document_id=req.document_id,
            department=req.department,
        )

        if not retrieval_out.chunks or (self.refuse_on_low_confidence and retrieval_out.low_confidence):
            return PolicyAskResponse(
                answer=INSUFFICIENT_EVIDENCE_MESSAGE,
                grounded=False,
                sources=[],
                low_confidence=True,
                metadata={"retrieved_chunks": len(retrieval_out.chunks)},
            )

        try:
            answer_text = self.generator.generate_answer(
                question=req.question,
                context=retrieval_out.context,
            )
        except LLMGenerationError:
            raise
        except Exception as exc:
            raise LLMGenerationError(f"Unexpected generation failure: {exc}") from exc

        cleaned_answer = (answer_text or "").strip()
        if not cleaned_answer or cleaned_answer == INSUFFICIENT_EVIDENCE_MESSAGE:
            return PolicyAskResponse(
                answer=INSUFFICIENT_EVIDENCE_MESSAGE,
                grounded=False,
                sources=[],
                low_confidence=retrieval_out.low_confidence,
                metadata={"retrieved_chunks": len(retrieval_out.chunks)},
            )

        citations = _build_citations(retrieval_out.chunks, include_passages=req.include_passages)
        return PolicyAskResponse(
            answer=cleaned_answer,
            grounded=True,
            sources=citations,
            low_confidence=retrieval_out.low_confidence,
            metadata={
                "retrieved_chunks": len(retrieval_out.chunks),
                "boundary_note": "Policy guidance only; live schedules, leave approvals, and substitution decisions belong to PostgreSQL and the rule engine.",
            },
        )

    def health_info(self) -> dict[str, Any]:
        return {
            "indexed_documents": len(self.retriever.vector_store.list_documents()),
            "indexed_chunks": self.retriever.vector_store.chunk_count(),
        }
