"""Pydantic schemas for RAG policy assistant requests, citations, and answers (Phase 5-6)."""

from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field, field_validator


INSUFFICIENT_EVIDENCE_MESSAGE = (
    "I could not find sufficient information about this in the uploaded college policy documents."
)


class PolicyAskRequest(BaseModel):
    """Request payload for asking a question about college policies."""

    question: str = Field(..., min_length=1, max_length=1000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    document_id: str | None = Field(default=None, max_length=128)
    department: str | None = Field(default=None, max_length=128)
    include_passages: bool = Field(default=False)

    @field_validator("question")
    @classmethod
    def validate_non_blank_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question must not be empty or whitespace-only.")
        return cleaned


class PolicySourceCitation(BaseModel):
    """Provenance metadata for a cited policy passage."""

    document: str
    document_id: str
    page: int | None = Field(default=None, ge=1)
    version: str | None = None
    department: str | None = None
    score: float | None = Field(default=None, ge=0.0, le=1.0)
    passage: str | None = None


class PolicyAskResponse(BaseModel):
    """Structured response returned by the policy RAG pipeline."""

    answer: str
    grounded: bool = False
    sources: list[PolicySourceCitation] = Field(default_factory=list)
    low_confidence: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)
