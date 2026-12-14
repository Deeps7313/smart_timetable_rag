"""Gemini API grounded response generator for college policy questions (Phase 5)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from app.schemas import INSUFFICIENT_EVIDENCE_MESSAGE


DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"

SYSTEM_POLICY_INSTRUCTION = (
    "You are a grounded College Policy Assistant for faculty and administrators. "
    "Answer strictly using ONLY the provided policy context excerpts. "
    "Never invent policies, rules, numbers, document names, or page numbers. "
    "Distinguish clearly between general institutional rules and department-specific rules when present. "
    "Provide a concise, clear explanation and cite the exact document name and page number for every claim. "
    "Do NOT approve leave, assign substitute faculty, check live timetable availability, or compute official faculty workload. "
    f"If the context does not contain enough information to answer accurately, respond with exact text: "
    f"\"{INSUFFICIENT_EVIDENCE_MESSAGE}\""
)


class LLMGenerationError(RuntimeError):
    """Raised when Gemini configuration or response generation fails."""


@runtime_checkable
class PolicyGenerator(Protocol):
    """Protocol for grounded answer generation from retrieved context."""

    def generate_answer(self, question: str, context: str) -> str:
        """Generate a grounded answer from context for `question`."""
        ...


@dataclass
class StubPolicyGenerator:
    """Deterministic offline/test generator that avoids external API calls."""

    canned_response: str | None = None

    def generate_answer(self, question: str, context: str) -> str:
        if self.canned_response is not None:
            return self.canned_response
        if not context or not context.strip():
            return INSUFFICIENT_EVIDENCE_MESSAGE
        first_line = context.strip().splitlines()[0]
        return f"Based on retrieved policy excerpts ({first_line}): see supporting passages."


def _build_generate_config(system_instruction: str) -> Any:
    try:
        from google.genai import types

        return types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.1,
        )
    except Exception:
        return {
            "system_instruction": system_instruction,
            "temperature": 0.1,
        }


class GeminiPolicyGenerator:
    """Google GenAI (google-genai) client wrapper for policy Q&A."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        client: Any = None,
        system_instruction: str = SYSTEM_POLICY_INSTRUCTION,
    ) -> None:
        resolved_key = (api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")).strip()
        self.model = (model or os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip()
        self.system_instruction = system_instruction
        self._client = client

        if self._client is None:
            if not resolved_key or resolved_key.lower() in {"changeme", "your_api_key_here", "invalid"}:
                raise LLMGenerationError(
                    "Missing or invalid GEMINI_API_KEY. Set a valid Gemini API key in the environment."
                )
            try:
                from google import genai
            except ImportError as exc:
                raise LLMGenerationError(
                    "google-genai package is not installed. Install google-genai to use Gemini."
                ) from exc
            try:
                self._client = genai.Client(api_key=resolved_key)
            except Exception as exc:
                raise LLMGenerationError(f"Failed to initialize Gemini client: {exc}") from exc

    def generate_answer(self, question: str, context: str) -> str:
        cleaned_q = (question or "").strip()
        if not cleaned_q:
            raise ValueError("Question cannot be empty.")
        if not context or not context.strip():
            return INSUFFICIENT_EVIDENCE_MESSAGE

        prompt = (
            f"Policy Context:\n{context.strip()}\n\n"
            f"Question:\n{cleaned_q}\n\n"
            "Answer using only the Policy Context above and cite document names and page numbers."
        )

        config = _build_generate_config(self.system_instruction)

        try:
            response = self._client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=config,
            )
        except LLMGenerationError:
            raise
        except Exception as exc:
            raise LLMGenerationError(f"Gemini API generation failed: {exc}") from exc

        text = getattr(response, "text", None)
        if not text or not text.strip():
            return INSUFFICIENT_EVIDENCE_MESSAGE
        return text.strip()
