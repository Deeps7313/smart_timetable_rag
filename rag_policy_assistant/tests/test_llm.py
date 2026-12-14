"""Tests for Phase 5 GeminiPolicyGenerator with mocked client and error cases."""

from types import SimpleNamespace
import pytest

from app.llm import GeminiPolicyGenerator, LLMGenerationError, StubPolicyGenerator
from app.schemas import INSUFFICIENT_EVIDENCE_MESSAGE


class _FakeModels:
    def __init__(
        self,
        reply_text: str = "Casual leave allows 10 days (Leave_Policy.pdf, Page 1).",
        should_fail: bool = False,
    ):
        self.reply_text = reply_text
        self.should_fail = should_fail
        self.last_call = None

    def generate_content(self, model: str, contents: str, config=None):
        self.last_call = {"model": model, "contents": contents, "config": config}
        if self.should_fail:
            raise RuntimeError("503 service unavailable")
        return SimpleNamespace(text=self.reply_text)


class _FakeClient:
    def __init__(self, models: _FakeModels):
        self.models = models


def test_missing_api_key_raises_llm_error(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(LLMGenerationError):
        GeminiPolicyGenerator(api_key="")


def test_grounded_answer_with_mocked_client():
    fake_models = _FakeModels()
    gen = GeminiPolicyGenerator(api_key="test-key", client=_FakeClient(fake_models))
    out = gen.generate_answer(
        question="How many days of casual leave are allowed?",
        context="[1] Document: Leave_Policy.pdf (Page 1)\nCasual leave allows 10 days per year.",
    )
    assert "Leave_Policy.pdf" in out
    assert fake_models.last_call is not None
    assert "Casual leave allows 10 days per year." in fake_models.last_call["contents"]


def test_empty_context_returns_refusal_without_calling_model():
    fake_models = _FakeModels()
    gen = GeminiPolicyGenerator(api_key="test-key", client=_FakeClient(fake_models))
    out = gen.generate_answer(question="What is the leave policy?", context="")
    assert out == INSUFFICIENT_EVIDENCE_MESSAGE
    assert fake_models.last_call is None


def test_gemini_api_error_mapped_to_llm_generation_error():
    fake_models = _FakeModels(should_fail=True)
    gen = GeminiPolicyGenerator(api_key="test-key", client=_FakeClient(fake_models))
    with pytest.raises(LLMGenerationError):
        gen.generate_answer(question="Leave rules?", context="[1] Leave_Policy.pdf (Page 1)\nDetails.")


def test_stub_generator_refuses_empty_context():
    stub = StubPolicyGenerator()
    assert stub.generate_answer("Any question?", "") == INSUFFICIENT_EVIDENCE_MESSAGE
