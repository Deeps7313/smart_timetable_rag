"""Central configuration for the RAG College Policy Assistant.

Design notes
------------
* Every value is overridable through environment variables or the module
  local ``.env`` file. Nothing operational is hardcoded in the RAG code.
* ``GEMINI_API_KEY`` is optional at import time so the ingestion, embedding
  and retrieval stages (which are fully local) keep working on a machine with
  no cloud credentials. The LLM stage fails loudly and explicitly when the
  key is missing, instead of silently degrading.
* Relative paths are resolved against the module root (the directory that
  contains ``app/``), not the current working directory. That keeps the
  service working when it is imported by the main FastAPI application from a
  different working directory.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# ---------------------------------------------------------------------------
# Module root: .../rag_policy_assistant
# ---------------------------------------------------------------------------
MODULE_ROOT: Path = Path(__file__).resolve().parent.parent
ENV_FILE: Path = MODULE_ROOT / ".env"

LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")


class Settings(BaseSettings):
    """Typed, validated runtime configuration."""

    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # -- Gemini (cloud generation) -----------------------------------------
    gemini_api_key: str = Field(
        default="",
        description="Google Gemini API key. Never logged, never persisted.",
    )
    gemini_model: str = Field(default="gemini-2.0-flash")
    gemini_timeout_seconds: float = Field(default=60.0, gt=0, le=600)
    gemini_max_retries: int = Field(default=2, ge=0, le=5)

    # -- Embeddings (local) -------------------------------------------------
    embedding_model_name: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2"
    )
    embedding_dimension: int = Field(default=384, gt=0)
    embedding_device: str = Field(default="cpu")
    embedding_batch_size: int = Field(default=32, ge=1, le=512)

    # -- Vector store (local ChromaDB) -------------------------------------
    chroma_collection_name: str = Field(
        default="faculty_college_policies", min_length=3, max_length=63
    )
    vector_db_dir: Path = Path("vector_db")
    chroma_distance_metric: Literal["cosine", "l2", "ip"] = "cosine"

    # -- Chunking ----------------------------------------------------------
    chunk_size: int = Field(default=500, ge=100, le=8000)
    chunk_overlap: int = Field(default=100, ge=0)

    # -- Retrieval ---------------------------------------------------------
    retrieval_top_k: int = Field(default=4, ge=1, le=50)
    retrieval_score_threshold: float = Field(default=0.25, ge=0.0, le=1.0)

    # -- Ingestion ---------------------------------------------------------
    data_dir: Path = Path("data")
    upload_dir: Path = Path("data/documents")
    sample_dir: Path = Path("data/sample_documents")
    max_upload_mb: int = Field(default=20, ge=1, le=200)
    max_pdf_pages: int = Field(default=500, ge=1)
    min_text_chars_per_page: int = Field(default=20, ge=0)

    # -- Service behaviour -------------------------------------------------
    log_level: str = Field(default="INFO")
    max_context_chars: int = Field(
        default=6000,
        ge=500,
        le=60000,
        description="Upper bound on the retrieved text forwarded to Gemini.",
    )
    policy_api_key: str = Field(
        default="",
        description=(
            "Optional shared secret protecting /policy/* routes once the "
            "module is mounted in the main backend. Empty disables the check."
        ),
    )

    # -- Validators --------------------------------------------------------
    @field_validator("log_level")
    @classmethod
    def _normalize_log_level(cls, value: str) -> str:
        normalized = value.strip().upper()
        if normalized not in LOG_LEVELS:
            raise ValueError(
                f"LOG_LEVEL must be one of {', '.join(LOG_LEVELS)}; "
                f"got {value!r}"
            )
        return normalized

    @field_validator("embedding_device")
    @classmethod
    def _normalize_device(cls, value: str) -> str:
        device = value.strip().lower()
        if not device:
            raise ValueError("EMBEDDING_DEVICE must not be empty")
        return device

    @field_validator("gemini_api_key", "policy_api_key")
    @classmethod
    def _strip_secret(cls, value: str) -> str:
        # Trailing whitespace from a copy/paste into .env breaks the API key
        # in hard-to-diagnose ways.
        return value.strip()

    @model_validator(mode="after")
    def _validate_and_resolve(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                "CHUNK_OVERLAP must be smaller than CHUNK_SIZE "
                f"(got overlap={self.chunk_overlap}, size={self.chunk_size})"
            )
        # Resolve relative paths against the module root so behaviour does not
        # depend on the current working directory.
        for field_name in ("vector_db_dir", "data_dir", "upload_dir", "sample_dir"):
            path: Path = getattr(self, field_name)
            if not path.is_absolute():
                object.__setattr__(self, field_name, (MODULE_ROOT / path).resolve())
        return self

    # -- Derived helpers ---------------------------------------------------
    @property
    def has_gemini_key(self) -> bool:
        """True when a Gemini API key is configured (value is never exposed)."""
        return bool(self.gemini_api_key)

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    def ensure_directories(self) -> dict[str, Path]:
        """Create the runtime directories the RAG module writes to."""
        created: dict[str, Path] = {}
        for path in (self.vector_db_dir, self.upload_dir, self.sample_dir, self.data_dir):
            path.mkdir(parents=True, exist_ok=True)
            created[path.name or "root"] = path
        return created

    def public_summary(self) -> dict[str, object]:
        """Non-secret configuration snapshot, safe to log or expose."""
        return {
            "gemini_model": self.gemini_model,
            "gemini_api_key_configured": self.has_gemini_key,
            "embedding_model_name": self.embedding_model_name,
            "embedding_dimension": self.embedding_dimension,
            "embedding_device": self.embedding_device,
            "chroma_collection_name": self.chroma_collection_name,
            "chroma_distance_metric": self.chroma_distance_metric,
            "vector_db_dir": str(self.vector_db_dir),
            "upload_dir": str(self.upload_dir),
            "sample_dir": str(self.sample_dir),
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "retrieval_top_k": self.retrieval_top_k,
            "retrieval_score_threshold": self.retrieval_score_threshold,
            "max_upload_mb": self.max_upload_mb,
            "max_context_chars": self.max_context_chars,
            "policy_api_key_configured": bool(self.policy_api_key),
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings singleton."""
    return Settings()


def reload_settings() -> Settings:
    """Re-read the environment. Used by tests and by ``/policy/health``."""
    get_settings.cache_clear()
    return get_settings()
