"""Tests for the configuration layer (Phase 1).

These tests must run without network access, without a Gemini key and
without loading the embedding model.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

MODULE_ROOT = Path(__file__).resolve().parent.parent
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from app.config import MODULE_ROOT as CONFIG_MODULE_ROOT  # noqa: E402
from app.config import Settings, get_settings, reload_settings  # noqa: E402


@pytest.fixture()
def clean_env(monkeypatch: pytest.MonkeyPatch):
    """Remove RAG env vars and the settings cache between tests."""
    keys = [
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "EMBEDDING_MODEL_NAME",
        "EMBEDDING_DIMENSION",
        "CHROMA_COLLECTION_NAME",
        "VECTOR_DB_DIR",
        "CHUNK_SIZE",
        "CHUNK_OVERLAP",
        "RETRIEVAL_TOP_K",
        "RETRIEVAL_SCORE_THRESHOLD",
        "MAX_UPLOAD_MB",
        "POLICY_API_KEY",
    ]
    for key in keys:
        monkeypatch.delenv(key, raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_module_root_is_package_parent() -> None:
    """MODULE_ROOT must be the directory that directly contains ``app``.

    Deliberately does NOT assert the directory *name*. Teammates will rename or
    nest this module inside the main project (for example ``services/policy_rag``),
    and a name assertion would fail on a correct checkout. The behaviour that
    actually matters is structural:

    * ``MODULE_ROOT`` is the parent of the importable ``app`` package, and
    * it is resolved from ``app/config.py`` itself, so it does not depend on the
      current working directory, and
    * it agrees with the root computed independently from the test file.
    """
    assert (CONFIG_MODULE_ROOT / "app" / "__init__.py").is_file()
    assert (CONFIG_MODULE_ROOT / "app" / "config.py").is_file()
    assert (CONFIG_MODULE_ROOT / "requirements.txt").is_file()
    assert CONFIG_MODULE_ROOT == MODULE_ROOT
    assert CONFIG_MODULE_ROOT.is_absolute()


def test_defaults_match_specification(clean_env: None) -> None:
    settings = Settings(_env_file=None)  # bypass .env so defaults are visible

    assert settings.chroma_collection_name == "faculty_college_policies"
    assert settings.embedding_model_name == "sentence-transformers/all-MiniLM-L6-v2"
    assert settings.embedding_dimension == 384
    assert settings.chunk_size == 500
    assert settings.chunk_overlap == 100
    assert settings.retrieval_top_k == 4
    assert settings.chroma_distance_metric == "cosine"
    assert settings.gemini_model


def test_relative_paths_resolve_against_module_root(clean_env: None) -> None:
    settings = Settings(
        _env_file=None, vector_db_dir=Path("vector_db"), upload_dir=Path("data/documents")
    )

    assert settings.vector_db_dir == CONFIG_MODULE_ROOT / "vector_db"
    assert settings.upload_dir == CONFIG_MODULE_ROOT / "data" / "documents"
    assert settings.vector_db_dir.is_absolute()


def test_absolute_paths_are_preserved(tmp_path: Path, clean_env: None) -> None:
    settings = Settings(_env_file=None, vector_db_dir=tmp_path / "chroma")

    assert settings.vector_db_dir == tmp_path / "chroma"


def test_overlap_must_be_smaller_than_chunk_size(clean_env: None) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, chunk_size=300, chunk_overlap=300)


def test_retrieval_threshold_bounds(clean_env: None) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, retrieval_score_threshold=1.5)


def test_top_k_must_be_positive(clean_env: None) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, retrieval_top_k=0)


def test_invalid_log_level_rejected(clean_env: None) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, log_level="verbose")


def test_log_level_normalised(clean_env: None) -> None:
    assert Settings(_env_file=None, log_level="debug").log_level == "DEBUG"


def test_env_var_overrides_default(monkeypatch: pytest.MonkeyPatch, clean_env: None) -> None:
    monkeypatch.setenv("CHROMA_COLLECTION_NAME", "policy_test_collection")
    monkeypatch.setenv("RETRIEVAL_TOP_K", "7")

    settings = reload_settings()

    assert settings.chroma_collection_name == "policy_test_collection"
    assert settings.retrieval_top_k == 7


def test_missing_gemini_key_is_not_fatal(clean_env: None) -> None:
    settings = Settings(_env_file=None, gemini_api_key="")

    assert settings.has_gemini_key is False


def test_gemini_key_whitespace_is_stripped(clean_env: None) -> None:
    settings = Settings(_env_file=None, gemini_api_key="  test-key-value  ")

    assert settings.has_gemini_key is True
    assert settings.gemini_api_key == "test-key-value"


def test_public_summary_never_leaks_secrets(clean_env: None) -> None:
    settings = Settings(_env_file=None, gemini_api_key="super-secret-key")

    summary = settings.public_summary()
    serialized = repr(summary)

    assert "super-secret-key" not in serialized
    assert summary["gemini_api_key_configured"] is True


def test_max_upload_bytes_derived(clean_env: None) -> None:
    settings = Settings(_env_file=None, max_upload_mb=5)

    assert settings.max_upload_bytes == 5 * 1024 * 1024


def test_ensure_directories_creates_paths(clean_env: None, tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        upload_dir=tmp_path / "data" / "documents",
        sample_dir=tmp_path / "data" / "sample_documents",
        vector_db_dir=tmp_path / "vector_db",
    )

    created = settings.ensure_directories()

    assert created
    for path in (settings.data_dir, settings.upload_dir, settings.sample_dir, settings.vector_db_dir):
        assert path.is_dir()
