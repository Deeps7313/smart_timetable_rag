"""Environment and dependency verification for Phase 1.

Run this after setup:

    . .venv/bin/activate
    python scripts/verify_setup.py

It checks, without needing a Gemini key:
  1. Python version
  2. Installed package versions
  3. Settings loading and validation rules
  4. Writable runtime directories
  5. Synthetic sample documents
  6. Sentence Transformer model load + embedding geometry
  7. ChromaDB persistent collection round-trip (add / query / delete)

Use ``--check-gemini`` to additionally perform one live Gemini call. That
option requires a valid GEMINI_API_KEY and consumes API quota.

Exit code 0 means every executed check passed, 1 means at least one failed.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from importlib import metadata
from pathlib import Path

# Keep the console output readable: no Hugging Face / tokenizers progress bars.
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

MODULE_ROOT = Path(__file__).resolve().parent.parent
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

EXPECTED_PYTHON = (3, 11)

REQUIRED_PACKAGES = [
    ("fastapi", "fastapi"),
    ("uvicorn", "uvicorn"),
    ("multipart", "python-multipart"),
    ("pydantic", "pydantic"),
    ("pydantic_settings", "pydantic-settings"),
    ("dotenv", "python-dotenv"),
    ("langchain_text_splitters", "langchain-text-splitters"),
    ("langchain_community", "langchain-community"),
    ("pypdf", "pypdf"),
    ("sentence_transformers", "sentence-transformers"),
    ("torch", "torch"),
    ("chromadb", "chromadb"),
    ("google.genai", "google-genai"),
    ("httpx", "httpx"),
    ("pytest", "pytest"),
]

results: list[tuple[str, bool, str]] = []


def record(name: str, ok: bool, detail: str = "", warn: bool = False) -> None:
    """Record one check.

    ``warn=True`` marks a non-blocking observation (passing exit code) such as
    a missing Gemini key, which only affects the /policy/ask endpoint.
    """
    results.append((name, ok, detail))
    status = "PASS" if ok else ("WARN" if warn else "FAIL")
    line = f"[{status}] {name}"
    if detail:
        line += f" - {detail}"
    print(line)


def check_python() -> None:
    ok = sys.version_info[:2] == EXPECTED_PYTHON
    record(
        "python-version",
        ok,
        f"{sys.version.split()[0]} (expected {EXPECTED_PYTHON[0]}.{EXPECTED_PYTHON[1]}.x)",
    )


def check_packages() -> None:
    for module_name, distribution in REQUIRED_PACKAGES:
        try:
            __import__(module_name)
        except Exception as exc:  # noqa: BLE001 - report every failure mode
            record(f"import:{module_name}", False, f"{type(exc).__name__}: {exc}")
            continue
        try:
            version = metadata.version(distribution)
        except metadata.PackageNotFoundError:
            version = "unknown-version"
        record(f"import:{module_name}", True, version)

    # System-level check: torch must be the CPU build, not a CUDA build.
    try:
        import torch

        record(
            "torch-cpu-build",
            "+cpu" in torch.__version__,
            f"torch {torch.__version__} (cuda available: {torch.cuda.is_available()})",
        )
    except Exception as exc:  # noqa: BLE001
        record("torch-cpu-build", False, f"{type(exc).__name__}: {exc}")


def check_settings() -> None:
    from pydantic import ValidationError

    from app.config import Settings, get_settings

    try:
        settings = get_settings()
    except Exception as exc:  # noqa: BLE001
        record("settings-load", False, f"{type(exc).__name__}: {exc}")
        return

    record(
        "settings-load",
        True,
        f"collection={settings.chroma_collection_name}, "
        f"chunk={settings.chunk_size}/{settings.chunk_overlap}, "
        f"top_k={settings.retrieval_top_k}",
    )
    record(
        "settings-paths-absolute",
        settings.vector_db_dir.is_absolute() and settings.upload_dir.is_absolute(),
        f"vector_db_dir={settings.vector_db_dir}",
    )
    record(
        "settings-gemini-key",
        True,
        "GEMINI_API_KEY configured" if settings.has_gemini_key
        else "GEMINI_API_KEY not set - local ingestion/embedding/retrieval still work; "
             "/policy/ask returns 503 until a key is configured",
        warn=not settings.has_gemini_key,
    )

    # Validation guard: overlap must stay below chunk size.
    try:
        Settings(chunk_size=200, chunk_overlap=200)
    except ValidationError:
        record("settings-reject-bad-chunking", True, "CHUNK_OVERLAP >= CHUNK_SIZE rejected")
    except Exception as exc:  # noqa: BLE001
        record("settings-reject-bad-chunking", False, f"{type(exc).__name__}: {exc}")
    else:
        record("settings-reject-bad-chunking", False, "invalid chunking config was accepted")


def check_directories() -> None:
    from app.config import get_settings

    settings = get_settings()
    try:
        dirs = settings.ensure_directories()
    except Exception as exc:  # noqa: BLE001
        record("directories", False, f"{type(exc).__name__}: {exc}")
        return
    record(
        "directories",
        all(path.is_dir() for path in dirs.values()),
        ", ".join(sorted(str(p) for p in dirs.values())),
    )


def check_sample_documents() -> None:
    from app.config import get_settings

    sample_dir = get_settings().sample_dir
    pdfs = sorted(sample_dir.glob("*.pdf"))
    expected = {
        "Faculty_Leave_Policy.pdf",
        "Faculty_Workload_Policy.pdf",
        "Faculty_Substitution_Guidelines.pdf",
    }
    found = {pdf.name for pdf in pdfs}
    record(
        "sample-documents",
        expected.issubset(found),
        f"{len(found)} PDF(s) in {sample_dir}; missing={sorted(expected - found) or 'none'}",
    )


def check_embedding_model() -> None:
    from app.config import get_settings

    settings = get_settings()
    try:
        from sentence_transformers import SentenceTransformer
    except Exception as exc:  # noqa: BLE001
        record("embedding-import", False, f"{type(exc).__name__}: {exc}")
        return

    try:
        model = SentenceTransformer(
            settings.embedding_model_name, device=settings.embedding_device
        )
    except Exception as exc:  # noqa: BLE001
        record(
            "embedding-model-load",
            False,
            f"{type(exc).__name__}: {exc} (first run needs network access to "
            f"Hugging Face, or a pre-populated HF cache)",
        )
        return

    record(
        "embedding-model-load",
        True,
        f"{settings.embedding_model_name} on {settings.embedding_device}",
    )

    try:
        import numpy as np

        vectors = model.encode(
            [
                "How many casual leave days are allowed for faculty?",
                "What is the casual leave entitlement for faculty members?",
                "The library reading room opens at nine in the morning.",
            ],
            normalize_embeddings=True,
        )
    except Exception as exc:  # noqa: BLE001
        record("embedding-generate", False, f"{type(exc).__name__}: {exc}")
        return

    dim = int(vectors.shape[1])
    record(
        "embedding-dimension",
        dim == settings.embedding_dimension,
        f"{dim} (configured {settings.embedding_dimension})",
    )

    related = float(np.dot(vectors[0], vectors[1]))
    unrelated = float(np.dot(vectors[0], vectors[2]))
    record(
        "embedding-similarity-sanity",
        related > 0.45 and related > unrelated + 0.2,
        f"related={related:.3f} unrelated={unrelated:.3f} "
        f"(threshold={settings.retrieval_score_threshold})",
    )


def check_chromadb() -> None:
    from app.config import get_settings

    settings = get_settings()
    try:
        import chromadb
    except Exception as exc:  # noqa: BLE001
        record("chromadb-import", False, f"{type(exc).__name__}: {exc}")
        return

    with tempfile.TemporaryDirectory(prefix="rag_chroma_check_") as tmp:
        try:
            client = chromadb.PersistentClient(path=tmp)
            collection = client.get_or_create_collection(
                name=settings.chroma_collection_name,
                metadata={"hnsw:space": settings.chroma_distance_metric},
            )
            collection.add(
                ids=["check-1", "check-2"],
                embeddings=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                documents=["leave policy text", "library timing text"],
                metadatas=[
                    {"document_id": "check-doc", "page": 4},
                    {"document_id": "check-doc", "page": 1},
                ],
            )
            result = collection.query(
                query_embeddings=[[0.95, 0.05, 0.0]],
                n_results=2,
                include=["documents", "metadatas", "distances"],
            )
            top_meta = result["metadatas"][0][0]
            top_distance = float(result["distances"][0][0])
            collection.delete(where={"document_id": "check-doc"})
            emptied = collection.count() == 0
        except Exception as exc:  # noqa: BLE001
            record("chromadb-roundtrip", False, f"{type(exc).__name__}: {exc}")
            return

    record(
        "chromadb-roundtrip",
        emptied and top_meta.get("page") == 4 and top_distance < 0.01,
        f"persistent client, {settings.chroma_distance_metric} space, nearest page="
        f"{top_meta.get('page')}, cosine distance={top_distance:.4f}, delete-by-metadata ok",
    )


def check_gemini_sdk(live: bool) -> None:
    from app.config import get_settings

    settings = get_settings()
    try:
        from google import genai
        from google.genai import types
    except Exception as exc:  # noqa: BLE001
        record("gemini-sdk-import", False, f"{type(exc).__name__}: {exc}")
        return

    record(
        "gemini-sdk-import",
        hasattr(genai, "Client") and hasattr(types, "GenerateContentConfig"),
        f"google-genai with Client/GenerateContentConfig, model={settings.gemini_model}",
    )

    if not live:
        record(
            "gemini-live-call",
            True,
            "skipped (pass --check-gemini to run one live call, requires GEMINI_API_KEY)",
        )
        return

    if not settings.has_gemini_key:
        record("gemini-live-call", False, "GEMINI_API_KEY is not configured")
        return

    try:
        client = genai.Client(
            api_key=settings.gemini_api_key,
            http_options=types.HttpOptions(
                timeout=int(settings.gemini_timeout_seconds * 1000)
            ),
        )
        response = client.models.generate_content(
            model=settings.gemini_model,
            contents="Reply with the single word OK.",
        )
        text = (getattr(response, "text", "") or "").strip()
        record("gemini-live-call", bool(text), f"model replied: {text[:40]!r}")
    except Exception as exc:  # noqa: BLE001
        record("gemini-live-call", False, f"{type(exc).__name__}: {exc}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify the RAG module environment")
    parser.add_argument(
        "--skip-model",
        action="store_true",
        help="Skip the Sentence Transformer load (no Hugging Face download)",
    )
    parser.add_argument(
        "--check-gemini",
        action="store_true",
        help="Perform one live Gemini API call (uses quota)",
    )
    args = parser.parse_args(argv)

    print("RAG College Policy Assistant - environment verification")
    print(f"Module root: {MODULE_ROOT}")
    print("-" * 78)

    check_python()
    check_packages()
    check_settings()
    check_directories()
    check_sample_documents()
    if args.skip_model:
        record("embedding-model-load", True, "skipped (--skip-model)")
    else:
        check_embedding_model()
    check_chromadb()
    check_gemini_sdk(args.check_gemini)

    failed = [name for name, ok, _ in results if not ok]
    print("-" * 78)
    print(f"{len(results) - len(failed)}/{len(results)} checks passed")
    if failed:
        print("Failed checks: " + ", ".join(failed))
        print(
            "Note: a missing GEMINI_API_KEY is expected in a fresh checkout and only "
            "blocks the /policy/ask endpoint."
        )
        return 1
    print("Environment is ready for Phase 2 (document ingestion).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
