"""FastAPI application entrypoint for rag_policy_assistant (Phase 7)."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI

from app.config import get_settings
from app.embeddings import build_embedding_provider
from app.llm import GeminiPolicyGenerator, StubPolicyGenerator
from app.rag_pipeline import PolicyRAGPipeline
from app.retrieval import PolicyRetriever
from app.routes import health_router, router as policy_router
from app.vector_store import POLICY_COLLECTION_NAME, PolicyVectorStore


def create_app(pipeline: PolicyRAGPipeline | None = None, upload_dir: Path | None = None) -> FastAPI:
    settings = get_settings()
    module_root = Path(__file__).resolve().parent.parent
    resolved_upload_dir = Path(upload_dir) if upload_dir is not None else module_root / "data" / "documents"

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        resolved_upload_dir.mkdir(parents=True, exist_ok=True)
        if getattr(app.state, "rag_pipeline", None) is None:
            provider_mode = os.getenv("EMBEDDING_PROVIDER", "sentence_transformer")
            model_name = getattr(settings, "embedding_model", "sentence-transformers/all-MiniLM-L6-v2")
            dimension = int(getattr(settings, "embedding_dimension", 384))
            persist_dir = str(module_root / "vector_db")

            embedder = build_embedding_provider(
                provider=provider_mode,
                model_name=model_name,
                dimension=dimension,
            )
            store = PolicyVectorStore(
                embedding_provider=embedder,
                persist_directory=persist_dir,
                collection_name=POLICY_COLLECTION_NAME,
            )
            retriever = PolicyRetriever(
                vector_store=store,
                top_k=int(getattr(settings, "retrieval_top_k", 4)),
                score_threshold=float(getattr(settings, "retrieval_score_threshold", 0.25)),
            )
            use_stub = os.getenv("POLICY_LLM_STUB", "").strip().lower() in {"1", "true", "yes"}
            generator = (
                StubPolicyGenerator()
                if use_stub
                else GeminiPolicyGenerator(
                    api_key=getattr(settings, "gemini_api_key", None),
                    model=getattr(settings, "gemini_model", None),
                )
            )
            app.state.rag_pipeline = PolicyRAGPipeline(
                retriever=retriever,
                generator=generator,
            )
        app.state.upload_dir = resolved_upload_dir
        yield

    app = FastAPI(
        title="College Policy RAG Assistant",
        version="0.7.0",
        lifespan=lifespan,
    )
    if pipeline is not None:
        app.state.rag_pipeline = pipeline
    app.state.upload_dir = resolved_upload_dir

    app.include_router(health_router)
    app.include_router(policy_router)
    return app


app = create_app()
