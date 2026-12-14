"""FastAPI endpoints for college policy document management and grounded Q&A (Phase 7)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile, status

from app.ingestion import (
    EmptyPDFError,
    EncryptedPDFError,
    IngestionError,
    InvalidPDFError,
    OCRRequiredError,
    PDFTooLargeError,
    TooManyPagesError,
    chunk_documents,
    load_and_validate_pdf,
    save_upload,
)
from app.llm import LLMGenerationError
from app.rag_pipeline import PolicyRAGPipeline
from app.schemas import PolicyAskRequest, PolicyAskResponse


router = APIRouter(prefix="/policy", tags=["College Policy Assistant"])
health_router = APIRouter(tags=["Health"])


def get_pipeline(request: Request) -> PolicyRAGPipeline:
    pipeline = getattr(request.app.state, "rag_pipeline", None)
    if pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Policy RAG pipeline is not initialized.",
        )
    return pipeline


def get_upload_dir(request: Request) -> Path:
    upload_dir = getattr(request.app.state, "upload_dir", None)
    if upload_dir is None:
        upload_dir = Path(__file__).resolve().parent.parent / "data" / "documents"
    path = Path(upload_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


@health_router.get("/health")
def health_check(pipeline: PolicyRAGPipeline = Depends(get_pipeline)) -> dict[str, Any]:
    info = pipeline.health_info()
    return {
        "status": "ok",
        "module": "rag_policy_assistant",
        **info,
    }


@router.post("/documents/upload", status_code=status.HTTP_201_CREATED)
async def upload_policy_document(
    file: UploadFile = File(...),
    document_id: str | None = Form(default=None),
    version: str | None = Form(default="1.0"),
    department: str | None = Form(default=None),
    pipeline: PolicyRAGPipeline = Depends(get_pipeline),
    upload_dir: Path = Depends(get_upload_dir),
) -> dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file must have a filename.")

    max_bytes = int(os.getenv("MAX_PDF_SIZE_MB", "15")) * 1024 * 1024
    max_pages = int(os.getenv("MAX_PDF_PAGES", "100"))
    chunk_size = int(os.getenv("CHUNK_SIZE", "500"))
    chunk_overlap = int(os.getenv("CHUNK_OVERLAP", "100"))

    saved_path: Path | None = None
    try:
        saved_path, _ = save_upload(
            file_obj=file.file,
            filename=file.filename,
            upload_dir=upload_dir,
            max_bytes=max_bytes,
        )
        resolved_doc_id = (document_id or saved_path.stem).strip()
        if not resolved_doc_id:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid document_id.")

        pages = load_and_validate_pdf(
            pdf_path=saved_path,
            max_bytes=max_bytes,
            max_pages=max_pages,
        )
        chunks = chunk_documents(
            pages=pages,
            document_id=resolved_doc_id,
            document_name=saved_path.name,
            version=version,
            department=department,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        indexed_count = pipeline.retriever.vector_store.upsert_document_chunks(
            document_id=resolved_doc_id,
            chunks=chunks,
            replace_existing=True,
        )
        return {
            "status": "indexed",
            "document_id": resolved_doc_id,
            "document_name": saved_path.name,
            "pages_extracted": len(pages),
            "chunks_indexed": indexed_count,
            "version": version,
            "department": department,
        }
    except (InvalidPDFError, PDFTooLargeError, TooManyPagesError, EncryptedPDFError, EmptyPDFError, OCRRequiredError) as exc:
        if saved_path and saved_path.exists():
            saved_path.unlink(missing_ok=True)
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except IngestionError as exc:
        if saved_path and saved_path.exists():
            saved_path.unlink(missing_ok=True)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Upload failed: {exc}") from exc


@router.get("/documents")
def list_policy_documents(pipeline: PolicyRAGPipeline = Depends(get_pipeline)) -> dict[str, Any]:
    docs = pipeline.retriever.vector_store.list_documents()
    return {
        "count": len(docs),
        "documents": docs,
    }


@router.delete("/documents/{document_id}")
def delete_policy_document(
    document_id: str,
    pipeline: PolicyRAGPipeline = Depends(get_pipeline),
) -> dict[str, Any]:
    removed = pipeline.retriever.vector_store.delete_document(document_id)
    if removed == 0:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' not found in policy index.",
        )
    return {
        "status": "deleted",
        "document_id": document_id,
        "chunks_removed": removed,
    }


@router.post("/documents/{document_id}/reindex")
def reindex_policy_document(
    document_id: str,
    version: str | None = Form(default=None),
    department: str | None = Form(default=None),
    pipeline: PolicyRAGPipeline = Depends(get_pipeline),
    upload_dir: Path = Depends(get_upload_dir),
) -> dict[str, Any]:
    matching_files = list(upload_dir.glob(f"{document_id}.pdf")) or [
        p for p in upload_dir.glob("*.pdf") if p.stem == document_id
    ]
    if not matching_files:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Source PDF for document_id '{document_id}' not found in uploads directory.",
        )
    pdf_path = matching_files[0]
    try:
        pages = load_and_validate_pdf(pdf_path=pdf_path)
        chunks = chunk_documents(
            pages=pages,
            document_id=document_id,
            document_name=pdf_path.name,
            version=version,
            department=department,
        )
        indexed_count = pipeline.retriever.vector_store.upsert_document_chunks(
            document_id=document_id,
            chunks=chunks,
            replace_existing=True,
        )
        return {
            "status": "reindexed",
            "document_id": document_id,
            "document_name": pdf_path.name,
            "chunks_indexed": indexed_count,
        }
    except IngestionError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc


@router.post("/ask", response_model=PolicyAskResponse)
def ask_policy_question(
    payload: PolicyAskRequest,
    pipeline: PolicyRAGPipeline = Depends(get_pipeline),
) -> PolicyAskResponse:
    try:
        return pipeline.ask(payload)
    except LLMGenerationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@router.get("/search-preview")
def preview_policy_retrieval(
    question: str = Query(..., min_length=1),
    top_k: int = Query(default=4, ge=1, le=20),
    pipeline: PolicyRAGPipeline = Depends(get_pipeline),
) -> dict[str, Any]:
    out = pipeline.retriever.retrieve(question=question, top_k=top_k)
    return {
        "query": out.query,
        "low_confidence": out.low_confidence,
        "matches": [
            {
                "document": c.document_name,
                "document_id": c.document_id,
                "page": c.page,
                "score": round(float(c.score), 4),
            }
            for c in out.chunks
        ],
    }
