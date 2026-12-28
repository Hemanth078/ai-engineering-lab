"""TrustLens AI FastAPI router."""

from typing import List

from fastapi import APIRouter, Depends, File, Form, UploadFile, status
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.core.security import get_current_user, require_roles
from app.database.session import get_db
from app.models.user import User
from app.modules.trustlens import service
from app.modules.trustlens.models import Document, DocumentChunk, RagExperimentRun, RagQueryLog
from app.modules.trustlens.schemas import (
    ChunkPreview,
    DocumentDetailOut,
    DocumentOut,
    EvaluateRequest,
    ExperimentRunOut,
    QueryHistoryItem,
    QueryRequest,
    QueryResponse,
)

router = APIRouter(prefix="/api/trustlens", tags=["trustlens"])


@router.post("/documents/upload", response_model=DocumentOut, status_code=status.HTTP_201_CREATED)
async def upload_document(
    file: UploadFile = File(...),
    chunk_strategy: str = Form("recursive"),
    chunk_size: int = Form(500),
    chunk_overlap: int = Form(80),
    embedding_backend: str = Form("hash_dense_384"),
    db: Session = Depends(get_db),
    current_user: User = Depends(require_roles("admin", "engineer")),
):
    raw_bytes = await file.read()
    doc = service.ingest_document(
        db=db,
        owner_id=current_user.id,
        filename=file.filename or "document.txt",
        raw_bytes=raw_bytes,
        chunk_strategy=chunk_strategy if chunk_strategy in {"fixed", "recursive"} else "recursive",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        embedding_backend=embedding_backend,
    )
    chunk_count = db.query(func.count(DocumentChunk.id)).filter(DocumentChunk.document_id == doc.id).scalar() or 0
    return DocumentOut(
        id=doc.id,
        filename=doc.filename,
        file_type=doc.file_type,
        file_size_bytes=doc.file_size_bytes,
        page_count=doc.page_count,
        chunk_strategy=doc.chunk_strategy,
        chunk_size=doc.chunk_size,
        chunk_overlap=doc.chunk_overlap,
        embedding_backend=doc.embedding_backend,
        chunk_count=chunk_count,
        doc_metadata=doc.doc_metadata,
        created_at=doc.created_at,
    )


@router.get("/documents", response_model=List[DocumentOut])
def list_documents(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    query = db.query(Document)
    if current_user.role != "admin":
        query = query.filter(Document.owner_id == current_user.id)
    docs = query.order_by(Document.created_at.desc()).all()

    results: List[DocumentOut] = []
    for doc in docs:
        chunk_count = (
            db.query(func.count(DocumentChunk.id)).filter(DocumentChunk.document_id == doc.id).scalar() or 0
        )
        results.append(
            DocumentOut(
                id=doc.id,
                filename=doc.filename,
                file_type=doc.file_type,
                file_size_bytes=doc.file_size_bytes,
                page_count=doc.page_count,
                chunk_strategy=doc.chunk_strategy,
                chunk_size=doc.chunk_size,
                chunk_overlap=doc.chunk_overlap,
                embedding_backend=doc.embedding_backend,
                chunk_count=chunk_count,
                doc_metadata=doc.doc_metadata,
                created_at=doc.created_at,
            )
        )
    return results


@router.get("/documents/{document_id}", response_model=DocumentDetailOut)
def get_document_detail(
    document_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    doc = service.get_authorized_document(db, document_id, current_user.id, current_user.role)
    chunks = (
        db.query(DocumentChunk)
        .filter(DocumentChunk.document_id == doc.id)
        .order_by(DocumentChunk.chunk_index.asc())
        .limit(50)
        .all()
    )
    return DocumentDetailOut(
        id=doc.id,
        filename=doc.filename,
        file_type=doc.file_type,
        file_size_bytes=doc.file_size_bytes,
        page_count=doc.page_count,
        chunk_strategy=doc.chunk_strategy,
        chunk_size=doc.chunk_size,
        chunk_overlap=doc.chunk_overlap,
        embedding_backend=doc.embedding_backend,
        chunk_count=len(doc.chunks),
        doc_metadata=doc.doc_metadata,
        created_at=doc.created_at,
        chunks=[
            ChunkPreview(
                id=c.id,
                chunk_index=c.chunk_index,
                page_number=c.page_number,
                token_count=c.token_count,
                content=c.content,
            )
            for c in chunks
        ],
    )


@router.delete("/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove_document(
    document_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_roles("admin", "engineer")),
):
    service.delete_document(db, document_id, current_user.id, current_user.role)
    return None


@router.post("/query", response_model=QueryResponse)
def query_rag(
    payload: QueryRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    return service.run_rag_query(
        db=db,
        user_id=current_user.id,
        user_role=current_user.role,
        payload=payload,
    )


@router.get("/queries", response_model=List[QueryHistoryItem])
def list_query_history(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    query = db.query(RagQueryLog)
    if current_user.role != "admin":
        query = query.filter(RagQueryLog.user_id == current_user.id)
    rows = query.order_by(RagQueryLog.created_at.desc()).limit(30).all()
    return [QueryHistoryItem.model_validate(r) for r in rows]


@router.post("/evaluate", response_model=ExperimentRunOut)
def evaluate_rag(
    payload: EvaluateRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_roles("admin", "engineer")),
):
    run = service.run_evaluation_experiment(
        db=db,
        user_id=current_user.id,
        user_role=current_user.role,
        payload=payload,
    )
    return ExperimentRunOut.model_validate(run)


@router.get("/experiments", response_model=List[ExperimentRunOut])
def list_experiments(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    query = db.query(RagExperimentRun)
    if current_user.role != "admin":
        query = query.filter(RagExperimentRun.user_id == current_user.id)
    rows = query.order_by(RagExperimentRun.created_at.desc()).limit(50).all()
    return [ExperimentRunOut.model_validate(r) for r in rows]
