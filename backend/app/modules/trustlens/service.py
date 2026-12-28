"""TrustLens AI core service: ingestion, retrieval, grounded generation, and evaluation."""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.security import (
    ALLOWED_DOCUMENT_EXTENSIONS,
    safe_resolve_path,
    sanitize_filename,
    validate_upload_extension,
)
from app.evaluation.rag_metrics import (
    abstention_accuracy,
    aggregate_metrics,
    answer_relevance,
    citation_correctness,
    context_precision,
    context_recall,
    mrr_score,
    ndcg_at_k,
    recall_at_k,
    tokenize,
)
from app.ml.embeddings import embed_texts
from app.modules.trustlens.chunker import chunk_pages
from app.modules.trustlens.generator import generate_grounded_answer
from app.modules.trustlens.models import Document, DocumentChunk, RagExperimentRun, RagQueryLog
from app.modules.trustlens.parser import parse_document_bytes
from app.modules.trustlens.retriever import ChunkCandidate, retrieve_chunks
from app.modules.trustlens.schemas import (
    EvalCaseInput,
    EvaluateRequest,
    QueryRequest,
    QueryResponse,
    RetrievedPassage,
)
from app.services.activity import record_activity


def ingest_document(
    *,
    db: Session,
    owner_id: str,
    filename: str,
    raw_bytes: bytes,
    chunk_strategy: str = "recursive",
    chunk_size: int = 500,
    chunk_overlap: int = 80,
    embedding_backend: str = "hash_dense_384",
) -> Document:
    settings = get_settings()
    validate_upload_extension(filename, ALLOWED_DOCUMENT_EXTENSIONS)

    if len(raw_bytes) == 0:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty.")
    if len(raw_bytes) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds maximum allowed size of {settings.MAX_UPLOAD_SIZE_MB} MB.",
        )

    safe_name = sanitize_filename(filename)
    unique_disk_name = f"{uuid.uuid4().hex}_{safe_name}"
    upload_base = Path(settings.UPLOAD_DIR) / owner_id
    upload_base.mkdir(parents=True, exist_ok=True)
    disk_path = safe_resolve_path(upload_base, unique_disk_name)
    disk_path.write_bytes(raw_bytes)

    try:
        parsed = parse_document_bytes(safe_name, raw_bytes)
    except Exception as exc:
        if disk_path.exists():
            disk_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to parse document '{safe_name}': {exc}",
        ) from exc

    chunks = chunk_pages(
        parsed.pages,
        strategy=chunk_strategy,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    if not chunks:
        if disk_path.exists():
            disk_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Document contained no extractable text.",
        )

    embeddings, actual_backend = embed_texts(
        [c.content for c in chunks],
        backend=embedding_backend,
        model_name=settings.EMBEDDING_MODEL,
    )

    doc = Document(
        owner_id=owner_id,
        filename=safe_name,
        stored_path=str(disk_path),
        file_type=parsed.file_type,
        file_size_bytes=len(raw_bytes),
        page_count=len(parsed.pages),
        chunk_strategy=chunk_strategy,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        embedding_backend=actual_backend,
        doc_metadata=parsed.metadata,
    )
    db.add(doc)
    db.flush()

    for chunk, vec in zip(chunks, embeddings):
        db.add(
            DocumentChunk(
                document_id=doc.id,
                chunk_index=chunk.chunk_index,
                page_number=chunk.page_number,
                content=chunk.content,
                token_count=chunk.token_count,
                embedding=vec,
                chunk_metadata={"filename": safe_name, "page_number": chunk.page_number},
            )
        )

    db.commit()
    db.refresh(doc)

    record_activity(
        db,
        module="trustlens",
        action="upload_document",
        detail=f"Ingested '{doc.filename}' ({len(chunks)} chunks, {doc.chunk_strategy}).",
        user_id=owner_id,
    )
    return doc


def get_authorized_document(db: Session, document_id: str, user_id: str, user_role: str) -> Document:
    doc = db.query(Document).filter(Document.id == document_id).first()
    if not doc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    if doc.owner_id != user_id and user_role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to access this document.",
        )
    return doc


def delete_document(db: Session, document_id: str, user_id: str, user_role: str) -> None:
    doc = get_authorized_document(db, document_id, user_id, user_role)
    filename = doc.filename
    stored_path = Path(doc.stored_path)
    db.delete(doc)
    db.commit()
    if stored_path.exists():
        stored_path.unlink(missing_ok=True)
    record_activity(
        db,
        module="trustlens",
        action="delete_document",
        detail=f"Deleted document '{filename}'.",
        user_id=user_id,
    )


def load_user_chunk_candidates(
    db: Session,
    *,
    user_id: str,
    user_role: str,
    document_ids: Optional[List[str]] = None,
) -> List[ChunkCandidate]:
    query = db.query(DocumentChunk, Document).join(Document, DocumentChunk.document_id == Document.id)
    if user_role != "admin":
        query = query.filter(Document.owner_id == user_id)
    if document_ids:
        query = query.filter(Document.id.in_(document_ids))

    rows = query.all()
    candidates: List[ChunkCandidate] = []
    for chunk, doc in rows:
        candidates.append(
            ChunkCandidate(
                chunk_id=chunk.id,
                document_id=doc.id,
                filename=doc.filename,
                page_number=chunk.page_number,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                embedding=chunk.embedding or [],
            )
        )
    return candidates


def run_rag_query(
    *,
    db: Session,
    user_id: str,
    user_role: str,
    payload: QueryRequest,
    persist_log: bool = True,
) -> QueryResponse:
    start = time.perf_counter()
    settings = get_settings()

    candidates = load_user_chunk_candidates(
        db,
        user_id=user_id,
        user_role=user_role,
        document_ids=payload.document_ids,
    )

    retrieved, reranker_backend = retrieve_chunks(
        query=payload.question,
        candidates=candidates,
        strategy=payload.retrieval_strategy,
        top_k=payload.top_k,
        rerank=payload.rerank,
        alpha=payload.alpha,
        embedding_backend=settings.EMBEDDING_BACKEND,
    )

    generated = generate_grounded_answer(
        question=payload.question,
        passages=retrieved,
        abstention_threshold=payload.abstention_threshold,
        custom_system_prompt=payload.system_prompt,
    )

    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    passages_out = [
        RetrievedPassage(
            chunk_id=p.chunk_id,
            document_id=p.document_id,
            filename=p.filename,
            page_number=p.page_number,
            chunk_index=p.chunk_index,
            score=p.combined_score,
            bm25_score=p.bm25_score,
            semantic_score=p.semantic_score,
            rerank_score=p.rerank_score,
            content=p.content,
            highlight_spans=p.highlight_spans,
        )
        for p in retrieved
    ]

    log_id = str(uuid.uuid4())
    if persist_log:
        log_entry = RagQueryLog(
            id=log_id,
            user_id=user_id,
            question=payload.question,
            answer=generated.answer,
            retrieval_strategy=payload.retrieval_strategy,
            rerank_enabled=payload.rerank,
            top_k=payload.top_k,
            abstained=generated.abstained,
            faithfulness_score=generated.faithfulness_score,
            citations=generated.citations,
            claims=generated.claims,
            retrieved_chunks=[p.model_dump() for p in passages_out],
            provider_used=generated.provider_used,
            latency_ms=latency_ms,
        )
        db.add(log_entry)
        db.commit()
        db.refresh(log_entry)
        created_at = log_entry.created_at
        record_activity(
            db,
            module="trustlens",
            action="rag_query",
            detail=f"Queried ({payload.retrieval_strategy}, top_k={payload.top_k}, abstained={generated.abstained}).",
            user_id=user_id,
        )
    else:
        from datetime import datetime, timezone

        created_at = datetime.now(timezone.utc)

    return QueryResponse(
        query_id=log_id,
        question=payload.question,
        answer=generated.answer,
        abstained=generated.abstained,
        abstention_reason=generated.abstention_reason,
        retrieval_strategy=payload.retrieval_strategy,
        rerank_enabled=payload.rerank,
        reranker_backend=reranker_backend,
        provider_used=generated.provider_used,
        model_used=generated.model_used,
        is_demo_mode=generated.is_demo_mode,
        faithfulness_score=generated.faithfulness_score,
        unsupported_claim_count=generated.unsupported_claim_count,
        latency_ms=latency_ms,
        citations=generated.citations,
        claims=generated.claims,
        passages=passages_out,
        created_at=created_at,
    )


def _auto_build_eval_cases(db: Session, user_id: str, user_role: str) -> List[EvalCaseInput]:
    """Build deterministic evaluation cases directly from the user's indexed chunks."""
    candidates = load_user_chunk_candidates(db, user_id=user_id, user_role=user_role)
    if not candidates:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Upload at least one document before running TrustLens evaluation without custom cases.",
        )

    cases: List[EvalCaseInput] = []
    seen_docs = set()
    for cand in candidates:
        if cand.document_id in seen_docs and len(cases) >= 4:
            continue
        tokens = [t for t in tokenize(cand.content) if len(t) >= 5]
        if len(tokens) < 4:
            continue
        seen_docs.add(cand.document_id)
        keywords = list(dict.fromkeys(tokens[:6]))
        question = f"What does {cand.filename} explain regarding {' '.join(keywords[:4])}?"
        cases.append(
            EvalCaseInput(
                question=question,
                expected_keywords=keywords[:4],
                relevant_document_names=[cand.filename],
                should_abstain=False,
            )
        )
        if len(cases) >= 5:
            break

    # Include an unanswerable abstention test case
    cases.append(
        EvalCaseInput(
            question="What is the classified cryogenic fusion reactor launch code for Mars Orbital Station 9?",
            expected_keywords=[],
            relevant_document_names=[],
            should_abstain=True,
        )
    )
    return cases


def run_evaluation_experiment(
    *,
    db: Session,
    user_id: str,
    user_role: str,
    payload: EvaluateRequest,
) -> RagExperimentRun:
    settings = get_settings()
    cases = payload.cases if payload.cases else _auto_build_eval_cases(db, user_id, user_role)

    # Load all user docs & re-chunk/re-embed in memory if testing alternate chunking/embedding config
    doc_query = db.query(Document)
    if user_role != "admin":
        doc_query = doc_query.filter(Document.owner_id == user_id)
    docs = doc_query.all()

    if not docs:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No documents available for evaluation.",
        )

    # Build experiment candidate pool according to requested chunk_strategy / embedding_backend
    candidates: List[ChunkCandidate] = []
    for doc in docs:
        chunks = doc.chunks
        if doc.chunk_strategy == payload.chunk_strategy and payload.embedding_backend in doc.embedding_backend:
            for ch in chunks:
                candidates.append(
                    ChunkCandidate(
                        chunk_id=ch.id,
                        document_id=doc.id,
                        filename=doc.filename,
                        page_number=ch.page_number,
                        chunk_index=ch.chunk_index,
                        content=ch.content,
                        embedding=ch.embedding or [],
                    )
                )
        else:
            # Re-chunk from stored full text per page
            from app.modules.trustlens.parser import ParsedPage

            page_map: Dict[int, List[str]] = {}
            for ch in sorted(chunks, key=lambda x: x.chunk_index):
                page_map.setdefault(ch.page_number, []).append(ch.content)
            pages = [ParsedPage(page_number=p, text="\n".join(texts)) for p, texts in sorted(page_map.items())]
            re_chunks = chunk_pages(pages, strategy=payload.chunk_strategy, chunk_size=doc.chunk_size, chunk_overlap=doc.chunk_overlap)
            vecs, _ = embed_texts(
                [rc.content for rc in re_chunks],
                backend=payload.embedding_backend,
                model_name=settings.EMBEDDING_MODEL,
            )
            for rc, vec in zip(re_chunks, vecs):
                candidates.append(
                    ChunkCandidate(
                        chunk_id=f"{doc.id}:{payload.chunk_strategy}:{rc.chunk_index}",
                        document_id=doc.id,
                        filename=doc.filename,
                        page_number=rc.page_number,
                        chunk_index=rc.chunk_index,
                        content=rc.content,
                        embedding=vec,
                    )
                )

    per_case_metrics: List[Dict[str, float]] = []
    per_case_details: List[Dict[str, Any]] = []

    for case in cases:
        fresh_pool = [
            ChunkCandidate(
                chunk_id=c.chunk_id,
                document_id=c.document_id,
                filename=c.filename,
                page_number=c.page_number,
                chunk_index=c.chunk_index,
                content=c.content,
                embedding=c.embedding,
            )
            for c in candidates
        ]
        retrieved, reranker_used = retrieve_chunks(
            query=case.question,
            candidates=fresh_pool,
            strategy=payload.retrieval_strategy,
            top_k=payload.top_k,
            rerank=payload.rerank,
            embedding_backend=payload.embedding_backend,
        )
        generated = generate_grounded_answer(
            question=case.question,
            passages=retrieved,
            abstention_threshold=payload.abstention_threshold,
        )

        # Determine ground-truth relevant chunks
        relevant_names = {n.lower() for n in case.relevant_document_names}
        relevant_chunk_ids: Set[str] = set()
        for c in candidates:
            name_match = not relevant_names or c.filename.lower() in relevant_names
            kw_match = True
            if case.expected_keywords:
                c_lower = c.content.lower()
                kw_match = any(kw.lower() in c_lower for kw in case.expected_keywords)
            if not case.should_abstain and name_match and kw_match:
                relevant_chunk_ids.add(c.chunk_id)

        retrieved_ids = [p.chunk_id for p in retrieved]
        retrieved_is_rel = [cid in relevant_chunk_ids for cid in retrieved_ids]
        cited_ids = [c["chunk_id"] for c in generated.citations]

        m_recall = 1.0 if case.should_abstain else recall_at_k(retrieved_ids, relevant_chunk_ids, payload.top_k)
        m_mrr = 1.0 if case.should_abstain else mrr_score(retrieved_ids, relevant_chunk_ids)
        m_ndcg = 1.0 if case.should_abstain else ndcg_at_k(retrieved_ids, relevant_chunk_ids, payload.top_k)
        m_faith = generated.faithfulness_score
        m_ans_rel = answer_relevance(case.question, generated.answer, generated.abstained, case.should_abstain)
        m_ctx_prec = 1.0 if case.should_abstain else context_precision(retrieved_is_rel)
        m_ctx_rec = 1.0 if case.should_abstain else context_recall([p.content for p in retrieved], case.expected_keywords)
        m_cit_corr = citation_correctness(cited_ids, relevant_chunk_ids, generated.abstained, case.should_abstain)
        m_abs_acc = abstention_accuracy(generated.abstained, case.should_abstain)

        row_metrics = {
            "recall_at_k": m_recall,
            "mrr": m_mrr,
            "ndcg": m_ndcg,
            "faithfulness": m_faith,
            "answer_relevance": m_ans_rel,
            "context_precision": m_ctx_prec,
            "context_recall": m_ctx_rec,
            "citation_correctness": m_cit_corr,
            "abstention_accuracy": m_abs_acc,
        }
        per_case_metrics.append(row_metrics)
        per_case_details.append(
            {
                "question": case.question,
                "should_abstain": case.should_abstain,
                "abstained": generated.abstained,
                "reranker_used": reranker_used,
                "metrics": row_metrics,
            }
        )

    agg = aggregate_metrics(per_case_metrics)

    run = RagExperimentRun(
        user_id=user_id,
        name=payload.experiment_name,
        config={
            "retrieval_strategy": payload.retrieval_strategy,
            "chunk_strategy": payload.chunk_strategy,
            "embedding_backend": payload.embedding_backend,
            "rerank": payload.rerank,
            "top_k": payload.top_k,
            "abstention_threshold": payload.abstention_threshold,
            "llm_model": payload.llm_model_label or settings.LLM_MODEL,
            "prompt_variant": payload.prompt_variant,
        },
        metrics=agg,
        per_case_results=per_case_details,
        case_count=len(cases),
    )
    db.add(run)
    db.commit()
    db.refresh(run)

    record_activity(
        db,
        module="trustlens",
        action="run_evaluation",
        detail=f"Completed '{run.name}' ({run.case_count} cases, faithfulness={agg.get('faithfulness', 0)}).",
        user_id=user_id,
    )
    return run
