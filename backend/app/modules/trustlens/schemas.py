"""Pydantic schemas for TrustLens AI."""

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class DocumentOut(BaseModel):
    id: str
    filename: str
    file_type: str
    file_size_bytes: int
    page_count: int
    chunk_strategy: str
    chunk_size: int
    chunk_overlap: int
    embedding_backend: str
    chunk_count: int = 0
    doc_metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime

    model_config = {"from_attributes": True}


class ChunkPreview(BaseModel):
    id: str
    chunk_index: int
    page_number: int
    token_count: int
    content: str


class DocumentDetailOut(DocumentOut):
    chunks: List[ChunkPreview] = Field(default_factory=list)


class QueryRequest(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    retrieval_strategy: Literal["bm25", "semantic", "hybrid"] = "hybrid"
    top_k: int = Field(default=5, ge=1, le=20)
    rerank: bool = False
    abstention_threshold: float = Field(default=0.18, ge=0.0, le=1.0)
    document_ids: Optional[List[str]] = None
    alpha: float = Field(default=0.6, ge=0.0, le=1.0)
    system_prompt: Optional[str] = Field(default=None, max_length=1500)


class RetrievedPassage(BaseModel):
    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    chunk_index: int
    score: float
    bm25_score: float = 0.0
    semantic_score: float = 0.0
    rerank_score: Optional[float] = None
    content: str
    highlight_spans: List[str] = Field(default_factory=list)


class CitationOut(BaseModel):
    citation_index: int
    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    relevance_score: float
    quote: str


class ClaimVerificationOut(BaseModel):
    claim: str
    is_supported: bool
    support_score: float
    supporting_citation_indices: List[int] = Field(default_factory=list)


class QueryResponse(BaseModel):
    query_id: str
    question: str
    answer: str
    abstained: bool
    abstention_reason: Optional[str] = None
    retrieval_strategy: str
    rerank_enabled: bool
    reranker_backend: str
    provider_used: str
    model_used: str
    is_demo_mode: bool
    faithfulness_score: float
    unsupported_claim_count: int
    latency_ms: float
    citations: List[CitationOut]
    claims: List[ClaimVerificationOut]
    passages: List[RetrievedPassage]
    created_at: datetime


class QueryHistoryItem(BaseModel):
    id: str
    question: str
    answer: str
    retrieval_strategy: str
    rerank_enabled: bool
    abstained: bool
    faithfulness_score: float
    provider_used: str
    latency_ms: float
    created_at: datetime

    model_config = {"from_attributes": True}


class EvalCaseInput(BaseModel):
    question: str = Field(min_length=2)
    expected_keywords: List[str] = Field(default_factory=list)
    relevant_document_names: List[str] = Field(default_factory=list)
    should_abstain: bool = False


class EvaluateRequest(BaseModel):
    experiment_name: str = Field(default="RAG Evaluation Run", min_length=2, max_length=160)
    retrieval_strategy: Literal["bm25", "semantic", "hybrid"] = "hybrid"
    chunk_strategy: Literal["fixed", "recursive"] = "recursive"
    embedding_backend: Literal["hash_dense_384", "sentence_transformer"] = "hash_dense_384"
    rerank: bool = False
    top_k: int = Field(default=5, ge=1, le=20)
    abstention_threshold: float = Field(default=0.18, ge=0.0, le=1.0)
    llm_model_label: Optional[str] = None
    prompt_variant: str = Field(default="evidence_strict_v1", max_length=80)
    cases: Optional[List[EvalCaseInput]] = None


class ExperimentRunOut(BaseModel):
    id: str
    name: str
    config: Dict[str, Any]
    metrics: Dict[str, Any]
    per_case_results: List[Dict[str, Any]]
    case_count: int
    created_at: datetime

    model_config = {"from_attributes": True}
