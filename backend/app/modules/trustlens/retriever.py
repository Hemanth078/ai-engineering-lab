"""TrustLens hybrid retrieval: BM25 keyword search, semantic cosine search, and reranking."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

from rank_bm25 import BM25Okapi

from app.core.config import get_settings
from app.core.logging import get_logger
from app.evaluation.rag_metrics import tokenize
from app.ml.embeddings import cosine_similarities, embed_texts

logger = get_logger(__name__)


@dataclass
class ChunkCandidate:
    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    chunk_index: int
    content: str
    embedding: List[float]
    bm25_score: float = 0.0
    semantic_score: float = 0.0
    combined_score: float = 0.0
    rerank_score: Optional[float] = None
    highlight_spans: List[str] = field(default_factory=list)


def _min_max_normalize(scores: List[float]) -> List[float]:
    if not scores:
        return []
    lo = min(scores)
    hi = max(scores)
    if hi <= lo:
        return [1.0 if s > 0 else 0.0 for s in scores]
    return [(s - lo) / (hi - lo) for s in scores]


def _extract_highlight_spans(query: str, content: str, max_spans: int = 3) -> List[str]:
    q_tokens = set(tokenize(query))
    if not q_tokens:
        return []
    sentences = re.split(r"(?<=[.!?])\s+|\n+", content.strip())
    scored: List[Tuple[float, str]] = []
    for sent in sentences:
        s = sent.strip()
        if len(s) < 12:
            continue
        s_tokens = set(tokenize(s))
        if not s_tokens:
            continue
        overlap = len(q_tokens & s_tokens) / max(1, len(q_tokens))
        if overlap > 0:
            scored.append((overlap, s[:260]))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [s for _, s in scored[:max_spans]]


@lru_cache(maxsize=1)
def _load_cross_encoder(model_name: str):
    from sentence_transformers import CrossEncoder  # type: ignore

    return CrossEncoder(model_name)


def _cross_feature_rerank(query: str, candidates: List[ChunkCandidate]) -> Tuple[List[ChunkCandidate], str]:
    settings = get_settings()
    if settings.RERANKER_ENABLED:
        try:
            ce = _load_cross_encoder(settings.RERANKER_MODEL)
            pairs = [(query, c.content) for c in candidates]
            raw_scores = ce.predict(pairs)
            norm_scores = _min_max_normalize([float(s) for s in raw_scores])
            for cand, rscore in zip(candidates, norm_scores):
                cand.rerank_score = round(float(rscore), 4)
                cand.combined_score = round(0.65 * rscore + 0.35 * cand.combined_score, 4)
            candidates.sort(key=lambda c: c.combined_score, reverse=True)
            return candidates, f"cross_encoder:{settings.RERANKER_MODEL}"
        except Exception as exc:
            logger.warning("CrossEncoder unavailable (%s); using cross_feature_reranker.", exc)

    q_tokens = tokenize(query)
    q_set = set(q_tokens)
    q_bigrams = set(zip(q_tokens, q_tokens[1:])) if len(q_tokens) > 1 else set()

    for cand in candidates:
        c_tokens = tokenize(cand.content)
        c_set = set(c_tokens)
        c_bigrams = set(zip(c_tokens, c_tokens[1:])) if len(c_tokens) > 1 else set()

        term_cov = len(q_set & c_set) / max(1, len(q_set))
        bigram_cov = len(q_bigrams & c_bigrams) / max(1, len(q_bigrams)) if q_bigrams else term_cov
        exact_phrase = 1.0 if query.lower().strip() in cand.content.lower() else 0.0

        rscore = min(
            1.0,
            0.45 * term_cov + 0.25 * bigram_cov + 0.15 * exact_phrase + 0.15 * cand.combined_score,
        )
        cand.rerank_score = round(float(rscore), 4)
        cand.combined_score = round(0.6 * rscore + 0.4 * cand.combined_score, 4)

    candidates.sort(key=lambda c: c.combined_score, reverse=True)
    return candidates, "cross_feature_reranker"


def retrieve_chunks(
    *,
    query: str,
    candidates: List[ChunkCandidate],
    strategy: str = "hybrid",
    top_k: int = 5,
    rerank: bool = False,
    alpha: float = 0.6,
    embedding_backend: str = "hash_dense_384",
) -> Tuple[List[ChunkCandidate], str]:
    """Retrieve and rank chunks using BM25, semantic search, or hybrid fusion."""
    if not candidates:
        return [], "none"

    q_tokens = tokenize(query)
    tokenized_corpus = [tokenize(c.content) for c in candidates]

    # BM25 raw scores
    bm25_raw: List[float] = [0.0] * len(candidates)
    if any(tokenized_corpus) and q_tokens:
        bm25 = BM25Okapi(tokenized_corpus)
        bm25_raw = [float(max(0.0, s)) for s in bm25.get_scores(q_tokens)]
    bm25_norm = _min_max_normalize(bm25_raw)

    # Semantic cosine scores
    q_vecs, _ = embed_texts([query], backend=embedding_backend)
    q_vec = q_vecs[0] if q_vecs else []
    sem_raw = cosine_similarities(q_vec, [c.embedding for c in candidates])

    for idx, cand in enumerate(candidates):
        cand.bm25_score = round(float(bm25_norm[idx]), 4)
        cand.semantic_score = round(float(sem_raw[idx]), 4)

        if strategy == "bm25":
            # Combine normalized BM25 with raw term overlap so weak matches don't inflate to 1.0
            q_set = set(q_tokens)
            c_set = set(tokenized_corpus[idx])
            overlap_ratio = len(q_set & c_set) / max(1, len(q_set))
            cand.combined_score = round(0.65 * cand.bm25_score + 0.35 * overlap_ratio if bm25_raw[idx] > 0 else 0.0, 4)
        elif strategy == "semantic":
            cand.combined_score = round(cand.semantic_score, 4)
        else:  # hybrid
            # Weight semantic and BM25, anchored by real signal strength
            bm25_signal = cand.bm25_score if bm25_raw[idx] > 0 else 0.0
            cand.combined_score = round(alpha * cand.semantic_score + (1.0 - alpha) * bm25_signal, 4)

        cand.highlight_spans = _extract_highlight_spans(query, cand.content)

    # Sort descending and take pool for optional reranking
    candidates.sort(key=lambda c: c.combined_score, reverse=True)
    pool_size = min(len(candidates), max(top_k * 3, top_k + 5))
    pool = candidates[:pool_size]

    reranker_backend = "none"
    if rerank and pool:
        pool, reranker_backend = _cross_feature_rerank(query, pool)

    return pool[:top_k], reranker_backend
