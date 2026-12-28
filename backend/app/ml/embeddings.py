"""Embedding generation and similarity utilities.

Supports:
- `hash_dense_384`: Fast, deterministic 384-d dense embeddings via scikit-learn HashingVectorizer.
- `sentence_transformer`: Local/HuggingFace SentenceTransformer when installed and available.
"""

from __future__ import annotations

from functools import lru_cache
from typing import List, Tuple

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

from app.core.logging import get_logger

logger = get_logger(__name__)

_WORD_VECTORIZER = HashingVectorizer(
    n_features=384,
    analyzer="word",
    ngram_range=(1, 2),
    lowercase=True,
    alternate_sign=True,
    norm=None,
)

_CHAR_VECTORIZER = HashingVectorizer(
    n_features=384,
    analyzer="char_wb",
    ngram_range=(3, 5),
    lowercase=True,
    alternate_sign=True,
    norm=None,
)


@lru_cache(maxsize=2)
def _load_sentence_transformer(model_name: str):
    from sentence_transformers import SentenceTransformer  # type: ignore

    return SentenceTransformer(model_name)


def embed_texts(
    texts: List[str],
    backend: str = "hash_dense_384",
    model_name: str = "all-MiniLM-L6-v2",
) -> Tuple[List[List[float]], str]:
    """Return (embeddings, actual_backend_used)."""
    if not texts:
        return [], backend

    if backend == "sentence_transformer":
        try:
            model = _load_sentence_transformer(model_name)
            vecs = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
            return [[float(x) for x in row] for row in vecs], f"sentence_transformer:{model_name}"
        except Exception as exc:
            logger.warning(
                "SentenceTransformer '%s' unavailable (%s); using hash_dense_384 backend.",
                model_name,
                exc,
            )

    word_mat = _WORD_VECTORIZER.transform(texts).toarray()
    char_mat = _CHAR_VECTORIZER.transform(texts).toarray()
    combined = (0.72 * word_mat) + (0.28 * char_mat)
    norms = np.linalg.norm(combined, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    normalized = combined / norms
    return [[round(float(v), 6) for v in row] for row in normalized], "hash_dense_384"


def cosine_similarities(query_vec: List[float], doc_vecs: List[List[float]]) -> List[float]:
    """Compute cosine similarity between a query vector and a list of document vectors."""
    if not query_vec or not doc_vecs:
        return [0.0] * len(doc_vecs)

    q = np.asarray(query_vec, dtype=np.float32)
    q_norm = float(np.linalg.norm(q))
    if q_norm == 0.0:
        return [0.0] * len(doc_vecs)
    q = q / q_norm

    # Align dimensions defensively in case stored embeddings came from a different backend
    target_dim = q.shape[0]
    aligned = []
    for vec in doc_vecs:
        if len(vec) == target_dim:
            aligned.append(vec)
        elif len(vec) > target_dim:
            aligned.append(vec[:target_dim])
        else:
            aligned.append(vec + [0.0] * (target_dim - len(vec)))

    mat = np.asarray(aligned, dtype=np.float32)
    d_norms = np.linalg.norm(mat, axis=1, keepdims=True)
    d_norms = np.where(d_norms == 0, 1.0, d_norms)
    mat = mat / d_norms
    sims = mat @ q
    return [float(max(0.0, min(1.0, s))) for s in sims]
