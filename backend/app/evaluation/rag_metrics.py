"""RAG retrieval and generation evaluation metrics."""

from __future__ import annotations

import math
import re
from typing import Dict, Iterable, List, Sequence, Set

TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


def tokenize(text: str) -> List[str]:
    return [t for t in TOKEN_RE.findall((text or "").lower()) if len(t) > 1]


def recall_at_k(retrieved_ids: Sequence[str], relevant_ids: Set[str], k: int) -> float:
    if not relevant_ids:
        return 1.0 if not retrieved_ids else 0.0
    top_k = retrieved_ids[:k]
    hits = sum(1 for doc_id in top_k if doc_id in relevant_ids)
    return round(hits / len(relevant_ids), 4)


def mrr_score(retrieved_ids: Sequence[str], relevant_ids: Set[str]) -> float:
    if not relevant_ids:
        return 0.0
    for idx, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_ids:
            return round(1.0 / idx, 4)
    return 0.0


def ndcg_at_k(retrieved_ids: Sequence[str], relevant_ids: Set[str], k: int) -> float:
    if not relevant_ids or k <= 0:
        return 0.0
    top_k = retrieved_ids[:k]
    dcg = 0.0
    for idx, doc_id in enumerate(top_k, start=1):
        rel = 1.0 if doc_id in relevant_ids else 0.0
        if rel > 0:
            dcg += rel / math.log2(idx + 1)

    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    if idcg == 0:
        return 0.0
    return round(dcg / idcg, 4)


def context_precision(retrieved_is_relevant: Sequence[bool]) -> float:
    if not retrieved_is_relevant:
        return 0.0
    return round(sum(1 for r in retrieved_is_relevant if r) / len(retrieved_is_relevant), 4)


def context_recall(retrieved_texts: Iterable[str], expected_facts: Sequence[str]) -> float:
    if not expected_facts:
        return 1.0
    joined_tokens = set(tokenize(" ".join(retrieved_texts)))
    if not joined_tokens:
        return 0.0

    covered = 0
    for fact in expected_facts:
        fact_tokens = set(tokenize(fact))
        if not fact_tokens:
            covered += 1
            continue
        overlap = len(fact_tokens & joined_tokens) / len(fact_tokens)
        if overlap >= 0.5:
            covered += 1
    return round(covered / len(expected_facts), 4)


def answer_relevance(question: str, answer: str, abstained: bool, should_abstain: bool) -> float:
    if abstained:
        return 1.0 if should_abstain else 0.0
    q_tokens = set(tokenize(question))
    a_tokens = set(tokenize(answer))
    if not q_tokens or not a_tokens:
        return 0.0
    overlap = len(q_tokens & a_tokens) / len(q_tokens)
    length_factor = min(1.0, len(a_tokens) / 12.0)
    return round(min(1.0, 0.7 * overlap + 0.3 * length_factor), 4)


def citation_correctness(
    cited_chunk_ids: Sequence[str],
    relevant_chunk_ids: Set[str],
    abstained: bool,
    should_abstain: bool,
) -> float:
    if abstained:
        return 1.0 if should_abstain and not cited_chunk_ids else 0.0
    if not cited_chunk_ids:
        return 0.0
    if not relevant_chunk_ids:
        return 0.0
    correct = sum(1 for cid in cited_chunk_ids if cid in relevant_chunk_ids)
    return round(correct / len(cited_chunk_ids), 4)


def abstention_accuracy(abstained: bool, should_abstain: bool) -> float:
    return 1.0 if abstained == should_abstain else 0.0


def aggregate_metrics(rows: List[Dict[str, float]]) -> Dict[str, float]:
    if not rows:
        return {}
    keys = rows[0].keys()
    return {
        k: round(sum(row[k] for row in rows) / len(rows), 4)
        for k in keys
    }
