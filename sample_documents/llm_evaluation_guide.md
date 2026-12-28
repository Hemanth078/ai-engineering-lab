# LLM & RAG Evaluation Metrics Reference

## Retrieval Metrics
- **Recall@K**: Proportion of all ground-truth relevant chunks appearing in the top-K retrieved results.
- **Mean Reciprocal Rank (MRR)**: Average of 1/rank for the first relevant chunk per query, measuring how early useful evidence appears.
- **nDCG@K**: Normalized Discounted Cumulative Gain rewards placing relevant passages higher in the ranking using logarithmic position discounting.
- **Context Precision**: Fraction of retrieved passages that are genuinely relevant to the query.
- **Context Recall**: Fraction of expected factual concepts covered by the retrieved context window.

## Generation & Safety Metrics
- **Faithfulness**: Share of generated answer claims that can be verified directly against the retrieved passages without extrinsic fabrication.
- **Answer Relevance**: Alignment between the user question intent and the generated response.
- **Citation Correctness**: Percentage of inline citations that point to genuinely relevant supporting passages.
- **Abstention Accuracy**: Measures whether the system correctly abstains on unanswerable queries while still answering supported queries.

Note on latency trade-offs: Enabling cross-encoder reranking improves precision and MRR on complex multi-clause queries, though it increases end-to-end query latency compared to single-stage retrieval.
