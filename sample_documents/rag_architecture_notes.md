# Enterprise RAG Architecture & Hybrid Retrieval Guide

## 1. Hybrid Retrieval Design
Production Retrieval-Augmented Generation (RAG) systems combine sparse lexical matching (BM25) with dense semantic vector similarity. Sparse retrieval excels at exact identifier lookup, error codes, and rare domain acronyms, whereas dense embeddings capture paraphrased intent and conceptual similarity.

Reciprocal Rank Fusion (RRF) or min-max normalized linear combination balances both signals. Empirical benchmarks across enterprise technical corpora typically achieve higher Recall@5 and nDCG@5 with alpha between 0.55 and 0.70 compared to standalone BM25 or standalone semantic search.

## 2. Chunking Trade-offs
Fixed-size chunking splits text uniformly at character or token boundaries and is fast to index, but it can sever sentences mid-claim. Recursive character chunking prioritizes paragraph breaks, newlines, and sentence boundaries before falling back to smaller spans, preserving coherent semantic units and improving context precision.

Recommended baseline configuration:
- Chunk size: 450 to 600 characters for dense Q&A
- Chunk overlap: 60 to 100 characters to prevent boundary context loss
- Cross-encoder reranking over top-15 candidates down to top-5 reduces irrelevant passages before generation.

## 3. Faithfulness, Grounding, and Abstention
Hallucinations occur when a language model extrapolates beyond retrieved passages. Grounded RAG pipelines mitigate this by:
1. Requiring inline numbered citations mapped to exact chunk IDs and page numbers.
2. Performing claim-level verification to flag unsupported statements.
3. Enforcing abstention thresholds when top retrieval relevance falls below a calibrated confidence floor (e.g. 0.18).
4. Treating retrieved text as untrusted data to resist prompt injection payloads embedded inside uploaded documents.
