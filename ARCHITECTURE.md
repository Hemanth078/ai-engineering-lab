# Architecture — AI Engineering Lab

## 1. High-Level System Architecture

AI Engineering Lab is organized as a modular monorepo with a unified **FastAPI** backend, **SQLAlchemy** persistence layer (SQLite default, PostgreSQL/pgvector production-ready), and a **React + TypeScript** single-page application.

```text
[React + Vite + Tailwind + Recharts SPA]
                 │  HTTP / JSON + JWT Bearer
                 ▼
       [FastAPI Application (app/main.py)]
        ├── /api/auth/* & /api/dashboard/*
        ├── /api/trustlens/*  ──► Parser ─► Chunker ─► Embeddings ─► Hybrid Retriever ─► Grounded Generator ─► Evaluator
        ├── /api/cortex/*     ──► Planner ─► Research ─► Analysis ─► Verification ─► Report Agent
        └── /api/sentinel/*   ──► CSV/JSON Log Ingest ─► Feature Extractor ─► IsolationForest / Z-Score ─► Incident Grouper ─► RCA
                 │
                 ▼
  [SQLAlchemy ORM] ──► SQLite (dev) / PostgreSQL + pgvector (prod)
  [Artifact Store] ──► Local ./data/uploads & ./data/sentinel_models (or AWS S3)
```

## 2. Core Cross-Cutting Layers

- **Authentication & RBAC (`app/core/security.py`)**: Uses `bcrypt` password hashing (cost 12) and HS256 JWT tokens (`PyJWT`). Supports `admin`, `engineer`, and `viewer` roles. Document and research task ownership is enforced per user (admins have global read scope).
- **File & Path Safety**: Filenames are sanitized via regex stripping, extensions are whitelisted (`pdf`, `docx`, `txt`, `md` for TrustLens; `csv` for Sentinel), file sizes are bounded (`MAX_UPLOAD_SIZE_MB`), and paths are verified via `safe_resolve_path`.
- **LLM Provider Abstraction (`app/services/llm_provider.py`)**: Supports `openai_compatible`, `local_hf`, and `deterministic_demo` modes. When no external model key is configured, responses are deterministically synthesized strictly from retrieved evidence and explicitly labeled `is_demo_mode=true`.

## 3. Module Design

### TrustLens AI (`app/modules/trustlens/`)
- **Ingestion**: `parser.py` extracts page-attributed text from PDF (`pypdf`), DOCX (`python-docx`), TXT, and Markdown. `chunker.py` supports fixed character windows and structure-aware recursive splitting.
- **Embeddings & Retrieval**: `app/ml/embeddings.py` generates deterministic 384-d L2-normalized dense embeddings (`hash_dense_384`) or optional `SentenceTransformer` vectors. `retriever.py` supports `bm25` (`rank_bm25`), `semantic` cosine search, `hybrid` fusion, and optional `CrossEncoder` / `cross_feature_reranker`.
- **Verification & Evaluation**: `generator.py` checks retrieval thresholds for abstention and runs sentence-level claim verification against retrieved passages. `app/evaluation/rag_metrics.py` computes Recall@K, MRR, nDCG, Faithfulness, Answer Relevance, Context Precision, Context Recall, Citation Correctness, and Abstention Accuracy.

### CortexAI (`app/modules/cortex/`)
- **Bounded 5-Agent Pipeline**: `PlannerAgent` → `ResearchAgent` → `AnalysisAgent` → `VerificationAgent` → `ReportAgent`.
- **State & Reliability**: Every stage updates an explicit `ResearchPipelineState` Pydantic model, executes within `execute_with_retry_and_timeout`, records latency and attempt counts into `AgentStepTrace`, and persists final structured reports (`ResearchReport`) exportable as Markdown.
- **Honest Tooling**: Never claims to browse external websites unless an external search tool is configured; explicitly documents local TrustLens knowledge-base grounding.

### AI Production Sentinel (`app/modules/sentinel/`)
- **Feature Engineering**: Extracts 9 numerical & temporal features (`latency_ms`, `error_rate`, `cpu_pct`, `memory_pct`, numeric severity, 5xx/4xx indicators, hour-of-day, and relative service latency ratio).
- **Models**: `IsolationForestDetector` (scikit-learn `StandardScaler` + `IsolationForest`) and `StatisticalZScoreDetector`, persisted via `joblib`.
- **Incident Grouping & RCA**: Clusters anomalous events per service within a 15-minute sliding window, assigns rule-based severity (`low`, `medium`, `high`, `critical`), generates evidence-backed root cause hypotheses explicitly flagged `is_confirmed=false`, and records operator `true_positive` / `false_positive` feedback.
