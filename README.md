# AI Engineering Lab

A unified portfolio monorepo containing three production-oriented, independently demonstrable AI engineering platforms powered by a shared FastAPI backend, persistent SQLAlchemy database, and React + TypeScript enterprise dashboard:

1. **TrustLens AI** — Evidence-Grounded RAG and LLM Evaluation Platform
2. **CortexAI** — Multi-Agent Research and Decision Intelligence Platform
3. **AI Production Sentinel** — ML-Powered Incident Detection and Root Cause Analysis Platform

---

## Repository Layout

```text
ai-engineering-lab/
├── backend/
│   ├── app/
│   │   ├── main.py
│   │   ├── core/               # Config, structured logging, bcrypt/JWT security, RBAC
│   │   ├── api/                # Shared /api/health, /api/auth, /api/dashboard/summary
│   │   ├── database/           # SQLAlchemy engine & session management
│   │   ├── models/             # User & ActivityLog ORM models
│   │   ├── schemas/            # Shared Pydantic schemas
│   │   ├── services/           # LLM provider abstraction & activity recording
│   │   ├── ml/                 # Dense embedding engine & cosine similarity
│   │   ├── evaluation/         # Recall@K, MRR, nDCG, precision/recall, faithfulness
│   │   └── modules/
│   │       ├── trustlens/      # PDF/DOCX/TXT/MD ingestion, chunking, hybrid RAG, eval
│   │       ├── cortex/         # 5-agent orchestrator, state traces, Markdown reports
│   │       └── sentinel/       # Log ingestion, Isolation Forest, Z-Score, RCA, eval
│   ├── tests/                  # Automated pytest suite
│   └── requirements.txt
├── frontend/                   # React + TypeScript + Vite + Tailwind + Recharts
├── datasets/                   # Synthetic labeled telemetry logs for Sentinel
├── sample_documents/           # Sample MD/TXT corpus for TrustLens & CortexAI demos
├── scripts/                    # Dataset generation and seeding utilities
├── infrastructure/             # Backend/Frontend Dockerfiles & Nginx proxy config
├── docker-compose.yml
├── ARCHITECTURE.md
├── DEVELOPMENT_STATUS.md
└── .env.example
```

---

## Quick Start (Local Development)

### 1. Environment Setup
Copy `.env.example` to `.env` if you want to customize secrets, PostgreSQL DSN, or OpenAI-compatible API keys. By default, the backend runs cleanly with SQLite (`ai_lab.db`) and `LLM_PROVIDER=deterministic_demo` (zero external API keys required, and never fabricates external LLM calls).

### 2. Start the Backend (FastAPI)
```bash
cd backend
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
API docs are available at `http://127.0.0.1:8000/docs`.

### 3. Start the Frontend (React + Vite)
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`, register an account, and explore all three platforms.

### 4. Run Automated Tests
```bash
cd backend
python -m pytest -v
```

---

## Demonstration Guide

### Workflow 1: TrustLens AI (Evidence-Grounded RAG & Evaluation)
1. Open **TrustLens AI → Documents**.
2. Upload files from `sample_documents/` (`rag_architecture_notes.md`, `llm_evaluation_guide.md`, `incident_response_playbook.txt`).
3. Switch to **Q&A & Citations**, select **Hybrid** retrieval with **Reranking** enabled, and ask:
   - *"How does hybrid retrieval balance BM25 and semantic vectors?"*
   - Inspect inline citations `[1]`, claim-level faithfulness checks, and BM25/Semantic/Rerank scores.
4. Test abstention by asking an unrelated question (e.g., *"What is the launch code for Mars Orbital Station 9?"*).
5. Open **Experiments** and run evaluations comparing `hybrid` vs `bm25` vs `semantic` and `recursive` vs `fixed` chunking.

### Workflow 2: CortexAI (Multi-Agent Research)
1. Open **CortexAI**.
2. Enter a research objective such as: *"Compare hybrid retrieval vs BM25 trade-offs and explain latency vs precision."*
3. Click **Launch Research**.
4. Inspect the **Agent Execution Timeline** (`PlannerAgent` → `ResearchAgent` → `AnalysisAgent` → `VerificationAgent` → `ReportAgent`), **Evidence** audit, and **Final Report** viewer, then click **Export MD** to download the Markdown report.

### Workflow 3: AI Production Sentinel (ML Anomaly Detection & RCA)
1. Open **Prod Sentinel**.
2. Upload `datasets/sentinel_production_logs.csv` (96 labeled production telemetry logs with 3 injected failure scenarios).
3. Inspect the **Latency & Anomaly Score Timeline** and click **Retrain & Rescore** or **Benchmark Detectors**.
4. Review grouped **Detected Incidents**, examine unconfirmed **Root Cause Hypotheses** vs **Potential Remediation Actions**, and submit operator feedback (`true_positive` / `false_positive` + confirmed root cause).

---

## Docker & AWS Deployment Guide

### Local Docker Compose
```bash
docker compose up --build
```
- Frontend: `http://localhost:3000`
- Backend API: `http://localhost:8000`
- PostgreSQL + pgvector: `localhost:5432`

### AWS Production Architecture (Recommended)
1. **Compute**: Deploy `infrastructure/Dockerfile.backend` to **Amazon ECS (Fargate)** behind an **Application Load Balancer (ALB)** with HTTPS (ACM).
2. **Frontend**: Build `frontend/` static assets (`npm run build`) and host on **Amazon S3 + CloudFront** (or serve via the Nginx container on ECS).
3. **Database**: Use **Amazon RDS for PostgreSQL 16** (with `pgvector` extension enabled) and store `DATABASE_URL` in **AWS Secrets Manager**.
4. **Object Storage**: Configure `AWS_S3_BUCKET` for uploaded documents and persisted Sentinel `.joblib` model artifacts.
5. **Observability**: Ship JSON structured logs from `app/core/logging.py` to **Amazon CloudWatch Logs** and optional experiment tracking to an **MLflow** server.
