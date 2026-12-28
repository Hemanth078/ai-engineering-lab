
# AI Engineering Lab

An AI-powered engineering platform featuring three practical AI systems built with Python, FastAPI, React, and TypeScript.

The project demonstrates how modern AI engineering concepts can be applied to real-world problems, including document intelligence, multi-agent research, and production log monitoring.

## Projects

### 1. TrustLens AI — Evidence-Grounded Document Intelligence

A Retrieval-Augmented Generation (RAG) application that allows users to ask questions about uploaded documents and receive answers supported by relevant evidence.

**Key features**
- Document-based question answering.
- Retrieval-Augmented Generation (RAG).
- Evidence-backed answers with citations.
- Hybrid document retrieval.
- Abstention when sufficient evidence is unavailable.

### 2. CortexAI — Multi-Agent Research System

A multi-agent AI workflow designed to research topics, analyze findings, verify information, and generate structured reports.

**Agents**
- Planner Agent
- Research Agent
- Analysis Agent
- Verification Agent
- Report Agent

**Key features**
- Coordinated multi-agent workflow.
- Research and evidence synthesis.
- Verification of findings.
- Structured reports and recommendations.

### 3. AI Production Sentinel — Log Anomaly Detection

An AI-powered monitoring module designed to identify unusual patterns in application logs and help detect potential production incidents.

**Key features**
- Log anomaly detection.
- Isolation Forest and statistical detection.
- Incident grouping.
- Monitoring-oriented analysis.

---

## Technology Stack

**Backend:** Python, FastAPI, SQLAlchemy, SQLite

**Frontend:** React, TypeScript, Vite, Tailwind CSS

**AI/ML:** Google Gemini, RAG, embeddings, hybrid retrieval, reranking, multi-agent workflows, scikit-learn, Isolation Forest

**Testing and Deployment:** Pytest, Docker, Nginx


---

## System Architecture

The platform is organized into three independent AI modules that share a common full-stack foundation.

```text
                  AI ENGINEERING LAB
                         |
          +--------------+--------------+
          |              |              |
      TrustLens AI     CortexAI     Production Sentinel
          |              |              |
       RAG Pipeline   Multi-Agent    Log Processing
          |           Workflow           |
       Retrieval          |          Anomaly Detection
          |           Research            |
       Evidence       Verification     Incident Grouping
       Validation          |              |
          |             Reports        Monitoring
          |
       Citations
          |
       Answers
```

## Project Structure

```text
ai-engineering-lab/
|
+-- backend/
|   +-- app/
|   |   +-- core/
|   |   +-- modules/
|   |   +-- api/
|   |   +-- main.py
|   +-- tests/
|   +-- requirements.txt
|   +-- .env.example
|
+-- frontend/
|   +-- src/
|   +-- public/
|   +-- package.json
|
+-- docs/
|
+-- .gitignore
+-- README.md
```

*Note: This is a simplified overview of the repository structure.*

## Getting Started

### Prerequisites

- Python 3.10 or later
- Node.js and npm
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/Hemanth078/ai-engineering-lab.git
cd ai-engineering-lab
```

### 2. Set Up the Backend

```powershell
cd backend

python -m venv venv

.\venv\Scripts\Activate.ps1

pip install -r requirements.txt

Copy-Item ..\.env.example .env
```

Configure your environment variables in `backend/.env` if required.

### 3. Start the Backend

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Backend API: http://127.0.0.1:8000

API Documentation: http://127.0.0.1:8000/docs

### 4. Set Up the Frontend

Open a second terminal:

```bash
cd frontend

npm install

npm run dev
```

Open the local URL displayed by Vite in your terminal.


---

## Running Tests

Run the backend test suite:

```bash
cd backend

pytest
```

## Engineering Highlights

This project focuses on practical AI engineering principles:

- **Grounded AI responses:** Using retrieved evidence to support generated answers.
- **Reliable retrieval:** Combining retrieval strategies to improve document search.
- **Multi-agent orchestration:** Separating research, analysis, verification, and reporting responsibilities.
- **Anomaly detection:** Applying machine learning techniques to identify unusual log patterns.
- **Backend engineering:** Building REST APIs using FastAPI.
- **Testing:** Validating application functionality with Pytest.

## Future Improvements

- Add more document formats and retrieval strategies.
- Improve agent evaluation and workflow observability.
- Introduce real-time production monitoring.
- Expand automated testing and deployment workflows.

## Author

**Hemanth Grandhisila**

B.E. Information Technology | 2027

GitHub: [Hemanth078](https://github.com/Hemanth078)

---

If you find this project interesting, feel free to explore the repository and share feedback!
