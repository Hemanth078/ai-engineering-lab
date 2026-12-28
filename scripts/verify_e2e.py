"""Live end-to-end verification script against running FastAPI + Vite servers."""

import pathlib
import sys
import time
import httpx


def wait_for_url(url: str, timeout_s: float = 30.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            r = httpx.get(url, timeout=2.0)
            if r.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"Timed out waiting for {url}")


def main() -> int:
    root = pathlib.Path(__file__).resolve().parent.parent
    base = "http://127.0.0.1:8000"
    fe_url = "http://127.0.0.1:5173"

    wait_for_url(f"{base}/api/health", timeout_s=35.0)
    wait_for_url(fe_url, timeout_s=20.0)

    with httpx.Client(base_url=base, timeout=30.0) as c:
        h = c.get("/api/health")
        assert h.status_code == 200, h.text

        reg = c.post(
            "/api/auth/register",
            json={
                "email": "demo@ailab.dev",
                "username": "demo_eng",
                "password": "DemoPassword123!",
                "role": "engineer",
            },
        )
        if reg.status_code == 409:
            reg = c.post(
                "/api/auth/login",
                json={"username_or_email": "demo_eng", "password": "DemoPassword123!"},
            )
        assert reg.status_code in (200, 201), reg.text
        hdr = {"Authorization": f"Bearer {reg.json()['access_token']}"}

        # 1. TrustLens: Upload sample documents, query, and evaluate
        for p in sorted((root / "sample_documents").iterdir()):
            up = c.post("/api/trustlens/documents/upload", headers=hdr, files={"file": (p.name, p.read_bytes())})
            assert up.status_code == 201, up.text

        q = c.post(
            "/api/trustlens/query",
            headers=hdr,
            json={
                "question": "How does hybrid retrieval balance BM25 and semantic vectors?",
                "retrieval_strategy": "hybrid",
                "top_k": 4,
                "rerank": True,
                "abstention_threshold": 0.15,
            },
        )
        assert q.status_code == 200 and not q.json()["abstained"], q.text

        ev = c.post(
            "/api/trustlens/evaluate",
            headers=hdr,
            json={
                "experiment_name": "Live E2E Hybrid Benchmark",
                "retrieval_strategy": "hybrid",
                "chunk_strategy": "recursive",
                "embedding_backend": "hash_dense_384",
                "rerank": True,
                "top_k": 5,
                "abstention_threshold": 0.18,
            },
        )
        assert ev.status_code == 200, ev.text

        # 2. CortexAI: Launch 5-agent research and export Markdown report
        cx = c.post(
            "/api/cortex/research",
            headers=hdr,
            json={
                "query": "Compare hybrid retrieval vs BM25 and explain latency trade-offs",
                "max_iterations": 4,
                "timeout_seconds": 30,
                "top_k_per_subtask": 3,
            },
        )
        assert cx.status_code == 201 and cx.json()["status"] == "completed", cx.text
        report_id = cx.json()["report"]["id"]
        md = c.get(f"/api/cortex/reports/{report_id}/export", headers=hdr)
        assert md.status_code == 200 and "# Research Brief:" in md.text

        # 3. Sentinel: Upload CSV logs, evaluate detectors, and submit incident feedback
        csv_bytes = (root / "datasets" / "sentinel_production_logs.csv").read_bytes()
        sn_up = c.post(
            "/api/sentinel/logs/upload",
            headers=hdr,
            files={"file": ("sentinel_production_logs.csv", csv_bytes, "text/csv")},
            data={"model_type": "isolation_forest", "group_incidents": "true"},
        )
        assert sn_up.status_code == 201 and sn_up.json()["ingested_count"] == 96, sn_up.text

        sn_ev = c.get("/api/sentinel/evaluate?model_type=isolation_forest", headers=hdr)
        assert sn_ev.status_code == 200, sn_ev.text

        incs = c.get("/api/sentinel/incidents", headers=hdr)
        assert incs.status_code == 200 and len(incs.json()) >= 1, incs.text
        fb = c.post(
            f"/api/sentinel/incidents/{incs.json()[0]['id']}/feedback",
            headers=hdr,
            json={"feedback_label": "true_positive", "notes": "Verified in live E2E test"},
        )
        assert fb.status_code == 200, fb.text

        # 4. Dashboard summary & frontend check
        dash = c.get("/api/dashboard/summary", headers=hdr)
        assert dash.status_code == 200, dash.text
        fe_resp = httpx.get(fe_url, timeout=10.0)
        assert fe_resp.status_code == 200 and "AI Engineering Lab" in fe_resp.text

        print(
            "LIVE E2E VERIFICATION PASSED:",
            {
                "trustlens_faithfulness": q.json()["faithfulness_score"],
                "trustlens_eval": ev.json()["metrics"],
                "cortex_steps": len(cx.json()["steps"]),
                "sentinel_eval_f1": sn_ev.json()["f1_score"],
                "sentinel_incidents": len(incs.json()),
                "dashboard_docs": dash.json()["trustlens_summary"]["documents"],
                "frontend_status": fe_resp.status_code,
            },
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
