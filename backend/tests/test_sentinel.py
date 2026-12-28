"""Automated tests for AI Production Sentinel: log ingestion, ML detection, incident grouping, feedback, and evaluation."""

from pathlib import Path
from tests.conftest import register_and_get_headers


def test_sentinel_csv_ingestion_training_incident_grouping_and_evaluation(client):
    headers = register_and_get_headers(client, "sn_tester", "sn@example.com")

    dataset_path = Path(__file__).resolve().parents[2] / "datasets" / "sentinel_production_logs.csv"
    assert dataset_path.exists(), f"Missing synthetic dataset at {dataset_path}"

    # 1. Upload synthetic CSV logs
    with dataset_path.open("rb") as f:
        up = client.post(
            "/api/sentinel/logs/upload",
            headers=headers,
            files={"file": ("sentinel_production_logs.csv", f, "text/csv")},
            data={"model_type": "isolation_forest", "group_incidents": "true"},
        )
    assert up.status_code == 201, up.text
    up_json = up.json()
    assert up_json["ingested_count"] == 96
    assert up_json["anomaly_count"] > 0
    assert up_json["incidents_created_or_updated"] >= 1

    # 2. Retrain Isolation Forest with calibrated contamination
    train_res = client.post(
        "/api/sentinel/train",
        headers=headers,
        json={
            "model_type": "isolation_forest",
            "contamination": 0.14,
            "zscore_threshold": 2.5,
            "rescore_existing": True,
        },
    )
    assert train_res.status_code == 200
    assert train_res.json()["trained_sample_count"] == 96

    # 3. Inspect grouped incidents & verify root cause suggestions are marked unconfirmed
    incs = client.get("/api/sentinel/incidents", headers=headers)
    assert incs.status_code == 200
    inc_list = incs.json()
    assert len(inc_list) >= 1
    first_id = inc_list[0]["id"]

    det = client.get(f"/api/sentinel/incidents/{first_id}", headers=headers)
    assert det.status_code == 200
    det_json = det.json()
    assert len(det_json["root_cause_hypotheses"]) >= 1
    assert det_json["root_cause_hypotheses"][0]["is_confirmed"] is False
    assert det_json["confirmed_root_cause"] is None

    # 4. Submit operator feedback
    fb = client.post(
        f"/api/sentinel/incidents/{first_id}/feedback",
        headers=headers,
        json={
            "feedback_label": "true_positive",
            "confirmed_root_cause": "Verified PgBouncer connection exhaustion",
            "notes": "Confirmed via pod metrics",
        },
    )
    assert fb.status_code == 200
    assert fb.json()["feedback_label"] == "true_positive"
    assert fb.json()["confirmed_root_cause"] == "Verified PgBouncer connection exhaustion"

    # 5. Evaluate Isolation Forest vs Statistical Z-Score
    ev = client.get("/api/sentinel/evaluate?model_type=isolation_forest", headers=headers)
    assert ev.status_code == 200
    ev_json = ev.json()
    assert ev_json["sample_count"] == 96
    assert ev_json["f1_score"] > 0.5
    assert len(ev_json["comparison"]) == 2

    # 6. Structured JSON log ingestion
    ing = client.post(
        "/api/sentinel/logs/ingest",
        headers=headers,
        json={
            "model_type": "statistical_zscore",
            "events": [
                {
                    "service_name": "api-gateway",
                    "severity": "CRITICAL",
                    "message": "Gateway timeout 504 storm",
                    "latency_ms": 2400.0,
                    "error_rate": 0.4,
                    "cpu_pct": 95.0,
                    "memory_pct": 88.0,
                    "status_code": 504,
                }
            ],
        },
    )
    assert ing.status_code == 201
    assert ing.json()["ingested_count"] == 1
