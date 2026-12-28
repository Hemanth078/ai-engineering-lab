"""Generate reproducible synthetic production telemetry CSV for AI Production Sentinel."""

import csv
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path


def generate_sentinel_dataset(output_path: Path, seed: int = 42) -> int:
    rng = random.Random(seed)
    base_time = datetime(2026, 12, 10, 10, 0, 0, tzinfo=timezone.utc)
    services = ["api-gateway", "auth-service", "inference-worker", "vector-db"]

    rows = []
    for i in range(96):
        ts = base_time + timedelta(minutes=i * 2)
        svc = services[i % len(services)]
        severity = "INFO"
        status_code = 200
        latency_ms = round(rng.uniform(18.0, 58.0), 2)
        error_rate = round(rng.uniform(0.0, 0.015), 4)
        cpu_pct = round(rng.uniform(18.0, 42.0), 2)
        memory_pct = round(rng.uniform(34.0, 54.0), 2)
        message = f"GET /v1/{svc}/health completed normally"
        is_anomaly = False

        # Incident cluster 1: vector-db connection pool exhaustion (indices 20..25)
        if 20 <= i <= 25 and svc in {"vector-db", "api-gateway"}:
            svc = "vector-db"
            severity = "ERROR" if i < 24 else "CRITICAL"
            status_code = 504
            latency_ms = round(rng.uniform(1450.0, 2900.0), 2)
            error_rate = round(rng.uniform(0.24, 0.45), 4)
            cpu_pct = round(rng.uniform(62.0, 79.0), 2)
            memory_pct = round(rng.uniform(58.0, 72.0), 2)
            message = "DB connection pool exhausted; downstream timeout after 1500ms"
            is_anomaly = True

        # Incident cluster 2: inference-worker memory leak / OOM pressure (indices 48..53)
        elif 48 <= i <= 53 and svc in {"inference-worker", "auth-service"}:
            svc = "inference-worker"
            severity = "CRITICAL"
            status_code = 500
            latency_ms = round(rng.uniform(920.0, 1850.0), 2)
            error_rate = round(rng.uniform(0.16, 0.32), 4)
            cpu_pct = round(rng.uniform(74.0, 88.0), 2)
            memory_pct = round(rng.uniform(89.0, 97.5), 2)
            message = "Worker memory leak detected; approaching OOMKilled threshold"
            is_anomaly = True

        # Incident cluster 3: api-gateway CPU throttling spike (indices 74..78)
        elif 74 <= i <= 78:
            svc = "api-gateway"
            severity = "ERROR"
            status_code = 503
            latency_ms = round(rng.uniform(780.0, 1320.0), 2)
            error_rate = round(rng.uniform(0.14, 0.28), 4)
            cpu_pct = round(rng.uniform(91.0, 99.0), 2)
            memory_pct = round(rng.uniform(60.0, 71.0), 2)
            message = "CPU throttling on gateway pods; request queue saturation"
            is_anomaly = True

        rows.append(
            {
                "timestamp": ts.isoformat(),
                "service_name": svc,
                "severity": severity,
                "message": message,
                "latency_ms": latency_ms,
                "error_rate": error_rate,
                "cpu_pct": cpu_pct,
                "memory_pct": memory_pct,
                "status_code": status_code,
                "is_anomaly": str(is_anomaly).lower(),
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "datasets" / "sentinel_production_logs.csv"
    count = generate_sentinel_dataset(out)
    print(f"Generated {count} synthetic log rows at {out}")
