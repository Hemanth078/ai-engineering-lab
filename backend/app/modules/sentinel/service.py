"""AI Production Sentinel service: log ingestion, ML detection, grouping, RCA, and evaluation."""

from __future__ import annotations

import csv
import io
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.security import ALLOWED_LOG_EXTENSIONS, validate_upload_extension
from app.modules.sentinel.detector import (
    FeatureRow,
    IsolationForestDetector,
    StatisticalZScoreDetector,
)
from app.modules.sentinel.models import Incident, LogEvent, SentinelEvaluationRun
from app.modules.sentinel.schemas import (
    IncidentFeedbackRequest,
    StructuredLogInput,
)
from app.services.activity import record_activity
from app.services.llm_provider import LLMProviderService


def _parse_bool(val: Any) -> Optional[bool]:
    if val is None or val == "":
        return None
    if isinstance(val, bool):
        return val
    s = str(val).strip().lower()
    if s in {"1", "true", "yes", "anomaly"}:
        return True
    if s in {"0", "false", "no", "normal"}:
        return False
    return None


def _parse_timestamp(raw: Optional[str]) -> datetime:
    if not raw:
        return datetime.now(timezone.utc)
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return datetime.now(timezone.utc)


def parse_csv_logs(raw_bytes: bytes) -> List[StructuredLogInput]:
    text = raw_bytes.decode("utf-8", errors="replace")
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="CSV file has no header row.")

    events: List[StructuredLogInput] = []
    for row in reader:
        svc = (row.get("service_name") or row.get("service") or "unknown-service").strip()
        sev = (row.get("severity") or row.get("level") or "INFO").strip().upper()
        msg = (row.get("message") or row.get("msg") or "Log event").strip()
        events.append(
            StructuredLogInput(
                timestamp=_parse_timestamp(row.get("timestamp")),
                service_name=svc,
                severity=sev,
                message=msg,
                latency_ms=float(row.get("latency_ms") or 25.0),
                error_rate=float(row.get("error_rate") or 0.0),
                cpu_pct=float(row.get("cpu_pct") or 20.0),
                memory_pct=float(row.get("memory_pct") or 35.0),
                status_code=int(float(row.get("status_code") or 200)),
                ground_truth_anomaly=_parse_bool(row.get("is_anomaly") or row.get("ground_truth_anomaly")),
            )
        )
    if not events:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="CSV contained zero log rows.")
    return events


def _model_path(model_type: str) -> Path:
    settings = get_settings()
    return Path(settings.SENTINEL_MODEL_DIR) / f"{model_type}.joblib"


def _to_feature_rows(events: List[LogEvent]) -> List[FeatureRow]:
    return [
        FeatureRow(
            timestamp=e.timestamp,
            service_name=e.service_name,
            severity=e.severity,
            latency_ms=e.latency_ms,
            error_rate=e.error_rate,
            cpu_pct=e.cpu_pct,
            memory_pct=e.memory_pct,
            status_code=e.status_code,
        )
        for e in events
    ]


def assign_severity(events: List[LogEvent], peak_score: float) -> str:
    max_err = max((e.error_rate for e in events), default=0.0)
    max_lat = max((e.latency_ms for e in events), default=0.0)
    has_5xx = any(e.status_code >= 500 for e in events)
    has_critical = any(e.severity.upper() in {"CRITICAL", "FATAL"} for e in events)

    if has_critical or (max_err >= 0.25 and has_5xx) or peak_score >= 0.88:
        return "critical"
    if has_5xx or max_err >= 0.1 or max_lat >= 1200 or len(events) >= 4:
        return "high"
    if peak_score >= 0.65 or max_lat >= 500:
        return "medium"
    return "low"


def analyze_incident_root_cause(service_name: str, events: List[LogEvent]) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Generate evidence-based root cause hypotheses (clearly separated from confirmed causes)."""
    avg_lat = sum(e.latency_ms for e in events) / max(1, len(events))
    max_lat = max((e.latency_ms for e in events), default=0.0)
    max_err = max((e.error_rate for e in events), default=0.0)
    max_cpu = max((e.cpu_pct for e in events), default=0.0)
    max_mem = max((e.memory_pct for e in events), default=0.0)
    five_xx = sum(1 for e in events if e.status_code >= 500)
    messages = " ".join(e.message.lower() for e in events)

    hypotheses: List[Dict[str, Any]] = []
    remediations: List[str] = []

    if "pool" in messages or "timeout" in messages or "connection" in messages or (max_lat >= 800 and five_xx > 0):
        hypotheses.append(
            {
                "hypothesis": f"Database or downstream dependency connection exhaustion in '{service_name}'",
                "confidence": "high_heuristic",
                "is_confirmed": False,
                "supporting_evidence": (
                    f"Peak latency reached {max_lat:.0f}ms (avg {avg_lat:.0f}ms) with {five_xx} HTTP 5xx responses "
                    f"and timeout/connection keywords in error logs."
                ),
            }
        )
        remediations.append("Inspect DB connection pool saturation and add circuit-breaker / bounded retry timeouts.")

    if max_mem >= 82.0 or "oom" in messages or "memory" in messages or "leak" in messages:
        hypotheses.append(
            {
                "hypothesis": f"Memory pressure / potential memory leak in '{service_name}'",
                "confidence": "medium_heuristic",
                "is_confirmed": False,
                "supporting_evidence": f"Peak memory utilization hit {max_mem:.1f}% across {len(events)} anomalous events.",
            }
        )
        remediations.append("Capture heap profile for the affected pods and verify cache/buffer eviction limits.")

    if max_cpu >= 85.0 or "cpu" in messages or "throttl" in messages:
        hypotheses.append(
            {
                "hypothesis": f"CPU saturation or runaway compute loop in '{service_name}'",
                "confidence": "medium_heuristic",
                "is_confirmed": False,
                "supporting_evidence": f"CPU utilization spiked to {max_cpu:.1f}% alongside elevated request latency.",
            }
        )
        remediations.append("Check horizontal pod autoscaler headroom and profile hot code paths.")

    if max_err >= 0.15 and not hypotheses:
        hypotheses.append(
            {
                "hypothesis": f"Elevated error rate surge ({max_err * 100:.1f}%) possibly from recent deployment or upstream fault",
                "confidence": "medium_heuristic",
                "is_confirmed": False,
                "supporting_evidence": f"Observed error rate up to {max_err * 100:.1f}% across {len(events)} anomalous logs.",
            }
        )
        remediations.append("Compare error timestamps with recent deploy SHA and consider rolling back or shifting traffic.")

    if not hypotheses:
        hypotheses.append(
            {
                "hypothesis": f"Multi-metric statistical deviation in '{service_name}'",
                "confidence": "low_heuristic",
                "is_confirmed": False,
                "supporting_evidence": f"Anomaly detector flagged {len(events)} events (avg latency {avg_lat:.0f}ms, max CPU {max_cpu:.1f}%).",
            }
        )
        remediations.append("Correlate anomaly window with distributed traces and upstream gateway metrics.")

    llm = LLMProviderService()
    if llm.is_external_configured:
        sample_msgs = "\n".join(f"- [{e.severity}] {e.message} (lat={e.latency_ms}ms, err={e.error_rate})" for e in events[:8])
        res = llm.generate(
            system_prompt="Provide one concise, strictly evidence-grounded root cause hypothesis and one diagnostic check.",
            user_prompt=f"Service: {service_name}\nEvents:\n{sample_msgs}",
            evidence_snippets=[e.message for e in events[:5]],
        )
        hypotheses.append(
            {
                "hypothesis": f"LLM-assisted hypothesis ({res.model})",
                "confidence": "llm_suggested",
                "is_confirmed": False,
                "supporting_evidence": res.text,
            }
        )

    return hypotheses, remediations


def group_anomalies_into_incidents(
    db: Session,
    anomalous_events: List[LogEvent],
    window_minutes: int = 15,
) -> int:
    """Group related anomalous events by service and time window into Incidents."""
    if not anomalous_events:
        return 0

    sorted_events = sorted(anomalous_events, key=lambda e: (e.service_name, e.timestamp))
    groups: List[List[LogEvent]] = []
    current_group: List[LogEvent] = []

    for ev in sorted_events:
        if not current_group:
            current_group = [ev]
            continue
        prev = current_group[-1]
        same_svc = ev.service_name == prev.service_name
        within_window = abs((ev.timestamp - prev.timestamp).total_seconds()) <= window_minutes * 60
        if same_svc and within_window:
            current_group.append(ev)
        else:
            groups.append(current_group)
            current_group = [ev]
    if current_group:
        groups.append(current_group)

    created_count = 0
    for grp in groups:
        svc = grp[0].service_name
        start_ts = min(e.timestamp for e in grp)
        end_ts = max(e.timestamp for e in grp)
        peak_score = max(e.anomaly_score for e in grp)

        # Check if an open incident for this service already overlaps this window
        existing = (
            db.query(Incident)
            .filter(
                Incident.service_name == svc,
                Incident.status.in_(["open", "acknowledged"]),
                Incident.ended_at >= start_ts - timedelta(minutes=window_minutes),
                Incident.started_at <= end_ts + timedelta(minutes=window_minutes),
            )
            .first()
        )

        if existing:
            for ev in grp:
                ev.incident_id = existing.id
            db.flush()
            all_inc_events = db.query(LogEvent).filter(LogEvent.incident_id == existing.id).all()
            existing.event_count = len(all_inc_events)
            existing.peak_anomaly_score = max(existing.peak_anomaly_score, peak_score)
            existing.started_at = min(existing.started_at, start_ts)
            existing.ended_at = max(existing.ended_at, end_ts)
            existing.severity = assign_severity(all_inc_events, existing.peak_anomaly_score)
            hyp, rem = analyze_incident_root_cause(svc, all_inc_events)
            existing.root_cause_hypotheses = hyp
            existing.remediation_suggestions = rem
            created_count += 1
        else:
            hyp, rem = analyze_incident_root_cause(svc, grp)
            sev = assign_severity(grp, peak_score)
            inc = Incident(
                title=f"[{sev.upper()}] {svc} anomaly cluster ({len(grp)} events)",
                service_name=svc,
                severity=sev,
                status="open",
                event_count=len(grp),
                peak_anomaly_score=round(float(peak_score), 4),
                started_at=start_ts,
                ended_at=end_ts,
                root_cause_hypotheses=hyp,
                remediation_suggestions=rem,
            )
            db.add(inc)
            db.flush()
            for ev in grp:
                ev.incident_id = inc.id
            created_count += 1

    db.commit()
    return created_count


def _get_or_fit_detector(db: Session, model_type: str, incoming_rows: List[FeatureRow]):
    path = _model_path(model_type)
    if model_type == "statistical_zscore":
        det = StatisticalZScoreDetector.load(path)
        if det is None:
            det = StatisticalZScoreDetector()
            existing = db.query(LogEvent).order_by(LogEvent.timestamp.desc()).limit(500).all()
            fit_rows = _to_feature_rows(existing) + incoming_rows
            det.fit_rows(fit_rows)
            det.save(path)
        return det

    det = IsolationForestDetector.load(path)
    if det is None:
        det = IsolationForestDetector()
        existing = db.query(LogEvent).order_by(LogEvent.timestamp.desc()).limit(500).all()
        fit_rows = _to_feature_rows(existing) + incoming_rows
        det.fit_rows(fit_rows)
        det.save(path)
    return det


def ingest_logs(
    *,
    db: Session,
    events_in: List[StructuredLogInput],
    model_type: str = "isolation_forest",
    group_incidents: bool = True,
    user_id: Optional[str] = None,
) -> Dict[str, Any]:
    start = time.perf_counter()

    feature_rows = [
        FeatureRow(
            timestamp=e.timestamp or datetime.now(timezone.utc),
            service_name=e.service_name,
            severity=e.severity,
            latency_ms=e.latency_ms,
            error_rate=e.error_rate,
            cpu_pct=e.cpu_pct,
            memory_pct=e.memory_pct,
            status_code=e.status_code,
        )
        for e in events_in
    ]

    det = _get_or_fit_detector(db, model_type, feature_rows)
    scores, flags = det.score_rows(feature_rows)

    created_events: List[LogEvent] = []
    anomalous_events: List[LogEvent] = []
    for item, f_row, score, flag in zip(events_in, feature_rows, scores, flags):
        ev = LogEvent(
            timestamp=f_row.timestamp,
            service_name=item.service_name,
            severity=item.severity.upper(),
            message=item.message,
            latency_ms=item.latency_ms,
            error_rate=item.error_rate,
            cpu_pct=item.cpu_pct,
            memory_pct=item.memory_pct,
            status_code=item.status_code,
            ground_truth_anomaly=item.ground_truth_anomaly,
            anomaly_score=score,
            is_anomaly=flag,
            model_used=model_type,
            raw_metrics=item.raw_metrics,
        )
        db.add(ev)
        created_events.append(ev)
        if flag:
            anomalous_events.append(ev)

    db.commit()
    for ev in anomalous_events:
        db.refresh(ev)

    incidents_touched = 0
    if group_incidents and anomalous_events:
        incidents_touched = group_anomalies_into_incidents(db, anomalous_events)

    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    record_activity(
        db,
        module="sentinel",
        action="ingest_logs",
        detail=f"Ingested {len(created_events)} logs ({len(anomalous_events)} anomalies, {incidents_touched} incidents).",
        user_id=user_id,
    )

    return {
        "ingested_count": len(created_events),
        "anomaly_count": len(anomalous_events),
        "incidents_created_or_updated": incidents_touched,
        "model_used": model_type,
        "detection_latency_ms": latency_ms,
    }


def train_detector(
    *,
    db: Session,
    model_type: str = "isolation_forest",
    contamination: float = 0.08,
    zscore_threshold: float = 2.6,
    rescore_existing: bool = True,
    user_id: Optional[str] = None,
) -> Dict[str, Any]:
    start = time.perf_counter()
    events = db.query(LogEvent).order_by(LogEvent.timestamp.asc()).all()
    if len(events) < 5:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Need at least 5 ingested log events before training a Sentinel detector.",
        )

    rows = _to_feature_rows(events)
    path = _model_path(model_type)

    if model_type == "statistical_zscore":
        det = StatisticalZScoreDetector(zscore_threshold=zscore_threshold)
    else:
        det = IsolationForestDetector(contamination=contamination)

    det.fit_rows(rows)
    det.save(path)

    anomalies_detected = 0
    incidents_grouped = 0
    if rescore_existing:
        scores, flags = det.score_rows(rows)
        # Clear previous incident links & recompute cleanly
        db.query(LogEvent).update({LogEvent.incident_id: None})
        db.query(Incident).delete()
        db.flush()

        anomalous_events: List[LogEvent] = []
        for ev, score, flag in zip(events, scores, flags):
            ev.anomaly_score = score
            ev.is_anomaly = flag
            ev.model_used = model_type
            if flag:
                anomalous_events.append(ev)
        db.commit()
        anomalies_detected = len(anomalous_events)
        incidents_grouped = group_anomalies_into_incidents(db, anomalous_events)

    duration_ms = round((time.perf_counter() - start) * 1000, 2)
    record_activity(
        db,
        module="sentinel",
        action="train_model",
        detail=f"Trained {model_type} on {len(events)} events ({anomalies_detected} anomalies).",
        user_id=user_id,
    )
    return {
        "model_type": model_type,
        "trained_sample_count": len(events),
        "anomalies_detected": anomalies_detected,
        "incidents_grouped": incidents_grouped,
        "model_path": str(path),
        "training_latency_ms": duration_ms,
    }


def _compute_classification_metrics(y_true: List[bool], y_pred: List[bool]) -> Dict[str, Any]:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t and p)
    fp = sum(1 for t, p in zip(y_true, y_pred) if not t and p)
    tn = sum(1 for t, p in zip(y_true, y_pred) if not t and not p)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t and not p)

    precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else 0.0
    recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else 0.0
    f1 = round((2 * precision * recall) / (precision + recall), 4) if (precision + recall) > 0 else 0.0
    fpr = round(fp / (fp + tn), 4) if (fp + tn) > 0 else 0.0

    return {
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "false_positive_rate": fpr,
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
    }


def evaluate_models(db: Session, model_type: str = "isolation_forest") -> Dict[str, Any]:
    labeled = (
        db.query(LogEvent)
        .filter(LogEvent.ground_truth_anomaly.isnot(None))
        .order_by(LogEvent.timestamp.asc())
        .all()
    )
    if len(labeled) < 5:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Need at least 5 log events with ground_truth_anomaly labels to run evaluation.",
        )

    rows = _to_feature_rows(labeled)
    y_true = [bool(e.ground_truth_anomaly) for e in labeled]

    comparison = []
    selected_result = None
    for m_type in ["isolation_forest", "statistical_zscore"]:
        t0 = time.perf_counter()
        det = _get_or_fit_detector(db, m_type, rows)
        _, preds = det.score_rows(rows)
        lat_ms = round((time.perf_counter() - t0) * 1000, 2)
        metrics = _compute_classification_metrics(y_true, preds)
        eval_row = SentinelEvaluationRun(
            model_type=m_type,
            sample_count=len(labeled),
            precision=metrics["precision"],
            recall=metrics["recall"],
            f1_score=metrics["f1_score"],
            false_positive_rate=metrics["false_positive_rate"],
            detection_latency_ms=lat_ms,
            confusion_matrix=metrics["confusion_matrix"],
        )
        db.add(eval_row)
        item = {
            "model_type": m_type,
            "sample_count": len(labeled),
            "detection_latency_ms": lat_ms,
            **metrics,
        }
        comparison.append(item)
        if m_type == model_type:
            selected_result = item

    db.commit()
    assert selected_result is not None
    return {**selected_result, "comparison": comparison}


def submit_incident_feedback(
    db: Session,
    incident_id: str,
    payload: IncidentFeedbackRequest,
    user_id: str,
) -> Incident:
    inc = db.query(Incident).filter(Incident.id == incident_id).first()
    if not inc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Incident not found.")

    inc.feedback_label = payload.feedback_label
    if payload.notes is not None:
        inc.feedback_notes = payload.notes
    if payload.confirmed_root_cause is not None:
        inc.confirmed_root_cause = payload.confirmed_root_cause
    if payload.status is not None:
        inc.status = payload.status
    elif payload.feedback_label == "false_positive":
        inc.status = "false_positive"

    db.commit()
    db.refresh(inc)

    record_activity(
        db,
        module="sentinel",
        action="incident_feedback",
        detail=f"Marked incident '{inc.title[:50]}' as {payload.feedback_label}.",
        user_id=user_id,
    )
    return inc
