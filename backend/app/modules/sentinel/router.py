"""AI Production Sentinel FastAPI router."""

from typing import List

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.security import get_current_user, require_roles, validate_upload_extension
from app.database.session import get_db
from app.models.user import User
from app.modules.sentinel import service
from app.modules.sentinel.models import Incident, LogEvent, SentinelEvaluationRun
from app.modules.sentinel.schemas import (
    IncidentDetailOut,
    IncidentFeedbackRequest,
    IncidentSummaryOut,
    IngestResponse,
    LogEventOut,
    LogIngestRequest,
    SentinelEvaluationOut,
    SentinelMetricsOut,
    TrainModelRequest,
    TrainModelResponse,
)

router = APIRouter(prefix="/api/sentinel", tags=["sentinel"])


@router.post("/logs/upload", response_model=IngestResponse, status_code=status.HTTP_201_CREATED)
async def upload_logs_csv(
    file: UploadFile = File(...),
    model_type: str = Form("isolation_forest"),
    group_incidents: bool = Form(True),
    db: Session = Depends(get_db),
    current_user: User = Depends(require_roles("admin", "engineer")),
):
    settings = get_settings()
    validate_upload_extension(file.filename or "logs.csv", {".csv"})
    raw_bytes = await file.read()
    if len(raw_bytes) == 0:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded CSV file is empty.")
    if len(raw_bytes) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"CSV exceeds maximum allowed size of {settings.MAX_UPLOAD_SIZE_MB} MB.",
        )
    events = service.parse_csv_logs(raw_bytes)
    res = service.ingest_logs(
        db=db,
        events_in=events,
        model_type=model_type if model_type in {"isolation_forest", "statistical_zscore"} else "isolation_forest",
        group_incidents=group_incidents,
        user_id=current_user.id,
    )
    return IngestResponse(**res)


@router.post("/logs/ingest", response_model=IngestResponse, status_code=status.HTTP_201_CREATED)
def ingest_structured_logs(
    payload: LogIngestRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_roles("admin", "engineer")),
):
    res = service.ingest_logs(
        db=db,
        events_in=payload.events,
        model_type=payload.model_type,
        group_incidents=payload.group_incidents,
        user_id=current_user.id,
    )
    return IngestResponse(**res)


@router.get("/incidents", response_model=List[IncidentSummaryOut])
def list_incidents(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    rows = db.query(Incident).order_by(Incident.started_at.desc()).limit(100).all()
    return [IncidentSummaryOut.model_validate(r) for r in rows]


@router.get("/incidents/{incident_id}", response_model=IncidentDetailOut)
def get_incident_detail(
    incident_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    from fastapi import HTTPException

    inc = db.query(Incident).filter(Incident.id == incident_id).first()
    if not inc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Incident not found.")
    events = (
        db.query(LogEvent)
        .filter(LogEvent.incident_id == inc.id)
        .order_by(LogEvent.timestamp.asc())
        .all()
    )
    return IncidentDetailOut(
        id=inc.id,
        title=inc.title,
        service_name=inc.service_name,
        severity=inc.severity,
        status=inc.status,
        event_count=inc.event_count,
        peak_anomaly_score=inc.peak_anomaly_score,
        started_at=inc.started_at,
        ended_at=inc.ended_at,
        feedback_label=inc.feedback_label,
        confirmed_root_cause=inc.confirmed_root_cause,
        created_at=inc.created_at,
        root_cause_hypotheses=inc.root_cause_hypotheses,
        remediation_suggestions=inc.remediation_suggestions,
        feedback_notes=inc.feedback_notes,
        events=[LogEventOut.model_validate(e) for e in events],
    )


@router.post("/incidents/{incident_id}/feedback", response_model=IncidentSummaryOut)
def feedback_on_incident(
    incident_id: str,
    payload: IncidentFeedbackRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_roles("admin", "engineer")),
):
    inc = service.submit_incident_feedback(db, incident_id, payload, current_user.id)
    return IncidentSummaryOut.model_validate(inc)


@router.post("/train", response_model=TrainModelResponse)
def train_sentinel_model(
    payload: TrainModelRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_roles("admin", "engineer")),
):
    res = service.train_detector(
        db=db,
        model_type=payload.model_type,
        contamination=payload.contamination,
        zscore_threshold=payload.zscore_threshold,
        rescore_existing=payload.rescore_existing,
        user_id=current_user.id,
    )
    return TrainModelResponse(**res)


@router.get("/evaluate", response_model=SentinelEvaluationOut)
def evaluate_sentinel(
    model_type: str = Query("isolation_forest"),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    res = service.evaluate_models(
        db,
        model_type=model_type if model_type in {"isolation_forest", "statistical_zscore"} else "isolation_forest",
    )
    return SentinelEvaluationOut(**res)


@router.get("/metrics", response_model=SentinelMetricsOut)
def get_sentinel_metrics(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    total_events = db.query(func.count(LogEvent.id)).scalar() or 0
    total_anomalies = db.query(func.count(LogEvent.id)).filter(LogEvent.is_anomaly.is_(True)).scalar() or 0
    open_incidents = db.query(func.count(Incident.id)).filter(Incident.status == "open").scalar() or 0

    events = db.query(LogEvent).order_by(LogEvent.timestamp.asc()).limit(500).all()
    svc_stats: dict = {}
    timeline = []
    for ev in events:
        s = svc_stats.setdefault(
            ev.service_name,
            {"service_name": ev.service_name, "total": 0, "anomalies": 0, "avg_latency_ms": 0.0, "_lat_sum": 0.0},
        )
        s["total"] += 1
        s["_lat_sum"] += ev.latency_ms
        if ev.is_anomaly:
            s["anomalies"] += 1

        timeline.append(
            {
                "timestamp": ev.timestamp.isoformat(),
                "service_name": ev.service_name,
                "latency_ms": ev.latency_ms,
                "error_rate": ev.error_rate,
                "anomaly_score": ev.anomaly_score,
                "is_anomaly": ev.is_anomaly,
            }
        )

    service_breakdown = []
    for s in svc_stats.values():
        service_breakdown.append(
            {
                "service_name": s["service_name"],
                "total": s["total"],
                "anomalies": s["anomalies"],
                "avg_latency_ms": round(s["_lat_sum"] / max(1, s["total"]), 2),
            }
        )

    recent_evals = (
        db.query(SentinelEvaluationRun)
        .order_by(SentinelEvaluationRun.created_at.desc())
        .limit(10)
        .all()
    )

    return SentinelMetricsOut(
        total_events=total_events,
        total_anomalies=total_anomalies,
        open_incidents=open_incidents,
        service_breakdown=service_breakdown,
        timeline=timeline[-120:],
        recent_evaluations=[
            {
                "id": e.id,
                "model_type": e.model_type,
                "sample_count": e.sample_count,
                "precision": e.precision,
                "recall": e.recall,
                "f1_score": e.f1_score,
                "false_positive_rate": e.false_positive_rate,
                "detection_latency_ms": e.detection_latency_ms,
                "confusion_matrix": e.confusion_matrix,
                "created_at": e.created_at.isoformat(),
            }
            for e in recent_evals
        ],
    )
