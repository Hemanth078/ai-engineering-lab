"""Health check and shared dashboard summary endpoints."""

from datetime import datetime, timezone

from fastapi import APIRouter, Depends
from sqlalchemy import func, text
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.security import get_current_user
from app.database.session import get_db
from app.models.audit import ActivityLog
from app.models.user import User
from app.schemas.common import ActivityItem, DashboardSummaryResponse, HealthComponentStatus, HealthResponse

router = APIRouter(prefix="/api", tags=["shared"])


@router.get("/health", response_model=HealthResponse)
def health_check(db: Session = Depends(get_db)):
    settings = get_settings()
    db_status = "healthy"
    db_detail = "Connected"
    try:
        db.execute(text("SELECT 1"))
    except Exception as exc:
        db_status = "degraded"
        db_detail = str(exc)

    llm_detail = (
        f"Configured ({settings.LLM_MODEL})"
        if settings.LLM_PROVIDER == "openai_compatible" and settings.LLM_API_KEY
        else "Deterministic demo mode active (no external API key required)"
    )

    return HealthResponse(
        status="ok" if db_status == "healthy" else "degraded",
        app_name=settings.APP_NAME,
        environment=settings.APP_ENV,
        llm_provider=settings.LLM_PROVIDER,
        llm_model=settings.LLM_MODEL,
        embedding_backend=settings.EMBEDDING_BACKEND,
        timestamp=datetime.now(timezone.utc),
        components=[
            HealthComponentStatus(name="database", status=db_status, detail=db_detail),
            HealthComponentStatus(name="llm_provider", status="healthy", detail=llm_detail),
            HealthComponentStatus(name="trustlens_rag", status="healthy", detail="Ready"),
            HealthComponentStatus(name="cortex_agents", status="healthy", detail="Ready"),
            HealthComponentStatus(name="sentinel_ml", status="healthy", detail="Ready"),
        ],
    )


@router.get("/dashboard/summary", response_model=DashboardSummaryResponse)
def dashboard_summary(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    from app.modules.cortex.models import ResearchTask
    from app.modules.sentinel.models import Incident, LogEvent, SentinelEvaluationRun
    from app.modules.trustlens.models import Document, DocumentChunk, RagExperimentRun, RagQueryLog

    settings = get_settings()

    doc_count = db.query(func.count(Document.id)).filter(Document.owner_id == current_user.id).scalar() or 0
    chunk_count = (
        db.query(func.count(DocumentChunk.id))
        .join(Document, DocumentChunk.document_id == Document.id)
        .filter(Document.owner_id == current_user.id)
        .scalar()
        or 0
    )
    query_count = db.query(func.count(RagQueryLog.id)).filter(RagQueryLog.user_id == current_user.id).scalar() or 0
    exp_count = db.query(func.count(RagExperimentRun.id)).scalar() or 0
    latest_exp = db.query(RagExperimentRun).order_by(RagExperimentRun.created_at.desc()).first()

    task_count = db.query(func.count(ResearchTask.id)).filter(ResearchTask.user_id == current_user.id).scalar() or 0
    completed_tasks = (
        db.query(func.count(ResearchTask.id))
        .filter(ResearchTask.user_id == current_user.id, ResearchTask.status == "completed")
        .scalar()
        or 0
    )

    log_count = db.query(func.count(LogEvent.id)).scalar() or 0
    incident_count = db.query(func.count(Incident.id)).scalar() or 0
    open_incidents = db.query(func.count(Incident.id)).filter(Incident.status == "open").scalar() or 0
    latest_sentinel_eval = (
        db.query(SentinelEvaluationRun).order_by(SentinelEvaluationRun.created_at.desc()).first()
    )

    act_query = db.query(ActivityLog)
    if current_user.role != "admin":
        act_query = act_query.filter(ActivityLog.user_id == current_user.id)
    activities = act_query.order_by(ActivityLog.created_at.desc()).limit(15).all()

    evaluation_highlights = []
    if latest_exp:
        evaluation_highlights.append(
            {
                "module": "TrustLens AI",
                "experiment_name": latest_exp.name,
                "metrics": latest_exp.metrics,
                "created_at": latest_exp.created_at.isoformat(),
            }
        )
    if latest_sentinel_eval:
        evaluation_highlights.append(
            {
                "module": "AI Production Sentinel",
                "experiment_name": f"{latest_sentinel_eval.model_type} evaluation",
                "metrics": {
                    "precision": latest_sentinel_eval.precision,
                    "recall": latest_sentinel_eval.recall,
                    "f1_score": latest_sentinel_eval.f1_score,
                    "false_positive_rate": latest_sentinel_eval.false_positive_rate,
                },
                "created_at": latest_sentinel_eval.created_at.isoformat(),
            }
        )

    return DashboardSummaryResponse(
        system_health={
            "api_status": "online",
            "database": "connected",
            "llm_mode": settings.LLM_PROVIDER,
            "embedding_backend": settings.EMBEDDING_BACKEND,
            "user_role": current_user.role,
        },
        trustlens_summary={
            "documents": doc_count,
            "chunks": chunk_count,
            "queries": query_count,
            "experiments": exp_count,
            "latest_metrics": latest_exp.metrics if latest_exp else None,
        },
        cortex_summary={
            "total_tasks": task_count,
            "completed_tasks": completed_tasks,
            "agents_configured": 5,
        },
        sentinel_summary={
            "total_logs": log_count,
            "total_incidents": incident_count,
            "open_incidents": open_incidents,
            "latest_f1": latest_sentinel_eval.f1_score if latest_sentinel_eval else None,
        },
        recent_activity=[ActivityItem.model_validate(a) for a in activities],
        evaluation_highlights=evaluation_highlights,
    )
