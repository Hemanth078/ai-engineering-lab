"""CortexAI FastAPI router."""

from typing import List

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy.orm import Session

from app.core.security import get_current_user, require_roles
from app.database.session import get_db
from app.models.user import User
from app.modules.cortex.agents import run_research_pipeline
from app.modules.cortex.models import ResearchReport, ResearchTask
from app.modules.cortex.schemas import (
    AgentStepTraceOut,
    CreateResearchRequest,
    ResearchReportOut,
    ResearchTaskDetailOut,
    ResearchTaskSummaryOut,
)

router = APIRouter(prefix="/api/cortex", tags=["cortex"])


def _authorize_task(task: ResearchTask, user: User) -> ResearchTask:
    if task.user_id != user.id and user.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to access this research task.",
        )
    return task


@router.post("/research", response_model=ResearchTaskDetailOut, status_code=status.HTTP_201_CREATED)
def start_research(
    payload: CreateResearchRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_roles("admin", "engineer")),
):
    task = run_research_pipeline(
        db=db,
        user_id=current_user.id,
        user_role=current_user.role,
        payload=payload,
    )
    return ResearchTaskDetailOut(
        id=task.id,
        query=task.query,
        status=task.status,
        current_stage=task.current_stage,
        max_iterations=task.max_iterations,
        total_duration_ms=task.total_duration_ms,
        error_message=task.error_message,
        report_id=task.report.id if task.report else None,
        created_at=task.created_at,
        completed_at=task.completed_at,
        state_snapshot=task.state_snapshot,
        steps=[AgentStepTraceOut.model_validate(s) for s in task.steps],
        report=ResearchReportOut.model_validate(task.report) if task.report else None,
    )


@router.get("/tasks", response_model=List[ResearchTaskSummaryOut])
def list_tasks(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    query = db.query(ResearchTask)
    if current_user.role != "admin":
        query = query.filter(ResearchTask.user_id == current_user.id)
    tasks = query.order_by(ResearchTask.created_at.desc()).limit(50).all()
    return [
        ResearchTaskSummaryOut(
            id=t.id,
            query=t.query,
            status=t.status,
            current_stage=t.current_stage,
            max_iterations=t.max_iterations,
            total_duration_ms=t.total_duration_ms,
            error_message=t.error_message,
            report_id=t.report.id if t.report else None,
            created_at=t.created_at,
            completed_at=t.completed_at,
        )
        for t in tasks
    ]


@router.get("/tasks/{task_id}", response_model=ResearchTaskDetailOut)
def get_task_detail(
    task_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    task = db.query(ResearchTask).filter(ResearchTask.id == task_id).first()
    if not task:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Research task not found.")
    _authorize_task(task, current_user)
    return ResearchTaskDetailOut(
        id=task.id,
        query=task.query,
        status=task.status,
        current_stage=task.current_stage,
        max_iterations=task.max_iterations,
        total_duration_ms=task.total_duration_ms,
        error_message=task.error_message,
        report_id=task.report.id if task.report else None,
        created_at=task.created_at,
        completed_at=task.completed_at,
        state_snapshot=task.state_snapshot,
        steps=[AgentStepTraceOut.model_validate(s) for s in task.steps],
        report=ResearchReportOut.model_validate(task.report) if task.report else None,
    )


@router.get("/reports/{report_id}", response_model=ResearchReportOut)
def get_report(
    report_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    report = db.query(ResearchReport).filter(ResearchReport.id == report_id).first()
    if not report:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Report not found.")
    _authorize_task(report.task, current_user)
    return ResearchReportOut.model_validate(report)


@router.get("/reports/{report_id}/export")
def export_report_markdown(
    report_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    report = db.query(ResearchReport).filter(ResearchReport.id == report_id).first()
    if not report:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Report not found.")
    _authorize_task(report.task, current_user)
    return Response(
        content=report.markdown_content,
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="cortex-report-{report.id[:8]}.md"'},
    )
