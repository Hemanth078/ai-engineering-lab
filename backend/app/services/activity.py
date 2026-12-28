"""Helper service for recording shared activity logs."""

from typing import Optional

from sqlalchemy.orm import Session

from app.models.audit import ActivityLog


def record_activity(
    db: Session,
    *,
    module: str,
    action: str,
    detail: str,
    user_id: Optional[str] = None,
    status: str = "success",
) -> ActivityLog:
    entry = ActivityLog(
        user_id=user_id,
        module=module,
        action=action,
        detail=detail[:1000],
        status=status,
    )
    db.add(entry)
    db.commit()
    db.refresh(entry)
    return entry
