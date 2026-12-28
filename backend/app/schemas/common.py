"""Shared API schemas for health and central dashboard summary."""

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel


class HealthComponentStatus(BaseModel):
    name: str
    status: str
    detail: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    app_name: str
    environment: str
    llm_provider: str
    llm_model: str
    embedding_backend: str
    timestamp: datetime
    components: List[HealthComponentStatus]


class ActivityItem(BaseModel):
    id: str
    module: str
    action: str
    detail: str
    status: str
    created_at: datetime

    model_config = {"from_attributes": True}


class DashboardSummaryResponse(BaseModel):
    system_health: Dict[str, Any]
    trustlens_summary: Dict[str, Any]
    cortex_summary: Dict[str, Any]
    sentinel_summary: Dict[str, Any]
    recent_activity: List[ActivityItem]
    evaluation_highlights: List[Dict[str, Any]]
