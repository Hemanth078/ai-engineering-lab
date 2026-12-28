"""Pydantic schemas for AI Production Sentinel."""

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class StructuredLogInput(BaseModel):
    timestamp: Optional[datetime] = None
    service_name: str = Field(min_length=1, max_length=100)
    severity: str = Field(default="INFO", max_length=20)
    message: str = Field(min_length=1, max_length=2000)
    latency_ms: float = Field(default=25.0, ge=0.0)
    error_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    cpu_pct: float = Field(default=20.0, ge=0.0, le=100.0)
    memory_pct: float = Field(default=35.0, ge=0.0, le=100.0)
    status_code: int = Field(default=200, ge=100, le=599)
    ground_truth_anomaly: Optional[bool] = None
    raw_metrics: Dict[str, Any] = Field(default_factory=dict)


class LogIngestRequest(BaseModel):
    events: List[StructuredLogInput] = Field(min_length=1, max_length=5000)
    model_type: Literal["isolation_forest", "statistical_zscore"] = "isolation_forest"
    group_incidents: bool = True


class LogEventOut(BaseModel):
    id: str
    timestamp: datetime
    service_name: str
    severity: str
    message: str
    latency_ms: float
    error_rate: float
    cpu_pct: float
    memory_pct: float
    status_code: int
    ground_truth_anomaly: Optional[bool] = None
    anomaly_score: float
    is_anomaly: bool
    model_used: str
    incident_id: Optional[str] = None

    model_config = {"from_attributes": True}


class IngestResponse(BaseModel):
    ingested_count: int
    anomaly_count: int
    incidents_created_or_updated: int
    model_used: str
    detection_latency_ms: float


class TrainModelRequest(BaseModel):
    model_type: Literal["isolation_forest", "statistical_zscore"] = "isolation_forest"
    contamination: float = Field(default=0.08, ge=0.01, le=0.45)
    zscore_threshold: float = Field(default=2.6, ge=1.0, le=6.0)
    rescore_existing: bool = True


class TrainModelResponse(BaseModel):
    model_type: str
    trained_sample_count: int
    anomalies_detected: int
    incidents_grouped: int
    model_path: str
    training_latency_ms: float


class IncidentFeedbackRequest(BaseModel):
    feedback_label: Literal["true_positive", "false_positive"]
    confirmed_root_cause: Optional[str] = Field(default=None, max_length=1000)
    notes: Optional[str] = Field(default=None, max_length=1000)
    status: Optional[Literal["open", "acknowledged", "resolved", "false_positive"]] = None


class IncidentSummaryOut(BaseModel):
    id: str
    title: str
    service_name: str
    severity: str
    status: str
    event_count: int
    peak_anomaly_score: float
    started_at: datetime
    ended_at: datetime
    feedback_label: Optional[str] = None
    confirmed_root_cause: Optional[str] = None
    created_at: datetime

    model_config = {"from_attributes": True}


class IncidentDetailOut(IncidentSummaryOut):
    root_cause_hypotheses: List[Dict[str, Any]]
    remediation_suggestions: List[str]
    feedback_notes: Optional[str] = None
    events: List[LogEventOut] = Field(default_factory=list)


class SentinelEvaluationOut(BaseModel):
    model_type: str
    sample_count: int
    precision: float
    recall: float
    f1_score: float
    false_positive_rate: float
    detection_latency_ms: float
    confusion_matrix: Dict[str, int]
    comparison: List[Dict[str, Any]] = Field(default_factory=list)


class SentinelMetricsOut(BaseModel):
    total_events: int
    total_anomalies: int
    open_incidents: int
    service_breakdown: List[Dict[str, Any]]
    timeline: List[Dict[str, Any]]
    recent_evaluations: List[Dict[str, Any]]
