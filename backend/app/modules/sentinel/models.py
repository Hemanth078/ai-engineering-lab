"""AI Production Sentinel ORM models: logs, incidents, feedback, and ML evaluations."""

import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.session import Base


class LogEvent(Base):
    __tablename__ = "sn_log_events"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True, nullable=False)
    service_name: Mapped[str] = mapped_column(String(100), index=True, nullable=False)
    severity: Mapped[str] = mapped_column(String(20), index=True, nullable=False)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    error_rate: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    cpu_pct: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    memory_pct: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    status_code: Mapped[int] = mapped_column(Integer, default=200, nullable=False)
    ground_truth_anomaly: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)
    anomaly_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    is_anomaly: Mapped[bool] = mapped_column(Boolean, default=False, index=True, nullable=False)
    model_used: Mapped[str] = mapped_column(String(64), default="unscored", nullable=False)
    incident_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("sn_incidents.id", ondelete="SET NULL"), index=True, nullable=True
    )
    raw_metrics: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False
    )

    incident: Mapped[Optional["Incident"]] = relationship("Incident", back_populates="events")


class Incident(Base):
    __tablename__ = "sn_incidents"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    service_name: Mapped[str] = mapped_column(String(100), index=True, nullable=False)
    severity: Mapped[str] = mapped_column(String(20), index=True, nullable=False)  # low|medium|high|critical
    status: Mapped[str] = mapped_column(String(32), default="open", nullable=False)  # open|acknowledged|resolved|false_positive
    event_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    peak_anomaly_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    ended_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    root_cause_hypotheses: Mapped[List[Dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    remediation_suggestions: Mapped[List[str]] = mapped_column(JSON, default=list, nullable=False)
    confirmed_root_cause: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    feedback_label: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)  # true_positive|false_positive
    feedback_notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False
    )

    events: Mapped[List["LogEvent"]] = relationship("LogEvent", back_populates="incident")


class SentinelEvaluationRun(Base):
    __tablename__ = "sn_evaluation_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    model_type: Mapped[str] = mapped_column(String(64), nullable=False)  # isolation_forest|statistical_zscore
    sample_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    precision: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    recall: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    f1_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    false_positive_rate: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    detection_latency_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    confusion_matrix: Mapped[Dict[str, int]] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False
    )
