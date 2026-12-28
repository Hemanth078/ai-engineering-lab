"""ML anomaly detection models: Isolation Forest & Statistical Z-Score baseline."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

SEVERITY_MAP = {
    "DEBUG": 0.0,
    "INFO": 1.0,
    "WARN": 2.0,
    "WARNING": 2.0,
    "ERROR": 3.0,
    "CRITICAL": 4.0,
    "FATAL": 4.0,
}


@dataclass
class FeatureRow:
    timestamp: datetime
    service_name: str
    severity: str
    latency_ms: float
    error_rate: float
    cpu_pct: float
    memory_pct: float
    status_code: int


def compute_service_baselines(rows: List[FeatureRow]) -> Tuple[Dict[str, float], float]:
    """Compute robust per-service median baseline latencies from training data."""
    if not rows:
        return {}, 35.0
    svc_latencies: Dict[str, List[float]] = {}
    all_lats: List[float] = []
    for r in rows:
        svc_latencies.setdefault(r.service_name, []).append(float(r.latency_ms))
        all_lats.append(float(r.latency_ms))
    baselines = {svc: float(max(1.0, np.median(vals))) for svc, vals in svc_latencies.items()}
    global_median = float(max(1.0, np.median(all_lats)))
    return baselines, global_median


def extract_feature_matrix(
    rows: List[FeatureRow],
    service_baselines: Optional[Dict[str, float]] = None,
    global_baseline: Optional[float] = None,
) -> np.ndarray:
    """Extract 9 numerical and temporal features using frozen training baselines when provided."""
    if not rows:
        return np.empty((0, 9), dtype=np.float64)

    if service_baselines is None:
        service_baselines, computed_global = compute_service_baselines(rows)
        fallback_lat = global_baseline if global_baseline is not None else computed_global
    else:
        fallback_lat = global_baseline if global_baseline is not None else 35.0

    features: List[List[float]] = []
    for r in rows:
        sev_num = SEVERITY_MAP.get(r.severity.upper(), 1.0)
        is_5xx = 1.0 if r.status_code >= 500 else 0.0
        is_4xx = 1.0 if 400 <= r.status_code < 500 else 0.0
        hour_norm = r.timestamp.hour / 23.0 if r.timestamp else 0.0
        base_lat = max(1.0, service_baselines.get(r.service_name, fallback_lat))
        lat_ratio = r.latency_ms / base_lat
        features.append(
            [
                float(r.latency_ms),
                float(r.error_rate),
                float(r.cpu_pct),
                float(r.memory_pct),
                sev_num,
                is_5xx,
                is_4xx,
                hour_norm,
                float(lat_ratio),
            ]
        )
    return np.asarray(features, dtype=np.float64)


class IsolationForestDetector:
    """Persisted scikit-learn Isolation Forest anomaly detector with frozen service baselines."""

    def __init__(self, contamination: float = 0.08, random_state: int = 42):
        self.contamination = contamination
        self.scaler = StandardScaler()
        self.model = IsolationForest(
            n_estimators=150,
            contamination=contamination,
            random_state=random_state,
        )
        self.service_baselines: Dict[str, float] = {}
        self.global_baseline: float = 35.0
        self.fitted = False

    def fit_rows(self, rows: List[FeatureRow]) -> None:
        self.service_baselines, self.global_baseline = compute_service_baselines(rows)
        X = extract_feature_matrix(rows, self.service_baselines, self.global_baseline)
        self.fit(X)

    def fit(self, X: np.ndarray) -> None:
        if len(X) < 5:
            raise ValueError("Need at least 5 log events to train Isolation Forest.")
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled)
        self.fitted = True

    def score_rows(self, rows: List[FeatureRow]) -> Tuple[List[float], List[bool]]:
        if not self.fitted:
            self.fit_rows(rows)
        X = extract_feature_matrix(rows, self.service_baselines, self.global_baseline)
        return self.score_and_predict(X)

    def score_and_predict(self, X: np.ndarray) -> Tuple[List[float], List[bool]]:
        if not self.fitted:
            self.fit(X)
        X_scaled = self.scaler.transform(X)
        preds = self.model.predict(X_scaled)  # -1 anomaly, 1 normal
        raw_df = self.model.decision_function(X_scaled)
        scores = [float(round(1.0 / (1.0 + np.exp(4.0 * val)), 4)) for val in raw_df]
        flags = [bool(p == -1) for p in preds]
        return scores, flags

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> Optional["IsolationForestDetector"]:
        if path.exists():
            return joblib.load(path)
        return None


class StatisticalZScoreDetector:
    """Statistical Z-Score baseline detector with frozen service baselines."""

    def __init__(self, zscore_threshold: float = 2.6):
        self.zscore_threshold = zscore_threshold
        self.means: Optional[np.ndarray] = None
        self.stds: Optional[np.ndarray] = None
        self.service_baselines: Dict[str, float] = {}
        self.global_baseline: float = 35.0
        self.fitted = False

    def fit_rows(self, rows: List[FeatureRow]) -> None:
        self.service_baselines, self.global_baseline = compute_service_baselines(rows)
        X = extract_feature_matrix(rows, self.service_baselines, self.global_baseline)
        self.fit(X)

    def fit(self, X: np.ndarray) -> None:
        if len(X) < 3:
            raise ValueError("Need at least 3 log events to fit statistical baseline.")
        self.means = np.mean(X, axis=0)
        stds = np.std(X, axis=0)
        self.stds = np.where(stds < 1e-6, 1.0, stds)
        self.fitted = True

    def score_rows(self, rows: List[FeatureRow]) -> Tuple[List[float], List[bool]]:
        if not self.fitted:
            self.fit_rows(rows)
        X = extract_feature_matrix(rows, self.service_baselines, self.global_baseline)
        return self.score_and_predict(X)

    def score_and_predict(self, X: np.ndarray) -> Tuple[List[float], List[bool]]:
        if not self.fitted or self.means is None or self.stds is None:
            self.fit(X)
        z_mat = np.abs((X - self.means) / self.stds)
        max_z = np.max(z_mat[:, :6], axis=1)
        scores = [float(round(min(1.0, z / (self.zscore_threshold * 1.8)), 4)) for z in max_z]
        flags = [bool(z >= self.zscore_threshold) for z in max_z]
        return scores, flags

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> Optional["StatisticalZScoreDetector"]:
        if path.exists():
            return joblib.load(path)
        return None
