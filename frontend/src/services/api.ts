import type {
  AuthResponse,
  DashboardSummary,
  HealthResponse,
  IncidentDetail,
  IncidentSummary,
  ResearchReport,
  ResearchTaskDetail,
  ResearchTaskSummary,
  SentinelEvaluation,
  SentinelMetrics,
  TrustLensDocument,
  TrustLensExperiment,
  TrustLensQueryHistoryItem,
  TrustLensQueryResponse,
  User,
} from "../types/api";
import { getStoredToken, setStoredToken } from "./tokenStorage";

const API_BASE = import.meta.env.VITE_API_BASE_URL || "";
async function request<T>(path: string, options: RequestInit = {}): Promise<T> {
  const token = getStoredToken();
  const headers = new Headers(options.headers || {});
  if (token) {
    headers.set("Authorization", `Bearer ${token}`);
  }
  if (!(options.body instanceof FormData) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  const resp = await fetch(`${API_BASE}${path}`, {
    ...options,
    headers,
  });

  if (!resp.ok) {
    let message = `Request failed (${resp.status})`;
    try {
      const err = await resp.json();
      if (typeof err?.detail === "string") {
        message = err.detail;
      } else if (Array.isArray(err?.detail)) {
        message = err.detail.map((d: { msg?: string }) => d.msg || "Validation error").join("; ");
      }
    } catch {
      // ignore json parse failure
    }
    throw new Error(message);
  }

  if (resp.status === 204) {
    return undefined as T;
  }
  return resp.json() as Promise<T>;
}

export const api = {
  // Shared
  health: () => request<HealthResponse>("/api/health"),
  dashboardSummary: () => request<DashboardSummary>("/api/dashboard/summary"),

  // Auth
  register: (payload: { email: string; username: string; password: string; role: string }) =>
    request<AuthResponse>("/api/auth/register", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  login: (payload: { username_or_email: string; password: string }) =>
    request<AuthResponse>("/api/auth/login", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  me: () => request<User>("/api/auth/me"),

  // TrustLens AI
  uploadDocument: (formData: FormData) =>
    request<TrustLensDocument>("/api/trustlens/documents/upload", {
      method: "POST",
      body: formData,
    }),
  listDocuments: () => request<TrustLensDocument[]>("/api/trustlens/documents"),
  deleteDocument: (documentId: string) =>
    request<void>(`/api/trustlens/documents/${documentId}`, { method: "DELETE" }),
  queryTrustLens: (payload: {
    question: string;
    retrieval_strategy: string;
    top_k: number;
    rerank: boolean;
    abstention_threshold: number;
    alpha?: number;
  }) =>
    request<TrustLensQueryResponse>("/api/trustlens/query", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  listTrustLensQueries: () => request<TrustLensQueryHistoryItem[]>("/api/trustlens/queries"),
  evaluateTrustLens: (payload: {
    experiment_name: string;
    retrieval_strategy: string;
    chunk_strategy: string;
    embedding_backend: string;
    rerank: boolean;
    top_k: number;
    abstention_threshold: number;
  }) =>
    request<TrustLensExperiment>("/api/trustlens/evaluate", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  listTrustLensExperiments: () => request<TrustLensExperiment[]>("/api/trustlens/experiments"),

  // CortexAI
  startResearch: (payload: {
    query: string;
    max_iterations: number;
    timeout_seconds: number;
    top_k_per_subtask: number;
  }) =>
    request<ResearchTaskDetail>("/api/cortex/research", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  listResearchTasks: () => request<ResearchTaskSummary[]>("/api/cortex/tasks"),
  getResearchTask: (taskId: string) => request<ResearchTaskDetail>(`/api/cortex/tasks/${taskId}`),
  getReport: (reportId: string) => request<ResearchReport>(`/api/cortex/reports/${reportId}`),
  downloadReportMarkdown: async (reportId: string) => {
    const token = getStoredToken();
    const resp = await fetch(`${API_BASE}/api/cortex/reports/${reportId}/export`, {
      headers: token ? { Authorization: `Bearer ${token}` } : {},
    });
    if (!resp.ok) throw new Error("Failed to export report markdown.");
    return resp.text();
  },

  // Sentinel
  uploadLogsCsv: (formData: FormData) =>
    request<{
      ingested_count: number;
      anomaly_count: number;
      incidents_created_or_updated: number;
      model_used: string;
      detection_latency_ms: number;
    }>("/api/sentinel/logs/upload", {
      method: "POST",
      body: formData,
    }),
  ingestStructuredLogs: (payload: {
    events: Array<{
      service_name: string;
      severity: string;
      message: string;
      latency_ms: number;
      error_rate: number;
      cpu_pct: number;
      memory_pct: number;
      status_code: number;
      ground_truth_anomaly?: boolean;
    }>;
    model_type: string;
  }) =>
    request<{
      ingested_count: number;
      anomaly_count: number;
      incidents_created_or_updated: number;
      model_used: string;
      detection_latency_ms: number;
    }>("/api/sentinel/logs/ingest", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  listIncidents: () => request<IncidentSummary[]>("/api/sentinel/incidents"),
  getIncidentDetail: (incidentId: string) => request<IncidentDetail>(`/api/sentinel/incidents/${incidentId}`),
  submitIncidentFeedback: (
    incidentId: string,
    payload: {
      feedback_label: "true_positive" | "false_positive";
      confirmed_root_cause?: string;
      notes?: string;
      status?: string;
    }
  ) =>
    request<IncidentSummary>(`/api/sentinel/incidents/${incidentId}/feedback`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  trainSentinel: (payload: {
    model_type: string;
    contamination: number;
    zscore_threshold: number;
    rescore_existing: boolean;
  }) =>
    request<{
      model_type: string;
      trained_sample_count: number;
      anomalies_detected: number;
      incidents_grouped: number;
      training_latency_ms: number;
    }>("/api/sentinel/train", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  evaluateSentinel: (modelType: string) =>
    request<SentinelEvaluation>(`/api/sentinel/evaluate?model_type=${encodeURIComponent(modelType)}`),
  getSentinelMetrics: () => request<SentinelMetrics>("/api/sentinel/metrics"),
};
