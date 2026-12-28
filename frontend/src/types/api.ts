export interface User {
  id: string;
  email: string;
  username: string;
  role: "admin" | "engineer" | "viewer" | string;
  is_active: boolean;
  created_at: string;
}

export interface AuthResponse {
  access_token: string;
  token_type: string;
  expires_in_minutes: number;
  user: User;
}

export interface HealthComponent {
  name: string;
  status: string;
  detail?: string;
}

export interface HealthResponse {
  status: string;
  app_name: string;
  environment: string;
  llm_provider: string;
  llm_model: string;
  embedding_backend: string;
  timestamp: string;
  components: HealthComponent[];
}

export interface ActivityItem {
  id: string;
  module: string;
  action: string;
  detail: string;
  status: string;
  created_at: string;
}

export interface DashboardSummary {
  system_health: {
    api_status: string;
    database: string;
    llm_mode: string;
    embedding_backend: string;
    user_role: string;
  };
  trustlens_summary: {
    documents: number;
    chunks: number;
    queries: number;
    experiments: number;
    latest_metrics: Record<string, number> | null;
  };
  cortex_summary: {
    total_tasks: number;
    completed_tasks: number;
    agents_configured: number;
  };
  sentinel_summary: {
    total_logs: number;
    total_incidents: number;
    open_incidents: number;
    latest_f1: number | null;
  };
  recent_activity: ActivityItem[];
  evaluation_highlights: Array<{
    module: string;
    experiment_name: string;
    metrics: Record<string, number>;
    created_at: string;
  }>;
}

// TrustLens AI
export interface TrustLensDocument {
  id: string;
  filename: string;
  file_type: string;
  file_size_bytes: number;
  page_count: number;
  chunk_strategy: string;
  chunk_size: number;
  chunk_overlap: number;
  embedding_backend: string;
  chunk_count: number;
  doc_metadata: Record<string, unknown>;
  created_at: string;
}

export interface RetrievedPassage {
  chunk_id: string;
  document_id: string;
  filename: string;
  page_number: number;
  chunk_index: number;
  score: number;
  bm25_score: number;
  semantic_score: number;
  rerank_score?: number | null;
  content: string;
  highlight_spans: string[];
}

export interface CitationItem {
  citation_index: number;
  chunk_id: string;
  document_id: string;
  filename: string;
  page_number: number;
  relevance_score: number;
  quote: string;
}

export interface ClaimVerification {
  claim: string;
  is_supported: boolean;
  support_score: number;
  supporting_citation_indices: number[];
}

export interface TrustLensQueryResponse {
  query_id: string;
  question: string;
  answer: string;
  abstained: boolean;
  abstention_reason?: string | null;
  retrieval_strategy: string;
  rerank_enabled: boolean;
  reranker_backend: string;
  provider_used: string;
  model_used: string;
  is_demo_mode: boolean;
  faithfulness_score: number;
  unsupported_claim_count: number;
  latency_ms: number;
  citations: CitationItem[];
  claims: ClaimVerification[];
  passages: RetrievedPassage[];
  created_at: string;
}

export interface TrustLensQueryHistoryItem {
  id: string;
  question: string;
  answer: string;
  retrieval_strategy: string;
  rerank_enabled: boolean;
  abstained: boolean;
  faithfulness_score: number;
  provider_used: string;
  latency_ms: number;
  created_at: string;
}

export interface TrustLensExperiment {
  id: string;
  name: string;
  config: Record<string, unknown>;
  metrics: Record<string, number>;
  per_case_results: Array<Record<string, unknown>>;
  case_count: number;
  created_at: string;
}

// CortexAI
export interface AgentStepTrace {
  id: string;
  step_order: number;
  agent_name: string;
  status: string;
  attempts: number;
  duration_ms: number;
  input_summary: string;
  output_payload: Record<string, unknown>;
  error?: string | null;
  created_at: string;
}

export interface ResearchReport {
  id: string;
  task_id: string;
  title: string;
  executive_summary: string;
  markdown_content: string;
  structured_sections: Array<{ heading: string; body: string }>;
  citations: Array<{
    evidence_id: string;
    document_id: string;
    filename: string;
    page_number: number;
    relevance_score: number;
    excerpt: string;
  }>;
  verification_summary: {
    verification_rate?: number;
    flagged_unsupported?: string[];
    verified_claims?: Array<{
      claim: string;
      status: string;
      support_score: number;
      supporting_evidence_ids: string[];
    }>;
  };
  created_at: string;
}

export interface ResearchTaskSummary {
  id: string;
  query: string;
  status: string;
  current_stage: string;
  max_iterations: number;
  total_duration_ms: number;
  error_message?: string | null;
  report_id?: string | null;
  created_at: string;
  completed_at?: string | null;
}

export interface ResearchTaskDetail extends ResearchTaskSummary {
  state_snapshot: Record<string, unknown>;
  steps: AgentStepTrace[];
  report?: ResearchReport | null;
}

// Sentinel
export interface IncidentSummary {
  id: string;
  title: string;
  service_name: string;
  severity: string;
  status: string;
  event_count: number;
  peak_anomaly_score: number;
  started_at: string;
  ended_at: string;
  feedback_label?: string | null;
  confirmed_root_cause?: string | null;
  created_at: string;
}

export interface LogEventItem {
  id: string;
  timestamp: string;
  service_name: string;
  severity: string;
  message: string;
  latency_ms: number;
  error_rate: number;
  cpu_pct: number;
  memory_pct: number;
  status_code: number;
  ground_truth_anomaly?: boolean | null;
  anomaly_score: number;
  is_anomaly: boolean;
  model_used: string;
  incident_id?: string | null;
}

export interface IncidentDetail extends IncidentSummary {
  root_cause_hypotheses: Array<{
    hypothesis: string;
    confidence: string;
    is_confirmed: boolean;
    supporting_evidence: string;
  }>;
  remediation_suggestions: string[];
  feedback_notes?: string | null;
  events: LogEventItem[];
}

export interface SentinelMetrics {
  total_events: number;
  total_anomalies: number;
  open_incidents: number;
  service_breakdown: Array<{
    service_name: string;
    total: number;
    anomalies: number;
    avg_latency_ms: number;
  }>;
  timeline: Array<{
    timestamp: string;
    service_name: string;
    latency_ms: number;
    error_rate: number;
    anomaly_score: number;
    is_anomaly: boolean;
  }>;
  recent_evaluations: Array<{
    id: string;
    model_type: string;
    sample_count: number;
    precision: number;
    recall: number;
    f1_score: number;
    false_positive_rate: number;
    detection_latency_ms: number;
    confusion_matrix: { tp: number; fp: number; tn: number; fn: number };
    created_at: string;
  }>;
}

export interface SentinelEvaluation {
  model_type: string;
  sample_count: number;
  precision: number;
  recall: number;
  f1_score: number;
  false_positive_rate: number;
  detection_latency_ms: number;
  confusion_matrix: { tp: number; fp: number; tn: number; fn: number };
  comparison: Array<{
    model_type: string;
    sample_count: number;
    precision: number;
    recall: number;
    f1_score: number;
    false_positive_rate: number;
    detection_latency_ms: number;
    confusion_matrix: { tp: number; fp: number; tn: number; fn: number };
  }>;
}
