"""Structured Pydantic schemas for CortexAI agents, state, tasks, and reports."""

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class ResearchSubtask(BaseModel):
    subtask_id: str
    title: str
    search_query: str
    rationale: str


class PlannerOutput(BaseModel):
    goal: str
    subtasks: List[ResearchSubtask]
    strategy_notes: str


class EvidenceItem(BaseModel):
    evidence_id: str
    subtask_id: str
    source_type: str  # local_knowledge_base | external_tool
    document_id: str
    filename: str
    page_number: int
    relevance_score: float
    excerpt: str


class ResearchOutput(BaseModel):
    findings: List[EvidenceItem]
    tools_used: List[str]
    external_search_configured: bool
    external_search_note: str
    total_evidence_count: int


class SourceRecommendation(BaseModel):
    evidence_id: str
    document_id: str
    filename: str
    page_number: int
    recommendation: str


class SourceFinding(BaseModel):
    evidence_id: str
    document_id: str
    filename: str
    page_number: int
    finding: str


class CategoryComparison(BaseModel):
    category: str
    sources: List[str]
    findings: List[SourceFinding] = Field(default_factory=list)
    recommendations: List[SourceRecommendation]
    agreements: List[str]
    additional_recommendations: List[str] = Field(default_factory=list)
    differences: List[str]
    contradictions: List[str]
    missing_evidence: List[str]
    limitations: str


class AnalysisOutput(BaseModel):
    research_query: str = ""
    key_insights: List[str]
    comparisons: List[str]
    contradictions: List[str]
    confidence_notes: str
    category_comparisons: List[CategoryComparison] = Field(default_factory=list)
    agreements: List[str] = Field(default_factory=list)
    additional_recommendations: List[str] = Field(default_factory=list)
    differences: List[str] = Field(default_factory=list)
    direct_contradictions: List[str] = Field(default_factory=list)
    missing_evidence: List[str] = Field(default_factory=list)
    comparison_method: str = "deterministic_demo"


class VerifiedClaimItem(BaseModel):
    claim: str
    status: str  # verified | partially_supported | unsupported
    support_score: float
    supporting_evidence_ids: List[str]


class VerificationOutput(BaseModel):
    verified_claims: List[VerifiedClaimItem]
    overall_verification_rate: float
    flagged_unsupported: List[str]
    claim_support_rate: float = 0.0
    citation_validity: float = 0.0
    source_coverage: float = 0.0
    research_completeness: float = 0.0
    unsupported_claim_count: int = 0
    missing_evidence_count: int = 0


class ReportSection(BaseModel):
    heading: str
    body: str


class ReportOutput(BaseModel):
    title: str
    executive_summary: str
    sections: List[ReportSection]
    citations: List[Dict[str, Any]]
    markdown_content: str


class ResearchPipelineState(BaseModel):
    task_id: str
    query: str
    current_stage: str = "queued"
    iteration: int = 0
    max_iterations: int = 5
    planner: Optional[PlannerOutput] = None
    research: Optional[ResearchOutput] = None
    analysis: Optional[AnalysisOutput] = None
    verification: Optional[VerificationOutput] = None
    report: Optional[ReportOutput] = None


class CreateResearchRequest(BaseModel):
    query: str = Field(min_length=4, max_length=2000)
    max_iterations: int = Field(default=4, ge=1, le=8)
    timeout_seconds: int = Field(default=45, ge=5, le=180)
    top_k_per_subtask: int = Field(default=5, ge=1, le=10)
    document_ids: Optional[List[str]] = None


class AgentStepTraceOut(BaseModel):
    id: str
    step_order: int
    agent_name: str
    status: str
    attempts: int
    duration_ms: float
    input_summary: str
    output_payload: Dict[str, Any]
    error: Optional[str] = None
    created_at: datetime

    model_config = {"from_attributes": True}


class ResearchReportOut(BaseModel):
    id: str
    task_id: str
    title: str
    executive_summary: str
    markdown_content: str
    structured_sections: List[Dict[str, Any]]
    citations: List[Dict[str, Any]]
    verification_summary: Dict[str, Any]
    created_at: datetime

    model_config = {"from_attributes": True}


class ResearchTaskSummaryOut(BaseModel):
    id: str
    query: str
    status: str
    current_stage: str
    max_iterations: int
    total_duration_ms: float
    error_message: Optional[str] = None
    report_id: Optional[str] = None
    created_at: datetime
    completed_at: Optional[datetime] = None


class ResearchTaskDetailOut(ResearchTaskSummaryOut):
    state_snapshot: Dict[str, Any] = Field(default_factory=dict)
    steps: List[AgentStepTraceOut] = Field(default_factory=list)
    report: Optional[ResearchReportOut] = None
