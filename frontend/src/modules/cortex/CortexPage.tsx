import React, { useEffect, useState } from "react";
import {
  BrainCircuit,
  CheckCircle2,
  Clock,
  Download,
  FileSearch,
  Play,
  ShieldAlert,
  XCircle,
} from "lucide-react";
import { api } from "../../services/api";
import type { ResearchTaskDetail, ResearchTaskSummary } from "../../types/api";
import { Badge, Card, EmptyState, ErrorBanner, LoadingState, SectionHeader } from "../../components/UI";

export const CortexPage: React.FC = () => {
  const [tasks, setTasks] = useState<ResearchTaskSummary[]>([]);
  const [activeTask, setActiveTask] = useState<ResearchTaskDetail | null>(null);
  const [query, setQuery] = useState("");
  const [maxIterations, setMaxIterations] = useState(4);
  const [topK, setTopK] = useState(3);
  const [loading, setLoading] = useState(true);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [viewMode, setViewMode] = useState<"timeline" | "evidence" | "report">("timeline");

  const loadTasks = async (selectId?: string) => {
    setLoading(true);
    setError(null);
    try {
      const list = await api.listResearchTasks();
      setTasks(list);
      const targetId = selectId || list[0]?.id;
      if (targetId) {
        const detail = await api.getResearchTask(targetId);
        setActiveTask(detail);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load research tasks.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadTasks();
  }, []);

  const handleLaunch = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!query.trim()) return;
    setRunning(true);
    setError(null);
    try {
      const detail = await api.startResearch({
        query,
        max_iterations: maxIterations,
        timeout_seconds: 45,
        top_k_per_subtask: topK,
      });
      setActiveTask(detail);
      setQuery("");
      const list = await api.listResearchTasks();
      setTasks(list);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to run multi-agent research.");
    } finally {
      setRunning(false);
    }
  };

  const handleSelectTask = async (taskId: string) => {
    setError(null);
    try {
      const detail = await api.getResearchTask(taskId);
      setActiveTask(detail);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load task details.");
    }
  };

  const handleExportMarkdown = async () => {
    if (!activeTask?.report?.id) return;
    try {
      const md = await api.downloadReportMarkdown(activeTask.report.id);
      const blob = new Blob([md], { type: "text/markdown;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `cortex-report-${activeTask.report.id.slice(0, 8)}.md`;
      a.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to export report.");
    }
  };

  if (loading) return <LoadingState message="Loading CortexAI workspace..." />;

  const researchStep = activeTask?.steps.find((s) => s.agent_name === "ResearchAgent");
  const evidenceItems = (researchStep?.output_payload?.findings as Array<Record<string, unknown>>) || [];
  const externalNote = (researchStep?.output_payload?.external_search_note as string) || "";

  return (
    <div className="space-y-6">
      <SectionHeader
        title="CortexAI"
        subtitle="5-Agent Research & Decision Intelligence Pipeline (Planner · Research · Analysis · Verification · Report)."
      />

      {error && <ErrorBanner message={error} onDismiss={() => setError(null)} />}

      {/* Launch Form */}
      <Card className="p-5">
        <form onSubmit={handleLaunch} className="space-y-4">
          <div>
            <label className="mb-1.5 block text-xs font-medium text-slate-300">Research Objective</label>
            <div className="flex flex-col gap-2 sm:flex-row">
              <input
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="e.g., Compare hybrid retrieval vs BM25 trade-offs and explain faithfulness safeguards"
                className="flex-1 rounded-lg border border-slate-700 bg-navy-950 px-3.5 py-2.5 text-sm text-slate-100 placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
              />
              <button
                type="submit"
                disabled={running}
                className="inline-flex items-center justify-center gap-2 rounded-lg bg-indigo-600 px-5 py-2.5 text-sm font-medium text-white hover:bg-indigo-500 disabled:opacity-50"
              >
                <Play className="h-4 w-4" />
                {running ? "Executing 5 Agents..." : "Launch Research"}
              </button>
            </div>
          </div>
          <div className="flex flex-wrap gap-4 text-xs text-slate-400">
            <label className="flex items-center gap-2">
              <span>Max Subtasks:</span>
              <input
                type="number"
                min={1}
                max={8}
                value={maxIterations}
                onChange={(e) => setMaxIterations(Number(e.target.value))}
                className="w-16 rounded border border-slate-700 bg-navy-950 px-2 py-1 text-slate-200"
              />
            </label>
            <label className="flex items-center gap-2">
              <span>Top-K per Subtask:</span>
              <input
                type="number"
                min={1}
                max={10}
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value))}
                className="w-16 rounded border border-slate-700 bg-navy-950 px-2 py-1 text-slate-200"
              />
            </label>
          </div>
        </form>
      </Card>

      <div className="grid gap-6 lg:grid-cols-3">
        {/* Task History List */}
        <Card className="p-5 h-fit">
          <h3 className="text-sm font-semibold text-slate-100 mb-3 flex items-center gap-2">
            <BrainCircuit className="h-4 w-4 text-indigo-400" /> Research Runs ({tasks.length})
          </h3>
          {tasks.length === 0 ? (
            <p className="text-xs text-slate-500">No research tasks executed yet.</p>
          ) : (
            <div className="space-y-2.5 max-h-[560px] overflow-y-auto pr-1">
              {tasks.map((t) => (
                <button
                  key={t.id}
                  onClick={() => handleSelectTask(t.id)}
                  className={`w-full text-left rounded-lg border p-3 text-xs transition ${
                    activeTask?.id === t.id
                      ? "border-indigo-500/60 bg-indigo-500/10"
                      : "border-slate-800 bg-navy-950/60 hover:border-slate-700"
                  }`}
                >
                  <p className="font-medium text-slate-200 line-clamp-2">{t.query}</p>
                  <div className="mt-2 flex items-center justify-between text-[11px] text-slate-500">
                    <Badge variant={t.status === "completed" ? "success" : t.status === "failed" ? "danger" : "info"}>
                      {t.status}
                    </Badge>
                    <span>{t.total_duration_ms.toFixed(1)} ms</span>
                  </div>
                </button>
              ))}
            </div>
          )}
        </Card>

        {/* Active Task Inspector */}
        <div className="lg:col-span-2 space-y-4">
          {!activeTask ? (
            <EmptyState
              title="Launch a CortexAI research task"
              description="Upload documents in TrustLens AI first, then launch a multi-agent research query above to trace all 5 agents."
            />
          ) : (
            <>
              <Card className="p-4 flex flex-wrap items-center justify-between gap-3">
                <div className="min-w-0 flex-1">
                  <p className="text-xs text-slate-400">Active Research Task</p>
                  <p className="text-sm font-semibold text-slate-100 truncate">{activeTask.query}</p>
                </div>
                <div className="flex items-center gap-2">
                  <div className="flex rounded-lg border border-slate-800 bg-navy-950 p-1 text-xs">
                    {[
                      { id: "timeline", label: "Agent Timeline" },
                      { id: "evidence", label: `Evidence (${evidenceItems.length})` },
                      { id: "report", label: "Final Report" },
                    ].map((tab) => (
                      <button
                        key={tab.id}
                        onClick={() => setViewMode(tab.id as "timeline" | "evidence" | "report")}
                        className={`rounded-md px-2.5 py-1 font-medium ${
                          viewMode === tab.id ? "bg-indigo-500/20 text-indigo-300" : "text-slate-400 hover:text-slate-200"
                        }`}
                      >
                        {tab.label}
                      </button>
                    ))}
                  </div>
                  {activeTask.report && (
                    <button
                      onClick={handleExportMarkdown}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800"
                    >
                      <Download className="h-3.5 w-3.5" /> Export MD
                    </button>
                  )}
                </div>
              </Card>

              {viewMode === "timeline" && (
                <Card className="p-5">
                  <h3 className="text-sm font-semibold text-slate-100 mb-4">Agent Execution Timeline</h3>
                  <div className="space-y-3">
                    {activeTask.steps.map((step) => (
                      <div key={step.id} className="rounded-lg border border-slate-800 bg-navy-950/70 p-4 text-xs">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="flex items-center gap-2">
                            {step.status === "completed" ? (
                              <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                            ) : (
                              <XCircle className="h-4 w-4 text-rose-400" />
                            )}
                            <span className="font-semibold text-slate-100">
                              Step {step.step_order}: {step.agent_name}
                            </span>
                            <Badge variant={step.status === "completed" ? "success" : "danger"}>{step.status}</Badge>
                          </div>
                          <div className="flex items-center gap-3 font-mono text-[11px] text-slate-400">
                            <span>Attempts: {step.attempts}</span>
                            <span className="inline-flex items-center gap-1">
                              <Clock className="h-3 w-3" /> {step.duration_ms.toFixed(2)} ms
                            </span>
                          </div>
                        </div>
                        <p className="mt-2 text-slate-400">{step.input_summary}</p>
                        <details className="mt-2">
                          <summary className="cursor-pointer text-indigo-400 hover:text-indigo-300">
                            Inspect structured Pydantic output
                          </summary>
                          <pre className="mt-2 max-h-60 overflow-auto rounded bg-navy-900 p-3 text-[11px] text-slate-300">
                            {JSON.stringify(step.output_payload, null, 2)}
                          </pre>
                        </details>
                      </div>
                    ))}
                  </div>
                </Card>
              )}

              {viewMode === "evidence" && (
                <Card className="p-5 space-y-3">
                  <div className="flex items-center justify-between">
                    <h3 className="text-sm font-semibold text-slate-100 flex items-center gap-2">
                      <FileSearch className="h-4 w-4 text-indigo-400" /> Retrieved Evidence Audit
                    </h3>
                    <Badge variant="info">Local Knowledge Base</Badge>
                  </div>
                  {externalNote && (
                    <p className="rounded-lg border border-slate-800 bg-navy-950 px-3 py-2 text-xs text-slate-400">
                      {externalNote}
                    </p>
                  )}
                  {evidenceItems.length === 0 ? (
                    <EmptyState
                      title="No local evidence found"
                      description="Upload relevant documents into TrustLens AI so the ResearchAgent can ground answers."
                    />
                  ) : (
                    evidenceItems.map((ev, idx) => (
                      <div key={idx} className="rounded-lg border border-slate-800 bg-navy-950/70 p-3.5 text-xs">
                        <div className="flex items-center justify-between mb-1.5">
                          <div className="flex items-center gap-2">
                            <Badge variant="info">{String(ev.evidence_id)}</Badge>
                            <span className="font-medium text-slate-200">{String(ev.filename)}</span>
                            <span className="text-slate-500">p.{String(ev.page_number)}</span>
                          </div>
                          <span className="font-mono text-slate-400">
                            Score: {Number(ev.relevance_score || 0).toFixed(3)}
                          </span>
                        </div>
                        <p className="text-slate-300 leading-relaxed">{String(ev.excerpt)}</p>
                      </div>
                    ))
                  )}
                </Card>
              )}

              {viewMode === "report" && (
                <Card className="p-5 space-y-5">
                  {!activeTask.report ? (
                    <EmptyState
                      title="No report generated"
                      description={activeTask.error_message || "Task did not produce a final report."}
                    />
                  ) : (
                    <>
                      <div className="border-b border-slate-800 pb-4">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <h2 className="text-lg font-semibold text-slate-100">{activeTask.report.title}</h2>
                          <Badge variant="success">
                            Verification Rate:{" "}
                            {((activeTask.report.verification_summary.verification_rate ?? 0) * 100).toFixed(0)}%
                          </Badge>
                        </div>
                        <p className="mt-2 text-sm text-slate-300 leading-relaxed">
                          {activeTask.report.executive_summary}
                        </p>
                      </div>

                      <div className="space-y-4">
                        {activeTask.report.structured_sections.map((sec, idx) => (
                          <div key={idx} className="rounded-lg border border-slate-800/80 bg-navy-950/50 p-4">
                            <h3 className="text-sm font-semibold text-indigo-300 mb-2">{sec.heading}</h3>
                            <div className="text-xs leading-relaxed text-slate-300 whitespace-pre-wrap">{sec.body}</div>
                          </div>
                        ))}
                      </div>

                      {(activeTask.report.verification_summary.flagged_unsupported?.length ?? 0) > 0 && (
                        <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 p-3 text-xs text-amber-200">
                          <div className="flex items-center gap-2 font-semibold mb-1">
                            <ShieldAlert className="h-4 w-4 text-amber-400" /> Flagged Unsupported Claims
                          </div>
                          {activeTask.report.verification_summary.flagged_unsupported?.map((c, i) => (
                            <p key={i}>• {c}</p>
                          ))}
                        </div>
                      )}
                    </>
                  )}
                </Card>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
};
