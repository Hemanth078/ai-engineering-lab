import React, { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  Activity,
  ArrowRight,
  BrainCircuit,
  CheckCircle2,
  Database,
  FileText,
  FlaskConical,
  ShieldCheck,
} from "lucide-react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../services/api";
import type { DashboardSummary, HealthResponse } from "../types/api";
import { Badge, Card, EmptyState, ErrorBanner, LoadingState, SectionHeader, StatCard } from "../components/UI";

export const OverviewPage: React.FC = () => {
  const [summary, setSummary] = useState<DashboardSummary | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadData = async () => {
    setLoading(true);
    setError(null);
    try {
      const [sumRes, healthRes] = await Promise.all([api.dashboardSummary(), api.health()]);
      setSummary(sumRes);
      setHealth(healthRes);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load dashboard overview.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadData();
  }, []);

  if (loading) return <LoadingState message="Loading AI Engineering Lab overview..." />;
  if (error) return <ErrorBanner message={error} />;
  if (!summary) return null;

  const evalChartData = summary.evaluation_highlights.flatMap((hl) =>
    Object.entries(hl.metrics || {}).slice(0, 5).map(([k, v]) => ({
      name: `${hl.module.split(" ")[0]}: ${k}`,
      value: Number(v),
    }))
  );

  return (
    <div className="space-y-6">
      <SectionHeader
        title="Platform Overview"
        subtitle="Unified control plane for Evidence-Grounded RAG, Multi-Agent Research, and ML Anomaly Detection."
        actions={
          <button
            onClick={loadData}
            className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800"
          >
            Refresh Telemetry
          </button>
        }
      />

      {/* Top KPI Row */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <StatCard
          label="TrustLens Corpus"
          value={summary.trustlens_summary.documents}
          hint={`${summary.trustlens_summary.chunks} indexed chunks · ${summary.trustlens_summary.queries} queries`}
          icon={<FileText className="h-5 w-5" />}
          accent="sky"
        />
        <StatCard
          label="CortexAI Research"
          value={summary.cortex_summary.total_tasks}
          hint={`${summary.cortex_summary.completed_tasks} completed · ${summary.cortex_summary.agents_configured} agents`}
          icon={<BrainCircuit className="h-5 w-5" />}
          accent="indigo"
        />
        <StatCard
          label="Sentinel Telemetry"
          value={summary.sentinel_summary.total_logs}
          hint={`${summary.sentinel_summary.open_incidents} open incidents (${summary.sentinel_summary.total_incidents} total)`}
          icon={<Activity className="h-5 w-5" />}
          accent="amber"
        />
        <StatCard
          label="Model Evaluations"
          value={summary.trustlens_summary.experiments + (summary.sentinel_summary.latest_f1 !== null ? 1 : 0)}
          hint={
            summary.sentinel_summary.latest_f1 !== null
              ? `Latest Sentinel F1: ${summary.sentinel_summary.latest_f1}`
              : "Run evaluations to track scores"
          }
          icon={<FlaskConical className="h-5 w-5" />}
          accent="emerald"
        />
      </div>

      {/* Application Launchpad */}
      <div className="grid gap-4 lg:grid-cols-3">
        <Card className="p-5 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 text-sky-400">
                <ShieldCheck className="h-5 w-5" />
                <h2 className="font-semibold text-slate-100">TrustLens AI</h2>
              </div>
              <Badge variant="info">RAG & Eval</Badge>
            </div>
            <p className="mt-2 text-xs leading-relaxed text-slate-400">
              Ingest PDF/DOCX/MD/TXT documents, compare BM25, semantic, and hybrid retrieval with reranking, inspect
              claim-level citations, and track Recall@K, MRR, nDCG, and Faithfulness.
            </p>
          </div>
          <Link
            to="/trustlens"
            className="mt-4 inline-flex items-center gap-1.5 text-xs font-medium text-sky-400 hover:text-sky-300"
          >
            Open TrustLens Workspace <ArrowRight className="h-3.5 w-3.5" />
          </Link>
        </Card>

        <Card className="p-5 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 text-indigo-400">
                <BrainCircuit className="h-5 w-5" />
                <h2 className="font-semibold text-slate-100">CortexAI</h2>
              </div>
              <Badge variant="info">5-Agent Pipeline</Badge>
            </div>
            <p className="mt-2 text-xs leading-relaxed text-slate-400">
              Orchestrate Planner, Research, Analysis, Verification, and Report agents with bounded loops, Pydantic
              state traces, evidence auditing, and Markdown report export.
            </p>
          </div>
          <Link
            to="/cortex"
            className="mt-4 inline-flex items-center gap-1.5 text-xs font-medium text-indigo-400 hover:text-indigo-300"
          >
            Open CortexAI Workspace <ArrowRight className="h-3.5 w-3.5" />
          </Link>
        </Card>

        <Card className="p-5 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 text-amber-400">
                <Activity className="h-5 w-5" />
                <h2 className="font-semibold text-slate-100">AI Production Sentinel</h2>
              </div>
              <Badge variant="warning">ML Ops & RCA</Badge>
            </div>
            <p className="mt-2 text-xs leading-relaxed text-slate-400">
              Ingest production logs, run Isolation Forest and Statistical Z-Score anomaly detectors, group anomalies into
              incidents, review root-cause hypotheses, and evaluate Precision/Recall/F1.
            </p>
          </div>
          <Link
            to="/sentinel"
            className="mt-4 inline-flex items-center gap-1.5 text-xs font-medium text-amber-400 hover:text-amber-300"
          >
            Open Sentinel Workspace <ArrowRight className="h-3.5 w-3.5" />
          </Link>
        </Card>
      </div>

      {/* System Health + Evaluation Chart */}
      <div className="grid gap-4 lg:grid-cols-2">
        <Card className="p-5">
          <div className="flex items-center justify-between mb-4">
            <h2 className="text-sm font-semibold text-slate-100 flex items-center gap-2">
              <Database className="h-4 w-4 text-sky-400" /> System Health & Runtime Mode
            </h2>
            <Badge variant={health?.status === "ok" ? "success" : "warning"}>
              {health?.status?.toUpperCase() || "UNKNOWN"}
            </Badge>
          </div>
          <div className="space-y-2.5">
            {health?.components.map((comp) => (
              <div
                key={comp.name}
                className="flex items-center justify-between rounded-lg border border-slate-800/80 bg-navy-950/60 px-3 py-2 text-xs"
              >
                <div className="flex items-center gap-2">
                  <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
                  <span className="font-mono text-slate-200">{comp.name}</span>
                </div>
                <span className="text-slate-400 truncate max-w-[260px]">{comp.detail || comp.status}</span>
              </div>
            ))}
          </div>
        </Card>

        <Card className="p-5">
          <h2 className="text-sm font-semibold text-slate-100 mb-4">Measured Model Evaluation Highlights</h2>
          {evalChartData.length === 0 ? (
            <EmptyState
              title="No evaluation runs recorded yet"
              description="Run a TrustLens RAG evaluation or a Sentinel ML evaluation to visualize real measured metrics here."
            />
          ) : (
            <div className="h-60">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={evalChartData} margin={{ top: 8, right: 12, left: -16, bottom: 20 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="name" tick={{ fill: "#94a3b8", fontSize: 10 }} angle={-15} textAnchor="end" />
                  <YAxis domain={[0, 1]} tick={{ fill: "#94a3b8", fontSize: 11 }} />
                  <Tooltip
                    contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155", fontSize: "12px" }}
                  />
                  <Bar dataKey="value" fill="#38bdf8" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </Card>
      </div>

      {/* Recent Activity */}
      <Card className="p-5">
        <h2 className="text-sm font-semibold text-slate-100 mb-4">Recent Platform Activity</h2>
        {summary.recent_activity.length === 0 ? (
          <EmptyState
            title="No activity recorded yet"
            description="Upload documents, run research tasks, or ingest logs to populate the audit feed."
          />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="py-2 pr-4 font-medium">Module</th>
                  <th className="py-2 pr-4 font-medium">Action</th>
                  <th className="py-2 pr-4 font-medium">Detail</th>
                  <th className="py-2 pr-4 font-medium">Status</th>
                  <th className="py-2 font-medium">Timestamp</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {summary.recent_activity.map((act) => (
                  <tr key={act.id} className="text-slate-300">
                    <td className="py-2.5 pr-4 font-mono text-sky-400">{act.module}</td>
                    <td className="py-2.5 pr-4 font-medium">{act.action}</td>
                    <td className="py-2.5 pr-4 text-slate-400 max-w-md truncate">{act.detail}</td>
                    <td className="py-2.5 pr-4">
                      <Badge variant={act.status === "success" ? "success" : "danger"}>{act.status}</Badge>
                    </td>
                    <td className="py-2.5 text-slate-500 whitespace-nowrap">
                      {new Date(act.created_at).toLocaleString()}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>
    </div>
  );
};
