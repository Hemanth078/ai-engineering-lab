import React, { useEffect, useState } from "react";
import {
  Activity,
  AlertOctagon,
  CheckCircle2,
  Cpu,
  FileUp,
  FlaskConical,
  RefreshCw,
  ShieldAlert,
} from "lucide-react";
import {
  Area,
  Bar,
  BarChart,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../../services/api";
import type {
  IncidentDetail,
  IncidentSummary,
  SentinelEvaluation,
  SentinelMetrics,
} from "../../types/api";
import { Badge, Card, EmptyState, ErrorBanner, LoadingState, SectionHeader, StatCard } from "../../components/UI";

const severityVariant = (sev: string) => {
  if (sev === "critical") return "danger";
  if (sev === "high") return "warning";
  if (sev === "medium") return "info";
  return "default";
};

export const SentinelPage: React.FC = () => {
  const [metrics, setMetrics] = useState<SentinelMetrics | null>(null);
  const [incidents, setIncidents] = useState<IncidentSummary[]>([]);
  const [selectedIncident, setSelectedIncident] = useState<IncidentDetail | null>(null);
  const [evaluation, setEvaluation] = useState<SentinelEvaluation | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Ingestion / Training state
  const [csvFile, setCsvFile] = useState<File | null>(null);
  const [modelType, setModelType] = useState<"isolation_forest" | "statistical_zscore">("isolation_forest");
  const [contamination, setContamination] = useState(0.12);
  const [busy, setBusy] = useState(false);

  // Feedback form state
  const [feedbackNotes, setFeedbackNotes] = useState("");
  const [confirmedCause, setConfirmedCause] = useState("");

  const loadAll = async (keepIncidentId?: string) => {
    setLoading(true);
    setError(null);
    try {
      const [m, incs] = await Promise.all([api.getSentinelMetrics(), api.listIncidents()]);
      setMetrics(m);
      setIncidents(incs);
      const targetId = keepIncidentId || incs[0]?.id;
      if (targetId) {
        const det = await api.getIncidentDetail(targetId);
        setSelectedIncident(det);
      } else {
        setSelectedIncident(null);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load Sentinel telemetry.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadAll();
  }, []);

  const handleUploadCsv = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!csvFile) return;
    setBusy(true);
    setError(null);
    try {
      const fd = new FormData();
      fd.append("file", csvFile);
      fd.append("model_type", modelType);
      fd.append("group_incidents", "true");
      await api.uploadLogsCsv(fd);
      setCsvFile(null);
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "CSV log upload failed.");
    } finally {
      setBusy(false);
    }
  };

  const handleTrain = async () => {
    setBusy(true);
    setError(null);
    try {
      await api.trainSentinel({
        model_type: modelType,
        contamination,
        zscore_threshold: 2.6,
        rescore_existing: true,
      });
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Model training failed.");
    } finally {
      setBusy(false);
    }
  };

  const handleEvaluate = async () => {
    setBusy(true);
    setError(null);
    try {
      const res = await api.evaluateSentinel(modelType);
      setEvaluation(res);
      await loadAll(selectedIncident?.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Evaluation failed.");
    } finally {
      setBusy(false);
    }
  };

  const handleFeedback = async (label: "true_positive" | "false_positive") => {
    if (!selectedIncident) return;
    setBusy(true);
    setError(null);
    try {
      await api.submitIncidentFeedback(selectedIncident.id, {
        feedback_label: label,
        confirmed_root_cause: confirmedCause.trim() || undefined,
        notes: feedbackNotes.trim() || undefined,
        status: label === "false_positive" ? "false_positive" : "acknowledged",
      });
      setFeedbackNotes("");
      setConfirmedCause("");
      await loadAll(selectedIncident.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Feedback submission failed.");
    } finally {
      setBusy(false);
    }
  };

  if (loading) return <LoadingState message="Loading AI Production Sentinel..." />;

  return (
    <div className="space-y-6">
      <SectionHeader
        title="AI Production Sentinel"
        subtitle="ML-powered telemetry anomaly detection, incident grouping, root-cause hypotheses, and model benchmarking."
        actions={
          <div className="flex flex-wrap gap-2">
            <button
              onClick={handleTrain}
              disabled={busy}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800 disabled:opacity-50"
            >
              <RefreshCw className="h-3.5 w-3.5" /> Retrain & Rescore
            </button>
            <button
              onClick={handleEvaluate}
              disabled={busy}
              className="inline-flex items-center gap-1.5 rounded-lg bg-amber-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-amber-500 disabled:opacity-50"
            >
              <FlaskConical className="h-3.5 w-3.5" /> Benchmark Detectors
            </button>
          </div>
        }
      />

      {error && <ErrorBanner message={error} onDismiss={() => setError(null)} />}

      {/* KPI Row */}
      <div className="grid gap-4 sm:grid-cols-3">
        <StatCard
          label="Ingested Log Events"
          value={metrics?.total_events ?? 0}
          icon={<Activity className="h-5 w-5" />}
          accent="sky"
        />
        <StatCard
          label="Anomalies Detected"
          value={metrics?.total_anomalies ?? 0}
          icon={<AlertOctagon className="h-5 w-5" />}
          accent="rose"
        />
        <StatCard
          label="Open Incidents"
          value={metrics?.open_incidents ?? 0}
          hint={`${incidents.length} total grouped incidents`}
          icon={<ShieldAlert className="h-5 w-5" />}
          accent="amber"
        />
      </div>

      {/* Upload & Detector Config + Anomaly Timeline */}
      <div className="grid gap-6 lg:grid-cols-3">
        <Card className="p-5">
          <h3 className="text-sm font-semibold text-slate-100 mb-4 flex items-center gap-2">
            <FileUp className="h-4 w-4 text-amber-400" /> Log CSV Ingestion & Detector
          </h3>
          <form onSubmit={handleUploadCsv} className="space-y-3 text-xs">
            <div>
              <label className="mb-1 block text-slate-300">CSV Log Dataset</label>
              <input
                type="file"
                accept=".csv"
                onChange={(e) => setCsvFile(e.target.files?.[0] || null)}
                className="w-full rounded-lg border border-slate-700 bg-navy-950 p-2 text-slate-300 file:mr-3 file:rounded file:border-0 file:bg-amber-500/20 file:px-3 file:py-1 file:text-xs file:text-amber-300"
              />
              <p className="mt-1 text-[11px] text-slate-500">
                Try <code>datasets/sentinel_production_logs.csv</code> for labeled anomalies.
              </p>
            </div>
            <div>
              <label className="mb-1 block text-slate-400">ML Detector</label>
              <select
                value={modelType}
                onChange={(e) => setModelType(e.target.value as "isolation_forest" | "statistical_zscore")}
                className="w-full rounded-md border border-slate-700 bg-navy-950 px-2.5 py-2 text-slate-200"
              >
                <option value="isolation_forest">Isolation Forest (scikit-learn)</option>
                <option value="statistical_zscore">Statistical Z-Score Baseline</option>
              </select>
            </div>
            {modelType === "isolation_forest" && (
              <div>
                <label className="mb-1 block text-slate-400">Contamination ({contamination})</label>
                <input
                  type="range"
                  min={0.02}
                  max={0.35}
                  step={0.02}
                  value={contamination}
                  onChange={(e) => setContamination(Number(e.target.value))}
                  className="w-full accent-amber-500"
                />
              </div>
            )}
            <button
              type="submit"
              disabled={!csvFile || busy}
              className="w-full rounded-lg bg-amber-600 px-4 py-2 text-sm font-medium text-white hover:bg-amber-500 disabled:opacity-50"
            >
              {busy ? "Scoring Logs..." : "Upload & Score Logs"}
            </button>
          </form>
        </Card>

        <Card className="p-5 lg:col-span-2">
          <h3 className="text-sm font-semibold text-slate-100 mb-4">Latency & Anomaly Score Timeline</h3>
          {!metrics || metrics.timeline.length === 0 ? (
            <EmptyState
              title="No telemetry events ingested"
              description="Upload a CSV log file or send structured JSON logs to visualize anomaly scores."
            />
          ) : (
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <ComposedChart data={metrics.timeline}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis
                    dataKey="timestamp"
                    tickFormatter={(v) => new Date(v).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}
                    tick={{ fill: "#94a3b8", fontSize: 10 }}
                  />
                  <YAxis yAxisId="left" tick={{ fill: "#94a3b8", fontSize: 11 }} />
                  <YAxis yAxisId="right" orientation="right" domain={[0, 1]} tick={{ fill: "#f59e0b", fontSize: 11 }} />
                  <Tooltip contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155", fontSize: "12px" }} />
                  <Legend wrapperStyle={{ fontSize: "11px" }} />
                  <Area
                    yAxisId="left"
                    type="monotone"
                    dataKey="latency_ms"
                    name="Latency (ms)"
                    fill="#38bdf822"
                    stroke="#38bdf8"
                  />
                  <Line
                    yAxisId="right"
                    type="monotone"
                    dataKey="anomaly_score"
                    name="Anomaly Score"
                    stroke="#f59e0b"
                    dot={false}
                    strokeWidth={2}
                  />
                </ComposedChart>
              </ResponsiveContainer>
            </div>
          )}
        </Card>
      </div>

      {/* Evaluation Comparison */}
      {evaluation && (
        <Card className="p-5">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
            <h3 className="text-sm font-semibold text-slate-100 flex items-center gap-2">
              <Cpu className="h-4 w-4 text-emerald-400" /> ML Detector Evaluation ({evaluation.sample_count} labeled logs)
            </h3>
            <Badge variant="info">Active: {evaluation.model_type}</Badge>
          </div>
          <div className="grid gap-6 lg:grid-cols-2">
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={evaluation.comparison}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="model_type" tick={{ fill: "#94a3b8", fontSize: 11 }} />
                  <YAxis domain={[0, 1]} tick={{ fill: "#94a3b8", fontSize: 11 }} />
                  <Tooltip contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155", fontSize: "12px" }} />
                  <Legend wrapperStyle={{ fontSize: "11px" }} />
                  <Bar dataKey="precision" name="Precision" fill="#38bdf8" />
                  <Bar dataKey="recall" name="Recall" fill="#34d399" />
                  <Bar dataKey="f1_score" name="F1 Score" fill="#f59e0b" />
                  <Bar dataKey="false_positive_rate" name="FPR" fill="#fb7185" />
                </BarChart>
              </ResponsiveContainer>
            </div>
            <div className="space-y-3 text-xs">
              {evaluation.comparison.map((row) => (
                <div key={row.model_type} className="rounded-lg border border-slate-800 bg-navy-950/60 p-3.5">
                  <div className="flex items-center justify-between mb-2">
                    <span className="font-mono font-semibold text-slate-100">{row.model_type}</span>
                    <span className="text-slate-400">Latency: {row.detection_latency_ms} ms</span>
                  </div>
                  <div className="grid grid-cols-4 gap-2 text-center font-mono">
                    <div className="rounded bg-navy-900 p-2">
                      <p className="text-[10px] text-slate-400">Precision</p>
                      <p className="text-sky-400 font-semibold">{row.precision.toFixed(3)}</p>
                    </div>
                    <div className="rounded bg-navy-900 p-2">
                      <p className="text-[10px] text-slate-400">Recall</p>
                      <p className="text-emerald-400 font-semibold">{row.recall.toFixed(3)}</p>
                    </div>
                    <div className="rounded bg-navy-900 p-2">
                      <p className="text-[10px] text-slate-400">F1</p>
                      <p className="text-amber-400 font-semibold">{row.f1_score.toFixed(3)}</p>
                    </div>
                    <div className="rounded bg-navy-900 p-2">
                      <p className="text-[10px] text-slate-400">FPR</p>
                      <p className="text-rose-400 font-semibold">{row.false_positive_rate.toFixed(3)}</p>
                    </div>
                  </div>
                  <p className="mt-2 text-[11px] text-slate-400 font-mono">
                    Confusion Matrix — TP: {row.confusion_matrix.tp} · FP: {row.confusion_matrix.fp} · TN:{" "}
                    {row.confusion_matrix.tn} · FN: {row.confusion_matrix.fn}
                  </p>
                </div>
              ))}
            </div>
          </div>
        </Card>
      )}

      {/* Incidents List + Detail */}
      <div className="grid gap-6 lg:grid-cols-3">
        <Card className="p-5 h-fit">
          <h3 className="text-sm font-semibold text-slate-100 mb-3">Detected Incidents ({incidents.length})</h3>
          {incidents.length === 0 ? (
            <p className="text-xs text-slate-500">No grouped incidents yet.</p>
          ) : (
            <div className="space-y-2.5 max-h-[540px] overflow-y-auto pr-1">
              {incidents.map((inc) => (
                <button
                  key={inc.id}
                  onClick={() => api.getIncidentDetail(inc.id).then(setSelectedIncident)}
                  className={`w-full text-left rounded-lg border p-3 text-xs transition ${
                    selectedIncident?.id === inc.id
                      ? "border-amber-500/60 bg-amber-500/10"
                      : "border-slate-800 bg-navy-950/60 hover:border-slate-700"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <Badge variant={severityVariant(inc.severity)}>{inc.severity.toUpperCase()}</Badge>
                    <span className="font-mono text-[11px] text-slate-400">peak {inc.peak_anomaly_score.toFixed(2)}</span>
                  </div>
                  <p className="mt-1.5 font-medium text-slate-100">{inc.title}</p>
                  <div className="mt-1.5 flex items-center justify-between text-[11px] text-slate-500">
                    <span>{inc.service_name}</span>
                    <span>{inc.status}</span>
                  </div>
                </button>
              ))}
            </div>
          )}
        </Card>

        <div className="lg:col-span-2">
          {!selectedIncident ? (
            <EmptyState
              title="Select an incident to inspect root-cause analysis"
              description="Upload logs containing anomalies to automatically cluster events and generate root-cause hypotheses."
            />
          ) : (
            <Card className="p-5 space-y-5">
              <div className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-800 pb-4">
                <div>
                  <div className="flex items-center gap-2">
                    <Badge variant={severityVariant(selectedIncident.severity)}>
                      {selectedIncident.severity.toUpperCase()}
                    </Badge>
                    <Badge>{selectedIncident.status}</Badge>
                    {selectedIncident.feedback_label && (
                      <Badge variant={selectedIncident.feedback_label === "true_positive" ? "success" : "warning"}>
                        {selectedIncident.feedback_label}
                      </Badge>
                    )}
                  </div>
                  <h3 className="mt-2 text-base font-semibold text-slate-100">{selectedIncident.title}</h3>
                  <p className="mt-1 text-xs text-slate-400">
                    Service: <span className="text-slate-200">{selectedIncident.service_name}</span> · Window:{" "}
                    {new Date(selectedIncident.started_at).toLocaleString()} –{" "}
                    {new Date(selectedIncident.ended_at).toLocaleTimeString()}
                  </p>
                </div>
              </div>

              {/* Confirmed Root Cause vs Suggested Hypotheses */}
              {selectedIncident.confirmed_root_cause && (
                <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/10 p-3 text-xs text-emerald-200">
                  <div className="flex items-center gap-2 font-semibold mb-1">
                    <CheckCircle2 className="h-4 w-4 text-emerald-400" /> Confirmed Root Cause
                  </div>
                  <p>{selectedIncident.confirmed_root_cause}</p>
                </div>
              )}

              <div>
                <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2">
                  Root Cause Hypotheses (Unconfirmed AI Suggestions)
                </h4>
                <div className="space-y-2.5">
                  {selectedIncident.root_cause_hypotheses.map((h, idx) => (
                    <div key={idx} className="rounded-lg border border-slate-800 bg-navy-950/70 p-3 text-xs">
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-semibold text-amber-300">{h.hypothesis}</span>
                        <Badge variant="warning">Suggested · Not Confirmed</Badge>
                      </div>
                      <p className="mt-1.5 text-slate-300">{h.supporting_evidence}</p>
                    </div>
                  ))}
                </div>
              </div>

              <div>
                <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2">
                  Potential Remediation Actions
                </h4>
                <ul className="space-y-1.5 text-xs text-slate-300 list-disc pl-5">
                  {selectedIncident.remediation_suggestions.map((r, i) => (
                    <li key={i}>{r}</li>
                  ))}
                </ul>
              </div>

              {/* Feedback Controls */}
              <div className="rounded-lg border border-slate-800 bg-navy-950/50 p-4 space-y-3 text-xs">
                <h4 className="font-semibold text-slate-200">Operator Feedback & Root Cause Confirmation</h4>
                <div className="grid gap-3 sm:grid-cols-2">
                  <input
                    type="text"
                    value={confirmedCause}
                    onChange={(e) => setConfirmedCause(e.target.value)}
                    placeholder="Confirmed root cause (optional)"
                    className="rounded-md border border-slate-700 bg-navy-950 px-3 py-1.5 text-slate-200"
                  />
                  <input
                    type="text"
                    value={feedbackNotes}
                    onChange={(e) => setFeedbackNotes(e.target.value)}
                    placeholder="Triage notes (optional)"
                    className="rounded-md border border-slate-700 bg-navy-950 px-3 py-1.5 text-slate-200"
                  />
                </div>
                <div className="flex flex-wrap gap-2">
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => handleFeedback("true_positive")}
                    className="rounded-md bg-emerald-600 px-3 py-1.5 font-medium text-white hover:bg-emerald-500 disabled:opacity-50"
                  >
                    Mark True Positive
                  </button>
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => handleFeedback("false_positive")}
                    className="rounded-md border border-rose-500/40 bg-rose-500/10 px-3 py-1.5 font-medium text-rose-300 hover:bg-rose-500/20 disabled:opacity-50"
                  >
                    Mark False Positive
                  </button>
                </div>
              </div>

              {/* Related Anomalous Log Events */}
              <div>
                <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2">
                  Correlated Anomalous Events ({selectedIncident.events.length})
                </h4>
                <div className="overflow-x-auto max-h-60">
                  <table className="w-full text-left text-xs">
                    <thead>
                      <tr className="border-b border-slate-800 text-slate-400">
                        <th className="py-1.5 pr-3">Time</th>
                        <th className="py-1.5 pr-3">Sev</th>
                        <th className="py-1.5 pr-3">Latency</th>
                        <th className="py-1.5 pr-3">Err</th>
                        <th className="py-1.5 pr-3">Score</th>
                        <th className="py-1.5">Message</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/70">
                      {selectedIncident.events.map((ev) => (
                        <tr key={ev.id} className="text-slate-300">
                          <td className="py-2 pr-3 font-mono text-[11px] whitespace-nowrap">
                            {new Date(ev.timestamp).toLocaleTimeString()}
                          </td>
                          <td className="py-2 pr-3 font-mono text-rose-400">{ev.severity}</td>
                          <td className="py-2 pr-3 font-mono">{ev.latency_ms}ms</td>
                          <td className="py-2 pr-3 font-mono">{(ev.error_rate * 100).toFixed(1)}%</td>
                          <td className="py-2 pr-3 font-mono text-amber-400">{ev.anomaly_score.toFixed(3)}</td>
                          <td className="py-2 text-slate-300">{ev.message}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </Card>
          )}
        </div>
      </div>
    </div>
  );
};
