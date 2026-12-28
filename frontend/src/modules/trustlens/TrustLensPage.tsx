import React, { useEffect, useState } from "react";
import {
  AlertTriangle,
  BookOpen,
  CheckCircle2,
  FileUp,
  FlaskConical,
  Search,
  Sparkles,
  Trash2,
} from "lucide-react";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../../services/api";
import type {
  TrustLensDocument,
  TrustLensExperiment,
  TrustLensQueryHistoryItem,
  TrustLensQueryResponse,
} from "../../types/api";
import { Badge, Card, EmptyState, ErrorBanner, LoadingState, SectionHeader } from "../../components/UI";

type Tab = "qa" | "documents" | "evaluation";

export const TrustLensPage: React.FC = () => {
  const [activeTab, setActiveTab] = useState<Tab>("qa");
  const [docs, setDocs] = useState<TrustLensDocument[]>([]);
  const [history, setHistory] = useState<TrustLensQueryHistoryItem[]>([]);
  const [experiments, setExperiments] = useState<TrustLensExperiment[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Upload state
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [chunkStrategy, setChunkStrategy] = useState<"recursive" | "fixed">("recursive");
  const [chunkSize, setChunkSize] = useState(500);
  const [chunkOverlap, setChunkOverlap] = useState(80);
  const [uploading, setUploading] = useState(false);

  // Query state
  const [question, setQuestion] = useState("");
  const [retrievalStrategy, setRetrievalStrategy] = useState<"hybrid" | "bm25" | "semantic">("hybrid");
  const [topK, setTopK] = useState(5);
  const [rerank, setRerank] = useState(true);
  const [abstentionThreshold, setAbstentionThreshold] = useState(0.18);
  const [querying, setQuerying] = useState(false);
  const [queryResult, setQueryResult] = useState<TrustLensQueryResponse | null>(null);

  // Evaluation state
  const [expName, setExpName] = useState("Hybrid + Recursive Baseline");
  const [evalRetrieval, setEvalRetrieval] = useState<"hybrid" | "bm25" | "semantic">("hybrid");
  const [evalChunk, setEvalChunk] = useState<"recursive" | "fixed">("recursive");
  const [evalRerank, setEvalRerank] = useState(true);
  const [evaluating, setEvaluating] = useState(false);

  const loadAll = async () => {
    setLoading(true);
    setError(null);
    try {
      const [d, h, e] = await Promise.all([
        api.listDocuments(),
        api.listTrustLensQueries(),
        api.listTrustLensExperiments(),
      ]);
      setDocs(d);
      setHistory(h);
      setExperiments(e);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load TrustLens data.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadAll();
  }, []);

  const handleUpload = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedFile) return;
    setUploading(true);
    setError(null);
    try {
      const fd = new FormData();
      fd.append("file", selectedFile);
      fd.append("chunk_strategy", chunkStrategy);
      fd.append("chunk_size", String(chunkSize));
      fd.append("chunk_overlap", String(chunkOverlap));
      fd.append("embedding_backend", "hash_dense_384");
      await api.uploadDocument(fd);
      setSelectedFile(null);
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed.");
    } finally {
      setUploading(false);
    }
  };

  const handleDeleteDoc = async (docId: string) => {
    setError(null);
    try {
      await api.deleteDocument(docId);
      setDocs((prev) => prev.filter((d) => d.id !== docId));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete document.");
    }
  };

  const handleQuery = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!question.trim()) return;
    setQuerying(true);
    setError(null);
    try {
      const res = await api.queryTrustLens({
        question,
        retrieval_strategy: retrievalStrategy,
        top_k: topK,
        rerank,
        abstention_threshold: abstentionThreshold,
      });
      setQueryResult(res);
      const updatedHist = await api.listTrustLensQueries();
      setHistory(updatedHist);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Query execution failed.");
    } finally {
      setQuerying(false);
    }
  };

  const handleRunEval = async (e: React.FormEvent) => {
    e.preventDefault();
    setEvaluating(true);
    setError(null);
    try {
      await api.evaluateTrustLens({
        experiment_name: expName,
        retrieval_strategy: evalRetrieval,
        chunk_strategy: evalChunk,
        embedding_backend: "hash_dense_384",
        rerank: evalRerank,
        top_k: 5,
        abstention_threshold: abstentionThreshold,
      });
      const updated = await api.listTrustLensExperiments();
      setExperiments(updated);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Evaluation failed.");
    } finally {
      setEvaluating(false);
    }
  };

  const expChartData = experiments.slice(0, 6).reverse().map((exp) => ({
    name: exp.name.slice(0, 18),
    recall_at_k: exp.metrics.recall_at_k ?? 0,
    mrr: exp.metrics.mrr ?? 0,
    ndcg: exp.metrics.ndcg ?? 0,
    faithfulness: exp.metrics.faithfulness ?? 0,
    citation_correctness: exp.metrics.citation_correctness ?? 0,
  }));

  if (loading) return <LoadingState message="Loading TrustLens AI workspace..." />;

  return (
    <div className="space-y-6">
      <SectionHeader
        title="TrustLens AI"
        subtitle="Evidence-grounded RAG with hybrid retrieval, claim verification, abstention, and MLOps evaluation."
        actions={
          <div className="flex rounded-lg border border-slate-800 bg-navy-900 p-1 text-xs">
            {[
              { id: "qa", label: "Q&A & Citations" },
              { id: "documents", label: `Documents (${docs.length})` },
              { id: "evaluation", label: `Experiments (${experiments.length})` },
            ].map((t) => (
              <button
                key={t.id}
                onClick={() => setActiveTab(t.id as Tab)}
                className={`rounded-md px-3 py-1.5 font-medium transition ${
                  activeTab === t.id ? "bg-sky-500/20 text-sky-300" : "text-slate-400 hover:text-slate-200"
                }`}
              >
                {t.label}
              </button>
            ))}
          </div>
        }
      />

      {error && <ErrorBanner message={error} onDismiss={() => setError(null)} />}

      {/* Q&A TAB */}
      {activeTab === "qa" && (
        <div className="grid gap-6 lg:grid-cols-3">
          <div className="space-y-4 lg:col-span-2">
            <Card className="p-5">
              <form onSubmit={handleQuery} className="space-y-4">
                <div>
                  <label className="mb-1.5 block text-xs font-medium text-slate-300">Ask your Knowledge Base</label>
                  <div className="flex gap-2">
                    <input
                      type="text"
                      value={question}
                      onChange={(e) => setQuestion(e.target.value)}
                      placeholder="e.g., How does hybrid retrieval balance BM25 and semantic vectors?"
                      className="flex-1 rounded-lg border border-slate-700 bg-navy-950 px-3.5 py-2.5 text-sm text-slate-100 placeholder-slate-500 focus:border-sky-500 focus:outline-none"
                    />
                    <button
                      type="submit"
                      disabled={querying}
                      className="inline-flex items-center gap-2 rounded-lg bg-sky-600 px-4 py-2.5 text-sm font-medium text-white hover:bg-sky-500 disabled:opacity-50"
                    >
                      <Search className="h-4 w-4" />
                      {querying ? "Retrieving..." : "Ask"}
                    </button>
                  </div>
                </div>

                <div className="grid gap-3 sm:grid-cols-4 text-xs">
                  <div>
                    <label className="mb-1 block text-slate-400">Strategy</label>
                    <select
                      value={retrievalStrategy}
                      onChange={(e) => setRetrievalStrategy(e.target.value as "hybrid" | "bm25" | "semantic")}
                      className="w-full rounded-md border border-slate-700 bg-navy-950 px-2.5 py-1.5 text-slate-200"
                    >
                      <option value="hybrid">Hybrid (BM25 + Vector)</option>
                      <option value="bm25">BM25 Keyword</option>
                      <option value="semantic">Semantic Vector</option>
                    </select>
                  </div>
                  <div>
                    <label className="mb-1 block text-slate-400">Top-K Passages</label>
                    <input
                      type="number"
                      min={1}
                      max={20}
                      value={topK}
                      onChange={(e) => setTopK(Number(e.target.value))}
                      className="w-full rounded-md border border-slate-700 bg-navy-950 px-2.5 py-1.5 text-slate-200"
                    />
                  </div>
                  <div>
                    <label className="mb-1 block text-slate-400">Abstention Floor ({abstentionThreshold})</label>
                    <input
                      type="range"
                      min={0}
                      max={0.6}
                      step={0.02}
                      value={abstentionThreshold}
                      onChange={(e) => setAbstentionThreshold(Number(e.target.value))}
                      className="w-full accent-sky-500"
                    />
                  </div>
                  <div className="flex items-end">
                    <label className="flex items-center gap-2 rounded-md border border-slate-700 bg-navy-950 px-3 py-1.5 w-full cursor-pointer">
                      <input
                        type="checkbox"
                        checked={rerank}
                        onChange={(e) => setRerank(e.target.checked)}
                        className="accent-sky-500"
                      />
                      <span className="text-slate-200">Reranking</span>
                    </label>
                  </div>
                </div>
              </form>
            </Card>

            {queryResult ? (
              <div className="space-y-4">
                <Card className="p-5">
                  <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
                    <div className="flex items-center gap-2">
                      <Sparkles className="h-4 w-4 text-sky-400" />
                      <h3 className="text-sm font-semibold text-slate-100">Grounded Answer</h3>
                    </div>
                    <div className="flex flex-wrap items-center gap-2">
                      <Badge variant={queryResult.abstained ? "warning" : "success"}>
                        {queryResult.abstained ? "Abstained (Insufficient Evidence)" : "Evidence Grounded"}
                      </Badge>
                      <Badge variant="info">Faithfulness: {(queryResult.faithfulness_score * 100).toFixed(0)}%</Badge>
                      <Badge>{queryResult.latency_ms} ms</Badge>
                    </div>
                  </div>
                  <p className="text-sm leading-relaxed text-slate-200 whitespace-pre-wrap">{queryResult.answer}</p>
                  <div className="mt-3 flex flex-wrap gap-3 text-[11px] text-slate-500">
                    <span>Provider: {queryResult.provider_used}</span>
                    <span>Reranker: {queryResult.reranker_backend}</span>
                    <span>Unsupported claims: {queryResult.unsupported_claim_count}</span>
                  </div>
                </Card>

                {/* Claim Verification */}
                {queryResult.claims.length > 0 && (
                  <Card className="p-5">
                    <h3 className="text-sm font-semibold text-slate-100 mb-3">Claim-Level Faithfulness Audit</h3>
                    <div className="space-y-2">
                      {queryResult.claims.map((cl, idx) => (
                        <div
                          key={idx}
                          className="flex items-start justify-between gap-3 rounded-lg border border-slate-800 bg-navy-950/60 p-3 text-xs"
                        >
                          <div className="flex items-start gap-2">
                            {cl.is_supported ? (
                              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-400" />
                            ) : (
                              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
                            )}
                            <span className="text-slate-200">{cl.claim}</span>
                          </div>
                          <div className="shrink-0 text-right">
                            <Badge variant={cl.is_supported ? "success" : "warning"}>
                              {cl.is_supported ? "Supported" : "Unsupported"}
                            </Badge>
                            <p className="mt-1 text-[10px] text-slate-500">score {cl.support_score.toFixed(2)}</p>
                          </div>
                        </div>
                      ))}
                    </div>
                  </Card>
                )}

                {/* Retrieved Passages & Citations */}
                <Card className="p-5">
                  <h3 className="text-sm font-semibold text-slate-100 mb-3">
                    Retrieved Passages & Citations ({queryResult.passages.length})
                  </h3>
                  {queryResult.passages.length === 0 ? (
                    <EmptyState
                      title="No matching passages"
                      description="Upload documents in the Documents tab first or adjust your query."
                    />
                  ) : (
                    <div className="space-y-3">
                      {queryResult.passages.map((p, idx) => (
                        <div key={p.chunk_id} className="rounded-lg border border-slate-800 bg-navy-950/70 p-3.5 text-xs">
                          <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
                            <div className="flex items-center gap-2">
                              <Badge variant="info">[{idx + 1}]</Badge>
                              <span className="font-medium text-slate-200">{p.filename}</span>
                              <span className="text-slate-500">Page {p.page_number} · Chunk #{p.chunk_index}</span>
                            </div>
                            <div className="flex items-center gap-2 font-mono text-[11px] text-slate-400">
                              <span>Score: {p.score.toFixed(3)}</span>
                              <span>BM25: {p.bm25_score.toFixed(2)}</span>
                              <span>Vec: {p.semantic_score.toFixed(2)}</span>
                              {p.rerank_score !== null && p.rerank_score !== undefined && (
                                <span className="text-sky-400">Rerank: {p.rerank_score.toFixed(2)}</span>
                              )}
                            </div>
                          </div>
                          <p className="text-slate-300 leading-relaxed">{p.content}</p>
                          {p.highlight_spans.length > 0 && (
                            <div className="mt-2 rounded border border-sky-500/20 bg-sky-500/5 px-2.5 py-1.5 text-[11px] text-sky-200">
                              <span className="font-semibold text-sky-400">Supporting highlight: </span>
                              {p.highlight_spans[0]}
                            </div>
                          )}
                        </div>
                      ))}
                    </div>
                  )}
                </Card>
              </div>
            ) : (
              <EmptyState
                title="Ask a question to inspect grounded retrieval"
                description={
                  docs.length === 0
                    ? "Start by uploading a PDF, DOCX, TXT, or Markdown document in the Documents tab."
                    : "Enter a query above to retrieve passages, inspect BM25 vs vector scores, and verify claims."
                }
              />
            )}
          </div>

          {/* Query History Sidebar */}
          <Card className="p-5 h-fit">
            <h3 className="text-sm font-semibold text-slate-100 mb-3 flex items-center gap-2">
              <BookOpen className="h-4 w-4 text-sky-400" /> Recent Query History
            </h3>
            {history.length === 0 ? (
              <p className="text-xs text-slate-500">No queries executed yet.</p>
            ) : (
              <div className="space-y-2.5 max-h-[540px] overflow-y-auto pr-1">
                {history.map((item) => (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => setQuestion(item.question)}
                    className="w-full text-left rounded-lg border border-slate-800 bg-navy-950/60 p-3 text-xs hover:border-sky-500/40 transition"
                  >
                    <p className="font-medium text-slate-200 line-clamp-2">{item.question}</p>
                    <div className="mt-2 flex items-center justify-between text-[11px] text-slate-500">
                      <span>{item.retrieval_strategy}</span>
                      <Badge variant={item.abstained ? "warning" : "success"}>
                        {item.abstained ? "Abstained" : `${(item.faithfulness_score * 100).toFixed(0)}% faithful`}
                      </Badge>
                    </div>
                  </button>
                ))}
              </div>
            )}
          </Card>
        </div>
      )}

      {/* DOCUMENTS TAB */}
      {activeTab === "documents" && (
        <div className="grid gap-6 lg:grid-cols-3">
          <Card className="p-5 h-fit">
            <h3 className="text-sm font-semibold text-slate-100 mb-4 flex items-center gap-2">
              <FileUp className="h-4 w-4 text-sky-400" /> Upload & Index Document
            </h3>
            <form onSubmit={handleUpload} className="space-y-4 text-xs">
              <div>
                <label className="mb-1.5 block text-slate-300">Document (PDF, DOCX, TXT, MD)</label>
                <input
                  type="file"
                  accept=".pdf,.docx,.txt,.md"
                  onChange={(e) => setSelectedFile(e.target.files?.[0] || null)}
                  className="w-full rounded-lg border border-slate-700 bg-navy-950 p-2 text-slate-300 file:mr-3 file:rounded file:border-0 file:bg-sky-500/20 file:px-3 file:py-1 file:text-xs file:text-sky-300"
                />
              </div>
              <div>
                <label className="mb-1 block text-slate-400">Chunking Strategy</label>
                <select
                  value={chunkStrategy}
                  onChange={(e) => setChunkStrategy(e.target.value as "recursive" | "fixed")}
                  className="w-full rounded-md border border-slate-700 bg-navy-950 px-2.5 py-2 text-slate-200"
                >
                  <option value="recursive">Recursive (Structure-Aware)</option>
                  <option value="fixed">Fixed Character Window</option>
                </select>
              </div>
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="mb-1 block text-slate-400">Chunk Size</label>
                  <input
                    type="number"
                    min={100}
                    max={4000}
                    value={chunkSize}
                    onChange={(e) => setChunkSize(Number(e.target.value))}
                    className="w-full rounded-md border border-slate-700 bg-navy-950 px-2.5 py-1.5 text-slate-200"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-slate-400">Overlap</label>
                  <input
                    type="number"
                    min={0}
                    max={1000}
                    value={chunkOverlap}
                    onChange={(e) => setChunkOverlap(Number(e.target.value))}
                    className="w-full rounded-md border border-slate-700 bg-navy-950 px-2.5 py-1.5 text-slate-200"
                  />
                </div>
              </div>
              <button
                type="submit"
                disabled={!selectedFile || uploading}
                className="w-full rounded-lg bg-sky-600 px-4 py-2 text-sm font-medium text-white hover:bg-sky-500 disabled:opacity-50"
              >
                {uploading ? "Processing & Embedding..." : "Upload & Index"}
              </button>
            </form>
          </Card>

          <Card className="p-5 lg:col-span-2">
            <h3 className="text-sm font-semibold text-slate-100 mb-4">Indexed Documents</h3>
            {docs.length === 0 ? (
              <EmptyState
                title="No documents uploaded yet"
                description="Upload sample files from sample_documents/ or your own PDF, DOCX, TXT, or Markdown files."
              />
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-800 text-slate-400">
                      <th className="py-2 pr-3 font-medium">Filename</th>
                      <th className="py-2 pr-3 font-medium">Type</th>
                      <th className="py-2 pr-3 font-medium">Pages</th>
                      <th className="py-2 pr-3 font-medium">Chunks</th>
                      <th className="py-2 pr-3 font-medium">Strategy</th>
                      <th className="py-2 text-right font-medium">Actions</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70">
                    {docs.map((d) => (
                      <tr key={d.id} className="text-slate-300">
                        <td className="py-2.5 pr-3 font-medium text-slate-100">{d.filename}</td>
                        <td className="py-2.5 pr-3 uppercase font-mono text-sky-400">{d.file_type}</td>
                        <td className="py-2.5 pr-3">{d.page_count}</td>
                        <td className="py-2.5 pr-3">{d.chunk_count}</td>
                        <td className="py-2.5 pr-3">
                          <Badge>{d.chunk_strategy} ({d.chunk_size})</Badge>
                        </td>
                        <td className="py-2.5 text-right">
                          <button
                            onClick={() => handleDeleteDoc(d.id)}
                            className="inline-flex items-center gap-1 rounded px-2 py-1 text-rose-400 hover:bg-rose-500/10"
                          >
                            <Trash2 className="h-3.5 w-3.5" /> Delete
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </Card>
        </div>
      )}

      {/* EVALUATION TAB */}
      {activeTab === "evaluation" && (
        <div className="space-y-6">
          <div className="grid gap-6 lg:grid-cols-3">
            <Card className="p-5">
              <h3 className="text-sm font-semibold text-slate-100 mb-4 flex items-center gap-2">
                <FlaskConical className="h-4 w-4 text-sky-400" /> Run RAG Experiment
              </h3>
              <form onSubmit={handleRunEval} className="space-y-3 text-xs">
                <div>
                  <label className="mb-1 block text-slate-400">Experiment Name</label>
                  <input
                    type="text"
                    required
                    value={expName}
                    onChange={(e) => setExpName(e.target.value)}
                    className="w-full rounded-md border border-slate-700 bg-navy-950 px-2.5 py-2 text-slate-100"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-slate-400">Retrieval Strategy</label>
                  <select
                    value={evalRetrieval}
                    onChange={(e) => setEvalRetrieval(e.target.value as "hybrid" | "bm25" | "semantic")}
                    className="w-full rounded-md border border-slate-700 bg-navy-950 px-2.5 py-2 text-slate-200"
                  >
                    <option value="hybrid">Hybrid</option>
                    <option value="bm25">BM25</option>
                    <option value="semantic">Semantic</option>
                  </select>
                </div>
                <div>
                  <label className="mb-1 block text-slate-400">Chunking Strategy</label>
                  <select
                    value={evalChunk}
                    onChange={(e) => setEvalChunk(e.target.value as "recursive" | "fixed")}
                    className="w-full rounded-md border border-slate-700 bg-navy-950 px-2.5 py-2 text-slate-200"
                  >
                    <option value="recursive">Recursive</option>
                    <option value="fixed">Fixed</option>
                  </select>
                </div>
                <label className="flex items-center gap-2 pt-1 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={evalRerank}
                    onChange={(e) => setEvalRerank(e.target.checked)}
                    className="accent-sky-500"
                  />
                  <span className="text-slate-200">Enable Cross-Feature Reranker</span>
                </label>
                <button
                  type="submit"
                  disabled={evaluating}
                  className="w-full rounded-lg bg-sky-600 px-4 py-2 text-sm font-medium text-white hover:bg-sky-500 disabled:opacity-50"
                >
                  {evaluating ? "Evaluating..." : "Execute Experiment"}
                </button>
              </form>
            </Card>

            <Card className="p-5 lg:col-span-2">
              <h3 className="text-sm font-semibold text-slate-100 mb-4">Experiment Metric Comparison</h3>
              {expChartData.length === 0 ? (
                <EmptyState
                  title="No experiment runs yet"
                  description="Upload at least one document and click 'Execute Experiment' to benchmark retrieval and generation metrics."
                />
              ) : (
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={expChartData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis dataKey="name" tick={{ fill: "#94a3b8", fontSize: 11 }} />
                      <YAxis domain={[0, 1]} tick={{ fill: "#94a3b8", fontSize: 11 }} />
                      <Tooltip contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155", fontSize: "12px" }} />
                      <Legend wrapperStyle={{ fontSize: "11px" }} />
                      <Bar dataKey="recall_at_k" name="Recall@K" fill="#38bdf8" />
                      <Bar dataKey="mrr" name="MRR" fill="#818cf8" />
                      <Bar dataKey="ndcg" name="nDCG" fill="#34d399" />
                      <Bar dataKey="faithfulness" name="Faithfulness" fill="#fbbf24" />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              )}
            </Card>
          </div>

          {experiments.length > 0 && (
            <Card className="p-5">
              <h3 className="text-sm font-semibold text-slate-100 mb-4">Stored Experiment Ledger</h3>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-800 text-slate-400">
                      <th className="py-2 pr-3">Experiment</th>
                      <th className="py-2 pr-3">Config</th>
                      <th className="py-2 pr-3">Recall@K</th>
                      <th className="py-2 pr-3">MRR</th>
                      <th className="py-2 pr-3">nDCG</th>
                      <th className="py-2 pr-3">Faithfulness</th>
                      <th className="py-2 pr-3">Ctx Prec</th>
                      <th className="py-2 pr-3">Ctx Rec</th>
                      <th className="py-2 pr-3">Citations</th>
                      <th className="py-2">Abstention</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70">
                    {experiments.map((e) => (
                      <tr key={e.id} className="text-slate-300">
                        <td className="py-2.5 pr-3 font-medium text-slate-100">{e.name}</td>
                        <td className="py-2.5 pr-3 text-[11px] text-slate-400">
                          {String(e.config.retrieval_strategy)} / {String(e.config.chunk_strategy)} /{" "}
                          {e.config.rerank ? "rerank" : "no-rerank"}
                        </td>
                        <td className="py-2.5 pr-3 font-mono">{e.metrics.recall_at_k?.toFixed(3)}</td>
                        <td className="py-2.5 pr-3 font-mono">{e.metrics.mrr?.toFixed(3)}</td>
                        <td className="py-2.5 pr-3 font-mono">{e.metrics.ndcg?.toFixed(3)}</td>
                        <td className="py-2.5 pr-3 font-mono text-emerald-400">{e.metrics.faithfulness?.toFixed(3)}</td>
                        <td className="py-2.5 pr-3 font-mono">{e.metrics.context_precision?.toFixed(3)}</td>
                        <td className="py-2.5 pr-3 font-mono">{e.metrics.context_recall?.toFixed(3)}</td>
                        <td className="py-2.5 pr-3 font-mono">{e.metrics.citation_correctness?.toFixed(3)}</td>
                        <td className="py-2.5 font-mono">{e.metrics.abstention_accuracy?.toFixed(3)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Card>
          )}
        </div>
      )}
    </div>
  );
};
