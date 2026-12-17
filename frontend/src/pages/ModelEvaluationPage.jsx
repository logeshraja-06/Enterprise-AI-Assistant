import React, { useCallback, useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  ClipboardCheck,
  Eye,
  EyeOff,
  Play,
  XCircle,
} from "lucide-react";
import {
  fetchRetrievalEvalQuestions,
  fetchRetrievalEvalResults,
  runRetrievalEvaluation,
} from "../api/client";
import { LLMEvaluationPanel } from "../components/llm/LLMEvaluationPanel";
import { AdvancedEvaluationPanel } from "../components/rag/AdvancedEvaluationPanel";
import { RAGEvaluationPanel } from "../components/rag/RAGEvaluationPanel";
import { Badge } from "../components/ui/Badge";
import { Card, CardHeader, MetricTile } from "../components/ui/Card";
import { ErrorBanner, LoadingSpinner } from "../components/ui/StateViews";

export function ModelEvaluationPage({ evalData, loading, error, onRetry }) {
  const [evalTab, setEvalTab] = useState("retrieval");
  const [categoryFilter, setCategoryFilter] = useState("all");
  const [showAnswers, setShowAnswers] = useState(true);

  const [annotationsData, setAnnotationsData] = useState(null);
  const [evalResults, setEvalResults] = useState(null);
  const [runningEval, setRunningEval] = useState(false);
  const [includeAblation, setIncludeAblation] = useState(true);
  const [evalError, setEvalError] = useState(null);
  const [expandedQ, setExpandedQ] = useState({});

  const loadEvalState = useCallback(async () => {
    try {
      const [annRes, resRes] = await Promise.all([
        fetchRetrievalEvalQuestions(),
        fetchRetrievalEvalResults(),
      ]);
      setAnnotationsData(annRes.data);
      if (resRes.data?.has_results) {
        setEvalResults(resRes.data);
      }
    } catch (err) {
      setEvalError(err.message);
    }
  }, []);

  useEffect(() => {
    loadEvalState();
  }, [loadEvalState]);

  const handleRunEvaluation = async () => {
    setRunningEval(true);
    setEvalError(null);
    try {
      const res = await runRetrievalEvaluation({
        ks: [1, 3, 5, 10],
        includeChunkingAblation: includeAblation,
      });
      setEvalResults(res.data);
    } catch (err) {
      setEvalError(err.message);
    } finally {
      setRunningEval(false);
    }
  };

  const questions = evalData?.questions || [];
  const counts = evalData?.category_counts || {};

  const filtered = useMemo(() => {
    if (categoryFilter === "all") return questions;
    return questions.filter((q) => q.category === categoryFilter);
  }, [questions, categoryFilter]);

  const perQById = useMemo(() => {
    const map = {};
    for (const row of evalResults?.per_question_answerable || []) {
      map[row.question_id] = row;
    }
    return map;
  }, [evalResults]);

  const annById = useMemo(() => {
    const map = {};
    for (const row of annotationsData?.annotations || []) {
      map[row.question_id] = row;
    }
    return map;
  }, [annotationsData]);

  if (loading && !evalData) {
    return <LoadingSpinner label="Loading evaluation benchmark dataset..." />;
  }

  const metrics = evalResults?.answerable_metrics;
  const lat = evalResults?.latency_stats;

  return (
    <div className="space-y-6 animate-enter-up">
      <div className="flex flex-wrap gap-2 border-b border-line pb-3">
        <button
          type="button"
          onClick={() => setEvalTab("retrieval")}
          className={`rounded-[7px] px-3.5 py-1.5 font-display text-xs font-semibold transition ${
            evalTab === "retrieval"
              ? "bg-[#141714] text-[#C6F432] dark:bg-[#C6F432] dark:text-[#141714]"
              : "border border-line bg-surface text-muted hover:text-ink"
          }`}
        >
          Phase 5 • Retrieval Benchmark
        </button>
        <button
          type="button"
          onClick={() => setEvalTab("llm")}
          className={`rounded-[7px] px-3.5 py-1.5 font-display text-xs font-semibold transition ${
            evalTab === "llm"
              ? "bg-[#141714] text-[#C6F432] dark:bg-[#C6F432] dark:text-[#141714]"
              : "border border-line bg-surface text-muted hover:text-ink"
          }`}
        >
          Phase 6 • LLM Prompt &amp; Hallucination Eval
        </button>
        <button
          type="button"
          onClick={() => setEvalTab("rag")}
          className={`rounded-[7px] px-3.5 py-1.5 font-display text-xs font-semibold transition ${
            evalTab === "rag"
              ? "bg-[#141714] text-[#C6F432] dark:bg-[#C6F432] dark:text-[#141714]"
              : "border border-line bg-surface text-muted hover:text-ink"
          }`}
        >
          Phase 7 • RAG Grounded Eval
        </button>
        <button
          type="button"
          onClick={() => setEvalTab("advanced_rag")}
          className={`rounded-[7px] px-3.5 py-1.5 font-display text-xs font-semibold transition ${
            evalTab === "advanced_rag"
              ? "bg-[#141714] text-[#C6F432] dark:bg-[#C6F432] dark:text-[#141714]"
              : "border border-line bg-surface text-muted hover:text-ink"
          }`}
        >
          Phase 8 • Ablation &amp; Holdout
        </button>
      </div>

      {evalTab === "advanced_rag" ? (
        <AdvancedEvaluationPanel />
      ) : evalTab === "rag" ? (
        <RAGEvaluationPanel />
      ) : evalTab === "llm" ? (
        <LLMEvaluationPanel />
      ) : (
        <>
          {(error || evalError) && (
            <ErrorBanner message={error || evalError} onRetry={onRetry || loadEvalState} />
          )}

      {/* Evaluation Header & Runner */}
      <div className="nx-card p-5">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="max-w-2xl">
            <span className="font-mono text-[10.5px] uppercase tracking-[0.14em] text-pine dark:text-[#C6F432]">
              Phase 5 Information Retrieval Evaluation
            </span>
            <h2 className="mt-1 font-display text-xl font-bold text-ink">
              Retrieval Quality &amp; Chunking Strategy Benchmark
            </h2>
            <p className="mt-1 text-xs leading-relaxed text-muted">
              Measures ChromaDB vector retrieval only (Hit Rate@K, Precision@K, Recall@K,
              MRR, nDCG@K). End-to-end RAG answer faithfulness awaits Phase 6 LLM integration.
            </p>
          </div>

          <div className="flex flex-col items-end gap-2">
            <button
              type="button"
              onClick={handleRunEvaluation}
              disabled={runningEval}
              className="inline-flex items-center gap-2 rounded-[7px] bg-[#141714] px-4 py-2 font-display text-xs font-semibold text-[#C6F432] disabled:opacity-50 dark:bg-[#C6F432] dark:text-[#141714]"
            >
              <Play className="h-3.5 w-3.5" />
              {runningEval ? "Evaluating 36 Queries..." : "Run Live Retrieval Evaluation"}
            </button>
            <label className="inline-flex cursor-pointer items-center gap-2 text-xs text-muted">
              <input
                type="checkbox"
                checked={includeAblation}
                onChange={(e) => setIncludeAblation(e.target.checked)}
                className="h-3.5 w-3.5 accent-[#244C3A] dark:accent-[#C6F432]"
              />
              Include isolated 4-way chunking ablation
            </label>
          </div>
        </div>

        <div className="mt-4 flex items-start gap-2 rounded-md border border-amber-600/25 bg-amber-500/10 px-3.5 py-2 text-[11.5px] text-amber-900 dark:text-amber-200">
          <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
          <span>
            {annotationsData?.annotation_notice ||
              "Provisional relevance labels derived deterministically from authoritative policy IDs & factual source spans (pending manual human review)."}
          </span>
        </div>
      </div>

      {/* Dataset Category Strip */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <MetricTile
          label="Total Questions"
          value={evalData?.total_questions ?? 36}
          hint="Nexora policy benchmark suite"
          icon={ClipboardCheck}
          accent="pine"
        />
        <MetricTile
          label="Answerable"
          value={counts.answerable ?? 24}
          hint="Scored by Hit@K, Precision, Recall, MRR, nDCG"
          accent="emerald"
        />
        <MetricTile
          label="Unanswerable"
          value={counts.unanswerable ?? 6}
          hint="Similarity != answerability check"
          accent="amber"
        />
        <MetricTile
          label="Ambiguous"
          value={counts.ambiguous ?? 6}
          hint="Multi-policy branch inspection"
          accent="neutral"
        />
      </div>

      {runningEval && (
        <LoadingSpinner label="Executing real ChromaDB + Exact NumPy queries across all benchmark questions..." />
      )}

      {/* Real Measured Evaluation Tables */}
      {!runningEval && evalResults && metrics && (
        <div className="space-y-6">
          <Card>
            <CardHeader
              eyebrow="24 Answerable Benchmark Queries"
              title="Measured Retrieval Metrics by Top-K"
              subtitle={`MRR = ${metrics.mrr} • Exact vs Chroma Top-5 agreement = ${metrics.exact_vs_chroma_top5_agreement} • Median E2E = ${lat?.end_to_end_median_ms} ms (p95 ${lat?.end_to_end_p95_ms} ms)`}
              action={
                <Badge tone="emerald">
                  Failed@K=1: {evalResults.failed_at_k1?.length ?? 0} • Failed@K=5:{" "}
                  {evalResults.failed_at_k5?.length ?? 0}
                </Badge>
              }
            />
            <div className="overflow-x-auto p-5">
              <table className="w-full border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-line bg-elevated font-mono text-[10.5px] uppercase text-muted">
                    <th className="px-4 py-2.5">Top-K</th>
                    <th className="px-4 py-2.5">Hit Rate@K</th>
                    <th className="px-4 py-2.5">Precision@K</th>
                    <th className="px-4 py-2.5">Recall@K</th>
                    <th className="px-4 py-2.5">nDCG@K</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-line font-mono">
                  {Object.values(metrics.by_k || {}).map((row) => (
                    <tr key={row.k} className="hover:bg-elevated/50">
                      <td className="px-4 py-3 font-semibold text-pine dark:text-[#C6F432]">
                        K = {row.k}
                      </td>
                      <td className="px-4 py-3 font-semibold text-ink">{row.hit_rate}</td>
                      <td className="px-4 py-3 text-ink">{row.precision}</td>
                      <td className="px-4 py-3 text-ink">{row.recall}</td>
                      <td className="px-4 py-3 text-ink">{row.ndcg}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>

          {/* Chunking Strategy & Input Mode Ablation */}
          {evalResults.chunking_ablation && (
            <Card>
              <CardHeader
                eyebrow="Isolated Strategy Experiment"
                title="Chunking Strategy &amp; Input Construction Comparison"
                subtitle={evalResults.chunking_ablation.limitations_note}
                action={<Badge tone="pine"><BarChart3 className="h-3 w-3" /> Isolated Chroma Collections</Badge>}
              />
              <div className="overflow-x-auto p-5">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-line bg-elevated font-mono text-[10.5px] uppercase text-muted">
                      <th className="px-3 py-2.5">Strategy</th>
                      <th className="px-3 py-2.5">Input Mode</th>
                      <th className="px-3 py-2.5">Chunks</th>
                      <th className="px-3 py-2.5">Hit@1</th>
                      <th className="px-3 py-2.5">Hit@3</th>
                      <th className="px-3 py-2.5">Hit@5</th>
                      <th className="px-3 py-2.5">Recall@5</th>
                      <th className="px-3 py-2.5">MRR</th>
                      <th className="px-3 py-2.5">Avg Tok</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-line font-mono">
                    {evalResults.chunking_ablation.strategies.map((s) => (
                      <tr key={`${s.strategy}-${s.input_mode}`} className="hover:bg-elevated/50">
                        <td className="px-3 py-2.5 font-semibold text-ink">{s.strategy}</td>
                        <td className="px-3 py-2.5 text-muted">{s.input_mode}</td>
                        <td className="px-3 py-2.5">{s.total_chunks}</td>
                        <td className="px-3 py-2.5">{s.hit_rate_at_1}</td>
                        <td className="px-3 py-2.5">{s.hit_rate_at_3}</td>
                        <td className="px-3 py-2.5">{s.hit_rate_at_5}</td>
                        <td className="px-3 py-2.5">{s.recall_at_5}</td>
                        <td className="px-3 py-2.5 font-semibold text-pine dark:text-[#C6F432]">{s.mrr}</td>
                        <td className="px-3 py-2.5">{s.avg_retrieved_chunk_tokens}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Card>
          )}
        </div>
      )}

      {/* Question-by-Question Evidence Explorer */}
      <Card>
        <CardHeader
          eyebrow="36-Question Audit Trail"
          title="Benchmark Explorer &amp; Provisional Relevance Labels"
          action={
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => setShowAnswers((v) => !v)}
                className="inline-flex items-center gap-1.5 rounded-md border border-line bg-elevated px-3 py-1.5 text-xs font-medium text-ink"
              >
                {showAnswers ? <EyeOff className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
                {showAnswers ? "Hide Answers" : "Show Answers"}
              </button>
              <div className="flex rounded-md border border-line bg-elevated p-0.5 text-xs">
                {["all", "answerable", "unanswerable", "ambiguous"].map((cat) => (
                  <button
                    key={cat}
                    type="button"
                    onClick={() => setCategoryFilter(cat)}
                    className={`rounded px-2.5 py-1 capitalize transition ${
                      categoryFilter === cat
                        ? "bg-surface font-semibold text-ink"
                        : "text-muted hover:text-ink"
                    }`}
                  >
                    {cat}
                  </button>
                ))}
              </div>
            </div>
          }
        />

        <div className="divide-y divide-line">
          {filtered.map((q) => {
            const evalRow = perQById[q.id];
            const ann = annById[q.id];
            const isOpen = !!expandedQ[q.id];
            const hit1 = evalRow?.metrics_by_k?.["k=1"]?.hit;
            const hit5 = evalRow?.metrics_by_k?.["k=5"]?.hit;

            return (
              <div key={q.id} className="p-4 text-xs">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-mono font-semibold text-ink">{q.id}</span>
                      <Badge
                        tone={
                          q.category === "answerable"
                            ? "emerald"
                            : q.category === "unanswerable"
                            ? "rose"
                            : "amber"
                        }
                      >
                        {q.category}
                      </Badge>
                      {q.source_policy_id && (
                        <Badge tone="neutral">{q.source_policy_id}</Badge>
                      )}
                      {evalRow && (
                        <Badge tone={hit1 ? "pine" : hit5 ? "amber" : "rose"}>
                          {hit1 ? (
                            <CheckCircle2 className="h-3 w-3" />
                          ) : (
                            <XCircle className="h-3 w-3" />
                          )}
                          Rank {evalRow.first_relevant_rank ?? "Miss"} • RR={evalRow.reciprocal_rank}
                        </Badge>
                      )}
                    </div>
                    <p className="mt-1.5 font-medium text-ink">{q.question}</p>
                    {showAnswers && (
                      <p className="mt-1 leading-relaxed text-muted">
                        <strong>Reference:</strong> {q.expected_answer}
                      </p>
                    )}
                  </div>

                  {(evalRow || ann) && (
                    <button
                      type="button"
                      onClick={() =>
                        setExpandedQ((p) => ({ ...p, [q.id]: !p[q.id] }))
                      }
                      className="inline-flex items-center gap-1 font-mono text-[11px] text-muted hover:text-ink"
                    >
                      {isOpen ? (
                        <>
                          <ChevronUp className="h-3.5 w-3.5" /> Hide Evidence
                        </>
                      ) : (
                        <>
                          <ChevronDown className="h-3.5 w-3.5" /> Inspect Retrieved
                        </>
                      )}
                    </button>
                  )}
                </div>

                {isOpen && (
                  <div className="mt-3 space-y-2 rounded-lg border border-line bg-elevated p-3 font-mono text-[11px]">
                    {ann?.relevant_chunk_ids?.length > 0 && (
                      <p className="text-muted">
                        Provisional Ground-Truth Chunks:{" "}
                        <span className="text-ink">
                          {ann.relevant_chunk_ids.join(", ")}
                        </span>{" "}
                        ({ann.annotation_status})
                      </p>
                    )}
                    {evalRow?.retrieved_top5?.map((r) => (
                      <div
                        key={r.chunk_id}
                        className="flex items-center justify-between gap-2 rounded border border-line bg-surface px-2.5 py-1.5"
                      >
                        <span className="truncate text-ink">
                          #{r.rank} [{r.policy_id}] {r.section_heading} ({r.chunk_id})
                        </span>
                        <span
                          className={
                            r.is_relevant
                              ? "font-semibold text-emerald-700 dark:text-emerald-300"
                              : "text-muted"
                          }
                        >
                          {r.is_relevant ? "RELEVANT" : "other"} • {r.cosine_similarity}
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </Card>
        </>
      )}
    </div>
  );
}
