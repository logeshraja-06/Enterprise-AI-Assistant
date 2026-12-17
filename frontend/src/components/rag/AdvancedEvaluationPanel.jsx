import React, { useCallback, useEffect, useState } from "react";
import { AlertTriangle, CheckCircle2, Cpu, Database, Play, ShieldCheck } from "lucide-react";
import {
  fetchAdvancedRAGEvaluationResults,
  runAdvancedRAGEvaluation,
} from "../../api/client";
import { Badge } from "../ui/Badge";
import { Card, CardHeader, MetricTile } from "../ui/Card";
import { ErrorBanner, LoadingSpinner } from "../ui/StateViews";

function fmtRatio(block) {
  if (!block || block.denominator === 0) return "—";
  return `${(block.rate * 100).toFixed(1)}% (${block.numerator}/${block.denominator})`;
}

export function AdvancedEvaluationPanel() {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [running, setRunning] = useState(false);
  const [liveSplitRes, setLiveSplitRes] = useState(null);
  const [error, setError] = useState(null);

  const loadSnapshot = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await fetchAdvancedRAGEvaluationResults();
      if (res.data?.has_results) {
        setData(res.data);
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadSnapshot();
  }, [loadSnapshot]);

  const handleRunRetrievalCheck = async (split) => {
    setRunning(true);
    setError(null);
    try {
      const res = await runAdvancedRAGEvaluation({
        split,
        retrievalOnly: true,
        rerankDevice: "auto",
      });
      setLiveSplitRes(res.data);
    } catch (err) {
      setError(err.message);
    } finally {
      setRunning(false);
    }
  };

  const retRows = data?.primary_retrieval_ablation_a_to_g?.configurations || [];
  const e2eMap = data?.primary_36_e2e_ablation || {};
  const holdoutE2E = data?.holdout_12_e2e || {};
  const stage1 = data?.stage1_diagnostics || {};
  const ceBench = stage1?.ce_cpu_vs_cuda || {};
  const hnswRows = stage1?.hnsw_study?.synthetic_scaling_benchmarks || [];
  const memCoexist = data?.coexistence_memory?.all_three_resident || {};

  return (
    <div className="space-y-6">
      <Card>
        <div className="flex flex-wrap items-center justify-between gap-4 p-5">
          <div className="max-w-2xl">
            <p className="font-mono text-[10.5px] uppercase tracking-[0.14em] text-pine dark:text-[#C6F432]">
              Phase 8 Advanced RAG • 7-Configuration Ablation &amp; Strict Holdout Audit
            </p>
            <h2 className="mt-1 font-display text-xl font-bold text-ink">
              BM25, Hybrid RRF, Cross-Encoder Reranking, Multi-Hop &amp; Compression Evaluation
            </h2>
            <p className="mt-1 text-xs leading-relaxed text-muted">
              Compares Configs A–G using both legacy verbatim scoring and Phase 8 revised mandatory/optional splits,
              with a separate 12-question unseen holdout verified after freezing the development configuration.
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              disabled={running}
              onClick={() => handleRunRetrievalCheck("development")}
              className="inline-flex items-center gap-1.5 rounded-[7px] bg-[#141714] px-3.5 py-2 font-display text-xs font-semibold text-[#C6F432] disabled:opacity-50 dark:bg-[#C6F432] dark:text-[#141714]"
            >
              <Play className="h-3.5 w-3.5" /> {running ? "Running..." : "Re-run Dev Retrieval (A-G)"}
            </button>
            <button
              type="button"
              disabled={running}
              onClick={() => handleRunRetrievalCheck("holdout")}
              className="inline-flex items-center gap-1.5 rounded-[7px] border border-line bg-elevated px-3.5 py-2 font-display text-xs font-semibold text-ink disabled:opacity-50"
            >
              <Play className="h-3.5 w-3.5" /> Verify Holdout Retrieval
            </button>
          </div>
        </div>

        <div className="mx-5 mb-5 flex items-start gap-2 rounded-lg border border-amber-500/30 bg-amber-500/10 p-3 text-xs text-amber-950 dark:text-amber-200">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
          <span>
            Empirical engineering finding: on the 54-chunk Nexora policy corpus, Sparse BM25 (MRR=0.9583) and Hybrid RRF (MRR=0.9375) ranked single-hop exact policy queries higher than MS MARCO Cross-Encoder (MRR=0.8889), while Frozen Phase 8 G (Hybrid+Rerank+Selective Multi-Hop+Compression) achieved 10/10 on dev, solved EVAL-024 multi-doc reasoning, ran fastest E2E (1054.7 ms), and scored 9/9 (100%) on unseen holdout answerables vs. 8/9 for Baseline A. MMR reduced dev accuracy (5/7) and remains off by default.
          </span>
        </div>
      </Card>

      {error && <ErrorBanner title="Evaluation Load Error" message={error} onRetry={loadSnapshot} />}
      {loading && !data && <LoadingSpinner label="Loading persisted Phase 8 evaluation & ablation metrics..." />}

      {data && (
        <>
          {/* Top KPI Summary */}
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <MetricTile
              label="Holdout Answerable (Frozen G)"
              value={fmtRatio(holdoutE2E?.G_full_advanced_multihop?.summary?.mandatory_answerable_correctness)}
              hint={`vs Baseline A: ${fmtRatio(holdoutE2E?.A_dense_baseline?.summary?.mandatory_answerable_correctness)}`}
              icon={ShieldCheck}
              accent="lime"
            />
            <MetricTile
              label="Best Single-Hop Retrieval"
              value="BM25 MRR 0.958"
              hint="Hybrid RRF MRR 0.938 • Dense 0.894"
              icon={Database}
              accent="pine"
            />
            <MetricTile
              label="Cross-Encoder Speedup"
              value={
                ceBench?.cuda?.warm_median_ms && ceBench?.cpu?.warm_median_ms
                  ? `${(ceBench.cpu.warm_median_ms / ceBench.cuda.warm_median_ms).toFixed(1)}x CUDA`
                  : "CUDA"
              }
              hint={`${ceBench?.cuda?.warm_median_ms} ms CUDA vs ${ceBench?.cpu?.warm_median_ms} ms CPU`}
              icon={Cpu}
              accent="emerald"
            />
            <MetricTile
              label="3-Model GPU Coexistence"
              value={
                memCoexist?.gpu?.vram_used_mib
                  ? `${memCoexist.gpu.vram_used_mib} / ${memCoexist.gpu.vram_total_mib} MiB`
                  : "—"
              }
              hint="MiniLM + CrossEncoder + Qwen2.5:3b Q4_K_M"
              icon={CheckCircle2}
              accent="slate"
            />
          </div>

          {/* 7-Config Retrieval Ablation Table */}
          <Card>
            <CardHeader
              eyebrow="Retrieval-Only Ablation (24 Primary Answerable Queries)"
              title="Configurations A–G Retrieval Metrics"
              subtitle="All configurations evaluated with identical SQLite ground-truth spans (use_cache=False)."
            />
            <div className="overflow-x-auto p-5">
              <table className="w-full text-left text-xs">
                <thead className="bg-elevated font-mono text-[10px] uppercase text-muted">
                  <tr>
                    <th className="px-3 py-2">Configuration</th>
                    <th className="px-3 py-2">Hit@1</th>
                    <th className="px-3 py-2">Hit@3</th>
                    <th className="px-3 py-2">Hit@5</th>
                    <th className="px-3 py-2">MRR</th>
                    <th className="px-3 py-2">nDCG@5</th>
                    <th className="px-3 py-2">Multi-Doc</th>
                    <th className="px-3 py-2">Median ms</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-line">
                  {retRows.map((row) => (
                    <tr key={row.config_id} className="hover:bg-elevated/50">
                      <td className="px-3 py-2 font-semibold text-ink">{row.label}</td>
                      <td className="px-3 py-2 font-mono">{row.hit_at_1.numerator}/{row.hit_at_1.denominator}</td>
                      <td className="px-3 py-2 font-mono">{row.hit_at_3.numerator}/{row.hit_at_3.denominator}</td>
                      <td className="px-3 py-2 font-mono">{row.hit_at_5.numerator}/{row.hit_at_5.denominator}</td>
                      <td className="px-3 py-2 font-mono font-bold text-pine dark:text-[#C6F432]">{row.mrr}</td>
                      <td className="px-3 py-2 font-mono">{row.ndcg_at_5}</td>
                      <td className="px-3 py-2 font-mono">
                        {row.multi_doc_retrieval_success
                          ? `${row.multi_doc_retrieval_success.numerator}/${row.multi_doc_retrieval_success.denominator}`
                          : "—"}
                      </td>
                      <td className="px-3 py-2 font-mono">{row.retrieval_latency_ms.median}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>

          {/* End-to-End 36 Primary + Unseen Holdout Comparison */}
          <Card>
            <CardHeader
              eyebrow="End-to-End Grounded Generation (Qwen2.5:3b Local)"
              title="Primary 36 & Unseen 12-Question Holdout Results"
              subtitle="Both Phase 7 legacy scoring and Phase 8 revised mandatory/optional scoring are reported side-by-side."
            />
            <div className="overflow-x-auto p-5">
              <table className="w-full text-left text-xs">
                <thead className="bg-elevated font-mono text-[10px] uppercase text-muted">
                  <tr>
                    <th className="px-3 py-2">Split / Config</th>
                    <th className="px-3 py-2">Mandatory Ans</th>
                    <th className="px-3 py-2">Legacy Ans</th>
                    <th className="px-3 py-2">Unans Abstain</th>
                    <th className="px-3 py-2">Ambig Clarify</th>
                    <th className="px-3 py-2">Citations</th>
                    <th className="px-3 py-2">Numeric</th>
                    <th className="px-3 py-2">E2E Med ms</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-line">
                  {Object.values(e2eMap).map((entry) => {
                    const s = entry.summary;
                    return (
                      <tr key={s.config_id} className="hover:bg-elevated/50">
                        <td className="px-3 py-2 font-semibold text-ink">Primary • {s.label}</td>
                        <td className="px-3 py-2 font-mono">{fmtRatio(s.mandatory_answerable_correctness)}</td>
                        <td className="px-3 py-2 font-mono">{fmtRatio(s.legacy_answerable_correctness)}</td>
                        <td className="px-3 py-2 font-mono">{fmtRatio(s.unanswerable_abstention)}</td>
                        <td className="px-3 py-2 font-mono">{fmtRatio(s.ambiguous_clarification)}</td>
                        <td className="px-3 py-2 font-mono">{fmtRatio(s.citation_validity)}</td>
                        <td className="px-3 py-2 font-mono">{fmtRatio(s.numeric_consistency)}</td>
                        <td className="px-3 py-2 font-mono">{s.latency_ms.median}</td>
                      </tr>
                    );
                  })}
                  {Object.values(holdoutE2E).map((entry) => {
                    const s = entry.summary;
                    return (
                      <tr key={`hold_${s.config_id}`} className="bg-[#C6F432]/10">
                        <td className="px-3 py-2 font-bold text-ink">UNSEEN HOLDOUT • {s.label}</td>
                        <td className="px-3 py-2 font-mono font-bold">{fmtRatio(s.mandatory_answerable_correctness)}</td>
                        <td className="px-3 py-2 font-mono">{fmtRatio(s.legacy_answerable_correctness)}</td>
                        <td className="px-3 py-2 font-mono">{fmtRatio(s.unanswerable_abstention)}</td>
                        <td className="px-3 py-2 font-mono">{fmtRatio(s.ambiguous_clarification)}</td>
                        <td className="px-3 py-2 font-mono">{fmtRatio(s.citation_validity)}</td>
                        <td className="px-3 py-2 font-mono">{fmtRatio(s.numeric_consistency)}</td>
                        <td className="px-3 py-2 font-mono">{s.latency_ms.median}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </Card>

          {/* HNSW Scaling Study Summary */}
          {hnswRows.length > 0 && (
            <Card>
              <CardHeader
                eyebrow="ChromaDB 1.5.9 Isolated HNSW Parameter Study"
                title="Why ef_search / max_neighbors (M) Mattered at 10,000 Vectors"
                subtitle="Reconciles Phase 5 low recall (0.40) at default m=16/ef=64 -> 1.000 recall at m=48/ef=200."
              />
              <div className="overflow-x-auto p-5">
                <table className="w-full text-left text-xs font-mono">
                  <thead className="bg-elevated text-[10px] uppercase text-muted">
                    <tr>
                      <th className="px-3 py-2">Vectors</th>
                      <th className="px-3 py-2">Distribution</th>
                      <th className="px-3 py-2">Preset</th>
                      <th className="px-3 py-2">Recall@5</th>
                      <th className="px-3 py-2">HNSW Med ms</th>
                      <th className="px-3 py-2">Exact NumPy ms</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-line">
                    {hnswRows.map((r, i) => (
                      <tr key={i}>
                        <td className="px-3 py-1.5">{r.vector_count}</td>
                        <td className="px-3 py-1.5">{r.distribution}</td>
                        <td className="px-3 py-1.5 font-semibold text-ink">{r.preset}</td>
                        <td className="px-3 py-1.5">{(r.recall_at_k * 100).toFixed(1)}%</td>
                        <td className="px-3 py-1.5">{r.query_latency_median_ms}</td>
                        <td className="px-3 py-1.5">{r.exact_numpy_median_ms}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Card>
          )}
        </>
      )}

      {liveSplitRes && (
        <Card>
          <CardHeader
            eyebrow="On-Demand Run Output"
            title={`Live ${liveSplitRes.split} Retrieval Ablation`}
            action={<Badge tone="emerald">Fresh Execution</Badge>}
          />
          <div className="overflow-x-auto p-5">
            <table className="w-full text-left text-xs font-mono">
              <thead className="bg-elevated text-[10px] uppercase text-muted">
                <tr>
                  <th className="px-3 py-2">Config</th>
                  <th className="px-3 py-2">Hit@1</th>
                  <th className="px-3 py-2">Hit@5</th>
                  <th className="px-3 py-2">MRR</th>
                  <th className="px-3 py-2">Median ms</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-line">
                {(liveSplitRes.retrieval_ablation?.configurations || []).map((r) => (
                  <tr key={r.config_id}>
                    <td className="px-3 py-1.5 text-ink font-sans font-semibold">{r.label}</td>
                    <td className="px-3 py-1.5">{r.hit_at_1.numerator}/{r.hit_at_1.denominator}</td>
                    <td className="px-3 py-1.5">{r.hit_at_5.numerator}/{r.hit_at_5.denominator}</td>
                    <td className="px-3 py-1.5">{r.mrr}</td>
                    <td className="px-3 py-1.5">{r.retrieval_latency_ms.median}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}
    </div>
  );
}

