import React, { useCallback, useEffect, useState } from "react";
import { AlertTriangle, CheckCircle2, Play } from "lucide-react";
import { fetchRAGEvalResults, runRAGEvaluation } from "../../api/client";
import { Badge } from "../ui/Badge";
import { Card, CardHeader, MetricTile } from "../ui/Card";
import { ErrorBanner } from "../ui/StateViews";

function fmtRatio(block) {
  if (!block) return "—";
  return `${(block.rate * 100).toFixed(1)}% (${block.numerator}/${block.denominator})`;
}

export function RAGEvaluationPanel() {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState(null);

  const loadLatest = useCallback(async () => {
    setLoading(true);
    try {
      const res = await fetchRAGEvalResults();
      if (res.data?.has_results) setData(res.data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadLatest();
  }, [loadLatest]);

  const handleRunEval = async () => {
    setRunning(true);
    setError(null);
    try {
      const res = await runRAGEvaluation({
        topK: 5,
        includeChallenge: true,
        includeThreeWayComparison: true,
      });
      setData(res.data);
    } catch (err) {
      setError(err.message);
    } finally {
      setRunning(false);
    }
  };

  const sum = data?.summary;
  const ret = sum?.retrieval_metrics_separate;
  const gen = sum?.generation_metrics_primary_36;
  const chal = sum?.challenge_set_separate;

  return (
    <div className="space-y-5">
      <Card>
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <p className="font-mono text-[10px] uppercase tracking-wider text-muted">
              Phase 7 End-to-End RAG Benchmark (36 Policy Questions + 10 Challenge Cases)
            </p>
            <h2 className="mt-1 font-display text-lg font-bold text-ink">
              Retrieval, Groundedness, Abstention & Citation Metrics
            </h2>
          </div>
          <button
            type="button"
            onClick={handleRunEval}
            disabled={running}
            className="inline-flex items-center gap-1.5 rounded-lg bg-[#141714] px-4 py-2 font-display text-xs font-semibold text-[#C6F432] transition hover:opacity-90 disabled:opacity-40 dark:bg-[#C6F432] dark:text-[#141714]"
          >
            <Play className="h-3.5 w-3.5" /> {running ? "Evaluating 46 Prompts..." : "Run Phase 7 RAG Evaluation"}
          </button>
        </div>

        <div className="mt-3 flex items-start gap-2 rounded-lg border border-amber-500/30 bg-amber-500/10 p-3 text-xs text-amber-950 dark:text-amber-200">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
          <span>
            Retrieval metrics (with Phase 5 provisional labels) are reported separately from deterministic/heuristic generation checks and the 10-case challenge set. All numerators and denominators are explicit.
          </span>
        </div>

        {error && (
          <div className="mt-3">
            <ErrorBanner title="RAG Evaluation Error" message={error} />
          </div>
        )}
      </Card>

      {loading && !data && <Card><p className="text-xs text-muted">Loading latest Phase 7 evaluation snapshot...</p></Card>}

      {sum && (
        <>
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            <MetricTile
              label="Answerable Claim Match"
              value={fmtRatio(gen?.answerable_correctness)}
              detail={gen?.answerable_correctness?.scoring_method}
            />
            <MetricTile
              label="Unanswerable Abstention"
              value={fmtRatio(gen?.unanswerable_abstention_rate)}
              detail="Primary out-of-scope questions"
            />
            <MetricTile
              label="Ambiguous Clarification"
              value={fmtRatio(gen?.ambiguous_clarification_rate)}
              detail="Underspecified multi-branch queries"
            />
            <MetricTile
              label="Citation Validity"
              value={fmtRatio(gen?.citation_validity_rate)}
              detail={`Median E2E: ${sum.latency_ms?.median} ms (p95 ${sum.latency_ms?.p95} ms)`}
            />
          </div>

          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            <MetricTile label="Retrieval Hit@1 / Hit@5" value={`${fmtRatio(ret?.hit_at_1)} • ${fmtRatio(ret?.hit_at_5)}`} detail={`MRR: ${ret?.mrr}`} />
            <MetricTile label="Numeric Consistency" value={fmtRatio(gen?.numeric_consistency_rate)} detail={gen?.numeric_consistency_rate?.scoring_method} />
            <MetricTile label="Negation Consistency" value={fmtRatio(gen?.negation_consistency_rate)} detail={gen?.negation_consistency_rate?.scoring_method} />
            <MetricTile label="Challenge Suite (Separate)" value={fmtRatio(chal?.challenge_pass_rate)} detail="10 adversarial/edge/follow-up tests" />
          </div>

          {data.comparison?.rows?.length > 0 && (
            <Card>
              <CardHeader
                eyebrow="3-Way Groundedness Ablation"
                title="Ungrounded Qwen vs. Manual Context vs. Automatic Phase 7 RAG"
                subtitle={`Evaluated on ${data.comparison.sample_count} representative questions`}
              />
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-line font-mono text-[10px] uppercase text-muted">
                      <th className="py-2 pr-3">ID / Category</th>
                      <th className="py-2 pr-3">Ungrounded Qwen</th>
                      <th className="py-2 pr-3">Manual Context</th>
                      <th className="py-2">Automatic RAG</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-line">
                    {data.comparison.rows.map((row) => (
                      <tr key={row.question_id} className="align-top">
                        <td className="py-2.5 pr-3 font-mono font-semibold text-ink whitespace-nowrap">
                          {row.question_id}
                          <div className="text-[10px] font-normal text-muted">{row.category}</div>
                        </td>
                        <td className="py-2.5 pr-3 text-muted max-w-xs">{row.ungrounded_qwen?.answer_preview}</td>
                        <td className="py-2.5 pr-3 text-muted max-w-xs">{row.manual_context_qwen?.answer_preview}</td>
                        <td className="py-2.5 text-ink max-w-xs">
                          <Badge tone={row.automatic_rag?.status === "answered" ? "emerald" : "amber"}>
                            {row.automatic_rag?.status}
                          </Badge>
                          <p className="mt-1">{row.automatic_rag?.answer_preview}</p>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Card>
          )}
        </>
      )}
    </div>
  );
}

