import React, { useCallback, useEffect, useState } from "react";
import { AlertTriangle, Play, Sparkles } from "lucide-react";
import { fetchLLMEvaluationResults, runLLMEvaluation } from "../../api/client";
import { Badge } from "../ui/Badge";
import { Card, CardHeader, MetricTile } from "../ui/Card";
import { ErrorBanner, LoadingSpinner } from "../ui/StateViews";

export function LLMEvaluationPanel() {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState(null);

  const loadLatest = useCallback(async () => {
    setError(null);
    try {
      const res = await fetchLLMEvaluationResults();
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

  const handleRun = async () => {
    setRunning(true);
    setError(null);
    try {
      const res = await runLLMEvaluation({});
      setData(res.data);
    } catch (err) {
      setError(err.message);
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="space-y-6">
      {error && <ErrorBanner message={error} onRetry={loadLatest} />}

      <Card>
        <CardHeader
          eyebrow="Phase 6 Local LLM Evaluation (Separate from Phase 5 Retrieval)"
          title="Instruction Following, Prompt Strategies & Hallucination Checks"
          subtitle="Evaluates 30 generative prompts, 6 prompt engineering strategies, and ungrounded vs. manual-context hallucinations using deterministic programmatic checks"
          action={
            <button
              type="button"
              onClick={handleRun}
              disabled={running}
              className="inline-flex items-center gap-1.5 rounded-[7px] bg-[#141714] px-4 py-2 font-display text-xs font-semibold text-[#C6F432] disabled:opacity-40 dark:bg-[#C6F432] dark:text-[#141714]"
            >
              <Play className="h-3.5 w-3.5" />
              {running ? "Evaluating 30 Prompts..." : "Run Phase 6 LLM Evaluation"}
            </button>
          }
        />
        <div className="p-5">
          <div className="flex items-start gap-2 rounded-md border border-amber-500/30 bg-amber-500/10 px-3.5 py-2 text-xs text-amber-950 dark:text-amber-200">
            <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
            <span>
              Phase 6 LLM behavioral evaluation never substitutes for Phase 7 RAG evaluation and never uses an unvalidated LLM judge as proof of correctness.
            </span>
          </div>
        </div>
      </Card>

      {(loading || running) && (
        <LoadingSpinner label="Running or loading Phase 6 generative prompt & hallucination suite..." />
      )}

      {!loading && !running && data && (
        <div className="space-y-6">
          <div className="grid gap-4 sm:grid-cols-3">
            <MetricTile
              label="Prompts Evaluated"
              value={data.prompts_evaluated}
              hint={`Model: ${data.model_id}`}
              icon={Sparkles}
              accent="pine"
            />
            <MetricTile
              label="JSON Schema Compliance"
              value={
                data.json_schema_compliance?.rate != null
                  ? `${data.json_schema_compliance.passed}/${data.json_schema_compliance.total}`
                  : "—"
              }
              hint="Strict programmatic json.loads() check"
              accent="emerald"
            />
            <MetricTile
              label="Median Gen Speed"
              value={`${data.median_generation_tok_per_sec ?? "—"} tok/s`}
              hint="Live local Ollama output rate"
              accent="neutral"
            />
          </div>

          {data.prompt_strategy_comparison?.strategies && (
            <Card>
              <CardHeader
                eyebrow="Zero-Shot vs Few-Shot vs Schema vs Manual Context"
                title="Prompt Engineering Strategy Comparison"
              />
              <div className="overflow-x-auto p-5">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-line bg-elevated font-mono text-[10.5px] uppercase text-muted">
                      <th className="px-3 py-2">Strategy</th>
                      <th className="px-3 py-2">Eval Tok</th>
                      <th className="px-3 py-2">tok/s</th>
                      <th className="px-3 py-2">Output Preview</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-line">
                    {data.prompt_strategy_comparison.strategies.map((s) => (
                      <tr key={s.strategy}>
                        <td className="px-3 py-2.5 font-mono font-semibold text-pine dark:text-[#C6F432]">
                          {s.strategy}
                        </td>
                        <td className="px-3 py-2.5 font-mono">{s.eval_count}</td>
                        <td className="px-3 py-2.5 font-mono">{s.generation_tokens_per_sec}</td>
                        <td className="px-3 py-2.5 text-ink">{s.response_preview}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Card>
          )}

          {data.hallucination_experiments?.cases && (
            <Card>
              <CardHeader
                eyebrow="Controlled Grounding Study"
                title="Hallucination & Policy Negation Findings"
                subtitle={data.hallucination_experiments.conclusion}
              />
              <div className="divide-y divide-line">
                {data.hallucination_experiments.cases.map((c) => (
                  <div key={c.case_id} className="space-y-1.5 p-4 text-xs">
                    <div className="flex items-center gap-2">
                      <Badge tone="amber">{c.case_id}</Badge>
                      <span className="font-semibold text-ink">{c.title}</span>
                    </div>
                    <p className="text-muted">{c.expected_observation}</p>
                    <div className="rounded-lg border border-line bg-elevated p-3 text-ink">
                      {c.response}
                    </div>
                  </div>
                ))}
              </div>
            </Card>
          )}
        </div>
      )}
    </div>
  );
}
