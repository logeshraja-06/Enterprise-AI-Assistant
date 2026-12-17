import React, { useState } from "react";
import {
  CheckCircle2,
  FlaskConical,
  Play,
  ShieldCheck,
  XCircle,
} from "lucide-react";
import { askRAG, previewRAGPipeline, runLLMGenerate } from "../../api/client";
import { MarkdownMessage } from "../llm/MarkdownMessage";
import { Badge } from "../ui/Badge";
import { Card, CardHeader, MetricTile } from "../ui/Card";
import { ErrorBanner } from "../ui/StateViews";

export function RAGStudioPanel({ policiesData }) {
  const [question, setQuestion] = useState(
    "How many unused PTO days can be carried over to the next year, and by what deadline?"
  );
  const [topK, setTopK] = useState(5);
  const [policyFilter, setPolicyFilter] = useState("");
  const [manualContext, setManualContext] = useState("");

  const [busy, setBusy] = useState(false);
  const [compareBusy, setCompareBusy] = useState(false);
  const [error, setError] = useState(null);

  const [ragTrace, setRagTrace] = useState(null);
  const [compareResult, setCompareResult] = useState(null);

  const policies = policiesData?.policies || [];

  const handlePreviewOnly = async () => {
    if (!question.trim()) return;
    setBusy(true);
    setError(null);
    try {
      const res = await previewRAGPipeline({
        question,
        topK,
        filters: policyFilter ? { policy_id: policyFilter } : null,
      });
      setRagTrace({ mode: "preview", ...res.data });
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  };

  const handleRunFullRAG = async (e) => {
    e?.preventDefault();
    if (!question.trim()) return;
    setBusy(true);
    setError(null);
    try {
      const res = await askRAG({
        question,
        top_k: Number(topK),
        filters: policyFilter ? { policy_id: policyFilter } : null,
      });
      setRagTrace({ mode: "full", ...res.data });
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  };

  const handleThreeWayCompare = async () => {
    if (!question.trim()) return;
    setCompareBusy(true);
    setError(null);
    try {
      // Sequential calls respect the single-GPU BoundedSemaphore(1) concurrency guard
      const ungroundedRes = await runLLMGenerate({
        prompt: question,
        system_prompt: "You are a helpful AI assistant. Answer clearly.",
        params: { temperature: 0.1, top_p: 0.9, top_k: 20, max_tokens: 320, context_length: 4096 },
      });
      const ragRes = await askRAG({
        question,
        top_k: Number(topK),
        filters: policyFilter ? { policy_id: policyFilter } : null,
      });

      let manualRes = null;
      const suppliedCtx =
        manualContext.trim() ||
        (ragRes.data?.selection_report?.selected_evidence || [])
          .map((e) => `[${e.policy_id}] ${e.chunk_text}`)
          .join("\n\n");

      if (suppliedCtx) {
        manualRes = await runLLMGenerate({
          prompt: `Context:\n${suppliedCtx}\n\nQuestion: ${question}`,
          system_prompt:
            "Answer using ONLY the supplied context. If insufficient, say there is not enough information.",
          params: { temperature: 0.1, top_p: 0.9, top_k: 20, max_tokens: 320, context_length: 4096 },
        });
      }

      setCompareResult({
        ungrounded: ungroundedRes.data,
        manual: manualRes?.data || null,
        rag: ragRes.data,
      });
      setRagTrace({ mode: "full", ...ragRes.data });
    } catch (err) {
      setError(err.message);
    } finally {
      setCompareBusy(false);
    }
  };

  const selectedEv = ragTrace?.selection_report?.selected_evidence || [];
  const rejectedEv = ragTrace?.selection_report?.rejected_evidence || [];
  const budget = ragTrace?.context_budget;
  const lat = ragTrace?.latency_breakdown_ms || {};

  return (
    <div className="space-y-5">
      <Card>
        <CardHeader
          eyebrow="Phase 7 Developer Inspector"
          title="End-to-End RAG Pipeline Studio"
          subtitle="Inspect query processing, ChromaDB candidates, evidence selection vs. rejection reasons, Qwen token budget, grounded prompts, citations & latency"
        />

        <form onSubmit={handleRunFullRAG} className="space-y-3">
          <div className="grid gap-3 md:grid-cols-12">
            <div className="md:col-span-7">
              <label className="mb-1 block font-mono text-[10px] uppercase tracking-wider text-muted">
                Employee Policy Question
              </label>
              <input
                type="text"
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                className="w-full rounded-lg border border-line bg-elevated px-3 py-2 text-sm text-ink focus:border-pine focus:outline-none dark:focus:border-[#C6F432]"
              />
            </div>
            <div className="md:col-span-3">
              <label className="mb-1 block font-mono text-[10px] uppercase tracking-wider text-muted">
                Policy Filter
              </label>
              <select
                value={policyFilter}
                onChange={(e) => setPolicyFilter(e.target.value)}
                className="w-full rounded-lg border border-line bg-elevated px-3 py-2 text-xs text-ink"
              >
                <option value="">All Nexora Policies (8)</option>
                {policies.map((p) => (
                  <option key={p.policy_id} value={p.policy_id}>
                    {p.policy_id} • {p.title}
                  </option>
                ))}
              </select>
            </div>
            <div className="md:col-span-2">
              <label className="mb-1 block font-mono text-[10px] uppercase tracking-wider text-muted">
                Top-K: {topK}
              </label>
              <input
                type="range"
                min={1}
                max={10}
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value))}
                className="mt-2 w-full accent-pine dark:accent-[#C6F432]"
              />
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <button
              type="submit"
              disabled={busy || compareBusy || !question.trim()}
              className="inline-flex items-center gap-1.5 rounded-lg bg-[#141714] px-4 py-2 font-display text-xs font-semibold text-[#C6F432] transition hover:opacity-90 disabled:opacity-40 dark:bg-[#C6F432] dark:text-[#141714]"
            >
              <Play className="h-3.5 w-3.5" /> {busy ? "Running RAG..." : "Execute Full RAG"}
            </button>
            <button
              type="button"
              disabled={busy || compareBusy || !question.trim()}
              onClick={handlePreviewOnly}
              className="inline-flex items-center gap-1.5 rounded-lg border border-line bg-elevated px-3.5 py-2 font-mono text-xs text-ink hover:border-pine disabled:opacity-40"
            >
              <FlaskConical className="h-3.5 w-3.5" /> Inspect Evidence & Prompt Only
            </button>
            <button
              type="button"
              disabled={busy || compareBusy || !question.trim()}
              onClick={handleThreeWayCompare}
              className="inline-flex items-center gap-1.5 rounded-lg border border-pine/40 bg-pine/10 px-3.5 py-2 font-mono text-xs font-medium text-pine hover:bg-pine/15 disabled:opacity-40 dark:border-[#C6F432]/40 dark:bg-[#C6F432]/10 dark:text-[#C6F432]"
            >
              {compareBusy ? "Comparing 3 Modes..." : "Compare: LLM vs Manual Context vs RAG"}
            </button>
          </div>
        </form>

        {error && (
          <div className="mt-3">
            <ErrorBanner title="RAG Studio Error" message={error} />
          </div>
        )}
      </Card>

      {ragTrace && (
        <>
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            <MetricTile
              label="Final Status"
              value={ragTrace.status || ragTrace.selection_report?.answerability_assessment || "preview"}
              detail={ragTrace.verified ? "Citations & numbers checked" : "Unverified or preview"}
            />
            <MetricTile
              label="Selected / Rejected"
              value={`${selectedEv.length} / ${rejectedEv.length}`}
              detail={`Max cosine sim: ${ragTrace.selection_report?.max_similarity ?? 0}`}
            />
            <MetricTile
              label="Prompt Token Budget"
              value={budget ? `${budget.total_prompt_tokens} / ${budget.context_length}` : "—"}
              detail={budget ? `${budget.token_count_mode} (${budget.evidence_tokens} ev tok)` : "N/A"}
            />
            <MetricTile
              label="E2E Stage Latency"
              value={lat.end_to_end_ms != null ? `${Math.round(lat.end_to_end_ms)} ms` : "—"}
              detail={`Ret: ${Math.round(lat.retrieval_end_to_end_ms || 0)} ms • Gen: ${Math.round(lat.generation_ms || 0)} ms`}
            />
          </div>

          <div className="grid gap-5 lg:grid-cols-12">
            {/* Evidence Selected & Rejected */}
            <Card className="lg:col-span-6">
              <CardHeader
                eyebrow="Stage 3 • Transparent Filtering"
                title="Selected vs. Rejected Evidence"
                subtitle={ragTrace.selection_report?.decision_reason}
              />
              <div className="space-y-2.5 max-h-[380px] overflow-y-auto pr-1">
                {selectedEv.map((ev) => (
                  <div key={ev.chunk_id} className="rounded-lg border border-emerald-500/30 bg-emerald-500/5 p-3 text-xs">
                    <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[11px]">
                      <span className="font-semibold text-emerald-700 dark:text-emerald-300">
                        [{ev.evidence_id}] {ev.policy_id} • Page {ev.source_page_numbers?.join(", ") || "?"}
                      </span>
                      <Badge tone="neutral">Cosine {ev.cosine_similarity.toFixed(3)} • Lex {ev.lexical_overlap_score}</Badge>
                    </div>
                    <p className="mt-1 font-mono text-[10px] text-muted">{ev.section_heading}</p>
                    <p className="mt-1.5 text-ink line-clamp-4">{ev.chunk_text}</p>
                  </div>
                ))}
                {rejectedEv.map((ev) => (
                  <div key={ev.chunk_id} className="rounded-lg border border-rose-500/30 bg-rose-500/5 p-3 text-xs opacity-85">
                    <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[11px]">
                      <span className="font-semibold text-rose-700 dark:text-rose-300">
                        REJECTED • {ev.policy_id} ({ev.chunk_id})
                      </span>
                      <Badge tone="rose">{ev.rejection_reason}</Badge>
                    </div>
                    <p className="mt-1 text-muted line-clamp-2">{ev.chunk_text}</p>
                  </div>
                ))}
              </div>
            </Card>

            {/* Grounded Output, Citations & Validation */}
            <Card className="lg:col-span-6">
              <CardHeader
                eyebrow="Stage 5–6 • Generation & Validation"
                title="Grounded Answer & Prompt Trace"
                subtitle={`Processed query: "${ragTrace.query_analysis?.retrieval_query}"`}
              />
              {ragTrace.answer && (
                <div className="mb-3 rounded-lg border border-line bg-elevated p-3">
                  <MarkdownMessage content={ragTrace.answer} />
                </div>
              )}
              {ragTrace.validation && (
                <div className="mb-3 flex flex-wrap items-center gap-2 text-xs">
                  <Badge tone={ragTrace.validation.citations_valid ? "emerald" : "rose"}>
                    {ragTrace.validation.citations_valid ? <CheckCircle2 className="mr-1 h-3 w-3 inline" /> : <XCircle className="mr-1 h-3 w-3 inline" />}
                    Citations Valid
                  </Badge>
                  <Badge tone={ragTrace.validation.numeric_consistency_passed ? "emerald" : "rose"}>
                    Numeric Check: {ragTrace.validation.numeric_consistency_passed ? "Pass" : "Flagged"}
                  </Badge>
                  <Badge tone="neutral">
                    Citations Resolved: {ragTrace.citations?.length ?? 0}
                  </Badge>
                </div>
              )}
              <details className="rounded-lg border border-line bg-elevated p-2.5 text-xs">
                <summary className="cursor-pointer font-mono text-[11px] font-semibold text-ink">
                  Inspect Grounded Prompt Messages ({ragTrace.prompt_messages_preview?.length || 0} messages)
                </summary>
                <pre className="mt-2 max-h-[240px] overflow-auto whitespace-pre-wrap font-mono text-[10.5px] text-muted">
                  {JSON.stringify(ragTrace.prompt_messages_preview, null, 2)}
                </pre>
              </details>
            </Card>
          </div>
        </>
      )}

      {compareResult && (
        <Card>
          <CardHeader
            eyebrow="Controlled Comparison"
            title="Ungrounded Qwen vs. Manual Context vs. Automatic RAG"
            subtitle="Side-by-side demonstration showing why ungrounded model weights cannot reliably cite Nexora facts"
          />
          <div className="grid gap-4 lg:grid-cols-3">
            <div className="rounded-lg border border-line bg-elevated p-3.5 text-xs">
              <div className="mb-2 flex items-center justify-between">
                <span className="font-mono font-semibold text-ink">1. Ungrounded Qwen2.5</span>
                <Badge tone="amber">No Policy Context</Badge>
              </div>
              <MarkdownMessage content={compareResult.ungrounded?.content || ""} />
            </div>
            <div className="rounded-lg border border-line bg-elevated p-3.5 text-xs">
              <div className="mb-2 flex items-center justify-between">
                <span className="font-mono font-semibold text-ink">2. Manual Context Only</span>
                <Badge tone="neutral">Supplied Snippet</Badge>
              </div>
              <MarkdownMessage content={compareResult.manual?.content || ""} />
            </div>
            <div className="rounded-lg border border-emerald-500/40 bg-emerald-500/5 p-3.5 text-xs">
              <div className="mb-2 flex items-center justify-between">
                <span className="font-mono font-semibold text-emerald-700 dark:text-emerald-300">
                  3. Automatic Phase 7 RAG
                </span>
                <Badge tone="emerald">
                  <ShieldCheck className="mr-1 h-3 w-3 inline" />
                  {compareResult.rag?.status}
                </Badge>
              </div>
              <MarkdownMessage content={compareResult.rag?.answer || ""} />
            </div>
          </div>
        </Card>
      )}
    </div>
  );
}
