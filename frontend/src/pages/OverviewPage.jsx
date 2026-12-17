import React, { useState } from "react";
import {
  ArrowRight,
  BookOpen,
  CheckCircle2,
  ClipboardCheck,
  Cpu,
  Database,
  Layers,
  Search,
  Server,
} from "lucide-react";
import { PHASE_ROADMAP } from "../data/navigation";
import { Badge } from "../components/ui/Badge";
import { Card, CardHeader } from "../components/ui/Card";
import { ErrorBanner, LoadingSpinner } from "../components/ui/StateViews";

const QUICK_QUERIES = [
  "How many Paid Time Off days do full-time employees receive?",
  "What is the home office equipment stipend and clawback rule?",
  "Are employees allowed to accept gift cards under $75?",
  "How long is the new-hire probation period and can they WFH?",
];

export function OverviewPage({
  healthData,
  systemInfo,
  docStats,
  chunkStats,
  embeddingStats,
  modelStatus,
  retrievalStatus,
  evalResults,
  loading,
  error,
  onRetry,
  onNavigate,
  onRunSearch,
}) {
  const [heroQuery, setHeroQuery] = useState("");

  if (loading && !systemInfo) {
    return <LoadingSpinner label="Connecting to NEXORA backend services..." />;
  }

  const handleHeroSubmit = (e) => {
    e.preventDefault();
    if (!heroQuery.trim()) {
      onNavigate("semantic-search");
      return;
    }
    onRunSearch(heroQuery.trim());
  };

  const datasets = systemInfo?.datasets;
  const hardware = systemInfo?.hardware;
  const evalMetrics = evalResults?.has_results ? evalResults.answerable_metrics : null;

  return (
    <div className="space-y-8 animate-enter-up">
      {error && <ErrorBanner message={error} onRetry={onRetry} />}

      {/* Editorial Hero Canvas */}
      <section className="relative overflow-hidden rounded-[14px] border border-[#2B332A] bg-[#141714] px-6 py-8 text-[#F1F4ED] sm:px-9 sm:py-10">
        <div
          aria-hidden="true"
          className="pointer-events-none absolute -right-24 -top-24 h-72 w-72 rounded-full bg-[#C6F432]/10 blur-3xl"
        />
        <div className="relative z-10 grid gap-8 lg:grid-cols-12 lg:items-end">
          <div className="lg:col-span-7">
            <div className="inline-flex items-center gap-2 rounded-md border border-[#30382E] bg-[#1C211B] px-2.5 py-1 font-mono text-[11px] uppercase tracking-[0.14em] text-[#C6F432]">
              <span className="h-1.5 w-1.5 rounded-full bg-[#C6F432]" />
              Phase 8 • Hybrid RAG, Cross-Encoder Reranking &amp; Citations
            </div>
            <h1 className="mt-4 font-display text-3xl font-bold tracking-tight text-[#F1F4ED] sm:text-5xl">
              Knowledge, connected.
            </h1>
            <p className="mt-3 max-w-xl text-sm leading-relaxed text-[#A0AA9D] sm:text-base">
              Your enterprise intelligence. Searchable, explainable and traceable.
            </p>

            {/* Primary Search Launcher */}
            <form onSubmit={handleHeroSubmit} className="mt-6 max-w-xl">
              <div className="flex flex-col gap-2 rounded-[10px] border border-[#30382E] bg-[#181C17] p-1.5 sm:flex-row sm:items-center">
                <div className="flex flex-1 items-center gap-2 px-2.5">
                  <Search className="h-4 w-4 shrink-0 text-[#A0AA9D]" />
                  <input
                    type="text"
                    value={heroQuery}
                    onChange={(e) => setHeroQuery(e.target.value)}
                    placeholder="Ask any Nexora policy question to retrieve source passages..."
                    aria-label="Hero semantic search input"
                    className="w-full bg-transparent py-2 text-xs text-[#F1F4ED] placeholder:text-[#777D75] focus:outline-none sm:text-sm"
                  />
                </div>
                <button
                  type="submit"
                  className="inline-flex items-center justify-center gap-1.5 rounded-[7px] bg-[#C6F432] px-4 py-2 font-display text-xs font-semibold text-[#141714] transition hover:bg-[#d5fa5c]"
                >
                  Search Corpus
                  <ArrowRight className="h-3.5 w-3.5" />
                </button>
              </div>
              <div className="mt-3 flex flex-wrap gap-1.5">
                {QUICK_QUERIES.map((q) => (
                  <button
                    key={q}
                    type="button"
                    onClick={() => onRunSearch(q)}
                    className="rounded border border-[#2C332A] bg-[#1A1F19] px-2.5 py-1 text-[11px] text-[#A0AA9D] transition hover:border-[#C6F432]/50 hover:text-[#F1F4ED]"
                  >
                    {q}
                  </button>
                ))}
              </div>
            </form>
          </div>

          {/* Asymmetric System Summary Panel inside Hero */}
          <div className="grid grid-cols-2 gap-3 lg:col-span-5">
            <div className="rounded-[10px] border border-[#2C332A] bg-[#181C17] p-4">
              <p className="font-mono text-[10px] uppercase tracking-[0.14em] text-[#A0AA9D]">
                Indexed Vectors
              </p>
              <p className="mt-1.5 font-display text-3xl font-bold text-[#C6F432]">
                {retrievalStatus?.chroma_indexed_vectors ?? "—"}
              </p>
              <p className="mt-1 font-mono text-[11px] text-[#777D75]">
                {retrievalStatus?.in_sync ? "SQLite ↔ Chroma synced" : "ChromaDB local"}
              </p>
            </div>
            <div className="rounded-[10px] border border-[#2C332A] bg-[#181C17] p-4">
              <p className="font-mono text-[10px] uppercase tracking-[0.14em] text-[#A0AA9D]">
                Active Embeddings
              </p>
              <p className="mt-1.5 font-display text-3xl font-bold text-[#F1F4ED]">
                {embeddingStats?.active_embeddings ?? "—"}
              </p>
              <p className="mt-1 font-mono text-[11px] text-[#777D75]">
                384-d FP32 • MiniLM-L6-v2
              </p>
            </div>
            <div className="rounded-[10px] border border-[#2C332A] bg-[#181C17] p-4">
              <p className="font-mono text-[10px] uppercase tracking-[0.14em] text-[#A0AA9D]">
                Policy Corpus
              </p>
              <p className="mt-1.5 font-display text-2xl font-bold text-[#F1F4ED]">
                {docStats?.processed_count ?? datasets?.policy_pdf_count ?? 8} Docs
              </p>
              <p className="mt-1 font-mono text-[11px] text-[#777D75]">
                {chunkStats?.active_chunks ?? 54} active chunks
              </p>
            </div>
            <div className="rounded-[10px] border border-[#2C332A] bg-[#181C17] p-4">
              <p className="font-mono text-[10px] uppercase tracking-[0.14em] text-[#A0AA9D]">
                Compute Device
              </p>
              <p className="mt-1.5 font-display text-base font-bold text-[#F1F4ED] truncate">
                {modelStatus?.cuda_available ? "RTX 4050 CUDA" : "CPU Mode"}
              </p>
              <p className="mt-1 font-mono text-[11px] text-[#777D75]">
                {hardware?.vram_total_mib ? `${hardware.vram_total_mib} MiB VRAM` : "Local CPU"}
              </p>
            </div>
          </div>
        </div>
      </section>

      {/* Asymmetric Main Grid: Evaluation & Vector Status vs Roadmap */}
      <div className="grid gap-6 lg:grid-cols-12">
        <div className="space-y-6 lg:col-span-5">
          {/* Retrieval Evaluation Snapshot */}
          <Card>
            <CardHeader
              eyebrow="Measured Benchmark"
              title="Retrieval Quality Snapshot"
              subtitle="24 answerable, 6 unanswerable, 6 ambiguous benchmark queries"
              action={
                <button
                  type="button"
                  onClick={() => onNavigate("evaluation")}
                  className="font-mono text-[11px] font-semibold text-pine hover:underline dark:text-[#C6F432]"
                >
                  Open Evaluation →
                </button>
              }
            />
            <div className="p-5">
              {evalMetrics ? (
                <div className="space-y-4">
                  <div className="grid grid-cols-3 gap-3">
                    <div className="rounded-lg border border-line bg-elevated p-3">
                      <span className="font-mono text-[10px] uppercase text-muted">
                        MRR
                      </span>
                      <p className="mt-1 font-display text-xl font-bold text-ink">
                        {evalMetrics.mrr}
                      </p>
                    </div>
                    <div className="rounded-lg border border-line bg-elevated p-3">
                      <span className="font-mono text-[10px] uppercase text-muted">
                        Hit@5
                      </span>
                      <p className="mt-1 font-display text-xl font-bold text-pine dark:text-[#C6F432]">
                        {evalMetrics.by_k?.["5"]?.hit_rate ?? "—"}
                      </p>
                    </div>
                    <div className="rounded-lg border border-line bg-elevated p-3">
                      <span className="font-mono text-[10px] uppercase text-muted">
                        nDCG@5
                      </span>
                      <p className="mt-1 font-display text-xl font-bold text-ink">
                        {evalMetrics.by_k?.["5"]?.ndcg ?? "—"}
                      </p>
                    </div>
                  </div>
                  <p className="font-mono text-[11px] text-muted">
                    Exact vs. Chroma Top-5 agreement:{" "}
                    <strong className="text-ink">
                      {evalMetrics.exact_vs_chroma_top5_agreement}
                    </strong>{" "}
                    • Median E2E:{" "}
                    <strong className="text-ink">
                      {evalResults.latency_stats?.end_to_end_median_ms} ms
                    </strong>
                  </p>
                </div>
              ) : (
                <div className="flex items-center justify-between gap-4 rounded-lg border border-dashed border-line bg-elevated p-4 text-xs">
                  <div className="flex items-center gap-2.5 text-muted">
                    <ClipboardCheck className="h-4 w-4 shrink-0" />
                    <span>No evaluation run persisted yet. Execute in Evaluation view.</span>
                  </div>
                  <button
                    type="button"
                    onClick={() => onNavigate("evaluation")}
                    className="shrink-0 rounded-md bg-pine px-3 py-1.5 text-xs font-medium text-white dark:bg-[#C6F432] dark:text-[#141714]"
                  >
                    Evaluate
                  </button>
                </div>
              )}
            </div>
          </Card>

          {/* Runtime Stack Diagnostics */}
          <Card>
            <CardHeader
              eyebrow="Live Environment"
              title="Architecture Readiness"
              action={<Cpu className="h-4 w-4 text-muted" />}
            />
            <div className="divide-y divide-line px-5 py-1 text-xs">
              <div className="flex items-center justify-between py-3">
                <span className="text-muted">Vector Index Collection</span>
                <span className="max-w-[200px] truncate font-mono text-ink">
                  {retrievalStatus?.collection_name || "—"}
                </span>
              </div>
              <div className="flex items-center justify-between py-3">
                <span className="text-muted">Distance Metric &amp; HNSW</span>
                <Badge tone="pine">
                  {retrievalStatus?.distance_space || "cosine"} • ef_s=
                  {retrievalStatus?.hnsw_configuration?.ef_search ?? 64}
                </Badge>
              </div>
              <div className="flex items-center justify-between py-3">
                <span className="text-muted">Runtime &amp; API</span>
                <span className="font-mono text-ink">
                  Python {systemInfo?.python_version} • FastAPI {systemInfo?.fastapi_version}
                </span>
              </div>
              <div className="flex items-center justify-between py-3">
                <span className="text-muted">API Health</span>
                <Badge tone={healthData?.status === "healthy" ? "emerald" : "rose"}>
                  {healthData?.status || "unknown"}
                </Badge>
              </div>
              <div className="flex items-center justify-between py-3">
                <span className="text-muted">Local LLM Runtime</span>
                <Badge tone="emerald">Phase 6 Active (Ollama)</Badge>
              </div>
              <div className="flex items-center justify-between py-3">
                <span className="text-muted">Grounded RAG &amp; Guardrails</span>
                <Badge tone="neutral">Upcoming (Phases 7–8)</Badge>
              </div>
            </div>
          </Card>

          {/* Quick Studio Actions */}
          <div className="grid grid-cols-2 gap-3">
            <button
              type="button"
              onClick={() => onNavigate("knowledge-base")}
              className="nx-card flex items-center justify-between p-4 text-left transition hover:border-pine dark:hover:border-[#C6F432]"
            >
              <div>
                <p className="font-display text-xs font-semibold text-ink">
                  Knowledge Base
                </p>
                <p className="mt-0.5 text-[11px] text-muted">
                  Docs, chunks &amp; sync
                </p>
              </div>
              <BookOpen className="h-4 w-4 text-pine dark:text-[#C6F432]" />
            </button>
            <button
              type="button"
              onClick={() => onNavigate("retrieval-lab")}
              className="nx-card flex items-center justify-between p-4 text-left transition hover:border-pine dark:hover:border-[#C6F432]"
            >
              <div>
                <p className="font-display text-xs font-semibold text-ink">
                  Retrieval Lab
                </p>
                <p className="mt-0.5 text-[11px] text-muted">
                  Chroma vs. Exact NN
                </p>
              </div>
              <Database className="h-4 w-4 text-pine dark:text-[#C6F432]" />
            </button>
          </div>
        </div>

        {/* Right: Phased Learning Architecture Timeline */}
        <Card className="lg:col-span-7">
            <CardHeader
              eyebrow="Incremental Architecture"
              title="Engineering Learning Roadmap"
              subtitle="Phases 1–7 completed and verified; Phase 8 security & HNSW tuning upcoming"
              action={<Layers className="h-4 w-4 text-muted" />}
            />
          <div className="divide-y divide-line p-5 pt-2">
            {PHASE_ROADMAP.map((item) => (
              <div
                key={item.phase}
                className="flex items-start gap-3.5 py-3.5 first:pt-2 last:pb-0"
              >
                <div className="mt-0.5 shrink-0">
                  {item.status === "completed" ? (
                    <CheckCircle2 className="h-4 w-4 text-pine dark:text-[#C6F432]" />
                  ) : (
                    <Server className="h-4 w-4 text-muted" />
                  )}
                </div>
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-display text-xs font-semibold text-ink">
                      {item.phase}: {item.title}
                    </span>
                    <Badge
                      tone={item.status === "completed" ? "emerald" : "neutral"}
                    >
                      {item.status === "completed" ? "Completed" : "Upcoming"}
                    </Badge>
                  </div>
                  <p className="mt-1 text-xs leading-relaxed text-muted">
                    {item.summary}
                  </p>
                </div>
              </div>
            ))}
          </div>
        </Card>
      </div>
    </div>
  );
}
