import React, { useCallback, useEffect, useState } from "react";
import {
  Cpu,
  Database,
  GitCompare,
  Layers,
  Play,
  RefreshCw,
  Scissors,
  Sparkles,
  Trash2,
} from "lucide-react";
import {
  clearRetrievalCaches,
  compareAdvancedRetrievalModes,
  fetchAdvancedRetrievalStatus,
  fetchRetrievalCacheStats,
  previewAdvancedRAG,
  runHNSWBenchmark,
} from "../../api/client";
import { Badge } from "../ui/Badge";
import { Card, CardHeader, MetricTile } from "../ui/Card";
import { ErrorBanner, LoadingSpinner } from "../ui/StateViews";

const SAMPLE_MULTI_HOP_QUERY =
  "A new hire starts on March 10 and asks if they can take 4 PTO days and work from home 2 days a week immediately. What do Nexora policies say?";

export function AdvancedRetrievalLabPanel({ policiesData }) {
  const [query, setQuery] = useState(SAMPLE_MULTI_HOP_QUERY);
  const [retrievalMode, setRetrievalMode] = useState("hybrid_reranked");
  const [topK, setTopK] = useState(5);
  const [rrfK, setRrfK] = useState(60);
  const [rerankDevice, setRerankDevice] = useState("auto");
  const [enableMMR, setEnableMMR] = useState(false);
  const [enableDecomp, setEnableDecomp] = useState(true);
  const [enableMultiHop, setEnableMultiHop] = useState(true);
  const [enableComp, setEnableComp] = useState(true);
  const [policyFilter, setPolicyFilter] = useState("");

  const [advStatus, setAdvStatus] = useState(null);
  const [cacheStats, setCacheStats] = useState(null);
  const [compareRes, setCompareRes] = useState(null);
  const [previewRes, setPreviewRes] = useState(null);
  const [hnswRes, setHnswRes] = useState(null);

  const [busyMode, setBusyMode] = useState("");
  const [error, setError] = useState(null);

  const policies = policiesData?.policies || [];

  const loadStatusAndCache = useCallback(async () => {
    try {
      const [st, cs] = await Promise.all([
        fetchAdvancedRetrievalStatus(),
        fetchRetrievalCacheStats(),
      ]);
      setAdvStatus(st.data);
      setCacheStats(cs.data);
    } catch (err) {
      setError(err.message);
    }
  }, []);

  useEffect(() => {
    loadStatusAndCache();
  }, [loadStatusAndCache]);

  const handleRunCompare = async () => {
    if (!query.trim()) return;
    setBusyMode("compare");
    setError(null);
    try {
      const res = await compareAdvancedRetrievalModes({
        query,
        topK,
        rrfK,
        filters: policyFilter ? { policy_id: policyFilter } : null,
        enableMMR,
        rerankDevice,
      });
      setCompareRes(res.data);
      await loadStatusAndCache();
    } catch (err) {
      setError(err.message);
    } finally {
      setBusyMode("");
    }
  };

  const handleRunPreview = async () => {
    if (!query.trim()) return;
    setBusyMode("preview");
    setError(null);
    try {
      const res = await previewAdvancedRAG({
        question: query,
        retrievalMode,
        topK,
        rrfK,
        enableMMR,
        enableDecomposition: enableDecomp,
        enableMultiHop,
        enableCompression: enableComp,
        rerankDevice,
        filters: policyFilter ? { policy_id: policyFilter } : null,
        useCache: true,
      });
      setPreviewRes(res.data);
      await loadStatusAndCache();
    } catch (err) {
      setError(err.message);
    } finally {
      setBusyMode("");
    }
  };

  const handleRunHNSW = async (vectorCount) => {
    setBusyMode(`hnsw_${vectorCount}`);
    setError(null);
    try {
      const res = await runHNSWBenchmark({
        vectorCount,
        distribution: "clustered",
        querySampleCount: 12,
        topK: 5,
      });
      setHnswRes(res.data);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusyMode("");
    }
  };

  const handleClearCaches = async () => {
    setError(null);
    try {
      const res = await clearRetrievalCaches();
      setCacheStats(res.data.stats);
    } catch (err) {
      setError(err.message);
    }
  };

  const bm25 = advStatus?.sparse_bm25;
  const ce = advStatus?.cross_encoder;
  const caches = cacheStats?.caches || {};

  return (
    <div className="space-y-6">
      {error && <ErrorBanner title="Advanced Retrieval Error" message={error} onRetry={loadStatusAndCache} />}

      {/* Status KPI Strip */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <MetricTile
          label="Sparse BM25 Index"
          value={bm25 ? `${bm25.chunk_count} chunks` : "—"}
          hint={bm25 ? `${bm25.vocabulary_terms} terms • avgdl=${bm25.avg_doc_length_tokens}` : "Loading..."}
          icon={Database}
          accent="pine"
        />
        <MetricTile
          label="Cross-Encoder"
          value={ce?.active_device ? ce.active_device.toUpperCase() : "READY"}
          hint="ms-marco-MiniLM-L6-v2 (rev 233902d2)"
          icon={Cpu}
          accent="lime"
        />
        <MetricTile
          label="Frozen Default"
          value="Hybrid+Rerank"
          hint="Selective Multi-Hop + Compression (MMR off)"
          icon={Sparkles}
          accent="emerald"
        />
        <MetricTile
          label="Hybrid Cache"
          value={
            caches.hybrid_results
              ? `${caches.hybrid_results.hits}H / ${caches.hybrid_results.misses}M`
              : "0H / 0M"
          }
          hint="Corpus-fingerprint invalidated (LRU + 15m TTL)"
          icon={Layers}
          accent="slate"
        />
      </div>

      {/* Advanced Query Studio */}
      <Card>
        <CardHeader
          eyebrow="Phase 8 Hybrid Retrieval & Multi-Hop Workbench"
          title="BM25 + Dense Vector + RRF + Cross-Encoder + Decomposition Explorer"
          subtitle="Inspect how sparse BM25, ChromaDB dense cosine, RRF rank fusion, Cross-Encoder reranking, conservative query decomposition, and extractive compression transform top-K evidence."
          action={<Badge tone="emerald">No Paid APIs</Badge>}
        />
        <div className="space-y-4 p-5">
          <div className="grid gap-3 lg:grid-cols-12">
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              aria-label="Phase 8 advanced retrieval query"
              className="lg:col-span-8 rounded-[7px] border border-line bg-elevated px-3.5 py-2 text-xs text-ink"
            />
            <select
              value={retrievalMode}
              onChange={(e) => setRetrievalMode(e.target.value)}
              aria-label="Retrieval mode"
              className="lg:col-span-2 rounded-[7px] border border-line bg-elevated px-2.5 py-2 text-xs text-ink"
            >
              <option value="hybrid_reranked">Hybrid + Reranked (Default)</option>
              <option value="hybrid_rrf">Hybrid RRF (No Rerank)</option>
              <option value="sparse_only">Sparse BM25 Only</option>
              <option value="dense_only">Dense Vector Only</option>
              <option value="dense_reranked">Dense + Reranked</option>
            </select>
            <select
              value={policyFilter}
              onChange={(e) => setPolicyFilter(e.target.value)}
              aria-label="Filter by policy"
              className="lg:col-span-2 rounded-[7px] border border-line bg-elevated px-2.5 py-2 text-xs text-ink"
            >
              <option value="">All Policies</option>
              {policies.map((p) => (
                <option key={p.policy_id} value={p.policy_id}>
                  {p.policy_id}
                </option>
              ))}
            </select>
          </div>

          <div className="flex flex-wrap items-center gap-4 text-xs text-muted">
            <label className="flex items-center gap-1.5 font-mono">
              Top-K:
              <input
                type="number"
                min={1}
                max={20}
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value))}
                className="w-14 rounded border border-line bg-elevated px-2 py-1 text-ink"
              />
            </label>
            <label className="flex items-center gap-1.5 font-mono">
              RRF k:
              <input
                type="number"
                min={1}
                max={200}
                value={rrfK}
                onChange={(e) => setRrfK(Number(e.target.value))}
                className="w-16 rounded border border-line bg-elevated px-2 py-1 text-ink"
              />
            </label>
            <label className="flex items-center gap-1.5 font-mono">
              Rerank Device:
              <select
                value={rerankDevice}
                onChange={(e) => setRerankDevice(e.target.value)}
                className="rounded border border-line bg-elevated px-2 py-1 text-ink"
              >
                <option value="auto">auto (CUDA if ready)</option>
                <option value="cuda">cuda</option>
                <option value="cpu">cpu</option>
              </select>
            </label>
            <label className="inline-flex items-center gap-1.5 cursor-pointer">
              <input
                type="checkbox"
                checked={enableDecomp}
                onChange={(e) => setEnableDecomp(e.target.checked)}
                className="accent-[#244C3A] dark:accent-[#C6F432]"
              />
              Query Decomposition
            </label>
            <label className="inline-flex items-center gap-1.5 cursor-pointer">
              <input
                type="checkbox"
                checked={enableMultiHop}
                onChange={(e) => setEnableMultiHop(e.target.checked)}
                className="accent-[#244C3A] dark:accent-[#C6F432]"
              />
              Bounded Multi-Hop
            </label>
            <label className="inline-flex items-center gap-1.5 cursor-pointer">
              <input
                type="checkbox"
                checked={enableComp}
                onChange={(e) => setEnableComp(e.target.checked)}
                className="accent-[#244C3A] dark:accent-[#C6F432]"
              />
              Extractive Compression
            </label>
            <label className="inline-flex items-center gap-1.5 cursor-pointer">
              <input
                type="checkbox"
                checked={enableMMR}
                onChange={(e) => setEnableMMR(e.target.checked)}
                className="accent-[#244C3A] dark:accent-[#C6F432]"
              />
              MMR Diversity (Optional)
            </label>
          </div>

          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              disabled={!!busyMode || !query.trim()}
              onClick={handleRunPreview}
              className="inline-flex items-center gap-1.5 rounded-[7px] bg-[#141714] px-4 py-2 font-display text-xs font-semibold text-[#C6F432] disabled:opacity-50 dark:bg-[#C6F432] dark:text-[#141714]"
            >
              <Play className="h-3.5 w-3.5" />
              {busyMode === "preview" ? "Tracing Pipeline..." : "Trace Full Advanced Pipeline"}
            </button>
            <button
              type="button"
              disabled={!!busyMode || !query.trim()}
              onClick={handleRunCompare}
              className="inline-flex items-center gap-1.5 rounded-[7px] border border-line bg-elevated px-4 py-2 font-display text-xs font-semibold text-ink hover:border-pine/50 disabled:opacity-50"
            >
              <GitCompare className="h-3.5 w-3.5" />
              {busyMode === "compare" ? "Comparing 4 Modes..." : "4-Way Method Compare"}
            </button>
          </div>

          {(busyMode === "preview" || busyMode === "compare") && (
            <LoadingSpinner label="Executing local retrieval, fusion, and neural Cross-Encoder reranking..." />
          )}

          {/* Pipeline Trace Result */}
          {previewRes && (
            <div className="space-y-4 border-t border-line pt-4">
              <div className="grid gap-3 md:grid-cols-2">
                <div className="rounded-lg border border-line bg-elevated p-3.5 text-xs">
                  <div className="flex items-center justify-between">
                    <span className="font-mono text-[10px] uppercase tracking-wider text-muted">
                      Query Decomposition ({previewRes.decomposition?.was_decomposed ? "Multi-Clause" : "Single Focus"})
                    </span>
                    <Badge tone={previewRes.decomposition?.was_decomposed ? "lime" : "slate"}>
                      {(previewRes.decomposition?.subqueries || []).length} subqueries
                    </Badge>
                  </div>
                  <ul className="mt-2 space-y-1 font-mono text-[11px] text-ink">
                    {(previewRes.decomposition?.subqueries || []).map((sq, i) => (
                      <li key={i} className="rounded bg-surface px-2 py-1 border border-line">
                        S{i + 1}: {sq}
                      </li>
                    ))}
                  </ul>
                </div>

                <div className="rounded-lg border border-line bg-elevated p-3.5 text-xs">
                  <div className="flex items-center justify-between">
                    <span className="font-mono text-[10px] uppercase tracking-wider text-muted">
                      <Scissors className="mr-1 inline h-3 w-3" /> Extractive Compression &amp; Latency
                    </span>
                    <Badge tone="emerald">
                      {previewRes.compression?.compression_applied
                        ? `-${previewRes.compression.reduction_percent}% chars`
                        : "Uncompressed"}
                    </Badge>
                  </div>
                  <div className="mt-2 flex flex-wrap gap-2 font-mono text-[11px] text-muted">
                    {Object.entries(previewRes.latency_breakdown_ms || {}).map(([k, v]) => (
                      <span key={k} className="rounded bg-surface px-2 py-0.5 border border-line">
                        {k}: <strong className="text-ink">{v} ms</strong>
                      </span>
                    ))}
                  </div>
                </div>
              </div>

              <div className="overflow-x-auto rounded-lg border border-line">
                <table className="w-full text-left text-xs">
                  <thead className="bg-elevated font-mono text-[10px] uppercase text-muted">
                    <tr>
                      <th className="px-3 py-2">Final Rank</th>
                      <th className="px-3 py-2">Policy &amp; Section</th>
                      <th className="px-3 py-2">Dense Cos / Rank</th>
                      <th className="px-3 py-2">Sparse BM25 / Rank</th>
                      <th className="px-3 py-2">RRF Score</th>
                      <th className="px-3 py-2">Reranker Score</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-line">
                    {(previewRes.raw_candidates || []).map((c, idx) => (
                      <tr key={c.chunk_id} className="hover:bg-elevated/60">
                        <td className="px-3 py-2 font-mono font-bold text-ink">#{idx + 1}</td>
                        <td className="px-3 py-2">
                          <div className="font-semibold text-ink">{c.policy_id} — {c.section_heading}</div>
                          <div className="mt-0.5 line-clamp-2 text-[11px] text-muted">{c.chunk_text}</div>
                        </td>
                        <td className="px-3 py-2 font-mono text-[11px]">
                          {c.cosine_similarity != null ? Number(c.cosine_similarity).toFixed(3) : "—"} (r{c.dense_rank ?? "—"})
                        </td>
                        <td className="px-3 py-2 font-mono text-[11px]">
                          {c.bm25_score != null ? Number(c.bm25_score).toFixed(2) : "—"} (r{c.sparse_rank ?? "—"})
                        </td>
                        <td className="px-3 py-2 font-mono text-[11px]">
                          {c.rrf_score != null ? Number(c.rrf_score).toFixed(4) : "—"}
                        </td>
                        <td className="px-3 py-2 font-mono text-[11px] font-semibold text-pine dark:text-[#C6F432]">
                          {c.reranker_score != null ? Number(c.reranker_score).toFixed(3) : "—"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* 4-Way Compare Grid */}
          {compareRes && (
            <div className="grid gap-4 border-t border-line pt-4 md:grid-cols-2">
              {Object.entries(compareRes.comparisons || {}).map(([modeKey, modeData]) => (
                <div key={modeKey} className="rounded-lg border border-line bg-elevated p-3.5 text-xs">
                  <div className="flex items-center justify-between">
                    <span className="font-mono font-bold uppercase text-ink">{modeKey}</span>
                    <span className="font-mono text-[11px] text-muted">
                      {modeData?.latency_breakdown_ms?.end_to_end_ms} ms
                    </span>
                  </div>
                  <div className="mt-2 space-y-1.5">
                    {(modeData?.results || []).map((r, i) => (
                      <div key={r.chunk_id} className="rounded border border-line bg-surface px-2.5 py-1.5">
                        <div className="flex items-center justify-between font-mono text-[10.5px]">
                          <span className="font-semibold text-ink">
                            #{i + 1} {r.policy_id} • {r.section_heading}
                          </span>
                          <span className="text-muted">
                            {r.reranker_score != null
                              ? `ce=${Number(r.reranker_score).toFixed(2)}`
                              : r.rrf_score != null
                              ? `rrf=${Number(r.rrf_score).toFixed(4)}`
                              : r.bm25_score != null
                              ? `bm25=${Number(r.bm25_score).toFixed(2)}`
                              : `cos=${Number(r.cosine_similarity).toFixed(3)}`}
                          </span>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </Card>

      {/* Isolated HNSW Benchmark & Cache Controls */}
      <div className="grid gap-5 lg:grid-cols-2">
        <Card>
          <CardHeader
            eyebrow="Vector Index Scaling Lab"
            title="Isolated ChromaDB HNSW Tuning (m / ef_search)"
            subtitle="Executes on isolated temporary Chroma collections without touching live Nexora vectors."
          />
          <div className="space-y-3 p-5 text-xs">
            <div className="flex flex-wrap gap-2">
              <button
                type="button"
                disabled={!!busyMode}
                onClick={() => handleRunHNSW(1000)}
                className="inline-flex items-center gap-1.5 rounded-[7px] bg-[#141714] px-3 py-1.5 font-display text-xs font-semibold text-[#C6F432] disabled:opacity-50 dark:bg-[#C6F432] dark:text-[#141714]"
              >
                <Play className="h-3 w-3" /> {busyMode === "hnsw_1000" ? "Benchmarking 1k..." : "Run 1,000 Vector HNSW"}
              </button>
              <button
                type="button"
                disabled={!!busyMode}
                onClick={() => handleRunHNSW(5000)}
                className="inline-flex items-center gap-1.5 rounded-[7px] border border-line bg-elevated px-3 py-1.5 font-display text-xs font-semibold text-ink disabled:opacity-50"
              >
                <Play className="h-3 w-3" /> {busyMode === "hnsw_5000" ? "Benchmarking 5k..." : "Run 5,000 Vector HNSW"}
              </button>
            </div>
            {hnswRes && (
              <div className="overflow-x-auto rounded-lg border border-line">
                <table className="w-full text-left text-[11px] font-mono">
                  <thead className="bg-elevated text-muted">
                    <tr>
                      <th className="px-2.5 py-1.5">Preset</th>
                      <th className="px-2.5 py-1.5">Recall@5</th>
                      <th className="px-2.5 py-1.5">Median ms</th>
                      <th className="px-2.5 py-1.5">Exact ms</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-line">
                    {(hnswRes.matching_rows || []).map((row, idx) => (
                      <tr key={idx}>
                        <td className="px-2.5 py-1.5 font-semibold text-ink">{row.preset}</td>
                        <td className="px-2.5 py-1.5">{(row.recall_at_k * 100).toFixed(1)}%</td>
                        <td className="px-2.5 py-1.5">{row.query_latency_median_ms}</td>
                        <td className="px-2.5 py-1.5">{row.exact_numpy_median_ms}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </Card>

        <Card>
          <CardHeader
            eyebrow="Thread-Safe LRU + TTL Retrieval Caches"
            title="Corpus-Fingerprint Auto-Invalidated Caches"
            subtitle="Caches query vectors, dense, sparse, hybrid, and reranker scores safely (never final answers or cross-tenant state)."
            action={
              <div className="flex gap-2">
                <button
                  type="button"
                  onClick={loadStatusAndCache}
                  className="inline-flex items-center gap-1 rounded border border-line px-2 py-1 font-mono text-[10.5px] text-muted hover:text-ink"
                >
                  <RefreshCw className="h-3 w-3" /> Refresh
                </button>
                <button
                  type="button"
                  onClick={handleClearCaches}
                  className="inline-flex items-center gap-1 rounded border border-rose-500/30 bg-rose-500/10 px-2 py-1 font-mono text-[10.5px] text-rose-600 dark:text-rose-300"
                >
                  <Trash2 className="h-3 w-3" /> Clear
                </button>
              </div>
            }
          />
          <div className="p-5">
            <div className="grid gap-2 sm:grid-cols-2 text-[11px] font-mono">
              {Object.entries(caches).map(([name, info]) => (
                <div key={name} className="rounded border border-line bg-elevated px-3 py-2">
                  <div className="font-semibold text-ink">{name}</div>
                  <div className="mt-1 text-muted">
                    entries={info.entries}/{info.max_entries} • hits={info.hits} • misses={info.misses} • inv={info.invalidations}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </Card>
      </div>
    </div>
  );
}

