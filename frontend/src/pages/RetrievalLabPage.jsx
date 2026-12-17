import React, { useCallback, useEffect, useState } from "react";
import {
  Database,
  FlaskConical,
  GitCompare,
  Play,
  RefreshCw,
  RotateCcw,
} from "lucide-react";
import {
  compareRetrievalMethods,
  fetchIndexStats,
  rebuildVectorIndex,
  syncVectorIndex,
} from "../api/client";
import { AdvancedRetrievalLabPanel } from "../components/rag/AdvancedRetrievalLabPanel";
import { RAGStudioPanel } from "../components/rag/RAGStudioPanel";
import { Badge } from "../components/ui/Badge";
import { Card, CardHeader } from "../components/ui/Card";
import { ErrorBanner, LoadingSpinner } from "../components/ui/StateViews";

export function RetrievalLabPage({ policiesData, onIndexUpdated }) {
  const [labTab, setLabTab] = useState("rag_studio");
  const [query, setQuery] = useState(
    "Can an employee book Premium Economy for an international work flight?"
  );
  const [topK, setTopK] = useState(5);
  const [policyFilter, setPolicyFilter] = useState("");
  const [threshold, setThreshold] = useState("");

  const [compareData, setCompareData] = useState(null);
  const [comparing, setComparing] = useState(false);
  const [indexStats, setIndexStats] = useState(null);
  const [statsLoading, setStatsLoading] = useState(true);
  const [syncBusy, setSyncBusy] = useState(false);
  const [syncMessage, setSyncMessage] = useState(null);
  const [error, setError] = useState(null);

  const policies = policiesData?.policies || [];

  const loadStats = useCallback(async () => {
    setStatsLoading(true);
    try {
      const res = await fetchIndexStats();
      setIndexStats(res.data);
    } catch (err) {
      setError(err.message);
    } finally {
      setStatsLoading(false);
    }
  }, []);

  useEffect(() => {
    loadStats();
  }, [loadStats]);

  const handleCompare = async (e) => {
    e?.preventDefault();
    if (!query.trim()) return;
    setComparing(true);
    setError(null);
    const filters = policyFilter ? { policy_id: policyFilter } : null;
    try {
      const res = await compareRetrievalMethods({
        query,
        topK,
        filters,
        similarityThreshold: threshold !== "" ? Number(threshold) : null,
      });
      setCompareData(res.data);
    } catch (err) {
      setError(err.message);
    } finally {
      setComparing(false);
    }
  };

  const handleSync = async () => {
    setSyncBusy(true);
    setSyncMessage(null);
    setError(null);
    try {
      const res = await syncVectorIndex(null, "lab_manual_sync");
      setSyncMessage(
        `Sync ${res.data.job_id}: ${res.data.upserted_count} upserted, ${res.data.deleted_count} deleted, ${res.data.skipped_count} skipped in ${res.data.sync_latency_ms} ms.`
      );
      await loadStats();
      onIndexUpdated?.();
    } catch (err) {
      setError(err.message);
    } finally {
      setSyncBusy(false);
    }
  };

  const handleRebuild = async () => {
    setSyncBusy(true);
    setSyncMessage(null);
    setError(null);
    try {
      const res = await rebuildVectorIndex();
      setSyncMessage(
        `Rebuild ${res.data.job_id}: ${res.data.chroma_vector_count} vectors freshly indexed in ${res.data.rebuild_total_latency_ms} ms.`
      );
      await loadStats();
      onIndexUpdated?.();
    } catch (err) {
      setError(err.message);
    } finally {
      setSyncBusy(false);
    }
  };

  return (
    <div className="space-y-6 animate-enter-up">
      <div className="flex flex-wrap gap-2 border-b border-line pb-3">
        <button
          type="button"
          onClick={() => setLabTab("advanced_rag")}
          className={`rounded-[7px] px-3.5 py-1.5 font-display text-xs font-semibold transition ${
            labTab === "advanced_rag"
              ? "bg-[#141714] text-[#C6F432] dark:bg-[#C6F432] dark:text-[#141714]"
              : "border border-line bg-surface text-muted hover:text-ink"
          }`}
        >
          Phase 8 • Hybrid, Rerank &amp; HNSW Lab
        </button>
        <button
          type="button"
          onClick={() => setLabTab("rag_studio")}
          className={`rounded-[7px] px-3.5 py-1.5 font-display text-xs font-semibold transition ${
            labTab === "rag_studio"
              ? "bg-[#141714] text-[#C6F432] dark:bg-[#C6F432] dark:text-[#141714]"
              : "border border-line bg-surface text-muted hover:text-ink"
          }`}
        >
          Phase 7 • RAG Studio Inspector
        </button>
        <button
          type="button"
          onClick={() => setLabTab("chroma_exact")}
          className={`rounded-[7px] px-3.5 py-1.5 font-display text-xs font-semibold transition ${
            labTab === "chroma_exact"
              ? "bg-[#141714] text-[#C6F432] dark:bg-[#C6F432] dark:text-[#141714]"
              : "border border-line bg-surface text-muted hover:text-ink"
          }`}
        >
          Phase 5 • Chroma vs. Exact NumPy Lab
        </button>
      </div>

      {labTab === "advanced_rag" ? (
        <AdvancedRetrievalLabPanel policiesData={policiesData} />
      ) : labTab === "rag_studio" ? (
        <RAGStudioPanel policiesData={policiesData} />
      ) : (
        <>
      {error && <ErrorBanner message={error} onRetry={loadStats} />}

      {/* Side-by-Side Comparison Query Form */}
      <Card>
        <CardHeader
          eyebrow="Correctness & Approximation Lab"
          title="ChromaDB HNSW vs. Brute-Force Exact NumPy Comparison"
          subtitle="Runs the exact same normalized 384-d query vector through ChromaDB's HNSW index and a linear NumPy cosine scan"
          action={<Badge tone="pine">Live Parity Check</Badge>}
        />
        <form onSubmit={handleCompare} className="space-y-4 p-5">
          <div className="grid gap-3 sm:grid-cols-12">
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              aria-label="Retrieval lab comparison query"
              className="sm:col-span-6 rounded-[7px] border border-line bg-elevated px-3.5 py-2 text-xs text-ink"
            />
            <select
              value={policyFilter}
              onChange={(e) => setPolicyFilter(e.target.value)}
              aria-label="Filter by Policy ID"
              className="sm:col-span-3 rounded-[7px] border border-line bg-elevated px-2.5 py-2 text-xs text-ink"
            >
              <option value="">All Policies</option>
              {policies.map((p) => (
                <option key={p.policy_id} value={p.policy_id}>
                  {p.policy_id}
                </option>
              ))}
            </select>
            <input
              type="number"
              step="0.05"
              min="-1"
              max="1"
              placeholder="Threshold"
              value={threshold}
              onChange={(e) => setThreshold(e.target.value)}
              className="sm:col-span-1 rounded-[7px] border border-line bg-elevated px-2.5 py-2 font-mono text-xs text-ink"
            />
            <button
              type="submit"
              disabled={comparing || !query.trim()}
              className="sm:col-span-2 inline-flex items-center justify-center gap-1.5 rounded-[7px] bg-[#141714] px-3 py-2 font-display text-xs font-semibold text-[#C6F432] disabled:opacity-50 dark:bg-[#C6F432] dark:text-[#141714]"
            >
              <Play className="h-3.5 w-3.5" />
              {comparing ? "Running..." : "Compare"}
            </button>
          </div>

          <div className="flex flex-wrap items-center gap-4 text-xs text-muted">
            <label className="flex items-center gap-2">
              <span className="font-mono">Top-K = {topK}</span>
              <input
                type="range"
                min={1}
                max={20}
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value))}
                className="accent-[#244C3A] dark:accent-[#C6F432]"
              />
            </label>
            <span className="font-mono text-[11px]">
              cos_sim = 1 - cosine_distance • Linear scan scans 100% of active SQLite matrix
            </span>
          </div>

          {comparing && <LoadingSpinner label="Comparing ChromaDB HNSW vs. Exact NumPy..." />}

          {!comparing && compareData && (
            <div className="space-y-4 border-t border-line pt-4">
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-line bg-elevated p-3 text-xs">
                <div className="flex flex-wrap items-center gap-3 font-mono">
                  <Badge tone="emerald">
                    <GitCompare className="h-3 w-3" />
                    Top-K Agreement: {(compareData.agreement.topk_recall_agreement * 100).toFixed(0)}%
                  </Badge>
                  <span>
                    Rank order exact match:{" "}
                    <strong>
                      {compareData.agreement.exact_rank_order_match ? "Yes" : "No"}
                    </strong>
                  </span>
                  <span>
                    Max score diff:{" "}
                    <strong>{compareData.agreement.max_similarity_diff}</strong>
                  </span>
                </div>
                <span className="font-mono text-[11px] text-muted">
                  Chroma {compareData.chroma.vector_search_latency_ms} ms vs NumPy{" "}
                  {compareData.exact_numpy.vector_search_latency_ms} ms
                </span>
              </div>

              <div className="grid gap-4 lg:grid-cols-2">
                {[
                  { title: "ChromaDB Cosine HNSW", payload: compareData.chroma },
                  { title: "Exact Brute-Force NumPy", payload: compareData.exact_numpy },
                ].map((side) => (
                  <div
                    key={side.title}
                    className="rounded-lg border border-line bg-elevated p-4"
                  >
                    <div className="mb-3 flex items-center justify-between border-b border-line pb-2">
                      <h4 className="font-display text-xs font-semibold text-ink">
                        {side.title}
                      </h4>
                      <span className="font-mono text-[11px] text-muted">
                        {side.payload.vector_search_latency_ms} ms search
                      </span>
                    </div>
                    <div className="space-y-2.5">
                      {side.payload.results.map((r) => {
                        const pct = Math.max(0, Math.min(100, Math.round(r.cosine_similarity * 100)));
                        return (
                          <div
                            key={r.chunk_id}
                            className="rounded border border-line bg-surface p-2.5 text-xs"
                          >
                            <div className="flex items-center justify-between gap-2 font-mono text-[11px]">
                              <span className="font-semibold text-pine dark:text-[#C6F432]">
                                #{r.rank} {r.policy_id}
                              </span>
                              <span className="text-ink">
                                sim={r.cosine_similarity.toFixed(4)}
                              </span>
                            </div>
                            <p className="mt-1 truncate text-[11px] text-muted">
                              {r.section_heading} ({r.chunk_id})
                            </p>
                            <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-line">
                              <div
                                className="h-full bg-pine dark:bg-[#C6F432]"
                                style={{ width: `${pct}%` }}
                              />
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </form>
      </Card>

      {/* Bottom Grid: Index Diagnostics + Conceptual HNSW Graph */}
      <div className="grid gap-6 lg:grid-cols-12">
        <Card className="lg:col-span-6">
          <CardHeader
            eyebrow="SQLite ↔ ChromaDB Outbox"
            title="Vector Index Diagnostics &amp; Synchronization"
            action={
              <div className="flex gap-2">
                <button
                  type="button"
                  onClick={handleSync}
                  disabled={syncBusy}
                  className="inline-flex items-center gap-1.5 rounded-md border border-line bg-elevated px-3 py-1.5 text-xs font-medium text-ink hover:border-muted disabled:opacity-50"
                >
                  <RefreshCw className={`h-3.5 w-3.5 ${syncBusy ? "animate-spin" : ""}`} />
                  Sync
                </button>
                <button
                  type="button"
                  onClick={handleRebuild}
                  disabled={syncBusy}
                  className="inline-flex items-center gap-1.5 rounded-md border border-line bg-elevated px-3 py-1.5 text-xs font-medium text-ink hover:border-muted disabled:opacity-50"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                  Rebuild
                </button>
              </div>
            }
          />
          <div className="space-y-4 p-5 text-xs">
            {syncMessage && (
              <div className="rounded-md border border-emerald-600/30 bg-emerald-500/10 px-3 py-2 font-mono text-[11px] text-emerald-800 dark:text-emerald-200">
                {syncMessage}
              </div>
            )}
            {statsLoading && <LoadingSpinner label="Inspecting ChromaDB index..." />}
            {!statsLoading && indexStats && (
              <>
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                  <div className="rounded border border-line bg-elevated p-3">
                    <span className="text-[10.5px] text-muted">Chroma Vectors</span>
                    <p className="mt-1 font-mono text-base font-semibold text-ink">
                      {indexStats.chroma_indexed_vectors}
                    </p>
                  </div>
                  <div className="rounded border border-line bg-elevated p-3">
                    <span className="text-[10.5px] text-muted">SQLite Active</span>
                    <p className="mt-1 font-mono text-base font-semibold text-ink">
                      {indexStats.sqlite_active_embeddings}
                    </p>
                  </div>
                  <div className="rounded border border-line bg-elevated p-3">
                    <span className="text-[10.5px] text-muted">Index Bytes</span>
                    <p className="mt-1 font-mono text-base font-semibold text-ink">
                      {(indexStats.index_storage_bytes / 1024).toFixed(1)} KB
                    </p>
                  </div>
                  <div className="rounded border border-line bg-elevated p-3">
                    <span className="text-[10.5px] text-muted">Roundtrip Parity</span>
                    <p className="mt-1 font-mono text-xs font-semibold text-emerald-700 dark:text-emerald-300">
                      {indexStats.roundtrip_verification?.consistent ? "EXACT" : "CHECK"}
                    </p>
                  </div>
                </div>

                <div className="rounded-lg border border-line bg-elevated p-3.5 font-mono text-[11px] space-y-1.5">
                  <p className="font-semibold text-ink">
                    Inspected HNSW Configuration (chromadb {indexStats.chromadb_version})
                  </p>
                  <p className="text-muted">
                    space: <span className="text-ink">{indexStats.distance_space}</span> •
                    ef_construction:{" "}
                    <span className="text-ink">
                      {indexStats.hnsw_configuration?.ef_construction ?? "—"}
                    </span>{" "}
                    • ef_search:{" "}
                    <span className="text-ink">
                      {indexStats.hnsw_configuration?.ef_search ?? "—"}
                    </span>{" "}
                    • max_neighbors:{" "}
                    <span className="text-ink">
                      {indexStats.hnsw_configuration?.max_neighbors ?? "—"}
                    </span>
                  </p>
                </div>

                <div>
                  <p className="mb-2 font-mono text-[10.5px] uppercase tracking-wider text-muted">
                    Recent Outbox Sync Jobs
                  </p>
                  <div className="max-h-40 overflow-y-auto rounded-lg border border-line divide-y divide-line">
                    {(indexStats.recent_sync_jobs || []).slice(0, 5).map((j) => (
                      <div
                        key={j.job_id}
                        className="flex items-center justify-between px-3 py-2 font-mono text-[11px]"
                      >
                        <span className="text-ink">
                          {j.job_id} ({j.job_type})
                        </span>
                        <span className="text-muted">
                          +{j.upserted_count} / -{j.deleted_count} • {j.status}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              </>
            )}
          </div>
        </Card>

        {/* Conceptual HNSW Educational Visualization */}
        <Card className="lg:col-span-6">
          <CardHeader
            eyebrow="Educational Architecture Diagram"
            title="Conceptual HNSW Graph Traversal"
            subtitle="Conceptual illustration only — actual internal C++ graph links are encapsulated by Chroma/hnswlib"
            action={<Badge tone="neutral">Conceptual Only</Badge>}
          />
          <div className="space-y-4 p-5 text-xs">
            <svg
              viewBox="0 0 460 220"
              className="w-full rounded-lg border border-line bg-elevated"
              role="img"
              aria-label="Conceptual three-layer HNSW graph diagram"
            >
              {/* Layer labels */}
              <text x="14" y="34" fontSize="10" fill="currentColor" opacity="0.6">
                Layer 2 (Coarse)
              </text>
              <text x="14" y="106" fontSize="10" fill="currentColor" opacity="0.6">
                Layer 1 (Medium)
              </text>
              <text x="14" y="178" fontSize="10" fill="currentColor" opacity="0.6">
                Layer 0 (All Vectors)
              </text>

              {/* Layer planes */}
              <line x1="115" y1="30" x2="435" y2="30" stroke="currentColor" strokeOpacity="0.2" strokeDasharray="3 3" />
              <line x1="115" y1="102" x2="435" y2="102" stroke="currentColor" strokeOpacity="0.2" strokeDasharray="3 3" />
              <line x1="115" y1="174" x2="435" y2="174" stroke="currentColor" strokeOpacity="0.2" />

              {/* Hops */}
              <line x1="150" y1="30" x2="310" y2="30" stroke="#C6F432" strokeWidth="2" />
              <line x1="310" y1="30" x2="310" y2="102" stroke="#C6F432" strokeWidth="1.5" strokeDasharray="4 2" />
              <line x1="310" y1="102" x2="365" y2="102" stroke="#C6F432" strokeWidth="2" />
              <line x1="365" y1="102" x2="365" y2="174" stroke="#C6F432" strokeWidth="1.5" strokeDasharray="4 2" />
              <line x1="365" y1="174" x2="405" y2="174" stroke="#C6F432" strokeWidth="2" />

              {/* Nodes */}
              <circle cx="150" cy="30" r="6" fill="#244C3A" />
              <circle cx="310" cy="30" r="6" fill="#C6F432" />
              {[150, 230, 310, 365].map((x) => (
                <circle key={`l1-${x}`} cx={x} cy="102" r="5" fill={x >= 310 ? "#C6F432" : "#777D75"} />
              ))}
              {[135, 180, 225, 270, 315, 365, 405, 430].map((x) => (
                <circle
                  key={`l0-${x}`}
                  cx={x}
                  cy="174"
                  r={x === 405 ? "7" : "4.5"}
                  fill={x === 405 ? "#C6F432" : x === 365 ? "#4EA17E" : "#777D75"}
                />
              ))}
              <text x="132" y="18" fontSize="9.5" fill="currentColor">Entry Point</text>
              <text x="380" y="198" fontSize="9.5" fill="currentColor">Top-K Neighbor</text>
            </svg>

            <div className="space-y-2 leading-relaxed text-muted">
              <p>
                <strong className="text-ink">Hierarchical Navigable Small World (HNSW)</strong>{" "}
                builds sparse long-range highway layers above a dense base layer (`O(log N)` traversal instead of `O(N)` brute-force scan).
              </p>
              <p>
                For only <strong>54</strong> vectors, in-memory NumPy matrix multiplication is often just as fast as HNSW because graph overhead dominates tiny arrays — HNSW matters when scaling to 100k+ vectors.
              </p>
            </div>
          </div>
        </Card>
      </div>
        </>
      )}
    </div>
  );
}

