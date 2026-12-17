import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  ChevronDown,
  ChevronUp,
  Clock,
  ExternalLink,
  Filter,
  History,
  Search,
  SlidersHorizontal,
  Trash2,
} from "lucide-react";
import { runSemanticSearch } from "../api/client";
import { Badge } from "../components/ui/Badge";
import { EmptyState, ErrorBanner, LoadingSpinner } from "../components/ui/StateViews";

const HISTORY_KEY = "nexora_semantic_search_history_v1";

const EXAMPLE_QUESTIONS = [
  "How many Paid Time Off (PTO) days do full-time Nexora Technologies employees receive per calendar year?",
  "Are employees allowed to accept gift cards from a vendor if the value is under $75?",
  "What are the hotel lodging limits and flight class rules for business travel?",
  "Within how many hours must a suspected phishing attempt or lost laptop be reported?",
  "Does Nexora Technologies offer paid pet bereavement leave if an employee's dog passes away?",
  "How much advance notice do I need to give before taking leave?",
];

export function SemanticSearchPage({
  policiesData,
  initialQuery = "",
  onClearInitialQuery,
  onOpenDocumentById,
}) {
  const [query, setQuery] = useState(
    initialQuery ||
      "What is the home office equipment stipend and what happens if an employee leaves early?"
  );
  const [topK, setTopK] = useState(5);
  const [categoryFilter, setCategoryFilter] = useState("");
  const [policyFilter, setPolicyFilter] = useState("");
  const [threshold, setThreshold] = useState("");
  const [devicePref, setDevicePref] = useState("auto");
  const [showFilters, setShowFilters] = useState(false);

  const [resultData, setResultData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [expandedMeta, setExpandedMeta] = useState({});
  const [history, setHistory] = useState(() => {
    try {
      return JSON.parse(window.localStorage.getItem(HISTORY_KEY) || "[]");
    } catch {
      return [];
    }
  });

  const abortRef = useRef(null);
  const policies = policiesData?.policies || [];

  const categories = useMemo(() => {
    return Array.from(new Set(policies.map((p) => p.category))).sort();
  }, [policies]);

  const executeSearch = async (overrideQuery) => {
    const qText = (overrideQuery ?? query).trim();
    if (!qText) return;

    if (abortRef.current) {
      abortRef.current.abort();
    }
    const ctrl = new AbortController();
    abortRef.current = ctrl;

    setLoading(true);
    setError(null);
    const activeFilters = {};
    if (categoryFilter) activeFilters.category = categoryFilter;
    if (policyFilter) activeFilters.policy_id = policyFilter;

    try {
      const res = await runSemanticSearch(
        {
          query: qText,
          topK,
          filters: Object.keys(activeFilters).length ? activeFilters : null,
          similarityThreshold: threshold !== "" ? Number(threshold) : null,
          devicePreference: devicePref,
        },
        ctrl.signal
      );
      setResultData(res.data);
      setHistory((prev) => {
        const next = [qText, ...prev.filter((item) => item !== qText)].slice(0, 8);
        try {
          window.localStorage.setItem(HISTORY_KEY, JSON.stringify(next));
        } catch {
          // Ignore storage quota errors
        }
        return next;
      });
    } catch (err) {
      if (!err.isCanceled) {
        setError(err.message || "Semantic search failed.");
      }
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (initialQuery && initialQuery.trim()) {
      setQuery(initialQuery);
      executeSearch(initialQuery);
      onClearInitialQuery?.();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [initialQuery]);

  useEffect(() => {
    return () => {
      if (abortRef.current) abortRef.current.abort();
    };
  }, []);

  const toggleExpand = (chunkId) => {
    setExpandedMeta((prev) => ({ ...prev, [chunkId]: !prev[chunkId] }));
  };

  return (
    <div className="space-y-6 animate-enter-up">
      {/* Editorial Header */}
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-line pb-5">
        <div>
          <span className="font-mono text-[11px] uppercase tracking-[0.14em] text-pine dark:text-[#C6F432]">
            ChromaDB Cosine Index • MiniLM Query Encoder
          </span>
          <h2 className="mt-1 font-display text-2xl font-bold text-ink sm:text-3xl">
            Semantic Policy Search
          </h2>
          <p className="mt-1 max-w-2xl text-xs leading-relaxed text-muted">
            Retrieves matching policy source passages ranked by cosine similarity.
            Evidence only — no LLM answer synthesis is active in Phase 5.
          </p>
        </div>
        <button
          type="button"
          onClick={() => setShowFilters((v) => !v)}
          className="inline-flex items-center gap-1.5 rounded-[7px] border border-line bg-surface px-3 py-1.5 text-xs font-medium text-ink transition hover:border-muted"
        >
          <SlidersHorizontal className="h-3.5 w-3.5" />
          Search Controls ({topK} Top-K)
        </button>
      </div>

      {/* Primary Search Box */}
      <form
        onSubmit={(e) => {
          e.preventDefault();
          executeSearch();
        }}
        className="nx-card p-3 sm:p-4"
      >
        <div className="flex flex-col gap-3 sm:flex-row sm:items-center">
          <div className="relative flex-1">
            <Search className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-muted" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Ask a specific Nexora Technologies policy question..."
              aria-label="Semantic search query input"
              className="w-full rounded-[8px] border border-line bg-elevated py-2.5 pl-10 pr-4 text-sm text-ink placeholder:text-muted focus:border-pine dark:focus:border-[#C6F432]"
            />
          </div>
          <button
            type="submit"
            disabled={loading || !query.trim()}
            className="inline-flex items-center justify-center gap-2 rounded-[8px] bg-[#141714] px-5 py-2.5 font-display text-xs font-semibold text-[#C6F432] transition hover:opacity-90 disabled:opacity-50 dark:bg-[#C6F432] dark:text-[#141714]"
          >
            {loading ? "Searching..." : "Retrieve Passages"}
          </button>
        </div>

        {showFilters && (
          <div className="mt-4 grid gap-3 border-t border-line pt-4 sm:grid-cols-2 lg:grid-cols-4">
            <label className="text-xs">
              <span className="font-mono text-[10.5px] uppercase tracking-wider text-muted">
                Top-K Results ({topK})
              </span>
              <input
                type="range"
                min={1}
                max={20}
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value))}
                className="mt-2 block w-full accent-[#244C3A] dark:accent-[#C6F432]"
              />
            </label>

            <label className="text-xs">
              <span className="font-mono text-[10.5px] uppercase tracking-wider text-muted">
                Policy Category Filter
              </span>
              <select
                value={categoryFilter}
                onChange={(e) => setCategoryFilter(e.target.value)}
                className="mt-1.5 w-full rounded-[7px] border border-line bg-elevated px-2.5 py-1.5 text-xs text-ink"
              >
                <option value="">All Categories</option>
                {categories.map((c) => (
                  <option key={c} value={c}>
                    {c}
                  </option>
                ))}
              </select>
            </label>

            <label className="text-xs">
              <span className="font-mono text-[10.5px] uppercase tracking-wider text-muted">
                Specific Policy Filter
              </span>
              <select
                value={policyFilter}
                onChange={(e) => setPolicyFilter(e.target.value)}
                className="mt-1.5 w-full rounded-[7px] border border-line bg-elevated px-2.5 py-1.5 text-xs text-ink"
              >
                <option value="">All Policies (8)</option>
                {policies.map((p) => (
                  <option key={p.policy_id} value={p.policy_id}>
                    {p.policy_id} — {p.title}
                  </option>
                ))}
              </select>
            </label>

            <label className="text-xs">
              <span className="font-mono text-[10.5px] uppercase tracking-wider text-muted">
                Min Cosine Similarity (Optional)
              </span>
              <div className="mt-1.5 flex gap-2">
                <input
                  type="number"
                  step="0.05"
                  min="-1"
                  max="1"
                  placeholder="None"
                  value={threshold}
                  onChange={(e) => setThreshold(e.target.value)}
                  className="w-full rounded-[7px] border border-line bg-elevated px-2.5 py-1.5 font-mono text-xs text-ink"
                />
                <select
                  value={devicePref}
                  onChange={(e) => setDevicePref(e.target.value)}
                  aria-label="Execution device preference"
                  className="rounded-[7px] border border-line bg-elevated px-2 py-1.5 font-mono text-xs text-ink"
                >
                  <option value="auto">auto</option>
                  <option value="cuda">cuda</option>
                  <option value="cpu">cpu</option>
                </select>
              </div>
            </label>
          </div>
        )}

        {/* Quick Dataset Suggestions & Recent History */}
        <div className="mt-3.5 flex flex-wrap items-center gap-1.5 border-t border-line pt-3">
          <span className="font-mono text-[10px] uppercase tracking-wider text-muted">
            Dataset Prompts:
          </span>
          {EXAMPLE_QUESTIONS.slice(0, 4).map((q) => (
            <button
              key={q}
              type="button"
              onClick={() => {
                setQuery(q);
                executeSearch(q);
              }}
              className="rounded border border-line bg-elevated px-2 py-0.5 text-[11px] text-muted transition hover:border-pine hover:text-ink dark:hover:border-[#C6F432]"
            >
              {q.length > 52 ? `${q.slice(0, 52)}...` : q}
            </button>
          ))}
        </div>
      </form>

      {/* Main Split: Ranked Results + Local Search History */}
      <div className="grid gap-6 lg:grid-cols-12">
        <div className="space-y-4 lg:col-span-9">
          {error && <ErrorBanner message={error} onRetry={() => executeSearch()} />}
          {loading && (
            <LoadingSpinner label="Encoding query via MiniLM and querying ChromaDB cosine index..." />
          )}

          {!loading && !error && resultData && (
            <>
              {/* Latency & Caveat Telemetry Bar */}
              <div className="nx-surface-elevated flex flex-wrap items-center justify-between gap-3 px-4 py-2.5 text-xs">
                <div className="flex flex-wrap items-center gap-3 font-mono text-[11px]">
                  <span className="font-semibold text-ink">
                    {resultData.result_count} passages returned
                  </span>
                  <span className="text-muted">•</span>
                  <span className="text-muted">
                    E2E:{" "}
                    <strong className="text-ink">
                      {resultData.end_to_end_latency_ms} ms
                    </strong>
                  </span>
                  <span className="text-muted">
                    Embed:{" "}
                    <strong className="text-ink">
                      {resultData.query_embedding_latency_ms} ms
                    </strong>{" "}
                    ({resultData.device_used.toUpperCase()})
                  </span>
                  <span className="text-muted">
                    Chroma Search:{" "}
                    <strong className="text-ink">
                      {resultData.vector_search_latency_ms} ms
                    </strong>
                  </span>
                </div>
                <Badge tone="neutral">{resultData.query_token_count} query tokens</Badge>
              </div>

              <div className="flex items-start gap-2 rounded-[8px] border border-amber-600/25 bg-amber-500/10 px-4 py-2.5 text-[11.5px] text-amber-900 dark:text-amber-200">
                <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                <span>{resultData.evidence_only_notice}</span>
              </div>

              {resultData.results.length === 0 ? (
                <EmptyState
                  icon={Filter}
                  title="No Passages Matched Criteria"
                  description="ChromaDB returned zero chunks meeting your current metadata filter or cosine similarity threshold. Lower the threshold or broaden filters to inspect nearest passages."
                />
              ) : (
                <div className="divide-y divide-line overflow-hidden rounded-[10px] border border-line bg-surface">
                  {resultData.results.map((item) => {
                    const isOpen = !!expandedMeta[item.chunk_id];
                    return (
                      <article
                        key={item.embedding_id}
                        className="p-5 transition-colors hover:bg-elevated/60"
                      >
                        <div className="flex flex-wrap items-start justify-between gap-4">
                          <div className="min-w-0 flex-1">
                            <div className="flex flex-wrap items-center gap-2">
                              <span className="font-mono text-xs font-bold text-pine dark:text-[#C6F432]">
                                #{String(item.rank).padStart(2, "0")}
                              </span>
                              <Badge tone="pine">
                                {item.policy_id || item.document_id}
                              </Badge>
                              {item.policy_version && (
                                <Badge tone="neutral">{item.policy_version}</Badge>
                              )}
                              {item.category && (
                                <Badge tone="neutral">{item.category}</Badge>
                              )}
                              <Badge tone="neutral">
                                Pages{" "}
                                {item.source_page_numbers?.length
                                  ? item.source_page_numbers.join(", ")
                                  : "N/A"}
                              </Badge>
                            </div>

                            <h3 className="mt-2 font-display text-sm font-semibold text-ink">
                              {item.policy_title || "Policy Document"}{" "}
                              {item.section_heading && (
                                <span className="font-normal text-muted">
                                  — {item.section_heading}
                                </span>
                              )}
                            </h3>
                          </div>

                          {/* Score Metrics */}
                          <div className="shrink-0 text-right">
                            <p className="font-mono text-[10px] uppercase tracking-wider text-muted">
                              Cosine Similarity
                            </p>
                            <p className="font-display text-lg font-bold text-pine dark:text-[#C6F432]">
                              {item.cosine_similarity.toFixed(4)}
                            </p>
                            <p className="font-mono text-[10.5px] text-muted">
                              cos dist {item.cosine_distance.toFixed(4)}
                            </p>
                          </div>
                        </div>

                        {/* Exact Retrieved Source Text */}
                        <div className="mt-3 rounded-[8px] border border-line bg-elevated p-3.5 text-xs leading-relaxed text-ink">
                          <pre className="whitespace-pre-wrap font-sans">
                            {item.chunk_text}
                          </pre>
                        </div>

                        {/* Action Bar */}
                        <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
                          <button
                            type="button"
                            onClick={() => toggleExpand(item.chunk_id)}
                            className="inline-flex items-center gap-1 font-mono text-[11px] text-muted hover:text-ink"
                          >
                            {isOpen ? (
                              <>
                                <ChevronUp className="h-3.5 w-3.5" /> Hide technical metadata
                              </>
                            ) : (
                              <>
                                <ChevronDown className="h-3.5 w-3.5" /> Technical metadata &amp; hashes
                              </>
                            )}
                          </button>

                          {onOpenDocumentById && (
                            <button
                              type="button"
                              onClick={() => onOpenDocumentById(item.document_id)}
                              className="inline-flex items-center gap-1.5 rounded-md border border-line bg-surface px-2.5 py-1 font-mono text-[11px] font-medium text-ink transition hover:border-pine dark:hover:border-[#C6F432]"
                            >
                              <ExternalLink className="h-3 w-3" />
                              Open Source Document
                            </button>
                          )}
                        </div>

                        {isOpen && (
                          <div className="mt-3 grid gap-2 rounded-[8px] border border-line bg-elevated p-3 font-mono text-[11px] text-muted sm:grid-cols-3">
                            <div>
                              <span className="block text-[10px] uppercase">Chunk ID</span>
                              <span className="text-ink">{item.chunk_id}</span>
                            </div>
                            <div>
                              <span className="block text-[10px] uppercase">Embedding ID</span>
                              <span className="text-ink">{item.embedding_id}</span>
                            </div>
                            <div>
                              <span className="block text-[10px] uppercase">SQLite Validated</span>
                              <span className="text-emerald-700 dark:text-emerald-300">
                                {item.validated_against_sqlite ? "True" : "False"} • norm=
                                {item.vector_norm}
                              </span>
                            </div>
                            <div>
                              <span className="block text-[10px] uppercase">Dot / L2 Dist</span>
                              <span className="text-ink">
                                {item.dot_product} / {item.euclidean_distance}
                              </span>
                            </div>
                            <div className="sm:col-span-2">
                              <span className="block text-[10px] uppercase">Content Hash</span>
                              <span className="break-all text-ink">
                                {item.chunk_content_hash}
                              </span>
                            </div>
                          </div>
                        )}
                      </article>
                    );
                  })}
                </div>
              )}
            </>
          )}

          {!loading && !error && !resultData && (
            <EmptyState
              icon={Search}
              title="Ready for Semantic Retrieval"
              description="Submit a policy question or click one of the Nexora benchmark prompts above to query the persistent ChromaDB cosine index."
            />
          )}
        </div>

        {/* Right Column: Local Search History */}
        <aside className="space-y-4 lg:col-span-3">
          <div className="nx-card p-4">
            <div className="flex items-center justify-between border-b border-line pb-2.5">
              <div className="flex items-center gap-1.5 font-display text-xs font-semibold text-ink">
                <History className="h-3.5 w-3.5 text-muted" />
                Recent Searches
              </div>
              {history.length > 0 && (
                <button
                  type="button"
                  onClick={() => {
                    setHistory([]);
                    try {
                      window.localStorage.removeItem(HISTORY_KEY);
                    } catch {
                      // ignore
                    }
                  }}
                  aria-label="Clear search history"
                  className="text-muted hover:text-ink"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              )}
            </div>
            <div className="mt-3 space-y-1.5">
              {history.length === 0 ? (
                <p className="text-xs text-muted">
                  Recent local queries will appear here.
                </p>
              ) : (
                history.map((h) => (
                  <button
                    key={h}
                    type="button"
                    onClick={() => {
                      setQuery(h);
                      executeSearch(h);
                    }}
                    className="flex w-full items-start gap-2 rounded-md border border-transparent px-2 py-1.5 text-left text-xs text-muted transition hover:border-line hover:bg-elevated hover:text-ink"
                  >
                    <Clock className="mt-0.5 h-3 w-3 shrink-0" />
                    <span className="line-clamp-2">{h}</span>
                  </button>
                ))
              )}
            </div>
          </div>
        </aside>
      </div>
    </div>
  );
}

