import React, { useEffect, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Clock,
  Columns2,
  Cpu,
  Database,
  FileSearch,
  FileText,
  Layers,
  RefreshCw,
  Scissors,
  X,
} from "lucide-react";
import {
  fetchDocumentChunks,
  fetchDocumentEmbeddings,
  fetchIndexStats,
  regenerateDocumentChunks,
  regenerateDocumentEmbeddings,
  syncVectorIndex,
} from "../../api/client";
import { Badge } from "../ui/Badge";
import { ErrorBanner, LoadingSpinner } from "../ui/StateViews";

export function DocumentInspectorModal({
  documentRecord,
  previewData,
  loading,
  error,
  onClose,
  onRetry,
}) {
  const [activeTab, setActiveTab] = useState("cleaned");
  const [selectedUnitIdx, setSelectedUnitIdx] = useState(0);

  // Phase 3 Chunks tab state
  const [docChunksData, setDocChunksData] = useState(null);
  const [chunksLoading, setChunksLoading] = useState(false);
  const [chunksError, setChunksError] = useState(null);
  const [selectedChunkIdx, setSelectedChunkIdx] = useState(0);
  const [regenStrategy, setRegenStrategy] = useState("structure_aware");
  const [regenerating, setRegenerating] = useState(false);

  // Phase 4 Embeddings tab state
  const [docEmbeddingsData, setDocEmbeddingsData] = useState(null);
  const [embLoading, setEmbLoading] = useState(false);
  const [embError, setEmbError] = useState(null);
  const [selectedEmbIdx, setSelectedEmbIdx] = useState(0);
  const [regenEmbDevice, setRegenEmbDevice] = useState("auto");
  const [regeneratingEmb, setRegeneratingEmb] = useState(false);

  // Phase 5 Index Status tab state
  const [indexStatsData, setIndexStatsData] = useState(null);
  const [indexLoading, setIndexLoading] = useState(false);
  const [syncingIndex, setSyncingIndex] = useState(false);

  const docId = documentRecord?.document_id;

  const loadIndexStats = async () => {
    setIndexLoading(true);
    try {
      const res = await fetchIndexStats();
      setIndexStatsData(res.data);
    } catch {
      // Leave optional index status blank if unreachable
    } finally {
      setIndexLoading(false);
    }
  };

  useEffect(() => {
    if (!docId) return;
    loadIndexStats();
  }, [docId]);

  useEffect(() => {
    const onKey = (e) => {
      if (e.key === "Escape") onClose?.();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const loadChunks = async (targetId) => {
    if (!targetId) return;
    setChunksLoading(true);
    setChunksError(null);
    try {
      const res = await fetchDocumentChunks(targetId);
      setDocChunksData(res.data);
      setSelectedChunkIdx(0);
    } catch (err) {
      setChunksError(err.message || "Failed to load chunks.");
    } finally {
      setChunksLoading(false);
    }
  };

  const loadEmbeddings = async (targetId) => {
    if (!targetId) return;
    setEmbLoading(true);
    setEmbError(null);
    try {
      const res = await fetchDocumentEmbeddings(targetId);
      setDocEmbeddingsData(res.data);
      setSelectedEmbIdx(0);
    } catch (err) {
      setEmbError(err.message || "Failed to load embeddings.");
    } finally {
      setEmbLoading(false);
    }
  };

  useEffect(() => {
    setSelectedUnitIdx(0);
    setSelectedChunkIdx(0);
    setSelectedEmbIdx(0);
    setDocChunksData(null);
    setDocEmbeddingsData(null);
    if (docId) {
      loadChunks(docId);
      loadEmbeddings(docId);
    }
  }, [docId]);

  const handleRegenerate = async () => {
    if (!docId) return;
    setRegenerating(true);
    setChunksError(null);
    try {
      await regenerateDocumentChunks(docId, {
        strategy: regenStrategy,
        chunkSizeTokens: 200,
        chunkOverlapTokens: 30,
        minChunkTokens: 40,
      });
      await loadChunks(docId);
      await loadEmbeddings(docId);
    } catch (err) {
      setChunksError(err.message);
    } finally {
      setRegenerating(false);
    }
  };

  const handleRegenerateEmbeddings = async () => {
    if (!docId) return;
    setRegeneratingEmb(true);
    setEmbError(null);
    try {
      await regenerateDocumentEmbeddings(docId, {
        devicePreference: regenEmbDevice,
        batchSize: 16,
        inputMode: "heading_plus_text",
      });
      await loadEmbeddings(docId);
    } catch (err) {
      setEmbError(err.message);
    } finally {
      setRegeneratingEmb(false);
    }
  };

  if (!documentRecord && !loading && !error) return null;

  const units = previewData?.units || [];
  const activeUnit = units[selectedUnitIdx] || units[0] || null;
  const fullRaw = units.map((u) => u.raw_text).join("\n\n");
  const fullCleaned = units.map((u) => u.cleaned_text).join("\n\n");

  const chunks = docChunksData?.chunks || [];
  const activeChunk = chunks[selectedChunkIdx] || chunks[0] || null;

  const embeddings = docEmbeddingsData?.items || [];
  const activeEmb = embeddings[selectedEmbIdx] || embeddings[0] || null;

  const statusTone =
    documentRecord?.processing_status === "PROCESSED"
      ? "emerald"
      : documentRecord?.processing_status === "OCR_REQUIRED"
      ? "amber"
      : "rose";

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Document Inspector"
      className="fixed inset-0 z-50 flex justify-end"
    >
      <div
        className="fixed inset-0 bg-black/55 backdrop-blur-[2px]"
        onClick={onClose}
      />
      <div className="relative z-10 flex h-full w-full max-w-4xl flex-col border-l border-line bg-surface text-ink shadow-2xl animate-enter-up">
        {/* Header */}
        <div className="flex items-start justify-between gap-4 border-b border-line bg-elevated px-5 py-4">
          <div className="flex items-start gap-3">
            <div className="rounded-lg bg-indigo-50 p-2 text-indigo-600">
              <FileSearch className="h-5 w-5" />
            </div>
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-mono text-xs font-semibold text-indigo-700">
                  {documentRecord?.policy_id || documentRecord?.document_id}
                </span>
                {documentRecord?.policy_version && (
                  <Badge tone="slate">{documentRecord.policy_version}</Badge>
                )}
                {documentRecord && (
                  <Badge tone={statusTone}>
                    {documentRecord.processing_status}
                  </Badge>
                )}
                <Badge tone="slate">
                  {documentRecord?.file_type?.toUpperCase()}
                </Badge>
                {docChunksData && (
                  <Badge
                    tone={
                      docChunksData.chunk_status === "CHUNKED"
                        ? "indigo"
                        : docChunksData.chunk_status === "STALE"
                        ? "amber"
                        : "slate"
                    }
                  >
                    {docChunksData.chunk_status === "CHUNKED"
                      ? `${docChunksData.total_chunks} Chunks`
                      : docChunksData.chunk_status}
                  </Badge>
                )}
              </div>
              <h3 className="mt-1 text-base font-semibold text-slate-900">
                {documentRecord?.policy_title ||
                  documentRecord?.original_filename ||
                  "Document Inspector"}
              </h3>
              <p className="mt-0.5 font-mono text-[11px] text-slate-500">
                {documentRecord?.original_filename} • SHA-256:{" "}
                {documentRecord?.sha256?.slice(0, 16)}...
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={onClose}
            aria-label="Close inspector"
            className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-200/70 hover:text-slate-700"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        {/* Navigation Tabs */}
        <div className="flex flex-wrap gap-1 border-b border-line bg-surface px-5 pt-2">
          {[
            { id: "cleaned", label: "Cleaned Text", icon: FileText },
            { id: "raw", label: "Original Text", icon: FileText },
            { id: "compare", label: "Raw vs Cleaned", icon: Columns2 },
            {
              id: "units",
              label:
                documentRecord?.file_type === "pdf"
                  ? `Pages (${units.length})`
                  : `Sections (${units.length})`,
              icon: Layers,
            },
            {
              id: "chunks",
              label: `Chunks (${docChunksData?.total_chunks ?? 0})`,
              icon: Scissors,
            },
            {
              id: "embeddings",
              label: `Embeddings (${docEmbeddingsData?.total ?? 0})`,
              icon: Cpu,
            },
            {
              id: "index",
              label: "Index Status",
              icon: Database,
            },
            { id: "diagnostics", label: "Overview & Quality", icon: CheckCircle2 },
          ].map((tab) => {
            const Icon = tab.icon;
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => setActiveTab(tab.id)}
                className={`inline-flex items-center gap-1.5 border-b-2 px-3 py-2 text-xs font-medium transition ${
                  active
                    ? "border-pine text-pine dark:border-[#C6F432] dark:text-[#C6F432]"
                    : "border-transparent text-muted hover:text-ink"
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                {tab.label}
              </button>
            );
          })}
        </div>

        {/* Body */}
        <div className="flex-1 overflow-y-auto bg-canvas/70 p-5">
          {loading && activeTab !== "chunks" && activeTab !== "embeddings" && (
            <LoadingSpinner label="Loading extracted text and unit previews..." />
          )}
          {!loading && error && activeTab !== "chunks" && activeTab !== "embeddings" && (
            <ErrorBanner message={error} onRetry={onRetry} />
          )}

          {!loading && !error && previewData && (
            <>
              {activeTab === "cleaned" && (
                <div className="space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-muted">
                    <span>
                      Cleaned Characters:{" "}
                      <strong className="text-ink">
                        {previewData.cleaned_character_count}
                      </strong>{" "}
                      • Words:{" "}
                      <strong className="text-ink">
                        {previewData.cleaned_word_count}
                      </strong>
                    </span>
                    <span className="font-mono">
                      Preprocessing v{documentRecord?.preprocessing_version}
                    </span>
                  </div>
                  <div className="rounded-xl border border-line bg-surface p-5">
                    <pre className="whitespace-pre-wrap font-sans text-sm leading-relaxed text-ink">
                      {fullCleaned || "(No cleaned text extracted)"}
                    </pre>
                  </div>
                </div>
              )}

              {activeTab === "raw" && (
                <div className="space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-muted">
                    <span>
                      Raw Characters:{" "}
                      <strong className="text-ink">
                        {previewData.raw_character_count}
                      </strong>{" "}
                      • Raw Words:{" "}
                      <strong className="text-ink">
                        {previewData.raw_word_count}
                      </strong>
                    </span>
                    <span>Preserved immutably for auditing</span>
                  </div>
                  <div className="rounded-xl border border-line bg-surface p-5">
                    <pre className="whitespace-pre-wrap font-mono text-xs leading-relaxed text-ink">
                      {fullRaw || "(No raw text extracted)"}
                    </pre>
                  </div>
                </div>
              )}

              {activeTab === "compare" && (
                <div className="space-y-4">
                  <div className="grid gap-3 rounded-xl border border-line bg-surface p-4 text-xs sm:grid-cols-3">
                    <div>
                      <span className="text-muted">Raw Chars</span>
                      <p className="font-mono text-sm font-semibold text-ink">
                        {previewData.raw_character_count}
                      </p>
                    </div>
                    <div>
                      <span className="text-muted">Cleaned Chars</span>
                      <p className="font-mono text-sm font-semibold text-pine dark:text-[#C6F432]">
                        {previewData.cleaned_character_count}
                      </p>
                    </div>
                    <div>
                      <span className="text-muted">Noise Removed</span>
                      <p className="font-mono text-sm font-semibold text-emerald-700 dark:text-emerald-300">
                        {previewData.raw_character_count -
                          previewData.cleaned_character_count}{" "}
                        chars
                      </p>
                    </div>
                  </div>

                  <div className="grid gap-4 lg:grid-cols-2">
                    <div className="rounded-xl border border-line bg-surface p-4">
                      <p className="mb-2 text-xs font-semibold uppercase tracking-wider text-muted">
                        Raw Extracted Text
                      </p>
                      <pre className="max-h-[420px] overflow-y-auto whitespace-pre-wrap font-mono text-xs leading-relaxed text-muted">
                        {fullRaw || "(Empty)"}
                      </pre>
                    </div>
                    <div className="rounded-xl border border-pine/30 bg-surface p-4 dark:border-[#C6F432]/30">
                      <p className="mb-2 text-xs font-semibold uppercase tracking-wider text-pine dark:text-[#C6F432]">
                        Cleaned Normalized Text
                      </p>
                      <pre className="max-h-[420px] overflow-y-auto whitespace-pre-wrap font-sans text-xs leading-relaxed text-ink">
                        {fullCleaned || "(Empty)"}
                      </pre>
                    </div>
                  </div>
                </div>
              )}

              {activeTab === "units" && (
                <div className="space-y-4">
                  <div className="flex flex-wrap gap-2">
                    {units.map((u, idx) => (
                      <button
                        key={u.unit_index}
                        type="button"
                        onClick={() => setSelectedUnitIdx(idx)}
                        className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
                          idx === selectedUnitIdx
                            ? "border-pine bg-pine text-white dark:border-[#C6F432] dark:bg-[#C6F432] dark:text-[#141714]"
                            : "border-line bg-surface text-ink hover:bg-elevated"
                        }`}
                      >
                        {u.page_number
                          ? `Page ${u.page_number}`
                          : u.section_title || `Unit ${idx + 1}`}
                      </button>
                    ))}
                  </div>

                  {activeUnit ? (
                    <div className="space-y-3 rounded-xl border border-line bg-surface p-5">
                      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line pb-3 text-xs">
                        <div className="flex items-center gap-2">
                          <Badge tone="indigo">{activeUnit.unit_type}</Badge>
                          <span className="font-semibold text-ink">
                            {activeUnit.page_number
                              ? `PDF Page ${activeUnit.page_number}`
                              : activeUnit.section_title || "Section"}
                          </span>
                          {activeUnit.line_start && (
                            <span className="font-mono text-muted">
                              Lines {activeUnit.line_start}–{activeUnit.line_end}
                            </span>
                          )}
                        </div>
                        <span className="font-mono text-muted">
                          {activeUnit.raw_char_count} raw →{" "}
                          {activeUnit.cleaned_char_count} cleaned chars
                        </span>
                      </div>

                      <div className="grid gap-4 lg:grid-cols-2">
                        <div>
                          <p className="mb-1.5 text-[11px] font-semibold uppercase tracking-wider text-muted">
                            Raw Unit Text
                          </p>
                          <pre className="max-h-80 overflow-y-auto whitespace-pre-wrap rounded-lg bg-elevated p-3 font-mono text-xs text-muted">
                            {activeUnit.raw_text || "(No text)"}
                          </pre>
                        </div>
                        <div>
                          <p className="mb-1.5 text-[11px] font-semibold uppercase tracking-wider text-pine dark:text-[#C6F432]">
                            Cleaned Unit Text
                          </p>
                          <pre className="max-h-80 overflow-y-auto whitespace-pre-wrap rounded-lg bg-pine/5 p-3 font-sans text-xs leading-relaxed text-ink dark:bg-[#C6F432]/5">
                            {activeUnit.cleaned_text || "(No text)"}
                          </pre>
                        </div>
                      </div>
                    </div>
                  ) : (
                    <p className="text-xs text-muted">
                      No page or section units available.
                    </p>
                  )}
                </div>
              )}

              {activeTab === "diagnostics" && documentRecord && (
                <div className="space-y-4">
                  <div className="grid gap-3 rounded-xl border border-line bg-surface p-4 text-xs sm:grid-cols-2 lg:grid-cols-4">
                    <div>
                      <span className="text-muted">Extraction Time</span>
                      <p className="mt-0.5 flex items-center gap-1 font-mono font-semibold text-ink">
                        <Clock className="h-3.5 w-3.5 text-pine dark:text-[#C6F432]" />
                        {documentRecord.extraction_time_ms} ms
                      </p>
                    </div>
                    <div>
                      <span className="text-muted">Preprocessing Time</span>
                      <p className="mt-0.5 font-mono font-semibold text-ink">
                        {documentRecord.preprocessing_time_ms} ms
                      </p>
                    </div>
                    <div>
                      <span className="text-muted">Total Pipeline Time</span>
                      <p className="mt-0.5 font-mono font-semibold text-emerald-700 dark:text-emerald-300">
                        {documentRecord.total_time_ms} ms
                      </p>
                    </div>
                    <div>
                      <span className="text-muted">Source Type</span>
                      <p className="mt-0.5 font-mono font-semibold text-ink">
                        {documentRecord.source_type}
                      </p>
                    </div>
                  </div>

                  {documentRecord.extraction_warnings?.length > 0 && (
                    <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-4 text-xs text-ink">
                      <div className="flex items-center gap-2 font-semibold text-amber-800 dark:text-amber-300">
                        <AlertTriangle className="h-4 w-4 text-amber-600 dark:text-amber-400" />
                        <span>Extraction Warnings</span>
                      </div>
                      <ul className="mt-2 list-disc space-y-1 pl-5 text-muted">
                        {documentRecord.extraction_warnings.map((w, idx) => (
                          <li key={idx}>{w}</li>
                        ))}
                      </ul>
                    </div>
                  )}

                  <div className="grid gap-4 lg:grid-cols-2">
                    <div className="rounded-xl border border-line bg-surface p-4">
                      <h4 className="text-xs font-semibold uppercase tracking-wider text-muted">
                        Quality Validation Checks
                      </h4>
                      <div className="mt-3 space-y-2">
                        {documentRecord.quality_checks.map((chk) => (
                          <div
                            key={chk.name}
                            className="rounded-lg border border-line bg-elevated px-3 py-2 text-xs"
                          >
                            <div className="flex items-center justify-between">
                              <span className="font-mono font-medium text-ink">
                                {chk.name}
                              </span>
                              <Badge tone={chk.passed ? "emerald" : "amber"}>
                                {chk.passed
                                  ? "PASS"
                                  : chk.severity.toUpperCase()}
                              </Badge>
                            </div>
                            <p className="mt-1 text-muted">{chk.message}</p>
                          </div>
                        ))}
                      </div>
                    </div>

                    <div className="rounded-xl border border-line bg-surface p-4">
                      <h4 className="text-xs font-semibold uppercase tracking-wider text-muted">
                        NLP Preprocessing Operations
                      </h4>
                      <div className="mt-3 space-y-2">
                        {documentRecord.preprocessing_operations.map((op) => (
                          <div
                            key={op.name}
                            className="rounded-lg border border-line bg-elevated px-3 py-2 text-xs"
                          >
                            <div className="flex items-center justify-between">
                              <span className="font-medium text-ink">
                                {op.name}
                              </span>
                              <Badge tone={op.applied ? "indigo" : "slate"}>
                                {op.applied ? "Applied" : "Unchanged"}
                              </Badge>
                            </div>
                            <p className="mt-1 text-muted">
                              {op.details || op.description}
                            </p>
                          </div>
                        ))}
                      </div>
                    </div>
                  </div>
                </div>
              )}
            </>
          )}

          {/* Chunks Tab (Phase 3) */}
          {activeTab === "chunks" && (
            <div className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-line bg-surface p-4 text-xs">
                <div>
                  <span className="font-semibold text-ink">
                    Chunk Lifecycle Status:{" "}
                  </span>
                  <Badge
                    tone={
                      docChunksData?.chunk_status === "CHUNKED"
                        ? "emerald"
                        : docChunksData?.chunk_status === "STALE"
                        ? "amber"
                        : "slate"
                    }
                  >
                    {docChunksData?.chunk_status || "UNKNOWN"}
                  </Badge>
                  {docChunksData?.active_run && (
                    <span className="ml-2 font-mono text-muted">
                      Strategy: {docChunksData.active_run.strategy} • Coverage:{" "}
                      {Math.round(
                        docChunksData.active_run.source_coverage_ratio * 100
                      )}
                      %
                    </span>
                  )}
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  <select
                    value={regenStrategy}
                    onChange={(e) => setRegenStrategy(e.target.value)}
                    className="rounded-lg border border-line bg-elevated px-2.5 py-1.5 text-xs text-ink"
                  >
                    <option value="structure_aware">structure_aware (Default)</option>
                    <option value="recursive">recursive</option>
                    <option value="fixed_size">fixed_size</option>
                  </select>
                  <button
                    type="button"
                    onClick={handleRegenerate}
                    disabled={regenerating}
                    className="inline-flex items-center gap-1.5 rounded-lg bg-pine px-3 py-1.5 text-xs font-medium text-white hover:bg-pine/90 disabled:opacity-50 dark:bg-[#C6F432] dark:text-[#141714]"
                  >
                    <RefreshCw
                      className={`h-3.5 w-3.5 ${
                        regenerating ? "animate-spin" : ""
                      }`}
                    />
                    {regenerating ? "Generating..." : "Regenerate Chunks"}
                  </button>
                </div>
              </div>

              {chunksLoading && (
                <LoadingSpinner label="Loading persisted document chunks..." />
              )}
              {chunksError && (
                <ErrorBanner
                  message={chunksError}
                  onRetry={() => loadChunks(docId)}
                />
              )}

              {!chunksLoading && !chunksError && chunks.length === 0 && (
                <div className="rounded-xl border border-dashed border-line bg-surface p-8 text-center text-xs text-muted">
                  No active chunks exist for this document yet. Click{" "}
                  <strong className="text-ink">Regenerate Chunks</strong> above to generate chunks
                  using the MiniLM tokenizer.
                </div>
              )}

              {!chunksLoading && chunks.length > 0 && activeChunk && (
                <div className="space-y-4">
                  {/* Chunk Selector Pills */}
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap gap-1.5">
                      {chunks.map((ch, idx) => (
                        <button
                          key={ch.chunk_id}
                          type="button"
                          onClick={() => setSelectedChunkIdx(idx)}
                          className={`rounded-lg border px-2.5 py-1 font-mono text-xs transition ${
                            idx === selectedChunkIdx
                              ? "border-pine bg-pine text-white dark:border-[#C6F432] dark:bg-[#C6F432] dark:text-[#141714]"
                              : "border-line bg-surface text-ink hover:bg-elevated"
                          }`}
                        >
                          #{ch.chunk_index} ({ch.token_count}t)
                        </button>
                      ))}
                    </div>

                    {/* Previous / Next Navigation */}
                    <div className="flex items-center gap-1.5">
                      <button
                        type="button"
                        disabled={selectedChunkIdx <= 0}
                        onClick={() =>
                          setSelectedChunkIdx((i) => Math.max(0, i - 1))
                        }
                        className="inline-flex items-center gap-1 rounded-lg border border-line bg-surface px-2.5 py-1 text-xs font-medium text-ink hover:bg-elevated disabled:opacity-40"
                      >
                        <ChevronLeft className="h-3.5 w-3.5" />
                        Previous
                      </button>
                      <button
                        type="button"
                        disabled={selectedChunkIdx >= chunks.length - 1}
                        onClick={() =>
                          setSelectedChunkIdx((i) =>
                            Math.min(chunks.length - 1, i + 1)
                          )
                        }
                        className="inline-flex items-center gap-1 rounded-lg border border-line bg-surface px-2.5 py-1 text-xs font-medium text-ink hover:bg-elevated disabled:opacity-40"
                      >
                        Next
                        <ChevronRight className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </div>

                  {/* Active Chunk Card */}
                  <div className="space-y-4 rounded-xl border border-line bg-surface p-5">
                    <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line pb-3 text-xs">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="font-mono font-semibold text-pine dark:text-[#C6F432]">
                          {activeChunk.chunk_id}
                        </span>
                        <Badge tone="indigo">
                          {activeChunk.chunking_strategy}
                        </Badge>
                        {activeChunk.source_page_numbers?.length > 0 ? (
                          <Badge tone="emerald">
                            Page{" "}
                            {activeChunk.source_page_numbers.join(", ")}
                          </Badge>
                        ) : (
                          <Badge tone="slate">
                            {activeChunk.section_heading || "Section Ref"}
                          </Badge>
                        )}
                      </div>
                      <span className="font-mono text-muted">
                        Index {activeChunk.chunk_index} of {chunks.length - 1}
                      </span>
                    </div>

                    <div className="grid gap-3 rounded-lg bg-elevated p-3 text-xs sm:grid-cols-4">
                      <div>
                        <span className="text-muted">Content Tokens</span>
                        <p className="font-mono font-semibold text-ink">
                          {activeChunk.token_count}
                        </p>
                      </div>
                      <div>
                        <span className="text-muted">
                          Encoded Total (w/ heading + [CLS]/[SEP])
                        </span>
                        <p className="font-mono font-semibold text-pine dark:text-[#C6F432]">
                          {activeChunk.encoded_token_count} / 256
                        </p>
                      </div>
                      <div>
                        <span className="text-muted">Characters / Words</span>
                        <p className="font-mono font-semibold text-ink">
                          {activeChunk.character_count}c /{" "}
                          {activeChunk.word_count}w
                        </p>
                      </div>
                      <div>
                        <span className="text-muted">Overlap Tokens</span>
                        <p className="font-mono font-semibold text-amber-700 dark:text-amber-300">
                          {activeChunk.overlap_token_count}
                        </p>
                      </div>
                    </div>

                    {activeChunk.contextual_heading && (
                      <div className="rounded-lg border border-pine/25 bg-pine/5 px-3 py-2 text-xs text-ink dark:border-[#C6F432]/25 dark:bg-[#C6F432]/5">
                        <span className="font-semibold">
                          Contextual Heading (stored separately):{" "}
                        </span>
                        <span className="font-mono">
                          {activeChunk.contextual_heading}
                        </span>
                      </div>
                    )}

                    <div>
                      <p className="mb-1.5 text-[11px] font-semibold uppercase tracking-wider text-muted">
                        Preserved Chunk Source Text
                      </p>
                      <pre className="whitespace-pre-wrap rounded-lg border border-line bg-elevated p-4 font-sans text-sm leading-relaxed text-ink">
                        {activeChunk.chunk_text}
                      </pre>
                    </div>

                    {activeChunk.quality_warnings?.length > 0 && (
                      <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 p-3 text-xs text-ink">
                        <p className="font-semibold text-amber-800 dark:text-amber-300">Quality Notes / Warnings:</p>
                        <ul className="mt-1 list-disc pl-5 text-muted">
                          {activeChunk.quality_warnings.map((w, i) => (
                            <li key={i}>{w}</li>
                          ))}
                        </ul>
                      </div>
                    )}

                    <div className="flex flex-wrap items-center justify-between gap-2 border-t border-line pt-3 font-mono text-[11px] text-muted">
                      <span>
                        Prev: {activeChunk.previous_chunk_id || "None"}
                      </span>
                      <span>
                        Next: {activeChunk.next_chunk_id || "None"}
                      </span>
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* Embeddings Tab (Phase 4) */}
          {activeTab === "embeddings" && (
            <div className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-line bg-surface p-4 text-xs">
                <div>
                  <span className="font-semibold text-ink">
                    Active Embeddings:{" "}
                  </span>
                  <Badge tone={embeddings.length > 0 ? "emerald" : "slate"}>
                    {embeddings.length > 0
                      ? `${embeddings.length} Vectors (384-d FP32)`
                      : "Not Generated"}
                  </Badge>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  <select
                    value={regenEmbDevice}
                    onChange={(e) => setRegenEmbDevice(e.target.value)}
                    className="rounded-lg border border-line bg-elevated px-2.5 py-1.5 text-xs text-ink"
                  >
                    <option value="auto">Device: auto</option>
                    <option value="cpu">Device: cpu</option>
                    <option value="cuda">Device: cuda</option>
                  </select>
                  <button
                    type="button"
                    onClick={handleRegenerateEmbeddings}
                    disabled={regeneratingEmb}
                    className="inline-flex items-center gap-1.5 rounded-lg bg-pine px-3 py-1.5 text-xs font-medium text-white hover:bg-pine/90 disabled:opacity-50 dark:bg-[#C6F432] dark:text-[#141714]"
                  >
                    <RefreshCw
                      className={`h-3.5 w-3.5 ${
                        regeneratingEmb ? "animate-spin" : ""
                      }`}
                    />
                    {regeneratingEmb
                      ? "Encoding..."
                      : "Regenerate Embeddings"}
                  </button>
                </div>
              </div>

              {embLoading && (
                <LoadingSpinner label="Loading persisted chunk embeddings..." />
              )}
              {embError && (
                <ErrorBanner
                  message={embError}
                  onRetry={() => loadEmbeddings(docId)}
                />
              )}

              {!embLoading && !embError && embeddings.length === 0 && (
                <div className="rounded-xl border border-dashed border-slate-300 bg-white p-8 text-center text-xs text-slate-500">
                  No active embeddings stored for this document. Click{" "}
                  <strong>Regenerate Embeddings</strong> above to encode its
                  active chunks.
                </div>
              )}

              {!embLoading && embeddings.length > 0 && activeEmb && (
                <div className="space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap gap-1.5">
                      {embeddings.map((em, idx) => (
                        <button
                          key={em.embedding_id}
                          type="button"
                          onClick={() => setSelectedEmbIdx(idx)}
                          className={`rounded-lg border px-2.5 py-1 font-mono text-xs transition ${
                            idx === selectedEmbIdx
                              ? "border-indigo-600 bg-indigo-600 text-white"
                              : "border-slate-200 bg-white text-slate-700 hover:bg-slate-100"
                          }`}
                        >
                          Chunk #{em.chunk_index ?? idx}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="space-y-4 rounded-xl border border-slate-200 bg-white p-5 text-xs">
                    <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="font-mono font-semibold text-indigo-700">
                          {activeEmb.embedding_id}
                        </span>
                        <Badge tone="emerald">
                          {activeEmb.embedding_dimension}-d{" "}
                          {activeEmb.embedding_dtype}
                        </Badge>
                        <Badge tone="indigo">
                          {activeEmb.inference_device.toUpperCase()}
                        </Badge>
                        <Badge tone="slate">
                          {activeEmb.input_mode}
                        </Badge>
                      </div>
                      <span className="font-mono text-slate-500">
                        rev: {activeEmb.model_revision.slice(0, 12)}
                      </span>
                    </div>

                    <div className="grid gap-3 rounded-lg bg-slate-50 p-3 sm:grid-cols-4">
                      <div>
                        <span className="text-slate-500">Vector Norm</span>
                        <p className="font-mono font-semibold text-slate-900">
                          {activeEmb.vector_norm}
                        </p>
                      </div>
                      <div>
                        <span className="text-slate-500">Encoded Tokens</span>
                        <p className="font-mono font-semibold text-indigo-700">
                          {activeEmb.encoded_token_count} / 256
                        </p>
                      </div>
                      <div>
                        <span className="text-slate-500">Binary Size</span>
                        <p className="font-mono font-semibold text-slate-900">
                          {activeEmb.vector_byte_size} bytes
                        </p>
                      </div>
                      <div>
                        <span className="text-slate-500">Artifact Row</span>
                        <p className="font-mono font-semibold text-slate-900">
                          row {activeEmb.row_index}
                        </p>
                      </div>
                    </div>

                    <div>
                      <p className="mb-1 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                        Source Chunk Preview ({activeEmb.section_heading || activeEmb.chunk_id})
                      </p>
                      <p className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-slate-700">
                        {activeEmb.chunk_text_preview}...
                      </p>
                    </div>

                    <div>
                      <p className="mb-1 text-[11px] font-semibold uppercase tracking-wider text-indigo-600">
                        Float32 Vector Preview (first 12 values)
                      </p>
                      <p className="break-all rounded-lg border border-indigo-100 bg-indigo-50/40 p-3 font-mono text-[11px] text-slate-800">
                        [{(activeEmb.vector_preview || []).join(", ")}, ...]
                      </p>
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}

          {activeTab === "index" && (
            <div className="space-y-4">
              {indexLoading && (
                <LoadingSpinner label="Checking ChromaDB vector index alignment..." />
              )}
              {!indexLoading && indexStatsData && (
                <div className="space-y-4 rounded-xl border border-line bg-surface p-5 text-xs">
                  <div className="flex flex-wrap items-center justify-between gap-3 border-b border-line pb-3">
                    <div>
                      <p className="font-mono text-[11px] uppercase tracking-wider text-muted">
                        ChromaDB Collection
                      </p>
                      <p className="font-mono text-sm font-semibold text-ink">
                        {indexStatsData.collection_name}
                      </p>
                    </div>
                    <button
                      type="button"
                      disabled={syncingIndex}
                      onClick={async () => {
                        setSyncingIndex(true);
                        try {
                          await syncVectorIndex(docId, "inspector_sync");
                          await loadIndexStats();
                        } finally {
                          setSyncingIndex(false);
                        }
                      }}
                      className="inline-flex items-center gap-1.5 rounded-md bg-pine px-3 py-1.5 text-xs font-medium text-white hover:opacity-90 disabled:opacity-50 dark:bg-[#C6F432] dark:text-[#141714]"
                    >
                      <RefreshCw
                        className={`h-3.5 w-3.5 ${
                          syncingIndex ? "animate-spin" : ""
                        }`}
                      />
                      {syncingIndex ? "Syncing..." : "Sync Vector Index"}
                    </button>
                  </div>

                  <div className="grid gap-3 sm:grid-cols-4">
                    <div className="rounded-lg border border-line bg-elevated p-3">
                      <span className="text-muted">Indexed for Doc</span>
                      <p className="mt-1 font-mono text-base font-semibold text-ink">
                        {indexStatsData.indexed_by_document?.[docId] ?? 0}
                      </p>
                    </div>
                    <div className="rounded-lg border border-line bg-elevated p-3">
                      <span className="text-muted">Active Embeddings</span>
                      <p className="mt-1 font-mono text-base font-semibold text-ink">
                        {docEmbeddingsData?.total ?? 0}
                      </p>
                    </div>
                    <div className="rounded-lg border border-line bg-elevated p-3">
                      <span className="text-muted">Distance Metric</span>
                      <p className="mt-1 font-mono text-base font-semibold text-ink">
                        {indexStatsData.distance_space}
                      </p>
                    </div>
                    <div className="rounded-lg border border-line bg-elevated p-3">
                      <span className="text-muted">Collection Sync</span>
                      <div className="mt-1">
                        <Badge tone={indexStatsData.in_sync ? "emerald" : "amber"}>
                          {indexStatsData.in_sync ? "IN SYNC" : "OUT OF SYNC"}
                        </Badge>
                      </div>
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
