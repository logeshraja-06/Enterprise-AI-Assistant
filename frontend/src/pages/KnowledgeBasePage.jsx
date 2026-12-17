import React, { useCallback, useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Database,
  Eye,
  FileWarning,
  RefreshCw,
  Search,
  Trash2,
  UploadCloud,
} from "lucide-react";
import {
  deleteDocument,
  fetchChunkStats,
  fetchDocumentPreview,
  fetchDocuments,
  fetchDocumentStats,
  fetchEmbeddingStats,
  fetchIndexStats,
  fetchPolicies,
  fetchPolicyDetail,
  ingestSamplePolicies,
  reprocessDocument,
  syncVectorIndex,
  uploadDocumentsWithProgress,
} from "../api/client";
import { DocumentInspectorModal } from "../components/documents/DocumentInspectorModal";
import { PolicyDetailModal } from "../components/policies/PolicyDetailModal";
import { Badge } from "../components/ui/Badge";
import { Card, CardHeader, MetricTile } from "../components/ui/Card";
import { EmptyState, ErrorBanner, LoadingSpinner } from "../components/ui/StateViews";

const ALLOWED_EXTS = [".pdf", ".docx", ".txt", ".md", ".markdown"];
const MAX_SIZE_BYTES = 20 * 1024 * 1024;

export function KnowledgeBasePage({ onDocumentsChanged, initialDocumentId = null, onClearInitialDocument }) {
  const [docsData, setDocsData] = useState(null);
  const [stats, setStats] = useState(null);
  const [chunkStats, setChunkStats] = useState(null);
  const [embStats, setEmbStats] = useState(null);
  const [indexStats, setIndexStats] = useState(null);
  const [policiesMap, setPoliciesMap] = useState({});
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const [page, setPage] = useState(1);
  const [search, setSearch] = useState("");
  const [statusFilter, setStatusFilter] = useState("");
  const [fileTypeFilter, setFileTypeFilter] = useState("");

  // Upload state
  const [showUpload, setShowUpload] = useState(false);
  const [dragActive, setDragActive] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [uploadReport, setUploadReport] = useState(null);
  const [clientErrors, setClientErrors] = useState([]);

  // Sync/Action state
  const [busyId, setBusyId] = useState(null);
  const [ingestingSamples, setIngestingSamples] = useState(false);
  const [deleteTarget, setDeleteTarget] = useState(null);
  const [statusNotice, setStatusNotice] = useState(null);

  // Slide-over Inspectors
  const [inspectorDoc, setInspectorDoc] = useState(null);
  const [inspectorPreview, setInspectorPreview] = useState(null);
  const [inspectorLoading, setInspectorLoading] = useState(false);
  const [inspectorError, setInspectorError] = useState(null);

  const [policyModalId, setPolicyModalId] = useState(null);
  const [policyDetail, setPolicyDetail] = useState(null);
  const [policyLoading, setPolicyLoading] = useState(false);
  const [policyError, setPolicyError] = useState(null);

  const loadAll = useCallback(async () => {
    setError(null);
    try {
      const [docsRes, dStatsRes, cStatsRes, eStatsRes, iStatsRes, polRes] =
        await Promise.all([
          fetchDocuments({
            page,
            pageSize: 20,
            search,
            status: statusFilter,
            fileType: fileTypeFilter,
          }),
          fetchDocumentStats(),
          fetchChunkStats(),
          fetchEmbeddingStats(),
          fetchIndexStats(),
          fetchPolicies(),
        ]);
      setDocsData(docsRes.data);
      setStats(dStatsRes.data);
      setChunkStats(cStatsRes.data);
      setEmbStats(eStatsRes.data);
      setIndexStats(iStatsRes.data);
      const map = {};
      for (const p of polRes.data?.policies || []) {
        map[p.policy_id] = p;
      }
      setPoliciesMap(map);
    } catch (err) {
      setError(err.message || "Failed to load Knowledge Base workspace.");
    } finally {
      setLoading(false);
    }
  }, [page, search, statusFilter, fileTypeFilter]);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  const embCountByDoc = useMemo(() => {
    const map = {};
    for (const row of embStats?.per_document_counts || []) {
      map[row.document_id] = row.embedding_count;
    }
    return map;
  }, [embStats]);

  const openInspector = useCallback(async (doc) => {
    setInspectorDoc(doc);
    setInspectorPreview(null);
    setInspectorError(null);
    setInspectorLoading(true);
    try {
      const res = await fetchDocumentPreview(doc.document_id);
      setInspectorPreview(res.data);
    } catch (err) {
      setInspectorError(err.message);
    } finally {
      setInspectorLoading(false);
    }
  }, []);

  useEffect(() => {
    if (!initialDocumentId || !docsData?.items) return;
    const match = docsData.items.find((d) => d.document_id === initialDocumentId);
    if (match) {
      openInspector(match);
      onClearInitialDocument?.();
    }
  }, [initialDocumentId, docsData, openInspector, onClearInitialDocument]);

  const openMarkdownSource = async (policyId) => {
    setPolicyModalId(policyId);
    setPolicyDetail(null);
    setPolicyError(null);
    setPolicyLoading(true);
    try {
      const res = await fetchPolicyDetail(policyId);
      setPolicyDetail(res.data);
    } catch (err) {
      setPolicyError(err.message);
    } finally {
      setPolicyLoading(false);
    }
  };

  const handleFilesSelected = async (fileList) => {
    const arr = Array.from(fileList || []);
    if (!arr.length) return;
    setClientErrors([]);
    setUploadReport(null);

    const errs = [];
    const valid = [];
    for (const f of arr) {
      const lower = f.name.toLowerCase();
      const dot = lower.lastIndexOf(".");
      const ext = dot >= 0 ? lower.slice(dot) : "";
      if (!ALLOWED_EXTS.includes(ext)) {
        errs.push(`${f.name}: unsupported extension '${ext || "none"}'`);
      } else if (f.size === 0) {
        errs.push(`${f.name}: empty 0-byte file`);
      } else if (f.size > MAX_SIZE_BYTES) {
        errs.push(`${f.name}: exceeds 20 MB cap`);
      } else {
        valid.push(f);
      }
    }
    setClientErrors(errs);
    if (!valid.length) return;

    setUploading(true);
    setUploadProgress(0);
    try {
      const res = await uploadDocumentsWithProgress(valid, setUploadProgress);
      setUploadReport(res.data);
      await loadAll();
      onDocumentsChanged?.();
    } catch (err) {
      setClientErrors((prev) => [...prev, err.message]);
    } finally {
      setUploading(false);
    }
  };

  const handleIngestSamples = async () => {
    setIngestingSamples(true);
    setStatusNotice(null);
    try {
      const res = await ingestSamplePolicies();
      setStatusNotice(
        `Sample ingestion verified: ${res.data.newly_ingested} newly ingested, ${res.data.already_present_skipped} idempotently skipped.`
      );
      await loadAll();
      onDocumentsChanged?.();
    } catch (err) {
      setError(err.message);
    } finally {
      setIngestingSamples(false);
    }
  };

  const handleReprocess = async (docId) => {
    setBusyId(docId);
    setStatusNotice(null);
    try {
      await reprocessDocument(docId);
      setStatusNotice(`Reprocessed document ${docId}; chunks, embeddings, and vector index reconciled.`);
      await loadAll();
      onDocumentsChanged?.();
    } catch (err) {
      setError(err.message);
    } finally {
      setBusyId(null);
    }
  };

  const confirmDelete = async () => {
    if (!deleteTarget) return;
    setBusyId(deleteTarget.document_id);
    try {
      await deleteDocument(deleteTarget.document_id);
      setStatusNotice(`Deleted '${deleteTarget.original_filename}' and pruned associated Chroma vectors.`);
      setDeleteTarget(null);
      await loadAll();
      onDocumentsChanged?.();
    } catch (err) {
      setError(err.message);
    } finally {
      setBusyId(null);
    }
  };

  const handleSyncAll = async () => {
    setBusyId("sync_all");
    try {
      const res = await syncVectorIndex(null, "kb_manual_sync");
      setStatusNotice(
        `Vector index synced: ${res.data.chroma_vector_count} indexed (+${res.data.upserted_count} / -${res.data.deleted_count}).`
      );
      await loadAll();
      onDocumentsChanged?.();
    } catch (err) {
      setError(err.message);
    } finally {
      setBusyId(null);
    }
  };

  if (loading && !docsData) {
    return <LoadingSpinner label="Loading Knowledge Base documents & vector status..." />;
  }

  const items = docsData?.items || [];

  return (
    <div className="space-y-6 animate-enter-up">
      {error && <ErrorBanner message={error} onRetry={loadAll} />}

      {statusNotice && (
        <div className="flex items-center justify-between gap-2 rounded-lg border border-emerald-600/30 bg-emerald-500/10 px-4 py-2.5 text-xs text-emerald-900 dark:text-emerald-200">
          <span>{statusNotice}</span>
          <button
            type="button"
            onClick={() => setStatusNotice(null)}
            className="font-mono text-[11px] underline"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Compact Metric Strip */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <MetricTile
          label="Documents"
          value={stats?.total_documents ?? 0}
          hint={`${stats?.total_pages ?? 0} PDF pages • ${stats?.total_words?.toLocaleString() ?? 0} words`}
          accent="pine"
        />
        <MetricTile
          label="Active Chunks"
          value={chunkStats?.active_chunks ?? 0}
          hint={`${chunkStats?.stale_chunks ?? 0} stale • ${chunkStats?.avg_tokens ?? 0} avg tok`}
          accent="neutral"
        />
        <MetricTile
          label="Embeddings (384-d)"
          value={embStats?.active_embeddings ?? 0}
          hint={`${embStats?.stale_embeddings ?? 0} stale • float32`}
          accent="emerald"
        />
        <MetricTile
          label="ChromaDB Indexed"
          value={indexStats?.chroma_indexed_vectors ?? 0}
          hint={indexStats?.in_sync ? "In sync with SQLite" : "Sync recommended"}
          icon={Database}
          accent="lime"
        />
      </div>

      {/* Main Corpus Table Card */}
      <Card>
        <CardHeader
          eyebrow="Enterprise Corpus & Sync Ledger"
          title="Ingested Policy Documents"
          subtitle="Synthetic Nexora Technologies dataset and uploaded local documents"
          action={
            <div className="flex flex-wrap gap-2">
              <button
                type="button"
                onClick={handleSyncAll}
                disabled={busyId === "sync_all"}
                className="inline-flex items-center gap-1.5 rounded-md border border-line bg-elevated px-3 py-1.5 text-xs font-medium text-ink hover:border-muted disabled:opacity-50"
              >
                <RefreshCw className={`h-3.5 w-3.5 ${busyId === "sync_all" ? "animate-spin" : ""}`} />
                Sync Vector Index
              </button>
              <button
                type="button"
                onClick={handleIngestSamples}
                disabled={ingestingSamples}
                className="inline-flex items-center gap-1.5 rounded-md border border-line bg-elevated px-3 py-1.5 text-xs font-medium text-ink hover:border-muted disabled:opacity-50"
              >
                {ingestingSamples ? "Checking..." : "Verify Sample PDFs"}
              </button>
              <button
                type="button"
                onClick={() => setShowUpload((v) => !v)}
                className="inline-flex items-center gap-1.5 rounded-md bg-[#141714] px-3.5 py-1.5 font-display text-xs font-semibold text-[#C6F432] dark:bg-[#C6F432] dark:text-[#141714]"
              >
                <UploadCloud className="h-3.5 w-3.5" />
                Upload Documents
              </button>
            </div>
          }
        />

        {/* Collapsible Drag & Drop Upload Workspace */}
        {showUpload && (
          <div className="border-b border-line bg-elevated p-5 space-y-4">
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setDragActive(true);
              }}
              onDragLeave={() => setDragActive(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragActive(false);
                handleFilesSelected(e.dataTransfer.files);
              }}
              className={`flex flex-col items-center justify-center rounded-lg border-2 border-dashed px-6 py-7 text-center transition ${
                dragActive
                  ? "border-pine bg-pine/5 dark:border-[#C6F432]"
                  : "border-line bg-surface"
              }`}
            >
              <UploadCloud className="h-7 w-7 text-pine dark:text-[#C6F432]" />
              <p className="mt-2 font-display text-sm font-semibold text-ink">
                Drag &amp; drop PDF, DOCX, TXT, or Markdown files
              </p>
              <p className="mt-1 text-xs text-muted">
                SHA-256 deduplicated • Max 20 MB per file • Local dev storage only
              </p>
              <label className="mt-3 cursor-pointer rounded-md border border-line bg-elevated px-4 py-1.5 text-xs font-medium text-ink hover:border-muted">
                Select Local Files
                <input
                  type="file"
                  multiple
                  accept=".pdf,.docx,.txt,.md,.markdown"
                  className="hidden"
                  onChange={(e) => handleFilesSelected(e.target.files)}
                />
              </label>
              {uploading && (
                <div className="mt-4 w-full max-w-xs">
                  <div className="h-1.5 overflow-hidden rounded-full bg-line">
                    <div
                      className="h-full bg-pine dark:bg-[#C6F432]"
                      style={{ width: `${uploadProgress}%` }}
                    />
                  </div>
                </div>
              )}
            </div>

            {clientErrors.length > 0 && (
              <div className="rounded-md border border-rose-500/35 bg-rose-500/10 p-3 text-xs text-rose-800 dark:text-rose-200">
                {clientErrors.map((msg, i) => (
                  <p key={i}>{msg}</p>
                ))}
              </div>
            )}

            {uploadReport && (
              <div className="rounded-md border border-line bg-surface p-3 text-xs text-ink">
                Upload batch finished: {uploadReport.processed_count} processed,{" "}
                {uploadReport.duplicate_count} duplicate skipped, {uploadReport.failed_count} failed.
              </div>
            )}
          </div>
        )}

        {/* Filter Bar */}
        <div className="flex flex-wrap items-center gap-3 border-b border-line bg-elevated px-5 py-3">
          <div className="relative flex-1 min-w-[200px]">
            <Search className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted" />
            <input
              type="text"
              value={search}
              onChange={(e) => {
                setSearch(e.target.value);
                setPage(1);
              }}
              placeholder="Filter by policy ID, title, or filename..."
              className="w-full rounded-md border border-line bg-surface py-1.5 pl-8 pr-3 text-xs text-ink placeholder:text-muted"
            />
          </div>
          <select
            value={statusFilter}
            onChange={(e) => {
              setStatusFilter(e.target.value);
              setPage(1);
            }}
            className="rounded-md border border-line bg-surface px-2.5 py-1.5 text-xs text-ink"
          >
            <option value="">All Statuses</option>
            <option value="PROCESSED">PROCESSED</option>
            <option value="OCR_REQUIRED">OCR_REQUIRED</option>
          </select>
          <select
            value={fileTypeFilter}
            onChange={(e) => {
              setFileTypeFilter(e.target.value);
              setPage(1);
            }}
            className="rounded-md border border-line bg-surface px-2.5 py-1.5 text-xs text-ink"
          >
            <option value="">All Formats</option>
            <option value="pdf">PDF</option>
            <option value="docx">DOCX</option>
            <option value="txt">TXT</option>
            <option value="md">Markdown</option>
          </select>
        </div>

        {/* Clean Responsive Document Table */}
        <div className="overflow-x-auto">
          {items.length === 0 ? (
            <div className="p-6">
              <EmptyState
                icon={FileWarning}
                title="No Documents Found"
                description="Adjust your search filter or upload new enterprise policy files."
              />
            </div>
          ) : (
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-line bg-elevated font-mono text-[10.5px] uppercase tracking-wider text-muted">
                  <th className="px-4 py-3">Policy / Document</th>
                  <th className="px-4 py-3">Category</th>
                  <th className="px-4 py-3">Ver / Pages</th>
                  <th className="px-4 py-3">Ingestion</th>
                  <th className="px-4 py-3">Emb / Index</th>
                  <th className="px-4 py-3 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-line">
                {items.map((doc) => {
                  const embCnt = embCountByDoc[doc.document_id] ?? 0;
                  const idxCnt = indexStats?.indexed_by_document?.[doc.document_id] ?? 0;
                  const cat =
                    doc.category ||
                    policiesMap[doc.policy_id]?.category ||
                    (doc.source_type === "uploaded" ? "Uploaded" : "—");
                  const isSynced = embCnt > 0 && idxCnt === embCnt;

                  return (
                    <tr
                      key={doc.document_id}
                      className="transition-colors hover:bg-elevated/60"
                    >
                      <td className="px-4 py-3">
                        <div className="flex items-center gap-2">
                          <span className="font-mono font-semibold text-pine dark:text-[#C6F432]">
                            {doc.policy_id || doc.file_type.toUpperCase()}
                          </span>
                          <span className="font-medium text-ink">
                            {doc.policy_title || doc.original_filename}
                          </span>
                        </div>
                        <p className="mt-0.5 font-mono text-[10.5px] text-muted">
                          {doc.original_filename} • {doc.document_id}
                        </p>
                      </td>
                      <td className="px-4 py-3 text-muted">{cat}</td>
                      <td className="px-4 py-3 font-mono text-ink">
                        {doc.policy_version || "—"} • {doc.page_count ?? "N/A"}p
                      </td>
                      <td className="px-4 py-3">
                        <Badge
                          tone={
                            doc.processing_status === "PROCESSED"
                              ? "emerald"
                              : doc.processing_status === "OCR_REQUIRED"
                              ? "amber"
                              : "rose"
                          }
                        >
                          <CheckCircle2 className="h-3 w-3" />
                          {doc.processing_status}
                        </Badge>
                      </td>
                      <td className="px-4 py-3">
                        <Badge tone={isSynced ? "pine" : "neutral"}>
                          {embCnt} emb • {idxCnt} chroma
                        </Badge>
                      </td>
                      <td className="px-4 py-3">
                        <div className="flex items-center justify-end gap-1.5">
                          <button
                            type="button"
                            onClick={() => openInspector(doc)}
                            className="inline-flex items-center gap-1 rounded border border-line bg-surface px-2.5 py-1 text-[11px] font-medium text-ink hover:border-pine dark:hover:border-[#C6F432]"
                          >
                            <Eye className="h-3 w-3" />
                            Inspect
                          </button>
                          {doc.policy_id && policiesMap[doc.policy_id] && (
                            <button
                              type="button"
                              onClick={() => openMarkdownSource(doc.policy_id)}
                              className="rounded border border-line bg-surface px-2 py-1 font-mono text-[11px] text-muted hover:text-ink"
                              title="View Reference Markdown Source"
                            >
                              MD
                            </button>
                          )}
                          <button
                            type="button"
                            disabled={busyId === doc.document_id}
                            onClick={() => handleReprocess(doc.document_id)}
                            aria-label={`Reprocess ${doc.original_filename}`}
                            className="rounded border border-line bg-surface p-1 text-muted hover:text-ink disabled:opacity-50"
                          >
                            <RefreshCw
                              className={`h-3.5 w-3.5 ${
                                busyId === doc.document_id ? "animate-spin" : ""
                              }`}
                            />
                          </button>
                          {doc.source_type === "uploaded" && (
                            <button
                              type="button"
                              onClick={() => setDeleteTarget(doc)}
                              aria-label={`Delete ${doc.original_filename}`}
                              className="rounded border border-line bg-surface p-1 text-rose-600 hover:bg-rose-500/10"
                            >
                              <Trash2 className="h-3.5 w-3.5" />
                            </button>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          )}
        </div>
      </Card>

      {/* Delete Confirmation Modal */}
      {deleteTarget && (
        <div
          role="dialog"
          aria-modal="true"
          className="fixed inset-0 z-50 flex items-center justify-center p-4"
        >
          <div
            className="fixed inset-0 bg-black/55"
            onClick={() => setDeleteTarget(null)}
          />
          <div className="nx-card relative z-10 w-full max-w-md p-6">
            <div className="flex items-start gap-3">
              <AlertTriangle className="h-5 w-5 shrink-0 text-rose-600" />
              <div className="text-xs">
                <h4 className="font-display text-sm font-semibold text-ink">
                  Confirm Document &amp; Vector Deletion
                </h4>
                <p className="mt-1.5 leading-relaxed text-muted">
                  Deletes <strong>{deleteTarget.original_filename}</strong>, cascades
                  its SQLite chunks/embeddings, cleans orphaned NumPy artifacts, and
                  removes its vectors from ChromaDB.
                </p>
              </div>
            </div>
            <div className="mt-5 flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setDeleteTarget(null)}
                className="rounded-md border border-line bg-elevated px-3.5 py-1.5 text-xs font-medium text-ink"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={confirmDelete}
                className="rounded-md bg-rose-600 px-3.5 py-1.5 text-xs font-medium text-white hover:bg-rose-500"
              >
                Delete Permanently
              </button>
            </div>
          </div>
        </div>
      )}

      {inspectorDoc && (
        <DocumentInspectorModal
          documentRecord={inspectorDoc}
          previewData={inspectorPreview}
          loading={inspectorLoading}
          error={inspectorError}
          onClose={() => setInspectorDoc(null)}
          onRetry={() => openInspector(inspectorDoc)}
        />
      )}

      <PolicyDetailModal
        policyId={policyModalId}
        policy={policyDetail}
        loading={policyLoading}
        error={policyError}
        onClose={() => setPolicyModalId(null)}
        onRetry={() => openMarkdownSource(policyModalId)}
      />
    </div>
  );
}
