import React, { useCallback, useEffect, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Database,
  Eye,
  FileCheck2,
  FileWarning,
  FolderKanban,
  RefreshCw,
  Search,
  Shield,
  Trash2,
  UploadCloud,
} from "lucide-react";
import {
  deleteDocument,
  fetchDocumentPreview,
  fetchDocuments,
  fetchDocumentStats,
  ingestSamplePolicies,
  reprocessDocument,
  uploadDocumentsWithProgress,
} from "../api/client";
import { DocumentInspectorModal } from "../components/documents/DocumentInspectorModal";
import { Badge } from "../components/ui/Badge";
import { Card, CardHeader, MetricTile } from "../components/ui/Card";
import {
  EmptyState,
  ErrorBanner,
  LoadingSpinner,
} from "../components/ui/StateViews";

const ALLOWED_EXTS = [".pdf", ".docx", ".txt", ".md", ".markdown"];
const MAX_SIZE_BYTES = 20 * 1024 * 1024;

function formatBytes(bytes) {
  if (!bytes && bytes !== 0) return "—";
  if (bytes < 1024) return `${bytes} B`;
  return `${(bytes / 1024).toFixed(1)} KB`;
}

export function DocumentManagementPage({ onDocumentsChanged }) {
  const [docsData, setDocsData] = useState(null);
  const [stats, setStats] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  // Filters & pagination
  const [page, setPage] = useState(1);
  const [search, setSearch] = useState("");
  const [statusFilter, setStatusFilter] = useState("");
  const [fileTypeFilter, setFileTypeFilter] = useState("");

  // Upload state
  const [dragActive, setDragActive] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [uploadReport, setUploadReport] = useState(null);
  const [clientErrors, setClientErrors] = useState([]);

  // Sample ingestion state
  const [ingestingSamples, setIngestingSamples] = useState(false);
  const [sampleReport, setSampleReport] = useState(null);

  // Actions & Inspector modal
  const [actionBusyId, setActionBusyId] = useState(null);
  const [deleteTarget, setDeleteTarget] = useState(null);
  const [inspectorDoc, setInspectorDoc] = useState(null);
  const [inspectorPreview, setInspectorPreview] = useState(null);
  const [inspectorLoading, setInspectorLoading] = useState(false);
  const [inspectorError, setInspectorError] = useState(null);

  const loadDocumentsAndStats = useCallback(async () => {
    setError(null);
    try {
      const [listRes, statsRes] = await Promise.all([
        fetchDocuments({
          page,
          pageSize: 12,
          search,
          status: statusFilter,
          fileType: fileTypeFilter,
        }),
        fetchDocumentStats(),
      ]);
      setDocsData(listRes.data);
      setStats(statsRes.data);
    } catch (err) {
      setError(err.message || "Failed to load ingested documents.");
    } finally {
      setLoading(false);
    }
  }, [page, search, statusFilter, fileTypeFilter]);

  useEffect(() => {
    loadDocumentsAndStats();
  }, [loadDocumentsAndStats]);

  const handleFilesSelected = async (fileList) => {
    const incoming = Array.from(fileList || []);
    if (incoming.length === 0) return;

    setClientErrors([]);
    setUploadReport(null);

    const validFiles = [];
    const rejected = [];

    for (const f of incoming) {
      const lower = f.name.toLowerCase();
      const dotIdx = lower.lastIndexOf(".");
      const ext = dotIdx >= 0 ? lower.slice(dotIdx) : "";
      if (!ALLOWED_EXTS.includes(ext)) {
        rejected.push(
          `${f.name}: unsupported extension '${ext || "none"}'. Allowed: PDF, DOCX, TXT, MD.`
        );
        continue;
      }
      if (f.size === 0) {
        rejected.push(`${f.name}: file is empty (0 bytes).`);
        continue;
      }
      if (f.size > MAX_SIZE_BYTES) {
        rejected.push(`${f.name}: exceeds 20 MB limit.`);
        continue;
      }
      validFiles.push(f);
    }

    if (rejected.length > 0) {
      setClientErrors(rejected);
    }
    if (validFiles.length === 0) return;

    setUploading(true);
    setUploadProgress(0);
    setError(null);

    try {
      const result = await uploadDocumentsWithProgress(validFiles, (pct) =>
        setUploadProgress(pct)
      );
      setUploadReport(result);
      await loadDocumentsAndStats();
      if (onDocumentsChanged) onDocumentsChanged();
    } catch (err) {
      setError(err.message || "Upload failed.");
    } finally {
      setUploading(false);
    }
  };

  const handleIngestSamples = async () => {
    setIngestingSamples(true);
    setError(null);
    try {
      const res = await ingestSamplePolicies();
      setSampleReport(res.data);
      await loadDocumentsAndStats();
      if (onDocumentsChanged) onDocumentsChanged();
    } catch (err) {
      setError(err.message);
    } finally {
      setIngestingSamples(false);
    }
  };

  const openInspector = async (doc) => {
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
  };

  const handleReprocess = async (doc) => {
    setActionBusyId(doc.document_id);
    setError(null);
    try {
      const res = await reprocessDocument(doc.document_id);
      await loadDocumentsAndStats();
      if (inspectorDoc?.document_id === doc.document_id) {
        await openInspector(res.data);
      }
      if (onDocumentsChanged) onDocumentsChanged();
    } catch (err) {
      setError(err.message);
    } finally {
      setActionBusyId(null);
    }
  };

  const handleConfirmDelete = async () => {
    if (!deleteTarget) return;
    setActionBusyId(deleteTarget.document_id);
    setError(null);
    try {
      await deleteDocument(deleteTarget.document_id);
      setDeleteTarget(null);
      await loadDocumentsAndStats();
      if (onDocumentsChanged) onDocumentsChanged();
    } catch (err) {
      setError(err.message);
      setDeleteTarget(null);
    } finally {
      setActionBusyId(null);
    }
  };

  const items = docsData?.items || [];

  return (
    <div className="space-y-6 animate-fade-slide-up">
      {error && (
        <ErrorBanner message={error} onRetry={loadDocumentsAndStats} />
      )}

      {/* Real Corpus Stats */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <MetricTile
          label="Ingested Documents"
          value={stats ? stats.total_documents : "—"}
          hint={
            stats
              ? `${stats.sample_policy_count} sample • ${stats.uploaded_count} uploaded`
              : "SQLite inventory"
          }
          icon={Database}
          accent="indigo"
        />
        <MetricTile
          label="Processed Ready"
          value={stats ? stats.processed_count : "—"}
          hint={
            stats
              ? `${stats.ocr_required_count} OCR required • ${stats.failed_count} failed`
              : "Quality validated"
          }
          icon={FileCheck2}
          accent="emerald"
        />
        <MetricTile
          label="Total PDF Pages"
          value={stats ? stats.total_pages : "—"}
          hint="Preserved page boundaries"
          icon={FolderKanban}
          accent="slate"
        />
        <MetricTile
          label="Cleaned Word Count"
          value={stats ? stats.total_words.toLocaleString() : "—"}
          hint={
            stats
              ? `${stats.total_cleaned_characters.toLocaleString()} cleaned chars`
              : "Normalized corpus"
          }
          icon={FileWarning}
          accent="indigo"
        />
      </div>

      {/* Drag & Drop Uploader */}
      <Card>
        <CardHeader
          title="Upload & Preprocess Documents"
          subtitle="Supports PDF, DOCX, TXT, and Markdown (max 20 MB per file, SHA-256 duplicate detection)"
          action={
            <button
              type="button"
              onClick={handleIngestSamples}
              disabled={ingestingSamples}
              className="inline-flex items-center gap-1.5 rounded-lg border border-indigo-200 bg-indigo-50 px-3 py-1.5 text-xs font-medium text-indigo-700 transition hover:bg-indigo-100 disabled:opacity-60"
            >
              <RefreshCw
                className={`h-3.5 w-3.5 ${
                  ingestingSamples ? "animate-spin" : ""
                }`}
              />
              {ingestingSamples
                ? "Ingesting Samples..."
                : "Ingest 8 Sample PDFs"}
            </button>
          }
        />

        <div className="space-y-4 p-5">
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
            className={`flex flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-8 text-center transition ${
              dragActive
                ? "border-indigo-500 bg-indigo-50/70"
                : "border-slate-300 bg-slate-50/60 hover:border-indigo-400"
            }`}
          >
            <div className="rounded-full bg-indigo-50 p-3 text-indigo-600">
              <UploadCloud className="h-6 w-6" />
            </div>
            <p className="mt-3 text-sm font-medium text-slate-900">
              Drag and drop policy files here, or browse from disk
            </p>
            <p className="mt-1 text-xs text-slate-500">
              Multiple files supported • PDF, DOCX, TXT, MD • Original files
              preserved immutably
            </p>
            <label className="mt-4 inline-flex cursor-pointer items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-medium text-white shadow-xs transition hover:bg-indigo-500">
              <span>Select Files</span>
              <input
                type="file"
                multiple
                accept=".pdf,.docx,.txt,.md,.markdown"
                onChange={(e) => {
                  handleFilesSelected(e.target.files);
                  e.target.value = "";
                }}
                className="hidden"
              />
            </label>
          </div>

          {/* Real Upload Progress */}
          {uploading && (
            <div className="rounded-xl border border-indigo-200 bg-indigo-50/60 p-4">
              <div className="flex items-center justify-between text-xs font-medium text-indigo-900">
                <span>Uploading and running NLP preprocessing pipeline...</span>
                <span className="font-mono">{uploadProgress}%</span>
              </div>
              <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-indigo-100">
                <div
                  className="h-full rounded-full bg-indigo-600 transition-all duration-150"
                  style={{ width: `${uploadProgress}%` }}
                />
              </div>
            </div>
          )}

          {/* Client-side validation errors */}
          {clientErrors.length > 0 && (
            <div className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-xs text-rose-800">
              <p className="font-semibold">Client Validation Rejected:</p>
              <ul className="mt-1.5 list-disc space-y-1 pl-5">
                {clientErrors.map((msg, i) => (
                  <li key={i}>{msg}</li>
                ))}
              </ul>
            </div>
          )}

          {/* Upload / Duplicate Detection Report */}
          {uploadReport && (
            <div className="rounded-xl border border-slate-200 bg-white p-4 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-semibold text-slate-900">
                  Upload Batch Summary ({uploadReport.total_submitted} file(s))
                </span>
                <div className="flex flex-wrap gap-2">
                  <Badge tone="emerald">
                    {uploadReport.processed_count} Processed
                  </Badge>
                  <Badge tone="amber">
                    {uploadReport.duplicate_count} Duplicate Skipped
                  </Badge>
                  {uploadReport.failed_count > 0 && (
                    <Badge tone="rose">
                      {uploadReport.failed_count} Failed
                    </Badge>
                  )}
                </div>
              </div>
              <div className="mt-3 space-y-1.5">
                {uploadReport.results.map((r, i) => (
                  <div
                    key={i}
                    className="flex flex-wrap items-center justify-between gap-2 rounded-lg bg-slate-50 px-3 py-2"
                  >
                    <span className="font-medium text-slate-800">
                      {r.filename}
                    </span>
                    <div className="flex items-center gap-2">
                      <span className="text-slate-600">{r.message}</span>
                      <Badge
                        tone={
                          r.status === "processed"
                            ? "emerald"
                            : r.status === "duplicate" ||
                              r.status === "ocr_required"
                            ? "amber"
                            : "rose"
                        }
                      >
                        {r.status}
                      </Badge>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Sample Ingestion & Markdown Comparison Report */}
          {sampleReport && (
            <div className="rounded-xl border border-emerald-200 bg-emerald-50/50 p-4 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-semibold text-emerald-950">
                  Sample PDF Ingestion (Idempotent Run)
                </span>
                <div className="flex gap-2">
                  <Badge tone="emerald">
                    {sampleReport.newly_ingested} Newly Ingested
                  </Badge>
                  <Badge tone="indigo">
                    {sampleReport.already_present_skipped} Duplicate Skipped
                  </Badge>
                </div>
              </div>
              <p className="mt-1 text-emerald-800">
                Markdown vs. PDF extraction audit:{" "}
                {
                  sampleReport.markdown_comparison.filter(
                    (c) => c.status === "consistent"
                  ).length
                }
                /{sampleReport.markdown_comparison.length} policies matched all
                IDs, versions, and numeric facts.
              </p>
            </div>
          )}
        </div>
      </Card>

      {/* Document Table */}
      <Card>
        <CardHeader
          title="Ingested Document Registry"
          subtitle="Persisted in SQLite (storage/database/enterprise_ai.db) & JSON (storage/processed/)"
          action={
            <div className="flex flex-wrap items-center gap-2">
              <div className="relative">
                <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-slate-400" />
                <input
                  type="text"
                  value={search}
                  onChange={(e) => {
                    setSearch(e.target.value);
                    setPage(1);
                  }}
                  placeholder="Search name or ID..."
                  className="rounded-lg border border-slate-200 bg-slate-50 py-1.5 pl-8 pr-3 text-xs text-slate-800 focus:border-indigo-500 focus:bg-white focus:outline-none"
                />
              </div>
              <select
                value={statusFilter}
                onChange={(e) => {
                  setStatusFilter(e.target.value);
                  setPage(1);
                }}
                className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-700"
              >
                <option value="">All Statuses</option>
                <option value="PROCESSED">PROCESSED</option>
                <option value="OCR_REQUIRED">OCR_REQUIRED</option>
                <option value="FAILED">FAILED</option>
              </select>
              <select
                value={fileTypeFilter}
                onChange={(e) => {
                  setFileTypeFilter(e.target.value);
                  setPage(1);
                }}
                className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-700"
              >
                <option value="">All Formats</option>
                <option value="pdf">PDF</option>
                <option value="docx">DOCX</option>
                <option value="txt">TXT</option>
                <option value="markdown">Markdown</option>
              </select>
            </div>
          }
        />

        {loading && !docsData ? (
          <div className="p-6">
            <LoadingSpinner label="Loading ingested documents from SQLite..." />
          </div>
        ) : items.length === 0 ? (
          <div className="p-6">
            <EmptyState
              icon={FolderKanban}
              title="No matching documents found"
              description="Upload a PDF, DOCX, TXT, or Markdown file above, or click 'Ingest 8 Sample PDFs'."
            />
          </div>
        ) : (
          <>
            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 bg-slate-50/80 text-slate-500">
                    <th className="px-4 py-3 font-semibold">Document / Policy</th>
                    <th className="px-4 py-3 font-semibold">Format &amp; Size</th>
                    <th className="px-4 py-3 font-semibold">Metrics</th>
                    <th className="px-4 py-3 font-semibold">Status</th>
                    <th className="px-4 py-3 font-semibold text-right">
                      Actions
                    </th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {items.map((doc) => {
                    const isSample = doc.source_type === "sample_policy";
                    const statusTone =
                      doc.processing_status === "PROCESSED"
                        ? "emerald"
                        : doc.processing_status === "OCR_REQUIRED"
                        ? "amber"
                        : "rose";
                    return (
                      <tr key={doc.document_id} className="hover:bg-slate-50/70">
                        <td className="px-4 py-3.5">
                          <div className="flex flex-wrap items-center gap-1.5">
                            <span className="font-mono font-semibold text-indigo-700">
                              {doc.policy_id || doc.document_id}
                            </span>
                            {doc.policy_version && (
                              <Badge tone="slate">{doc.policy_version}</Badge>
                            )}
                            {isSample && (
                              <Badge tone="indigo">Sample Corpus</Badge>
                            )}
                          </div>
                          <p className="mt-1 font-medium text-slate-900">
                            {doc.policy_title || doc.original_filename}
                          </p>
                          <p className="font-mono text-[11px] text-slate-400">
                            {doc.original_filename}
                          </p>
                        </td>
                        <td className="whitespace-nowrap px-4 py-3.5 text-slate-600">
                          <div className="font-medium uppercase">
                            {doc.file_type}
                          </div>
                          <div className="text-[11px] text-slate-400">
                            {formatBytes(doc.file_size_bytes)} •{" "}
                            {doc.page_count
                              ? `${doc.page_count} page(s)`
                              : "Flow layout"}
                          </div>
                        </td>
                        <td className="whitespace-nowrap px-4 py-3.5 font-mono text-[11px] text-slate-600">
                          <div>
                            {doc.character_count} → {doc.cleaned_character_count}{" "}
                            chars
                          </div>
                          <div className="text-slate-400">
                            {doc.cleaned_word_count} words • {doc.total_time_ms}{" "}
                            ms
                          </div>
                        </td>
                        <td className="whitespace-nowrap px-4 py-3.5">
                          <Badge tone={statusTone}>
                            {doc.processing_status}
                          </Badge>
                          {doc.extraction_warnings?.length > 0 && (
                            <p className="mt-1 text-[11px] text-amber-700">
                              {doc.extraction_warnings.length} warning(s)
                            </p>
                          )}
                        </td>
                        <td className="whitespace-nowrap px-4 py-3.5 text-right">
                          <div className="inline-flex items-center gap-1.5">
                            <button
                              type="button"
                              onClick={() => openInspector(doc)}
                              className="inline-flex items-center gap-1 rounded-lg bg-slate-900 px-2.5 py-1.5 text-[11px] font-medium text-white hover:bg-indigo-600"
                            >
                              <Eye className="h-3.5 w-3.5" />
                              Inspect
                            </button>
                            <button
                              type="button"
                              onClick={() => handleReprocess(doc)}
                              disabled={actionBusyId === doc.document_id}
                              title="Reprocess from immutable original file"
                              className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-[11px] font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50"
                            >
                              <RefreshCw
                                className={`h-3.5 w-3.5 ${
                                  actionBusyId === doc.document_id
                                    ? "animate-spin"
                                    : ""
                                }`}
                              />
                              Reprocess
                            </button>
                            {isSample ? (
                              <span
                                title="Canonical sample policies are protected from deletion"
                                className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-slate-100 px-2.5 py-1.5 text-[11px] text-slate-400"
                              >
                                <Shield className="h-3.5 w-3.5" />
                                Protected
                              </span>
                            ) : (
                              <button
                                type="button"
                                onClick={() => setDeleteTarget(doc)}
                                className="inline-flex items-center gap-1 rounded-lg border border-rose-200 bg-rose-50 px-2.5 py-1.5 text-[11px] font-medium text-rose-700 hover:bg-rose-100"
                              >
                                <Trash2 className="h-3.5 w-3.5" />
                                Delete
                              </button>
                            )}
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            {/* Pagination Footer */}
            {docsData && docsData.total_pages > 1 && (
              <div className="flex items-center justify-between border-t border-slate-100 px-5 py-3 text-xs text-slate-600">
                <span>
                  Page {docsData.page} of {docsData.total_pages} (
                  {docsData.total} total)
                </span>
                <div className="flex gap-2">
                  <button
                    type="button"
                    disabled={page <= 1}
                    onClick={() => setPage((p) => Math.max(1, p - 1))}
                    className="rounded-lg border border-slate-200 px-3 py-1 disabled:opacity-40"
                  >
                    Previous
                  </button>
                  <button
                    type="button"
                    disabled={page >= docsData.total_pages}
                    onClick={() => setPage((p) => p + 1)}
                    className="rounded-lg border border-slate-200 px-3 py-1 disabled:opacity-40"
                  >
                    Next
                  </button>
                </div>
              </div>
            )}
          </>
        )}
      </Card>

      {/* Safe Delete Confirmation Modal */}
      {deleteTarget && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4">
          <div
            className="fixed inset-0 bg-slate-950/50 backdrop-blur-xs"
            onClick={() => setDeleteTarget(null)}
          />
          <div className="relative z-10 w-full max-w-md rounded-2xl border border-slate-200 bg-white p-6 shadow-xl">
            <div className="flex items-start gap-3">
              <div className="rounded-full bg-rose-50 p-2 text-rose-600">
                <AlertTriangle className="h-5 w-5" />
              </div>
              <div>
                <h4 className="text-sm font-semibold text-slate-900">
                  Delete Uploaded Document?
                </h4>
                <p className="mt-1 text-xs leading-relaxed text-slate-600">
                  This permanently removes{" "}
                  <strong>{deleteTarget.original_filename}</strong> from SQLite,
                  raw/cleaned JSON storage, and the uploads folder.
                </p>
              </div>
            </div>
            <div className="mt-5 flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setDeleteTarget(null)}
                className="rounded-lg border border-slate-200 px-3.5 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={handleConfirmDelete}
                disabled={actionBusyId === deleteTarget.document_id}
                className="inline-flex items-center gap-1.5 rounded-lg bg-rose-600 px-3.5 py-2 text-xs font-medium text-white hover:bg-rose-500 disabled:opacity-60"
              >
                <CheckCircle2 className="h-3.5 w-3.5" />
                Confirm Delete
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Raw / Cleaned / Page-by-Page Inspector Modal */}
      <DocumentInspectorModal
        documentRecord={inspectorDoc}
        previewData={inspectorPreview}
        loading={inspectorLoading}
        error={inspectorError}
        onClose={() => setInspectorDoc(null)}
        onRetry={() => inspectorDoc && openInspector(inspectorDoc)}
      />
    </div>
  );
}
