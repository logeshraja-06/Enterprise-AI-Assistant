import React from "react";
import { FileText, X } from "lucide-react";
import { Badge } from "../ui/Badge";
import { ErrorBanner, LoadingSpinner } from "../ui/StateViews";

export function PolicyDetailModal({
  policyId,
  policy,
  loading,
  error,
  onClose,
  onRetry,
}) {
  if (!policyId) return null;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Policy Source Viewer"
      className="fixed inset-0 z-50 flex justify-end"
    >
      <div
        className="fixed inset-0 bg-black/55 backdrop-blur-[2px]"
        onClick={onClose}
      />
      <div className="relative z-10 flex h-full w-full max-w-3xl flex-col border-l border-line bg-surface text-ink shadow-2xl animate-enter-up">
        <div className="flex items-start justify-between gap-4 border-b border-line bg-elevated px-6 py-4">
          <div className="flex items-start gap-3">
            <div className="rounded-lg border border-line bg-surface p-2 text-pine dark:text-[#C6F432]">
              <FileText className="h-5 w-5" />
            </div>
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-mono text-xs font-semibold text-pine dark:text-[#C6F432]">
                  {policyId}
                </span>
                {policy && <Badge tone="neutral">{policy.version}</Badge>}
                <Badge tone="pine">Synthetic Learning Data</Badge>
              </div>
              <h3 className="mt-1 font-display text-base font-semibold text-ink">
                {policy?.title || "Loading Policy Document..."}
              </h3>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close modal"
            className="rounded-md border border-line bg-surface p-1.5 text-muted hover:text-ink"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto p-6">
          {loading && <LoadingSpinner label="Fetching policy source text..." />}
          {!loading && error && (
            <ErrorBanner message={error} onRetry={onRetry} />
          )}
          {!loading && !error && policy && (
            <div className="space-y-4">
              <div className="grid gap-3 rounded-lg border border-line bg-elevated p-4 text-xs sm:grid-cols-3">
                <div>
                  <span className="text-muted">Owner</span>
                  <p className="font-medium text-ink">{policy.owner}</p>
                </div>
                <div>
                  <span className="text-muted">Effective Date</span>
                  <p className="font-mono font-medium text-ink">
                    {policy.effective_date}
                  </p>
                </div>
                <div>
                  <span className="text-muted">PDF Artifact</span>
                  <p className="font-mono font-medium text-ink">
                    {policy.pdf_file} ({policy.page_count} pages)
                  </p>
                </div>
              </div>

              <div className="rounded-lg border border-line bg-surface p-5">
                <pre className="whitespace-pre-wrap font-sans text-sm leading-relaxed text-ink">
                  {policy.content_markdown}
                </pre>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

