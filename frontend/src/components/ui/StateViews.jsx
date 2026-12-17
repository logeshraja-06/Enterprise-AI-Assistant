import React from "react";
import { AlertCircle, Clock, Inbox, RefreshCw } from "lucide-react";

export function LoadingSpinner({ label = "Loading...", rows = 3 }) {
  return (
    <div
      role="status"
      aria-live="polite"
      className="nx-card space-y-3 p-6"
    >
      <div className="flex items-center gap-2.5 text-xs font-medium text-muted">
        <span className="h-3.5 w-3.5 animate-spin rounded-full border-2 border-line border-t-pine dark:border-t-[#C6F432]" />
        <span>{label}</span>
      </div>
      <div className="space-y-2">
        {Array.from({ length: rows }).map((_, i) => (
          <div
            key={i}
            className="h-3.5 animate-pulse rounded bg-[#E7EAE2] dark:bg-[#252B24]"
            style={{ width: `${92 - i * 14}%` }}
          />
        ))}
      </div>
    </div>
  );
}

export function ErrorBanner({
  title = "Operation Error",
  message,
  onRetry,
}) {
  return (
    <div
      role="alert"
      className="flex flex-wrap items-start justify-between gap-4 rounded-[10px] border border-rose-500/35 bg-rose-500/10 p-4 text-rose-900 dark:text-rose-200"
    >
      <div className="flex items-start gap-3">
        <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600 dark:text-rose-400" />
        <div className="text-xs">
          <p className="font-semibold">{title}</p>
          <p className="mt-0.5 leading-relaxed opacity-90">{message}</p>
        </div>
      </div>
      {onRetry && (
        <button
          type="button"
          onClick={onRetry}
          className="inline-flex items-center gap-1.5 rounded-md border border-rose-500/40 bg-surface px-3 py-1.5 text-xs font-medium text-rose-800 transition hover:bg-rose-500/15 dark:text-rose-200"
        >
          <RefreshCw className="h-3.5 w-3.5" />
          Retry
        </button>
      )}
    </div>
  );
}

export function EmptyState({ icon: Icon = Inbox, title, description, action }) {
  return (
    <div className="nx-surface-elevated flex flex-col items-center justify-center border-dashed px-6 py-12 text-center">
      <div className="flex h-10 w-10 items-center justify-center rounded-lg border border-line bg-surface text-muted">
        <Icon className="h-5 w-5" />
      </div>
      <h4 className="mt-3 font-display text-sm font-semibold text-ink">
        {title}
      </h4>
      <p className="mt-1 max-w-md text-xs leading-relaxed text-muted">
        {description}
      </p>
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
}

export function UpcomingFeatureBanner({
  phase,
  title,
  description,
  plannedItems = [],
}) {
  return (
    <div className="nx-card overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line bg-elevated px-5 py-3">
        <div className="flex items-center gap-2">
          <span className="inline-flex items-center gap-1.5 rounded-[5px] bg-[#141714] px-2.5 py-0.5 font-mono text-[11px] font-medium text-[#C6F432] dark:bg-[#C6F432] dark:text-[#141714]">
            <Clock className="h-3 w-3" />
            {phase} • Upcoming
          </span>
          <span className="font-mono text-[11px] text-muted">
            Intentionally disabled outside Phase 5 scope
          </span>
        </div>
      </div>
      <div className="p-5">
        <h3 className="font-display text-base font-semibold text-ink">
          {title}
        </h3>
        <p className="mt-1.5 max-w-3xl text-xs leading-relaxed text-muted">
          {description}
        </p>
        {plannedItems.length > 0 && (
          <ul className="mt-4 grid gap-2 sm:grid-cols-2">
            {plannedItems.map((item) => (
              <li
                key={item}
                className="flex items-start gap-2 rounded-md border border-line bg-elevated px-3 py-2 text-xs text-ink"
              >
                <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-pine dark:bg-[#C6F432]" />
                <span>{item}</span>
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}
