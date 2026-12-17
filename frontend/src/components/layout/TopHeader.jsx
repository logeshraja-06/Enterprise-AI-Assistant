import React, { useEffect, useRef, useState } from "react";
import { Menu, Moon, RefreshCw, Search, Sun } from "lucide-react";
import { useTheme } from "../../context/ThemeContext";

export function TopHeader({
  group,
  title,
  backendStatus,
  modelStatus,
  retrievalStatus,
  onOpenMobileMenu,
  onRefreshStatus,
  onGlobalSearch,
}) {
  const { theme, toggleTheme } = useTheme();
  const [cmdQuery, setCmdQuery] = useState("");
  const inputRef = useRef(null);

  useEffect(() => {
    const onKeyDown = (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        inputRef.current?.focus();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  const handleSubmit = (e) => {
    e.preventDefault();
    if (!cmdQuery.trim()) return;
    onGlobalSearch(cmdQuery.trim());
    setCmdQuery("");
  };

  const apiConnected = backendStatus.state === "connected";
  const gpuReady = modelStatus?.cuda_available;

  return (
    <header className="sticky top-0 z-30 border-b border-line bg-surface/95 backdrop-blur-sm transition-colors duration-200">
      <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6 lg:px-8">
        {/* Left: Mobile Trigger + Breadcrumb */}
        <div className="flex items-center gap-3 min-w-0">
          <button
            type="button"
            onClick={onOpenMobileMenu}
            aria-label="Open navigation menu"
            className="rounded-md border border-line bg-elevated p-2 text-ink hover:border-muted lg:hidden"
          >
            <Menu className="h-4 w-4" />
          </button>

          <nav aria-label="Breadcrumb" className="min-w-0">
            <div className="flex items-center gap-1.5 font-mono text-[11px] uppercase tracking-[0.12em] text-muted">
              <span>{group}</span>
              <span>/</span>
              <span className="truncate font-semibold text-ink">{title}</span>
            </div>
          </nav>
        </div>

        {/* Center: Global Command Search */}
        <form
          onSubmit={handleSubmit}
          className="order-3 w-full md:order-2 md:max-w-sm lg:max-w-md"
        >
          <div className="relative flex items-center">
            <Search className="pointer-events-none absolute left-3 h-3.5 w-3.5 text-muted" />
            <input
              ref={inputRef}
              type="text"
              value={cmdQuery}
              onChange={(e) => setCmdQuery(e.target.value)}
              placeholder="Search policies semantically (Ctrl+K)..."
              aria-label="Global policy semantic search"
              className="w-full rounded-[7px] border border-line bg-elevated py-1.5 pl-8 pr-14 text-xs text-ink placeholder:text-muted focus:border-pine dark:focus:border-[#C6F432]"
            />
            <span className="pointer-events-none absolute right-2 rounded border border-line bg-surface px-1.5 py-0.5 font-mono text-[10px] text-muted">
              ↵
            </span>
          </div>
        </form>

        {/* Right: Telemetry Pills + Theme + Refresh */}
        <div className="order-2 flex items-center gap-2 md:order-3">
          <div className="hidden items-center gap-2 font-mono text-[11px] xl:flex">
            <span className="inline-flex items-center gap-1.5 rounded-[6px] border border-line bg-elevated px-2.5 py-1 text-ink">
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  gpuReady ? "bg-[#244C3A] dark:bg-[#C6F432]" : "bg-muted"
                }`}
              />
              {gpuReady ? "CUDA GPU" : "CPU"}
            </span>
            <span className="inline-flex items-center gap-1.5 rounded-[6px] border border-line bg-elevated px-2.5 py-1 text-ink">
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  retrievalStatus?.index_ready ? "bg-emerald-500" : "bg-amber-500"
                }`}
              />
              Index: {retrievalStatus?.chroma_indexed_vectors ?? "—"}
            </span>
          </div>

          <span
            className={`inline-flex items-center gap-1.5 rounded-[6px] border px-2.5 py-1 font-mono text-[11px] font-medium ${
              apiConnected
                ? "border-emerald-600/30 bg-emerald-500/10 text-emerald-800 dark:text-emerald-300"
                : "border-rose-600/30 bg-rose-500/10 text-rose-800 dark:text-rose-300"
            }`}
          >
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                apiConnected ? "bg-emerald-500" : "bg-rose-500"
              }`}
            />
            <span className="hidden sm:inline">
              {apiConnected
                ? `API ${backendStatus.latencyMs ?? 0}ms`
                : "Offline"}
            </span>
          </span>

          <button
            type="button"
            onClick={toggleTheme}
            aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
            title={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
            className="rounded-[7px] border border-line bg-elevated p-1.5 text-ink transition hover:border-muted"
          >
            {theme === "dark" ? (
              <Sun className="h-4 w-4 text-[#C6F432]" />
            ) : (
              <Moon className="h-4 w-4 text-ink" />
            )}
          </button>

          <button
            type="button"
            onClick={onRefreshStatus}
            aria-label="Refresh system status"
            title="Refresh system status"
            className="rounded-[7px] border border-line bg-elevated p-1.5 text-ink transition hover:border-muted"
          >
            <RefreshCw
              className={`h-4 w-4 ${
                backendStatus.state === "checking" ? "animate-spin" : ""
              }`}
            />
          </button>
        </div>
      </div>
    </header>
  );
}
