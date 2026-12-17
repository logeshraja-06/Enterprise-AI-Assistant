import React, { useCallback, useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  Cpu,
  Database,
  DownloadCloud,
  HardDrive,
  Play,
  Power,
  RefreshCw,
  Zap,
} from "lucide-react";
import {
  fetchLLMDiagnostics,
  fetchLLMModelDetail,
  fetchLLMModels,
  loadLLMModel,
  runLLMBenchmarks,
  unloadLLMModel,
} from "../api/client";
import { Badge } from "../components/ui/Badge";
import { Card, CardHeader, MetricTile } from "../components/ui/Card";
import { ErrorBanner, LoadingSpinner } from "../components/ui/StateViews";

function formatBytesMiB(bytes) {
  if (bytes == null) return "—";
  return `${(bytes / (1024 * 1024)).toFixed(1)} MiB`;
}

export function LLMModelsPage() {
  const [modelsData, setModelsData] = useState(null);
  const [diagnostics, setDiagnostics] = useState(null);
  const [selectedDetail, setSelectedDetail] = useState(null);
  const [benchmark, setBenchmark] = useState(null);

  const [loading, setLoading] = useState(true);
  const [actionBusy, setActionBusy] = useState(null);
  const [benching, setBenching] = useState(false);
  const [error, setError] = useState(null);
  const [statusNote, setStatusNote] = useState(null);
  const [confirmCandidate, setConfirmCandidate] = useState(null);

  const refresh = useCallback(async () => {
    setError(null);
    try {
      const [mRes, dRes] = await Promise.all([fetchLLMModels(), fetchLLMDiagnostics()]);
      setModelsData(mRes.data);
      setDiagnostics(dRes.data);
      if (mRes.data?.installed_models?.length > 0 && !selectedDetail) {
        const firstId = mRes.data.installed_models[0].model_id;
        fetchLLMModelDetail(firstId)
          .then((det) => setSelectedDetail(det.data))
          .catch(() => {});
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }, [selectedDetail]);

  useEffect(() => {
    refresh();
  }, [refresh]);

  const handleLoad = async (modelId) => {
    setActionBusy(`load:${modelId}`);
    setError(null);
    try {
      const res = await loadLLMModel(modelId, "5m", 4096);
      setStatusNote(
        `Loaded ${modelId} (${res.data.placement?.toUpperCase()}) in ${res.data.load_duration_ms ?? res.data.wall_time_ms} ms (VRAM ${formatBytesMiB(res.data.vram_bytes)}).`
      );
      await refresh();
    } catch (err) {
      setError(err.message);
    } finally {
      setActionBusy(null);
    }
  };

  const handleUnload = async (modelId) => {
    setActionBusy(`unload:${modelId}`);
    setError(null);
    try {
      const res = await unloadLLMModel(modelId);
      setStatusNote(
        `Unloaded ${modelId} (released runtime memory cleanly in ${res.data.wall_time_ms} ms).`
      );
      await refresh();
    } catch (err) {
      setError(err.message);
    } finally {
      setActionBusy(null);
    }
  };

  const handleInspect = async (modelId) => {
    setActionBusy(`inspect:${modelId}`);
    try {
      const res = await fetchLLMModelDetail(modelId);
      setSelectedDetail(res.data);
    } catch (err) {
      setError(err.message);
    } finally {
      setActionBusy(null);
    }
  };

  const handleBenchmark = async () => {
    const target = modelsData?.default_model || modelsData?.installed_models?.[0]?.model_id;
    if (!target) return;
    setBenching(true);
    setError(null);
    try {
      const res = await runLLMBenchmarks(target, true);
      setBenchmark(res.data);
      await refresh();
    } catch (err) {
      setError(err.message);
    } finally {
      setBenching(false);
    }
  };

  if (loading && !modelsData) {
    return <LoadingSpinner label="Inspecting local Ollama runtime & GPU residency..." />;
  }

  const installed = modelsData?.installed_models || [];
  const running = diagnostics?.running_models || [];
  const sysMem = diagnostics?.system_memory;

  return (
    <div className="space-y-6 animate-enter-up">
      {error && <ErrorBanner message={error} onRetry={refresh} />}
      {statusNote && (
        <div className="rounded-[10px] border border-emerald-600/30 bg-emerald-500/10 px-4 py-2.5 text-xs text-emerald-900 dark:text-emerald-200">
          {statusNote}
        </div>
      )}

      {/* Hardware & Runtime Residency Tiles */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <MetricTile
          label="Ollama Runtime"
          value={modelsData?.runtime_available ? `v${modelsData.runtime_version}` : "Offline"}
          hint="Localhost 127.0.0.1:11434"
          icon={Cpu}
          accent={modelsData?.runtime_available ? "pine" : "amber"}
        />
        <MetricTile
          label="Installed Models"
          value={installed.length}
          hint={`Default: ${modelsData?.default_model || "qwen2.5:3b"}`}
          icon={HardDrive}
          accent="neutral"
        />
        <MetricTile
          label="Loaded Residency"
          value={running.length > 0 ? running[0].placement.toUpperCase() : "Unloaded"}
          hint={
            running.length > 0
              ? `VRAM ${formatBytesMiB(running[0].size_vram_bytes)} • RAM ${formatBytesMiB(running[0].size_ram_bytes)}`
              : "Zero LLM VRAM resident"
          }
          icon={Database}
          accent={running.length > 0 ? "emerald" : "neutral"}
        />
        <MetricTile
          label="RTX 4050 VRAM Free"
          value={
            sysMem?.gpu?.gpu_available ? `${sysMem.gpu.vram_free_mib} MiB` : "CPU Only"
          }
          hint={
            sysMem?.gpu?.gpu_available
              ? `${sysMem.gpu.vram_used_mib} / ${sysMem.gpu.vram_total_mib} MiB used`
              : "No NVIDIA telemetry"
          }
          icon={Activity}
          accent="pine"
        />
      </div>

      {/* Installed Local Models */}
      <Card>
        <CardHeader
          eyebrow="GGUF Local Model Inventory"
          title="Installed Ollama Models & VRAM Controls"
          subtitle="Explicit load/unload controls prevent unexpected out-of-memory spikes alongside MiniLM"
          action={
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={refresh}
                className="inline-flex items-center gap-1 rounded-md border border-line bg-surface px-2.5 py-1.5 text-xs text-ink"
              >
                <RefreshCw className="h-3.5 w-3.5" /> Refresh
              </button>
              <button
                type="button"
                onClick={handleBenchmark}
                disabled={benching || installed.length === 0}
                className="inline-flex items-center gap-1.5 rounded-[7px] bg-[#141714] px-3.5 py-1.5 font-display text-xs font-semibold text-[#C6F432] disabled:opacity-40 dark:bg-[#C6F432] dark:text-[#141714]"
              >
                <Play className="h-3.5 w-3.5" />
                {benching ? "Benchmarking..." : "Run Performance Benchmark"}
              </button>
            </div>
          }
        />

        <div className="p-5">
          {!modelsData?.runtime_available ? (
            <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 p-4 text-xs text-ink">
              <p className="font-semibold">Local Ollama runtime is offline.</p>
              <p className="mt-1 text-muted">
                Start Ollama cleanly (`ollama serve`) on 127.0.0.1:11434 and click Refresh.
              </p>
            </div>
          ) : installed.length === 0 ? (
            <p className="text-xs text-muted">No Ollama models installed yet.</p>
          ) : (
            <div className="space-y-3">
              {installed.map((m) => (
                <div
                  key={m.model_id}
                  className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-line bg-elevated p-4 text-xs"
                >
                  <div className="space-y-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-display text-sm font-bold text-ink">
                        {m.model_id}
                      </span>
                      <Badge tone={m.loaded ? "emerald" : "neutral"}>
                        {m.loaded ? `Loaded (${m.placement.toUpperCase()})` : "Unloaded"}
                      </Badge>
                      {m.quantization_format && (
                        <Badge tone="pine">{m.quantization_format}</Badge>
                      )}
                      {m.parameter_count && (
                        <Badge tone="neutral">{m.parameter_count}</Badge>
                      )}
                    </div>
                    <p className="font-mono text-[11px] text-muted">
                      Weight File: {m.size_gb} GB • Family: {m.family || "—"} • Digest:{" "}
                      {m.digest ? `${m.digest.slice(0, 16)}...` : "—"}
                    </p>
                  </div>

                  <div className="flex flex-wrap items-center gap-2">
                    <button
                      type="button"
                      onClick={() => handleInspect(m.model_id)}
                      className="rounded-md border border-line bg-surface px-3 py-1.5 font-medium text-ink hover:border-pine dark:hover:border-[#C6F432]"
                    >
                      Inspect Architecture
                    </button>
                    <button
                      type="button"
                      onClick={() => handleLoad(m.model_id)}
                      disabled={actionBusy != null}
                      className="inline-flex items-center gap-1 rounded-md border border-pine/40 bg-pine/10 px-3 py-1.5 font-medium text-pine disabled:opacity-40 dark:border-[#C6F432]/40 dark:bg-[#C6F432]/15 dark:text-[#C6F432]"
                    >
                      <Zap className="h-3.5 w-3.5" /> Load
                    </button>
                    <button
                      type="button"
                      onClick={() => handleUnload(m.model_id)}
                      disabled={actionBusy != null}
                      className="inline-flex items-center gap-1 rounded-md border border-line bg-surface px-3 py-1.5 font-medium text-muted hover:text-ink disabled:opacity-40"
                    >
                      <Power className="h-3.5 w-3.5" /> Unload
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </Card>

      {/* Architecture & Metadata Inspector */}
      {selectedDetail && (
        <Card>
          <CardHeader
            eyebrow="Verified Modelfile & Tensor Metadata"
            title={`Model Architecture: ${selectedDetail.model_id}`}
            subtitle={`License: ${selectedDetail.license_name || "See model modelfile"} • Capabilities: ${(selectedDetail.capabilities || []).join(", ")}`}
          />
          <div className="grid gap-3 p-5 font-mono text-xs sm:grid-cols-3 lg:grid-cols-6">
            <div className="rounded-lg border border-line bg-elevated p-3">
              <span className="text-[10px] uppercase text-muted">Architecture</span>
              <p className="mt-0.5 font-semibold text-ink">{selectedDetail.architecture || "—"}</p>
            </div>
            <div className="rounded-lg border border-line bg-elevated p-3">
              <span className="text-[10px] uppercase text-muted">Parameters</span>
              <p className="mt-0.5 font-semibold text-ink">{selectedDetail.parameter_count || "—"}</p>
            </div>
            <div className="rounded-lg border border-line bg-elevated p-3">
              <span className="text-[10px] uppercase text-muted">Quantization</span>
              <p className="mt-0.5 font-semibold text-pine dark:text-[#C6F432]">
                {selectedDetail.quantization_format || "—"}
              </p>
            </div>
            <div className="rounded-lg border border-line bg-elevated p-3">
              <span className="text-[10px] uppercase text-muted">Decoder Blocks</span>
              <p className="mt-0.5 font-semibold text-ink">
                {selectedDetail.details?.block_count ?? "—"} layers
              </p>
            </div>
            <div className="rounded-lg border border-line bg-elevated p-3">
              <span className="text-[10px] uppercase text-muted">Heads (Q / KV)</span>
              <p className="mt-0.5 font-semibold text-ink">
                {selectedDetail.details?.attention_head_count ?? "—"} /{" "}
                {selectedDetail.details?.attention_head_count_kv ?? "—"}
              </p>
            </div>
            <div className="rounded-lg border border-line bg-elevated p-3">
              <span className="text-[10px] uppercase text-muted">Max / Active Ctx</span>
              <p className="mt-0.5 font-semibold text-ink">
                {selectedDetail.model_context_length ?? "—"} /{" "}
                {selectedDetail.effective_runtime_context}
              </p>
            </div>
          </div>
        </Card>
      )}

      {/* Measured Performance Benchmark Results */}
      {benching && (
        <LoadingSpinner label="Executing cold load, warm streaming TTFT, length scaling, context comparison & MiniLM coexistence..." />
      )}
      {!benching && benchmark && (
        <Card>
          <CardHeader
            eyebrow="Measured Laptop Hardware Telemetry"
            title={`Performance Dashboard: ${benchmark.model_id}`}
            subtitle="All values below come strictly from live Ollama + nvidia-smi measurements on this workstation"
            action={<Badge tone="emerald">Measured Only</Badge>}
          />
          <div className="space-y-5 p-5 text-xs">
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4 font-mono">
              <div className="rounded-lg border border-line bg-elevated p-3">
                <span className="text-[10px] uppercase text-muted">Cold Model Load</span>
                <p className="mt-1 text-base font-bold text-ink">
                  {benchmark.cold_load?.load_duration_ms ?? benchmark.cold_load?.wall_time_ms} ms
                </p>
              </div>
              <div className="rounded-lg border border-line bg-elevated p-3">
                <span className="text-[10px] uppercase text-muted">Warm Streaming TTFT</span>
                <p className="mt-1 text-base font-bold text-pine dark:text-[#C6F432]">
                  {benchmark.warm_streaming_summary?.ttft_median_ms} ms
                </p>
              </div>
              <div className="rounded-lg border border-line bg-elevated p-3">
                <span className="text-[10px] uppercase text-muted">Generation Speed</span>
                <p className="mt-1 text-base font-bold text-ink">
                  {benchmark.warm_streaming_summary?.generation_tok_per_sec_median} tok/s
                </p>
              </div>
              <div className="rounded-lg border border-line bg-elevated p-3">
                <span className="text-[10px] uppercase text-muted">MiniLM + LLM Coexistence</span>
                <p className="mt-1 text-sm font-bold text-emerald-600 dark:text-emerald-300">
                  {benchmark.minilm_coexistence?.ollama_reply_ok
                    ? `PASS (${benchmark.minilm_coexistence.minilm_device_used.toUpperCase()})`
                    : "Check Error"}
                </p>
              </div>
            </div>

            <div className="grid gap-4 lg:grid-cols-2">
              <div className="overflow-x-auto rounded-lg border border-line">
                <table className="w-full border-collapse text-left font-mono text-xs">
                  <thead>
                    <tr className="border-b border-line bg-elevated text-[10px] uppercase text-muted">
                      <th className="px-3 py-2">max_tokens</th>
                      <th className="px-3 py-2">Eval Tokens</th>
                      <th className="px-3 py-2">Duration (ms)</th>
                      <th className="px-3 py-2">Gen tok/s</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-line">
                    {(benchmark.output_length_scaling || []).map((row) => (
                      <tr key={row.max_tokens}>
                        <td className="px-3 py-2 font-semibold">{row.max_tokens}</td>
                        <td className="px-3 py-2">{row.eval_count}</td>
                        <td className="px-3 py-2">{row.total_duration_ms}</td>
                        <td className="px-3 py-2 text-pine dark:text-[#C6F432]">
                          {row.generation_tokens_per_sec}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="overflow-x-auto rounded-lg border border-line">
                <table className="w-full border-collapse text-left font-mono text-xs">
                  <thead>
                    <tr className="border-b border-line bg-elevated text-[10px] uppercase text-muted">
                      <th className="px-3 py-2">Context Size</th>
                      <th className="px-3 py-2">Prompt tok/s</th>
                      <th className="px-3 py-2">Gen tok/s</th>
                      <th className="px-3 py-2">Runtime VRAM</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-line">
                    {(benchmark.context_comparison || []).map((row) => (
                      <tr key={row.context_length}>
                        <td className="px-3 py-2 font-semibold">{row.context_length}</td>
                        <td className="px-3 py-2">{row.prompt_tokens_per_sec}</td>
                        <td className="px-3 py-2">{row.generation_tokens_per_sec}</td>
                        <td className="px-3 py-2">{formatBytesMiB(row.runtime_vram_bytes)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </Card>
      )}

      {/* Optional Comparison Model Catalog (Explicit Storage Confirmation) */}
      <Card>
        <CardHeader
          eyebrow="RTX 4050 6GB Candidate Catalog"
          title="Optional Alternative Models (Manual Pull Confirmation)"
          subtitle="Models are never downloaded silently. Review estimated disk footprint before pulling optional comparison models."
        />
        <div className="grid gap-3 p-5 sm:grid-cols-2 lg:grid-cols-4">
          {(modelsData?.recommended_catalog || []).map((cand) => {
            const isInstalled = installed.some((m) => m.model_id === cand.model_id);
            return (
              <div
                key={cand.model_id}
                className="flex flex-col justify-between rounded-xl border border-line bg-elevated p-4 text-xs"
              >
                <div>
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono font-bold text-ink">{cand.model_id}</span>
                    <Badge tone={isInstalled ? "emerald" : "neutral"}>
                      {isInstalled ? "Installed" : `~${cand.estimated_download_gb} GB`}
                    </Badge>
                  </div>
                  <p className="mt-1 font-semibold text-ink">{cand.display_name}</p>
                  <p className="mt-1 text-[11px] leading-relaxed text-muted">{cand.notes}</p>
                </div>
                {!isInstalled && (
                  <button
                    type="button"
                    onClick={() => setConfirmCandidate(cand)}
                    className="mt-3 inline-flex items-center justify-center gap-1 rounded-md border border-line bg-surface px-2.5 py-1.5 font-mono text-[11px] text-ink hover:border-pine dark:hover:border-[#C6F432]"
                  >
                    <DownloadCloud className="h-3 w-3" /> Prepare Pull Command
                  </button>
                )}
              </div>
            );
          })}
        </div>

        {confirmCandidate && (
          <div className="border-t border-line bg-amber-500/10 p-4 text-xs">
            <div className="flex items-start justify-between gap-3">
              <div className="space-y-1">
                <p className="flex items-center gap-1.5 font-semibold text-ink">
                  <AlertTriangle className="h-4 w-4 text-amber-600" />
                  Storage Confirmation Required (~{confirmCandidate.estimated_download_gb} GB download)
                </p>
                <p className="text-muted">
                  Confirm available disk space on your `OLLAMA_MODELS` drive before executing manually in PowerShell:
                </p>
                <code className="block rounded border border-line bg-surface px-3 py-1.5 font-mono text-[11.5px] text-ink">
                  ollama pull {confirmCandidate.model_id}
                </code>
              </div>
              <button
                type="button"
                onClick={() => setConfirmCandidate(null)}
                className="rounded border border-line bg-surface px-2.5 py-1 text-[11px] text-ink"
              >
                Dismiss
              </button>
            </div>
          </div>
        )}
      </Card>
    </div>
  );
}

