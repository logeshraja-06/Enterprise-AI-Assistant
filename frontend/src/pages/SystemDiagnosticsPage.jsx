import React, { useState } from "react";
import { Cpu, Play } from "lucide-react";
import { runEmbeddingsBenchmark, runRetrievalBenchmarks } from "../api/client";
import { Badge } from "../components/ui/Badge";
import { Card, CardHeader } from "../components/ui/Card";
import { ErrorBanner, LoadingSpinner } from "../components/ui/StateViews";

export function SystemDiagnosticsPage({ systemInfo, modelStatus, retrievalStatus }) {
  const [retBench, setRetBench] = useState(null);
  const [embBench, setEmbBench] = useState(null);
  const [busyRet, setBusyRet] = useState(false);
  const [busyEmb, setBusyEmb] = useState(false);
  const [error, setError] = useState(null);

  const handleRunRetrievalBench = async () => {
    setBusyRet(true);
    setError(null);
    try {
      const res = await runRetrievalBenchmarks({
        repetitions: 5,
        includeSyntheticScaling: true,
        syntheticSizes: [1000, 10000],
      });
      setRetBench(res.data);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusyRet(false);
    }
  };

  const handleRunEmbeddingBench = async () => {
    setBusyEmb(true);
    setError(null);
    try {
      const res = await runEmbeddingsBenchmark({
        repetitions: 3,
        includeFp16IfCuda: true,
      });
      setEmbBench(res.data);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusyEmb(false);
    }
  };

  return (
    <div className="space-y-6 animate-enter-up">
      {error && <ErrorBanner message={error} />}

      {/* Hardware & Runtime Summary */}
      <Card>
        <CardHeader
          eyebrow="Live Hardware & Vector Telemetry"
          title="System Diagnostics"
          action={<Cpu className="h-4 w-4 text-muted" />}
        />
        <div className="grid gap-4 p-5 sm:grid-cols-2 lg:grid-cols-4 text-xs">
          <div className="rounded-lg border border-line bg-elevated p-3.5">
            <span className="font-mono text-[10px] uppercase text-muted">Compute</span>
            <p className="mt-1 font-semibold text-ink">
              {modelStatus?.gpu_name || systemInfo?.hardware?.gpu_name || "Host CPU"}
            </p>
            <p className="mt-0.5 font-mono text-[11px] text-muted">
              PyTorch {modelStatus?.torch_version || "—"} • CUDA{" "}
              {modelStatus?.cuda_runtime_version || "N/A"}
            </p>
          </div>
          <div className="rounded-lg border border-line bg-elevated p-3.5">
            <span className="font-mono text-[10px] uppercase text-muted">VRAM / Model</span>
            <p className="mt-1 font-semibold text-ink">
              {systemInfo?.hardware?.vram_total_mib ?? "—"} MiB Total
            </p>
            <p className="mt-0.5 font-mono text-[11px] text-muted">
              {modelStatus?.model_identifier}
            </p>
          </div>
          <div className="rounded-lg border border-line bg-elevated p-3.5">
            <span className="font-mono text-[10px] uppercase text-muted">Vector Index</span>
            <p className="mt-1 font-semibold text-ink">
              chromadb {retrievalStatus?.chromadb_version || "1.5.9"}
            </p>
            <p className="mt-0.5 font-mono text-[11px] text-muted">
              {(retrievalStatus?.index_storage_bytes ?? 0 / 1024) > 0
                ? `${(retrievalStatus.index_storage_bytes / 1024).toFixed(1)} KB`
                : "—"}{" "}
              • HNSW runs on CPU
            </p>
          </div>
          <div className="rounded-lg border border-line bg-elevated p-3.5">
            <span className="font-mono text-[10px] uppercase text-muted">Process</span>
            <p className="mt-1 font-semibold text-ink">
              Python {systemInfo?.python_version}
            </p>
            <p className="mt-0.5 font-mono text-[11px] text-muted">
              Uptime {systemInfo?.uptime_seconds ?? 0}s
            </p>
          </div>
        </div>
      </Card>

      {/* Retrieval & Synthetic Scaling Benchmark */}
      <Card>
        <CardHeader
          eyebrow="Phase 5 Benchmarks"
          title="ChromaDB Initialization, Search Latency &amp; Isolated Synthetic Scaling"
          subtitle="Distinguishes neural query embedding (CUDA/CPU) from vector index traversal (CPU)"
          action={
            <button
              type="button"
              onClick={handleRunRetrievalBench}
              disabled={busyRet}
              className="inline-flex items-center gap-1.5 rounded-md bg-[#141714] px-3.5 py-1.5 font-display text-xs font-semibold text-[#C6F432] disabled:opacity-50 dark:bg-[#C6F432] dark:text-[#141714]"
            >
              <Play className="h-3.5 w-3.5" />
              {busyRet ? "Benchmarking..." : "Run Retrieval Benchmarks"}
            </button>
          }
        />
        <div className="p-5 text-xs space-y-4">
          {busyRet && <LoadingSpinner label="Running 5-rep Chroma vs Exact & 1k/10k scaling benchmarks..." />}
          {!busyRet && !retBench && (
            <p className="text-muted">
              Click <strong>Run Retrieval Benchmarks</strong> to measure real cold/warm Chroma access,
              CPU vs. CUDA query embedding latency, filtered latency, RSS RAM, GPU VRAM, and isolated 1k/10k vector scaling.
            </p>
          )}
          {!busyRet && retBench && (
            <div className="space-y-4">
              <div className="grid gap-3 sm:grid-cols-4 font-mono">
                <div className="rounded border border-line bg-elevated p-3">
                  <span className="text-[10px] text-muted">Chroma Cold / Warm</span>
                  <p className="mt-1 font-semibold text-ink">
                    {retBench.chroma_initialization.cold_client_access_ms} /{" "}
                    {retBench.chroma_initialization.warm_collection_access_ms} ms
                  </p>
                </div>
                <div className="rounded border border-line bg-elevated p-3">
                  <span className="text-[10px] text-muted">Chroma Search Median</span>
                  <p className="mt-1 font-semibold text-ink">
                    {retBench.vector_search_latency.chroma_hnsw_median_ms} ms
                  </p>
                </div>
                <div className="rounded border border-line bg-elevated p-3">
                  <span className="text-[10px] text-muted">Filtered Search Median</span>
                  <p className="mt-1 font-semibold text-ink">
                    {retBench.vector_search_latency.filtered_chroma_median_ms} ms
                  </p>
                </div>
                <div className="rounded border border-line bg-elevated p-3">
                  <span className="text-[10px] text-muted">Host RSS / GPU Peak</span>
                  <p className="mt-1 font-semibold text-ink">
                    {retBench.memory.host_process_rss_mib} MB /{" "}
                    {retBench.memory.gpu_memory?.peak_allocated_mib ?? "—"} MB
                  </p>
                </div>
              </div>

              {retBench.synthetic_scaling?.length > 0 && (
                <div className="overflow-x-auto">
                  <table className="w-full border-collapse text-left font-mono text-[11px]">
                    <thead>
                      <tr className="border-b border-line bg-elevated text-muted">
                        <th className="px-3 py-2">Synthetic Size</th>
                        <th className="px-3 py-2">Build (ms)</th>
                        <th className="px-3 py-2">Chroma HNSW (ms)</th>
                        <th className="px-3 py-2">NumPy Scan (ms)</th>
                        <th className="px-3 py-2">Recall@5 (random)</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-line">
                      {retBench.synthetic_scaling.map((s) => (
                        <tr key={s.synthetic_vector_count}>
                          <td className="px-3 py-2 font-semibold">{s.synthetic_vector_count.toLocaleString()} vecs</td>
                          <td className="px-3 py-2">{s.isolated_index_build_ms}</td>
                          <td className="px-3 py-2">{s.chroma_hnsw_median_ms}</td>
                          <td className="px-3 py-2">{s.exact_numpy_median_ms}</td>
                          <td className="px-3 py-2">{s.hnsw_recall_at_5_vs_exact}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}
        </div>
      </Card>

      {/* Phase 4 Embedding CPU vs CUDA Benchmark */}
      <Card>
        <CardHeader
          eyebrow="Phase 4 Corpus Inference"
          title="CPU vs. RTX 4050 Batch Inference Benchmark"
          action={
            <button
              type="button"
              onClick={handleRunEmbeddingBench}
              disabled={busyEmb}
              className="inline-flex items-center gap-1.5 rounded-md border border-line bg-elevated px-3 py-1.5 text-xs font-medium text-ink disabled:opacity-50"
            >
              <Play className="h-3.5 w-3.5" />
              {busyEmb ? "Running..." : "Run CPU vs GPU Batch Bench"}
            </button>
          }
        />
        <div className="p-5 text-xs">
          {busyEmb && <LoadingSpinner label="Running batch 1/8/16/32 benchmark..." />}
          {!busyEmb && embBench && (
            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-left font-mono text-[11px]">
                <thead>
                  <tr className="border-b border-line bg-elevated text-muted">
                    <th className="px-3 py-2">Device</th>
                    <th className="px-3 py-2">Batch</th>
                    <th className="px-3 py-2">Median (ms)</th>
                    <th className="px-3 py-2">p95 (ms)</th>
                    <th className="px-3 py-2">Emb / sec</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-line">
                  {Object.entries(embBench.devices || {}).flatMap(([dev, d]) =>
                    (d.batch_benchmarks || []).map((b) => (
                      <tr key={`${dev}-${b.batch_size}`}>
                        <td className="px-3 py-2 uppercase font-semibold">{dev}</td>
                        <td className="px-3 py-2">{b.batch_size}</td>
                        <td className="px-3 py-2">{b.median_latency_ms}</td>
                        <td className="px-3 py-2">{b.p95_latency_ms}</td>
                        <td className="px-3 py-2">{b.embeddings_per_second}</td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          )}
          {!busyEmb && !embBench && (
            <p className="text-muted">
              Measures real `float32` batch encoding speed on host CPU vs. RTX 4050 CUDA.
            </p>
          )}
        </div>
      </Card>
    </div>
  );
}

