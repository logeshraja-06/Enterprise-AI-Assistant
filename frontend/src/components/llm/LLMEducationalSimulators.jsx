import React, { useMemo, useState } from "react";
import { Calculator, Cpu, Info, Layers } from "lucide-react";
import { calculateQuantizationMemory } from "../../api/client";
import { Badge } from "../ui/Badge";
import { Card, CardHeader } from "../ui/Card";

// Illustrative toy logits (strictly educational simulation — NOT Ollama internal logits)
const TOY_LOGITS = [
  { token: "leave", logit: 4.8 },
  { token: "vacation", logit: 4.2 },
  { token: "time", logit: 3.5 },
  { token: "salary", logit: 2.1 },
  { token: "remote", logit: 1.4 },
  { token: "keyboard", logit: -0.6 },
];

export function SamplingEducationalVisualizer() {
  const [simTemp, setSimTemp] = useState(0.7);
  const [simTopK, setSimTopK] = useState(4);
  const [simTopP, setSimTopP] = useState(0.9);
  const [kvCtx, setKvCtx] = useState(4096);

  const distribution = useMemo(() => {
    const safeT = Math.max(0.05, simTemp);
    const scaled = TOY_LOGITS.map((item) => ({
      ...item,
      scaledLogit: item.logit / safeT,
    }));
    const maxL = Math.max(...scaled.map((s) => s.scaledLogit));
    const exps = scaled.map((s) => ({ ...s, expVal: Math.exp(s.scaledLogit - maxL) }));
    const sumExp = exps.reduce((acc, s) => acc + s.expVal, 0);
    let cumulative = 0;

    return exps.map((item, idx) => {
      const prob = item.expVal / sumExp;
      const inTopK = idx < simTopK;
      const beforeCum = cumulative;
      cumulative += prob;
      const inTopP = beforeCum < simTopP || idx === 0;
      return {
        ...item,
        prob,
        pct: Math.round(prob * 1000) / 10,
        cumulativePct: Math.min(100, Math.round(cumulative * 1000) / 10),
        survives: inTopK && inTopP,
      };
    });
  }, [simTemp, simTopK, simTopP]);

  // 4x4 Causal attention mask matrix ("Employees receive 20 days")
  const causalTokens = ["Employees", "receive", "20", "days"];
  const kvMb = ((2 * 36 * 2 * 128 * kvCtx * 2) / (1024 * 1024)).toFixed(1);

  return (
    <div className="grid gap-6 lg:grid-cols-2">
      {/* 1. Softmax + Temperature + Top-K + Top-P Simulation */}
      <Card>
        <CardHeader
          eyebrow="Educational Simulation • Not Live Ollama Logits"
          title="Next-Token Softmax, Temperature, Top-K & Top-P"
          subtitle="Interactive toy distribution showing how temperature sharpens/flattens logits and how Top-K vs. Top-P filter candidate tokens"
          action={<Badge tone="amber">Simulation Only</Badge>}
        />
        <div className="space-y-4 p-5 text-xs">
          <div className="grid gap-3 sm:grid-cols-3">
            <label className="block">
              <span className="font-mono text-[10.5px] uppercase text-muted">
                Temperature: {simTemp.toFixed(2)}
              </span>
              <input
                type="range"
                min={0.05}
                max={1.8}
                step={0.05}
                value={simTemp}
                onChange={(e) => setSimTemp(Number(e.target.value))}
                className="mt-1 w-full accent-[#244C3A] dark:accent-[#C6F432]"
              />
            </label>
            <label className="block">
              <span className="font-mono text-[10.5px] uppercase text-muted">
                Top-K Sampling: {simTopK}
              </span>
              <input
                type="range"
                min={1}
                max={6}
                step={1}
                value={simTopK}
                onChange={(e) => setSimTopK(Number(e.target.value))}
                className="mt-1 w-full accent-[#244C3A] dark:accent-[#C6F432]"
              />
            </label>
            <label className="block">
              <span className="font-mono text-[10.5px] uppercase text-muted">
                Top-P Nucleus: {simTopP.toFixed(2)}
              </span>
              <input
                type="range"
                min={0.2}
                max={1.0}
                step={0.05}
                value={simTopP}
                onChange={(e) => setSimTopP(Number(e.target.value))}
                className="mt-1 w-full accent-[#244C3A] dark:accent-[#C6F432]"
              />
            </label>
          </div>

          <div className="space-y-2 rounded-lg border border-line bg-elevated p-3.5">
            {distribution.map((row) => (
              <div key={row.token} className="space-y-1">
                <div className="flex items-center justify-between font-mono text-[11px]">
                  <span className={row.survives ? "font-semibold text-ink" : "line-through text-muted"}>
                    &ldquo;{row.token}&rdquo; (logit {row.logit})
                  </span>
                  <span className="text-muted">
                    {row.pct}% • cum {row.cumulativePct}%
                  </span>
                </div>
                <div className="h-2 w-full overflow-hidden rounded-full bg-surface">
                  <div
                    className={`h-full transition-all duration-150 ${
                      row.survives
                        ? "bg-[#244C3A] dark:bg-[#C6F432]"
                        : "bg-muted/30"
                    }`}
                    style={{ width: `${Math.max(2, row.pct)}%` }}
                  />
                </div>
              </div>
            ))}
          </div>

          <p className="text-[11px] leading-relaxed text-muted">
            Note: <strong>Greedy decoding</strong> (`temp → 0` or `Top-K = 1`) always picks{" "}
            <code>&ldquo;leave&rdquo;</code>. Unlike Phase 5 <strong>Retrieval Top-K</strong> (number
            of chunks fetched from ChromaDB), <strong>LLM Top-K</strong> limits vocabulary candidates per
            generated token step.
          </p>
        </div>
      </Card>

      {/* 2. Causal Attention Mask & KV Cache Concept */}
      <Card>
        <CardHeader
          eyebrow="Decoder-Only Internals (Conceptual)"
          title="Causal Self-Attention Mask & KV Cache"
          subtitle="Decoder blocks mask future tokens (`-∞` before Softmax) and cache past K/V tensors instead of recomputing them every step"
          action={<Badge tone="pine">Decoder Concept</Badge>}
        />
        <div className="space-y-4 p-5 text-xs">
          <div className="overflow-x-auto">
            <table className="w-full border-collapse font-mono text-[11px]">
              <thead>
                <tr>
                  <th className="p-1.5 text-left text-muted">Query \ Key</th>
                  {causalTokens.map((t) => (
                    <th key={t} className="p-1.5 text-center text-muted">
                      {t}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {causalTokens.map((qTok, r) => (
                  <tr key={qTok}>
                    <td className="p-1.5 font-semibold text-ink">{qTok}</td>
                    {causalTokens.map((_, c) => {
                      const allowed = c <= r;
                      return (
                        <td
                          key={c}
                          className={`border border-line p-1.5 text-center ${
                            allowed
                              ? "bg-pine/15 font-semibold text-pine dark:bg-[#C6F432]/15 dark:text-[#C6F432]"
                              : "bg-elevated text-muted/50"
                          }`}
                        >
                          {allowed ? "✓ attend" : "-∞ mask"}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="rounded-lg border border-line bg-elevated p-3.5">
            <div className="flex items-center justify-between">
              <span className="font-semibold text-ink flex items-center gap-1.5">
                <Layers className="h-3.5 w-3.5 text-pine dark:text-[#C6F432]" />
                GQA KV Cache Growth (Qwen2.5-3B: 36 layers, 2 KV heads)
              </span>
              <span className="font-mono font-semibold text-pine dark:text-[#C6F432]">
                {kvMb} MiB (FP16)
              </span>
            </div>
            <input
              type="range"
              min={512}
              max={8192}
              step={512}
              value={kvCtx}
              onChange={(e) => setKvCtx(Number(e.target.value))}
              className="mt-2 w-full accent-[#244C3A] dark:accent-[#C6F432]"
            />
            <div className="mt-1 flex justify-between font-mono text-[10.5px] text-muted">
              <span>512 ctx</span>
              <span>Selected: {kvCtx} tokens</span>
              <span>8192 ctx</span>
            </div>
          </div>
        </div>
      </Card>
    </div>
  );
}

export function QuantizationMemoryCalculator() {
  const [paramsB, setParamsB] = useState(3.09);
  const [ctxLen, setCtxLen] = useState(4096);
  const [calcData, setCalcData] = useState(null);
  const [loading, setLoading] = useState(false);

  const runCalc = async () => {
    setLoading(true);
    try {
      const res = await calculateQuantizationMemory({
        parameters_billions: Number(paramsB),
        context_length: Number(ctxLen),
        num_layers: 36,
        num_kv_heads: 2,
        head_dim: 128,
      });
      setCalcData(res.data);
    } finally {
      setLoading(false);
    }
  };

  return (
    <Card>
      <CardHeader
        eyebrow="GGUF & Precision Trade-offs"
        title="Theoretical Quantization & VRAM Calculator"
        subtitle="Compares FP32, FP16/BF16, INT8 (Q8_0), Q4_K_M, and Q4_0 weights + KV cache against the 6GB RTX 4050 VRAM budget"
        action={
          <button
            type="button"
            onClick={runCalc}
            disabled={loading}
            className="inline-flex items-center gap-1.5 rounded-[7px] bg-[#141714] px-3 py-1.5 font-display text-xs font-semibold text-[#C6F432] dark:bg-[#C6F432] dark:text-[#141714]"
          >
            <Calculator className="h-3.5 w-3.5" />
            {loading ? "Calculating..." : "Calculate Memory"}
          </button>
        }
      />
      <div className="space-y-4 p-5 text-xs">
        <div className="grid gap-3 sm:grid-cols-2">
          <label className="block">
            <span className="font-mono text-[10.5px] uppercase text-muted">
              Model Size Preset (Billions of Params)
            </span>
            <select
              value={paramsB}
              onChange={(e) => setParamsB(Number(e.target.value))}
              className="mt-1 w-full rounded-[7px] border border-line bg-elevated px-3 py-2 font-mono text-xs text-ink"
            >
              <option value={1.54}>1.54B (e.g., qwen2.5:1.5b)</option>
              <option value={3.09}>3.09B (e.g., qwen2.5:3b default)</option>
              <option value={4.3}>4.30B (e.g., gemma3:4b)</option>
              <option value={7.62}>7.62B (e.g., qwen2.5:7b)</option>
            </select>
          </label>
          <label className="block">
            <span className="font-mono text-[10.5px] uppercase text-muted">
              Context Window (`num_ctx`)
            </span>
            <select
              value={ctxLen}
              onChange={(e) => setCtxLen(Number(e.target.value))}
              className="mt-1 w-full rounded-[7px] border border-line bg-elevated px-3 py-2 font-mono text-xs text-ink"
            >
              <option value={2048}>2048 tokens</option>
              <option value={4096}>4096 tokens</option>
              <option value={8192}>8192 tokens</option>
            </select>
          </label>
        </div>

        {calcData && (
          <div className="space-y-3">
            <div className="flex items-center gap-2 rounded-md border border-line bg-elevated px-3 py-2 text-[11px] text-muted">
              <Info className="h-3.5 w-3.5 shrink-0 text-pine dark:text-[#C6F432]" />
              <span>{calcData.disclaimer}</span>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-left font-mono text-xs">
                <thead>
                  <tr className="border-b border-line bg-elevated text-[10.5px] uppercase text-muted">
                    <th className="px-3 py-2">Precision / Format</th>
                    <th className="px-3 py-2">Bytes/Param</th>
                    <th className="px-3 py-2">Weights (GB)</th>
                    <th className="px-3 py-2">KV + Buffers</th>
                    <th className="px-3 py-2">Est. Total VRAM</th>
                    <th className="px-3 py-2">RTX 4050 (6GB)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-line">
                  {calcData.formats.map((f) => (
                    <tr key={f.format}>
                      <td className="px-3 py-2.5 font-sans font-medium text-ink">{f.format}</td>
                      <td className="px-3 py-2.5 text-muted">{f.effective_bytes_per_param}</td>
                      <td className="px-3 py-2.5 text-ink">{f.weights_gb} GB</td>
                      <td className="px-3 py-2.5 text-muted">
                        {(f.kv_cache_mb + f.activation_scratch_mb).toFixed(0)} MiB
                      </td>
                      <td className="px-3 py-2.5 font-semibold text-ink">
                        {f.estimated_total_vram_gb} GB
                      </td>
                      <td className="px-3 py-2.5">
                        <Badge tone={f.fits_6gb_rtx4050 ? "emerald" : "rose"}>
                          {f.fits_6gb_rtx4050 ? "Fits GPU" : "Exceeds / Spills CPU"}
                        </Badge>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    </Card>
  );
}

