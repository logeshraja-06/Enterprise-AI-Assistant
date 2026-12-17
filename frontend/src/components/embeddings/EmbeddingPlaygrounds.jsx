import React, { useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  ChevronDown,
  ChevronUp,
  Cpu,
  GitCompare,
  Layers,
  Play,
  ScatterChart,
  Sparkles,
} from "lucide-react";
import {
  comparePairwiseTexts,
  encodeUserTexts,
  fetchEmbeddingsPCA,
  inspectTransformerForward,
} from "../../api/client";
import { Badge } from "../ui/Badge";
import { Card, CardHeader } from "../ui/Card";
import { ErrorBanner, LoadingSpinner } from "../ui/StateViews";

const SIMILARITY_PRESETS = [
  {
    label: "Leave vs. Vacation (Paraphrase)",
    a: "Employees receive annual paid time off and sick leave.",
    b: "Staff members are entitled to yearly vacation days and illness leave.",
  },
  {
    label: "Password Security vs. Salary",
    a: "Multi-factor authentication and 14-character passwords are mandatory.",
    b: "Salaries are paid bi-weekly every second Friday via direct deposit.",
  },
  {
    label: "Identical Sentences",
    a: "Business gifts cannot exceed $75 USD per vendor per calendar year.",
    b: "Business gifts cannot exceed $75 USD per vendor per calendar year.",
  },
  {
    label: "Negated Policy Polarity",
    a: "Employees are allowed to accept gift cards from vendors.",
    b: "Employees are NOT allowed to accept gift cards from vendors.",
  },
  {
    label: "Conflicting Numbers (Safety Trap)",
    a: "Employees receive 10 leave days.",
    b: "Employees receive 20 leave days.",
  },
];

const CATEGORY_COLORS = {
  "Human Resources": "#4f46e5",
  "Information Security": "#e11d48",
  "Finance & Accounting": "#059669",
  "Workplace & Remote": "#d97706",
  "People Operations": "#0284c7",
  "Total Rewards": "#7c3aed",
  "Governance & Ethics": "#334155",
  Uploaded: "#64748b",
};

export function EmbeddingPlaygroundPanel() {
  const [text, setText] = useState(
    "POL-HR-001 (v2.1): Full-time employees receive 20 business days of Paid Time Off per calendar year."
  );
  const [device, setDevice] = useState("auto");
  const [normalize, setNormalize] = useState(true);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [showAllValues, setShowAllValues] = useState(false);

  const handleEncode = async () => {
    if (!text.trim()) return;
    setLoading(true);
    setError(null);
    try {
      const res = await encodeUserTexts({
        texts: [text],
        devicePreference: device,
        batchSize: 1,
        normalizeEmbeddings: normalize,
        includeFullVectors: true,
      });
      setResult(res.data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const item = result?.items?.[0] || null;

  return (
    <Card>
      <CardHeader
        title="Embedding Playground (Real SentenceTransformer Inference)"
        subtitle="Encodes input text into a 384-dimensional FP32 vector using sentence-transformers/all-MiniLM-L6-v2"
        action={<Badge tone="indigo">FP32 Inference</Badge>}
      />
      <div className="space-y-4 p-5">
        <textarea
          rows={3}
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder="Enter a policy sentence (<= 256 tokens)..."
          className="w-full rounded-xl border border-line bg-surface p-3.5 font-mono text-xs text-ink focus:border-pine focus:outline-none dark:focus:border-[#C6F432]"
        />

        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-4 text-xs text-ink">
            <label className="inline-flex items-center gap-2">
              <span className="font-medium">Device:</span>
              <select
                value={device}
                onChange={(e) => setDevice(e.target.value)}
                className="rounded-lg border border-line bg-surface px-2.5 py-1.5 text-xs text-ink"
              >
                <option value="auto">auto (CUDA if available)</option>
                <option value="cpu">cpu</option>
                <option value="cuda">cuda (RTX 4050)</option>
              </select>
            </label>
            <label className="inline-flex cursor-pointer items-center gap-2">
              <input
                type="checkbox"
                checked={normalize}
                onChange={(e) => setNormalize(e.target.checked)}
                className="h-4 w-4 rounded border-line text-pine accent-pine dark:accent-[#C6F432]"
              />
              <span>L2 Normalize Vector</span>
            </label>
          </div>

          <button
            type="button"
            onClick={handleEncode}
            disabled={loading || !text.trim()}
            className="inline-flex items-center gap-1.5 rounded-lg bg-pine px-4 py-2 text-xs font-medium text-white hover:bg-pine/90 disabled:opacity-50 dark:bg-[#C6F432] dark:text-[#141714] dark:hover:bg-[#d2f852]"
          >
            <Play className="h-3.5 w-3.5" />
            {loading ? "Encoding..." : "Generate Embedding"}
          </button>
        </div>

        {error && <ErrorBanner message={error} />}

        {result && item && (
          <div className="space-y-4 border-t border-line pt-4">
            <div className="grid gap-3 sm:grid-cols-3 lg:grid-cols-6">
              <div className="rounded-lg border border-line bg-elevated p-3 text-xs">
                <span className="text-muted">Tokens</span>
                <p className="font-mono text-sm font-semibold text-ink">{item.token_count}</p>
              </div>
              <div className="rounded-lg border border-pine/30 bg-pine/5 p-3 text-xs dark:border-[#C6F432]/30 dark:bg-[#C6F432]/10">
                <span className="text-pine dark:text-[#C6F432]">Dimension</span>
                <p className="font-mono text-sm font-semibold text-ink">
                  {item.dimension}
                </p>
              </div>
              <div className="rounded-lg border border-line bg-elevated p-3 text-xs">
                <span className="text-muted">L2 Norm</span>
                <p className="font-mono text-sm font-semibold text-ink">{item.vector_norm}</p>
              </div>
              <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/10 p-3 text-xs">
                <span className="text-emerald-700 dark:text-emerald-300">Device</span>
                <p className="font-mono text-sm font-semibold uppercase text-emerald-900 dark:text-emerald-200">
                  {result.device_used}
                </p>
              </div>
              <div className="rounded-lg border border-line bg-elevated p-3 text-xs">
                <span className="text-muted">Dtype</span>
                <p className="font-mono text-sm font-semibold text-ink">{result.dtype}</p>
              </div>
              <div className="rounded-lg border border-line bg-elevated p-3 text-xs">
                <span className="text-muted">Latency</span>
                <p className="font-mono text-sm font-semibold text-ink">{result.latency_ms} ms</p>
              </div>
            </div>

            <div className="grid gap-4 lg:grid-cols-2">
              <div className="rounded-xl border border-line bg-elevated p-4 text-xs">
                <p className="font-semibold text-ink">
                  Actual Tokens ({item.token_count}) &amp; IDs
                </p>
                <p className="mt-1.5 break-all font-mono text-[11px] text-muted">
                  [{item.tokens.join(", ")}]
                </p>
                <p className="mt-2 break-all font-mono text-[11px] text-muted">
                  IDs: [{item.token_ids.join(", ")}]
                </p>
              </div>

              <div className="rounded-xl border border-pine/25 bg-pine/5 p-4 text-xs dark:border-[#C6F432]/25 dark:bg-[#C6F432]/5">
                <div className="flex items-center justify-between">
                  <p className="font-semibold text-ink">
                    Vector Preview (first 16 of {item.dimension} dims)
                  </p>
                  <button
                    type="button"
                    onClick={() => setShowAllValues((v) => !v)}
                    className="inline-flex items-center gap-1 rounded-md border border-line bg-surface px-2.5 py-1 text-[11px] font-medium text-ink hover:bg-elevated"
                  >
                    {showAllValues ? (
                      <>
                        <ChevronUp className="h-3 w-3" /> Collapse 384 values
                      </>
                    ) : (
                      <>
                        <ChevronDown className="h-3 w-3" /> Inspect all 384 values
                      </>
                    )}
                  </button>
                </div>
                <p className="mt-2 max-h-48 overflow-y-auto break-all font-mono text-[11px] text-ink">
                  [
                  {(showAllValues
                    ? item.vector_values
                    : item.vector_preview
                  )?.join(", ")}
                  {!showAllValues ? ", ...]" : "]"}
                </p>
              </div>
            </div>
          </div>
        )}
      </div>
    </Card>
  );
}

export function TransformerInspectorPanel() {
  const [text, setText] = useState(
    "Employees must NOT exceed $50/day for domestic meals."
  );
  const [device, setDevice] = useState("auto");
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const handleInspect = async () => {
    if (!text.trim()) return;
    setLoading(true);
    setError(null);
    try {
      const res = await inspectTransformerForward(text, device);
      setData(res.data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <Card>
      <CardHeader
        title="Educational Transformer Forward-Pass Inspector"
        subtitle="Inspects real tensor shapes, 6 MiniLM encoder layers, hidden states, mean pooling, and L2 normalization"
        action={
          <Badge tone="indigo">
            <Layers className="h-3 w-3" />6 Layers • 12 Heads
          </Badge>
        }
      />
      <div className="space-y-5 p-5">
        <div className="flex flex-wrap items-center gap-2 rounded-xl border border-line bg-elevated p-3 text-xs text-ink">
          <span className="font-semibold text-ink">Conceptual Pipeline:</span>
          {[
            "Text",
            "Tokens",
            "Token IDs",
            "Token + Pos Embeddings",
            "6 Transformer Layers",
            "Hidden States",
            "Mean Pooling",
            "L2 Norm (384-d)",
          ].map((stage, idx, arr) => (
            <React.Fragment key={stage}>
              <span className="rounded border border-line bg-surface px-2 py-0.5 font-medium text-ink">
                {stage}
              </span>
              {idx < arr.length - 1 && <span className="text-muted">→</span>}
            </React.Fragment>
          ))}
        </div>

        <div className="flex flex-col gap-3 sm:flex-row">
          <input
            type="text"
            value={text}
            onChange={(e) => setText(e.target.value)}
            className="flex-1 rounded-xl border border-line bg-surface px-3.5 py-2 font-mono text-xs text-ink focus:border-pine focus:outline-none dark:focus:border-[#C6F432]"
          />
          <select
            value={device}
            onChange={(e) => setDevice(e.target.value)}
            className="rounded-xl border border-line bg-surface px-3 py-2 text-xs text-ink"
          >
            <option value="auto">auto</option>
            <option value="cpu">cpu</option>
            <option value="cuda">cuda</option>
          </select>
          <button
            type="button"
            onClick={handleInspect}
            disabled={loading || !text.trim()}
            className="inline-flex items-center justify-center gap-1.5 rounded-xl bg-pine px-4 py-2 text-xs font-medium text-white hover:bg-pine/90 disabled:opacity-50 dark:bg-[#C6F432] dark:text-[#141714]"
          >
            <Cpu className="h-3.5 w-3.5" />
            {loading ? "Inspecting..." : "Inspect Forward Pass"}
          </button>
        </div>

        {error && <ErrorBanner message={error} />}

        {data && (
          <div className="space-y-4 border-t border-line pt-4">
            <div className="grid gap-3 sm:grid-cols-4">
              <div className="rounded-lg border border-line bg-elevated p-3 text-xs">
                <span className="text-muted">Architecture</span>
                <p className="font-mono font-semibold text-ink">
                  {data.transformer_layer_count} layers • {data.attention_head_count} heads
                </p>
              </div>
              <div className="rounded-lg border border-line bg-elevated p-3 text-xs">
                <span className="text-muted">Parameters</span>
                <p className="font-mono font-semibold text-ink">
                  {data.total_parameters.toLocaleString()}
                </p>
              </div>
              <div className="rounded-lg border border-pine/30 bg-pine/5 p-3 text-xs dark:border-[#C6F432]/30 dark:bg-[#C6F432]/10">
                <span className="text-pine dark:text-[#C6F432]">Input → Last Hidden</span>
                <p className="font-mono font-semibold text-ink">
                  [{data.input_tensor_shape.join("×")}] → [
                  {data.last_hidden_state_shape.join("×")}]
                </p>
              </div>
              <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/10 p-3 text-xs">
                <span className="text-emerald-700 dark:text-emerald-300">Pooled → Norm</span>
                <p className="font-mono font-semibold text-emerald-900 dark:text-emerald-200">
                  [{data.pooled_embedding_shape.join("×")}] • norm={data.vector_norm}
                </p>
              </div>
            </div>

            <div className="grid gap-4 lg:grid-cols-2 text-xs">
              <div className="rounded-xl border border-line bg-surface p-4">
                <p className="font-semibold text-ink">
                  Measured Tensor Shapes Across Layers
                </p>
                <ul className="mt-2 space-y-1 font-mono text-[11px] text-muted">
                  <li>
                    1. input_ids &amp; attention_mask: [{data.input_tensor_shape.join(", ")}]
                  </li>
                  <li>
                    2. initial_embeddings (word + pos): [{data.initial_token_embedding_shape.join(", ")}]
                  </li>
                  {data.hidden_state_shapes.slice(1).map((sh, i) => (
                    <li key={i}>
                      {i + 3}. encoder_layer_{i + 1}_output: [{sh.join(", ")}]
                    </li>
                  ))}
                  <li>
                    9. mean_pooled_sentence: [{data.pooled_embedding_shape.join(", ")}]
                  </li>
                </ul>
              </div>

              <div className="rounded-xl border border-line bg-surface p-4">
                <p className="font-semibold text-ink">
                  Tokens, IDs &amp; Attention Mask
                </p>
                <div className="mt-2 max-h-44 overflow-y-auto space-y-1 font-mono text-[11px]">
                  {data.tokens.map((t, i) => (
                    <div
                      key={i}
                      className="flex items-center justify-between rounded bg-elevated px-2 py-0.5"
                    >
                      <span className="text-ink">{t}</span>
                      <span className="text-muted">
                        id={data.token_ids[i]} • mask={data.attention_mask[i]}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            </div>

            <div className="rounded-xl border border-line bg-elevated p-4 text-xs">
              <p className="font-semibold text-ink">
                Attention Matrix Inspection
              </p>
              <p className="mt-1 text-muted">
                {data.attention_inspection.note}
              </p>
              {data.attention_inspection.supported &&
                data.attention_inspection.matrix_preview && (
                  <div className="mt-3 overflow-x-auto">
                    <table className="border-collapse font-mono text-[10px]">
                      <thead>
                        <tr>
                          <th className="p-1 text-slate-400">q \ k</th>
                          {data.tokens
                            .slice(0, data.attention_inspection.preview_token_cap)
                            .map((t, i) => (
                              <th key={i} className="p-1 text-slate-600">
                                {t}
                              </th>
                            ))}
                        </tr>
                      </thead>
                      <tbody>
                        {data.attention_inspection.matrix_preview.map(
                          (row, rIdx) => (
                            <tr key={rIdx}>
                              <td className="p-1 font-semibold text-slate-600">
                                {data.tokens[rIdx]}
                              </td>
                              {row.map((val, cIdx) => (
                                <td
                                  key={cIdx}
                                  style={{
                                    backgroundColor: `rgba(79, 70, 229, ${Math.min(
                                      0.85,
                                      val * 1.6
                                    )})`,
                                    color: val > 0.35 ? "#fff" : "#1e293b",
                                  }}
                                  className="border border-white/60 px-1.5 py-0.5 text-center"
                                >
                                  {val.toFixed(2)}
                                </td>
                              ))}
                            </tr>
                          )
                        )}
                      </tbody>
                    </table>
                  </div>
                )}
            </div>
          </div>
        )}
      </div>
    </Card>
  );
}

export function SimilarityPlaygroundPanel() {
  const [textA, setTextA] = useState(SIMILARITY_PRESETS[4].a);
  const [textB, setTextB] = useState(SIMILARITY_PRESETS[4].b);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const handleCompare = async () => {
    if (!textA.trim() || !textB.trim()) return;
    setLoading(true);
    setError(null);
    try {
      const res = await comparePairwiseTexts(textA, textB, "auto");
      setResult(res.data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <Card>
      <CardHeader
        title="Pairwise Vector Similarity Playground (Educational Only)"
        subtitle="Compares two user sentences using cosine similarity, dot product, and Euclidean distance (no corpus retrieval)"
        action={
          <Badge tone="indigo">
            <GitCompare className="h-3 w-3" />
            Pairwise Math
          </Badge>
        }
      />
      <div className="space-y-4 p-5">
        <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-4 text-xs text-ink">
          <div className="flex items-center gap-2 font-semibold text-amber-800 dark:text-amber-300">
            <AlertTriangle className="h-4 w-4 text-amber-600 dark:text-amber-400" />
            <span>Similarity Is NOT Factual Equivalence</span>
          </div>
          <p className="mt-1 leading-relaxed text-muted">
            Embedding similarity measures shared topic/vocabulary patterns, NOT
            truth or logical agreement. Conflicting rules like{" "}
            <em>&ldquo;10 leave days&rdquo;</em> vs.{" "}
            <em>&ldquo;20 leave days&rdquo;</em> or{" "}
            <em>&ldquo;allowed&rdquo;</em> vs.{" "}
            <em>&ldquo;NOT allowed&rdquo;</em> still score high cosine
            similarity!
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs font-medium text-muted">Examples:</span>
          {SIMILARITY_PRESETS.map((p) => (
            <button
              key={p.label}
              type="button"
              onClick={() => {
                setTextA(p.a);
                setTextB(p.b);
              }}
              className="rounded-lg border border-line bg-elevated px-2.5 py-1.5 text-xs font-medium text-ink hover:border-pine dark:hover:border-[#C6F432]"
            >
              {p.label}
            </button>
          ))}
        </div>

        <div className="grid gap-4 md:grid-cols-2">
          <div>
            <label className="block text-xs font-semibold text-ink">
              Text A
            </label>
            <textarea
              rows={3}
              value={textA}
              onChange={(e) => setTextA(e.target.value)}
              className="mt-1 w-full rounded-xl border border-line bg-surface p-3 text-xs text-ink focus:border-pine focus:outline-none dark:focus:border-[#C6F432]"
            />
          </div>
          <div>
            <label className="block text-xs font-semibold text-ink">
              Text B
            </label>
            <textarea
              rows={3}
              value={textB}
              onChange={(e) => setTextB(e.target.value)}
              className="mt-1 w-full rounded-xl border border-line bg-surface p-3 text-xs text-ink focus:border-pine focus:outline-none dark:focus:border-[#C6F432]"
            />
          </div>
        </div>

        <div className="flex justify-end">
          <button
            type="button"
            onClick={handleCompare}
            disabled={loading || !textA.trim() || !textB.trim()}
            className="inline-flex items-center gap-1.5 rounded-lg bg-pine px-4 py-2 text-xs font-medium text-white hover:bg-pine/90 disabled:opacity-50 dark:bg-[#C6F432] dark:text-[#141714]"
          >
            <Sparkles className="h-3.5 w-3.5" />
            {loading ? "Computing..." : "Compare Vectors"}
          </button>
        </div>

        {error && <ErrorBanner message={error} />}

        {result && (
          <div className="space-y-4 border-t border-line pt-4">
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
              <div className="rounded-xl border border-pine/30 bg-pine/5 p-3.5 text-xs dark:border-[#C6F432]/30 dark:bg-[#C6F432]/10">
                <span className="text-pine dark:text-[#C6F432]">Cosine Similarity</span>
                <p className="mt-1 font-mono text-lg font-semibold text-ink">
                  {result.cosine_similarity}
                </p>
                <p className="mt-0.5 text-[11px] text-muted">
                  Angle alignment (-1 to 1)
                </p>
              </div>
              <div className="rounded-xl border border-line bg-elevated p-3.5 text-xs">
                <span className="text-muted">Dot Product (Normalized)</span>
                <p className="mt-1 font-mono text-lg font-semibold text-ink">
                  {result.dot_product}
                </p>
                <p className="mt-0.5 text-[11px] text-muted">
                  Equals cosine when norm=1
                </p>
              </div>
              <div className="rounded-xl border border-line bg-elevated p-3.5 text-xs">
                <span className="text-muted">Euclidean Distance</span>
                <p className="mt-1 font-mono text-lg font-semibold text-ink">
                  {result.euclidean_distance}
                </p>
                <p className="mt-0.5 text-[11px] text-muted">
                  Straight-line L2 distance (0 to 2)
                </p>
              </div>
              <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/10 p-3.5 text-xs">
                <span className="text-emerald-700 dark:text-emerald-300">Vector Norms</span>
                <p className="mt-1 font-mono text-sm font-semibold text-emerald-900 dark:text-emerald-200">
                  A={result.norm_a} | B={result.norm_b}
                </p>
                <p className="mt-0.5 text-[11px] text-emerald-700 dark:text-emerald-300">
                  Unnorm: A={result.unnormalized_norm_a} | B={result.unnormalized_norm_b}
                </p>
              </div>
            </div>

            <div className="rounded-xl border border-line bg-elevated p-3 text-xs text-muted">
              <strong>Unnormalized comparison:</strong> Dot product ={" "}
              <span className="font-mono">{result.unnormalized_dot_product}</span>,
              Euclidean distance ={" "}
              <span className="font-mono">
                {result.unnormalized_euclidean_distance}
              </span>{" "}
              • Computed on <strong className="uppercase">{result.device_used}</strong>{" "}
              in <span className="font-mono">{result.latency_ms} ms</span>.
            </div>
          </div>
        )}
      </div>
    </Card>
  );
}

export function PCAVisualizationPanel() {
  const [pca, setPca] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [selectedPoint, setSelectedPoint] = useState(null);

  useEffect(() => {
    fetchEmbeddingsPCA()
      .then((res) => {
        setPca(res.data);
        if (res.data.points?.length > 0) {
          setSelectedPoint(res.data.points[0]);
        }
      })
      .catch((err) => setError(err.message))
      .finally(() => setLoading(false));
  }, []);

  const scaledPoints = useMemo(() => {
    const pts = pca?.points || [];
    if (pts.length === 0) return [];
    const xs = pts.map((p) => p.x);
    const ys = pts.map((p) => p.y);
    const minX = Math.min(...xs);
    const maxX = Math.max(...xs);
    const minY = Math.min(...ys);
    const maxY = Math.max(...ys);
    const spanX = maxX - minX || 1;
    const spanY = maxY - minY || 1;

    return pts.map((p) => ({
      ...p,
      cx: 45 + ((p.x - minX) / spanX) * 510,
      cy: 315 - ((p.y - minY) / spanY) * 270,
    }));
  }, [pca]);

  const categories = useMemo(() => {
    const set = new Set((pca?.points || []).map((p) => p.category));
    return Array.from(set);
  }, [pca]);

  if (loading) {
    return <LoadingSpinner label="Computing 2D PCA over active 384-d embeddings..." />;
  }
  if (error) {
    return <ErrorBanner message={error} />;
  }

  return (
    <Card>
      <CardHeader
        title="2D PCA Projection of Corpus Embeddings (Lightweight SVG)"
        subtitle="Compresses 384-dimensional vectors to 2 principal components using NumPy SVD"
        action={
          <Badge tone="indigo">
            <ScatterChart className="h-3 w-3" />
            {pca?.total_points ?? 0} Vectors
          </Badge>
        }
      />
      <div className="space-y-4 p-5">
        {!pca?.available ? (
          <div className="rounded-xl border border-dashed border-line bg-elevated p-6 text-center text-xs text-muted">
            {pca?.reason ||
              "Generate corpus embeddings first to compute the 2D PCA projection."}
          </div>
        ) : (
          <>
            <div className="rounded-xl border border-line bg-elevated p-3 text-xs text-ink">
              <strong>Explained Variance:</strong> PC1 ={" "}
              <span className="font-mono font-semibold">
                {(pca.explained_variance_ratio[0] * 100).toFixed(2)}%
              </span>
              , PC2 ={" "}
              <span className="font-mono font-semibold">
                {(pca.explained_variance_ratio[1] * 100).toFixed(2)}%
              </span>{" "}
              (Cumulative:{" "}
              <span className="font-mono font-semibold">
                {(pca.cumulative_explained_variance * 100).toFixed(2)}%
              </span>
              ).{" "}
              <span className="text-muted">{pca.note}</span>
            </div>

            <div className="flex flex-wrap gap-3 text-xs">
              {categories.map((cat) => (
                <span key={cat} className="inline-flex items-center gap-1.5">
                  <span
                    className="h-2.5 w-2.5 rounded-full"
                    style={{
                      backgroundColor: CATEGORY_COLORS[cat] || "#64748b",
                    }}
                  />
                  <span className="text-ink">{cat}</span>
                </span>
              ))}
            </div>

            <div className="grid gap-5 lg:grid-cols-3">
              <div className="rounded-xl border border-line bg-surface p-3 lg:col-span-2">
                <svg
                  viewBox="0 0 600 360"
                  className="h-auto w-full"
                  role="img"
                  aria-label="2D PCA projection of corpus chunk embeddings"
                >
                  <line
                    x1="40"
                    y1="320"
                    x2="570"
                    y2="320"
                    stroke="#cbd5e1"
                    strokeWidth="1"
                  />
                  <line
                    x1="40"
                    y1="30"
                    x2="40"
                    y2="320"
                    stroke="#cbd5e1"
                    strokeWidth="1"
                  />
                  <text
                    x="300"
                    y="348"
                    textAnchor="middle"
                    fontSize="11"
                    fill="#64748b"
                  >
                    Principal Component 1 ({(pca.explained_variance_ratio[0] * 100).toFixed(1)}%)
                  </text>
                  <text
                    x="16"
                    y="175"
                    textAnchor="middle"
                    fontSize="11"
                    fill="#64748b"
                    transform="rotate(-90 16 175)"
                  >
                    PC2 ({(pca.explained_variance_ratio[1] * 100).toFixed(1)}%)
                  </text>

                  {scaledPoints.map((pt) => {
                    const isSelected =
                      selectedPoint?.chunk_id === pt.chunk_id;
                    const fill = CATEGORY_COLORS[pt.category] || "#64748b";
                    return (
                      <g
                        key={pt.chunk_id}
                        className="cursor-pointer"
                        onClick={() => setSelectedPoint(pt)}
                      >
                        <circle
                          cx={pt.cx}
                          cy={pt.cy}
                          r={isSelected ? 7.5 : 5}
                          fill={fill}
                          fillOpacity={isSelected ? 1 : 0.82}
                          stroke={isSelected ? "#0f172a" : "#ffffff"}
                          strokeWidth={isSelected ? 2 : 1.2}
                        >
                          <title>
                            {pt.policy_id || pt.document_id} #{pt.chunk_index} (
                            {pt.section_heading || ""})
                          </title>
                        </circle>
                      </g>
                    );
                  })}
                </svg>
              </div>

              <div className="rounded-xl border border-line bg-elevated p-4 text-xs">
                <p className="font-semibold text-ink">
                  Selected Chunk Point
                </p>
                {selectedPoint ? (
                  <div className="mt-3 space-y-2">
                    <div className="flex flex-wrap gap-1.5">
                      <Badge tone="indigo">
                        {selectedPoint.policy_id || selectedPoint.document_id}
                      </Badge>
                      <Badge tone="slate">#{selectedPoint.chunk_index}</Badge>
                    </div>
                    <p className="font-semibold text-ink">
                      {selectedPoint.policy_title}
                    </p>
                    <p className="text-muted">
                      {selectedPoint.section_heading || "Section"}
                    </p>
                    <p className="font-mono text-[11px] text-muted">
                      {selectedPoint.chunk_id} • PC=({selectedPoint.x},{" "}
                      {selectedPoint.y}) • norm={selectedPoint.vector_norm}
                    </p>
                    <div className="rounded-lg border border-line bg-surface p-3 text-ink">
                      {selectedPoint.chunk_text_preview}...
                    </div>
                  </div>
                ) : (
                  <p className="mt-2 text-muted">
                    Click any dot in the scatter plot to inspect its chunk.
                  </p>
                )}
              </div>
            </div>
          </>
        )}
      </div>
    </Card>
  );
}

