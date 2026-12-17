import React, { useEffect, useState } from "react";
import { BarChart3, Cpu, FlaskConical, Play, Scissors } from "lucide-react";
import {
  compareChunkingStrategies,
  fetchTokenizerInfo,
  previewChunks,
  runNLPPreprocess,
  runTokenize,
} from "../api/client";
import { Badge } from "../components/ui/Badge";
import { Card, CardHeader } from "../components/ui/Card";
import { ErrorBanner, LoadingSpinner } from "../components/ui/StateViews";

export function NLPPlaygroundPage() {
  const [subTab, setSubTab] = useState("tokenizer");
  const [tokInfo, setTokInfo] = useState(null);

  // Tokenization state
  const [tokText, setTokText] = useState(
    "Effective 2026-01-01: employees must NOT submit claims older than 60 days."
  );
  const [tokResult, setTokResult] = useState(null);
  const [tokLoading, setTokLoading] = useState(false);

  // Chunking preview & compare state
  const [chunkText, setChunkText] = useState(
    `1. Purpose and Scope\nFull-time employees receive 20 business days of Paid Time Off per calendar year.\n\n2. Carryover Limit\nUp to 5 unused PTO days may be carried over and must be used by March 31.`
  );
  const [chunkStrategy, setChunkStrategy] = useState("structure_aware");
  const [chunkSize, setChunkSize] = useState(100);
  const [chunkOverlap, setChunkOverlap] = useState(20);
  const [chunkPreview, setChunkPreview] = useState(null);
  const [chunkComparison, setChunkComparison] = useState(null);
  const [comparing, setComparing] = useState(false);

  // NLP Preprocessing state
  const [nlpText, setNlpText] = useState(
    "POL-HR-001 (v2.1):   Employees   must NOT submit expenses\u200b older than 60 days. Meal per diem is $50/day."
  );
  const [pdfMode, setPdfMode] = useState(false);
  const [nlpResult, setNlpResult] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    fetchTokenizerInfo()
      .then((res) => setTokInfo(res.data))
      .catch(() => {});
  }, []);

  const handleTokenize = async () => {
    setTokLoading(true);
    setError(null);
    try {
      const res = await runTokenize(tokText, {
        includeSpecialTokens: true,
        includePaddingTruncationDemo: true,
        demoMaxLength: 12,
      });
      setTokResult(res.data);
    } catch (err) {
      setError(err.message);
    } finally {
      setTokLoading(false);
    }
  };

  const handleChunkPreview = async () => {
    setError(null);
    try {
      const res = await previewChunks({
        text: chunkText,
        title: "Sample Policy Extract",
        strategy: chunkStrategy,
        chunkSizeTokens: chunkSize,
        chunkOverlapTokens: chunkOverlap,
        minChunkTokens: 20,
      });
      setChunkPreview(res.data);
    } catch (err) {
      setError(err.message);
    }
  };

  const handleCompare = async () => {
    setComparing(true);
    setError(null);
    try {
      const res = await compareChunkingStrategies({
        chunkSizeTokens: 200,
        chunkOverlapTokens: 30,
        minChunkTokens: 40,
      });
      setChunkComparison(res.data);
    } catch (err) {
      setError(err.message);
    } finally {
      setComparing(false);
    }
  };

  const handlePreprocess = async () => {
    setError(null);
    try {
      const res = await runNLPPreprocess(nlpText, pdfMode);
      setNlpResult(res.data);
    } catch (err) {
      setError(err.message);
    }
  };

  return (
    <div className="space-y-6 animate-enter-up">
      {error && <ErrorBanner message={error} />}

      <div className="flex flex-wrap gap-2 border-b border-line pb-3">
        {[
          { id: "tokenizer", label: "WordPiece Tokenization", icon: Cpu },
          { id: "chunking", label: "Chunking & Strategy Compare", icon: Scissors },
          { id: "preprocessing", label: "NLP Preprocessing", icon: FlaskConical },
        ].map((t) => {
          const Icon = t.icon;
          const active = subTab === t.id;
          return (
            <button
              key={t.id}
              type="button"
              onClick={() => setSubTab(t.id)}
              className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition ${
                active
                  ? "bg-[#141714] text-[#C6F432] dark:bg-[#C6F432] dark:text-[#141714]"
                  : "border border-line bg-surface text-muted hover:text-ink"
              }`}
            >
              <Icon className="h-3.5 w-3.5" />
              {t.label}
            </button>
          );
        })}
      </div>

      {subTab === "tokenizer" && (
        <Card>
          <CardHeader
            eyebrow="Phase 3 Educational Playground"
            title="MiniLM WordPiece Tokenizer"
            subtitle="Inspect real WordPiece subwords, token IDs, character offsets, and vocabulary limits"
            action={
              <Badge tone="pine">
                {tokInfo?.vocab_size?.toLocaleString() || "30,522"} vocab • 256 limit
              </Badge>
            }
          />
          <div className="space-y-4 p-5 text-xs">
            <textarea
              rows={3}
              value={tokText}
              onChange={(e) => setTokText(e.target.value)}
              className="w-full rounded-md border border-line bg-elevated p-3 font-mono text-xs text-ink"
            />
            <button
              type="button"
              onClick={handleTokenize}
              disabled={tokLoading}
              className="inline-flex items-center gap-1.5 rounded-md bg-pine px-4 py-2 font-medium text-white dark:bg-[#C6F432] dark:text-[#141714]"
            >
              <Play className="h-3.5 w-3.5" />
              {tokLoading ? "Tokenizing..." : "Run Tokenizer"}
            </button>

            {tokResult && (
              <div className="space-y-3 border-t border-line pt-4">
                <p className="font-mono text-muted">
                  Chars: <strong className="text-ink">{tokResult.character_count}</strong> •
                  Words: <strong className="text-ink">{tokResult.word_count}</strong> •
                  Tokens: <strong className="text-ink">{tokResult.token_count}</strong> •{" "}
                  Latency: {tokResult.tokenization_latency_ms} ms
                </p>
                <div className="flex flex-wrap gap-1.5">
                  {tokResult.tokens.map((t, idx) => (
                    <span
                      key={idx}
                      className="rounded border border-line bg-elevated px-2 py-0.5 font-mono text-[11px] text-ink"
                      title={`id=${t.token_id}`}
                    >
                      {t.token} <span className="text-muted">({t.token_id})</span>
                    </span>
                  ))}
                </div>
              </div>
            )}
          </div>
        </Card>
      )}

      {subTab === "chunking" && (
        <div className="space-y-6">
          <Card>
            <CardHeader
              eyebrow="Preview Only (No DB Mutation)"
              title="Interactive Chunking Playground"
              action={<Badge tone="neutral">Isolated Preview</Badge>}
            />
            <div className="space-y-4 p-5 text-xs">
              <textarea
                rows={4}
                value={chunkText}
                onChange={(e) => setChunkText(e.target.value)}
                className="w-full rounded-md border border-line bg-elevated p-3 font-mono text-xs text-ink"
              />
              <div className="flex flex-wrap items-center gap-3">
                <select
                  value={chunkStrategy}
                  onChange={(e) => setChunkStrategy(e.target.value)}
                  className="rounded-md border border-line bg-elevated px-2.5 py-1.5 text-xs text-ink"
                >
                  <option value="structure_aware">structure_aware</option>
                  <option value="recursive">recursive</option>
                  <option value="fixed_size">fixed_size</option>
                </select>
                <label className="flex items-center gap-1.5 font-mono">
                  Size:
                  <input
                    type="number"
                    value={chunkSize}
                    onChange={(e) => setChunkSize(Number(e.target.value))}
                    className="w-16 rounded border border-line bg-elevated px-2 py-1 text-ink"
                  />
                </label>
                <label className="flex items-center gap-1.5 font-mono">
                  Overlap:
                  <input
                    type="number"
                    value={chunkOverlap}
                    onChange={(e) => setChunkOverlap(Number(e.target.value))}
                    className="w-16 rounded border border-line bg-elevated px-2 py-1 text-ink"
                  />
                </label>
                <button
                  type="button"
                  onClick={handleChunkPreview}
                  className="inline-flex items-center gap-1.5 rounded-md bg-pine px-4 py-1.5 font-medium text-white dark:bg-[#C6F432] dark:text-[#141714]"
                >
                  Generate Preview
                </button>
              </div>
              {chunkPreview && (
                <div className="space-y-2 border-t border-line pt-4">
                  <p className="font-mono text-muted">
                    Generated {chunkPreview.total_chunks} preview chunks in{" "}
                    {chunkPreview.latency_ms} ms:
                  </p>
                  {chunkPreview.chunks.map((c) => (
                    <div
                      key={c.chunk_index}
                      className="rounded border border-line bg-elevated p-3"
                    >
                      <div className="flex justify-between font-mono text-[11px] text-muted">
                        <span>Chunk #{c.chunk_index + 1} • {c.section_heading || "Body"}</span>
                        <span>{c.token_count} tokens</span>
                      </div>
                      <p className="mt-1 whitespace-pre-wrap text-ink">{c.chunk_text}</p>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </Card>

          <Card>
            <CardHeader
              title="Live Corpus Strategy Comparison"
              action={
                <button
                  type="button"
                  onClick={handleCompare}
                  disabled={comparing}
                  className="inline-flex items-center gap-1.5 rounded-md border border-line bg-elevated px-3 py-1.5 text-xs font-medium text-ink"
                >
                  <BarChart3 className="h-3.5 w-3.5" />
                  {comparing ? "Comparing..." : "Compare 3 Strategies"}
                </button>
              }
            />
            <div className="p-5 text-xs">
              {comparing && <LoadingSpinner label="Comparing fixed_size, recursive, and structure_aware..." />}
              {chunkComparison && (
                <div className="overflow-x-auto">
                  <table className="w-full border-collapse text-left font-mono text-[11px]">
                    <thead>
                      <tr className="border-b border-line bg-elevated text-muted">
                        <th className="px-3 py-2">Strategy</th>
                        <th className="px-3 py-2">Chunks</th>
                        <th className="px-3 py-2">Avg Tokens</th>
                        <th className="px-3 py-2">Coverage</th>
                        <th className="px-3 py-2">Time (ms)</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-line">
                      {chunkComparison.strategies.map((s) => (
                        <tr key={s.strategy}>
                          <td className="px-3 py-2 font-semibold">{s.strategy}</td>
                          <td className="px-3 py-2">{s.total_chunks}</td>
                          <td className="px-3 py-2">{s.avg_tokens}</td>
                          <td className="px-3 py-2">{Math.round(s.average_source_coverage_ratio * 100)}%</td>
                          <td className="px-3 py-2">{s.generation_time_ms}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          </Card>
        </div>
      )}

      {subTab === "preprocessing" && (
        <Card>
          <CardHeader
            eyebrow="Phase 2 Rule-Based Cleaning"
            title="Lossless NLP Preprocessing Playground"
            subtitle="Normalizes Unicode NFC and whitespace while protecting dates, currency, policy IDs, and negation words"
          />
          <div className="space-y-4 p-5 text-xs">
            <textarea
              rows={3}
              value={nlpText}
              onChange={(e) => setNlpText(e.target.value)}
              className="w-full rounded-md border border-line bg-elevated p-3 font-mono text-xs text-ink"
            />
            <div className="flex flex-wrap items-center justify-between gap-3">
              <label className="inline-flex items-center gap-2 text-muted">
                <input
                  type="checkbox"
                  checked={pdfMode}
                  onChange={(e) => setPdfMode(e.target.checked)}
                />
                Repair PDF hyphen line wraps
              </label>
              <button
                type="button"
                onClick={handlePreprocess}
                className="rounded-md bg-pine px-4 py-2 font-medium text-white dark:bg-[#C6F432] dark:text-[#141714]"
              >
                Run Backend Cleaning
              </button>
            </div>
            {nlpResult && (
              <div className="grid gap-4 border-t border-line pt-4 lg:grid-cols-2">
                <div className="rounded border border-line bg-elevated p-3">
                  <p className="font-mono text-[11px] text-muted">
                    Raw ({nlpResult.raw_char_count} chars)
                  </p>
                  <pre className="mt-1 whitespace-pre-wrap text-ink">{nlpResult.raw_text}</pre>
                </div>
                <div className="rounded border border-line bg-elevated p-3">
                  <p className="font-mono text-[11px] text-pine dark:text-[#C6F432]">
                    Cleaned ({nlpResult.cleaned_char_count} chars • {nlpResult.preprocessing_time_ms} ms)
                  </p>
                  <pre className="mt-1 whitespace-pre-wrap text-ink">{nlpResult.cleaned_text}</pre>
                </div>
              </div>
            )}
          </div>
        </Card>
      )}
    </div>
  );
}

