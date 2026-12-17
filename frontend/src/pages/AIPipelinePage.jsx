import React, { useCallback, useEffect, useState } from "react";
import {
  Bot,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Cpu,
  Database,
  FileSearch,
  GitBranch,
  RefreshCw,
  Scissors,
  Search,
  ShieldCheck,
  Sparkles,
  UploadCloud,
} from "lucide-react";
import {
  fetchChunkStats,
  fetchDocumentStats,
  fetchEmbeddingModelStatus,
  fetchEmbeddingStats,
  fetchIndexStats,
  fetchTokenizerInfo,
  generateChunks,
  generateCorpusEmbeddings,
  syncVectorIndex,
} from "../api/client";
import { Badge } from "../components/ui/Badge";
import { Card, CardHeader } from "../components/ui/Card";
import { ErrorBanner } from "../components/ui/StateViews";

export function AIPipelinePage({ onNavigate }) {
  const [docStats, setDocStats] = useState(null);
  const [chunkStats, setChunkStats] = useState(null);
  const [tokInfo, setTokInfo] = useState(null);
  const [embStats, setEmbStats] = useState(null);
  const [modelStatus, setModelStatus] = useState(null);
  const [indexStats, setIndexStats] = useState(null);
  const [showTechDetails, setShowTechDetails] = useState(false);
  const [busyStage, setBusyStage] = useState(null);
  const [actionMsg, setActionMsg] = useState(null);
  const [error, setError] = useState(null);

  const loadAll = useCallback(async () => {
    setError(null);
    try {
      const [d, c, t, e, m, i] = await Promise.all([
        fetchDocumentStats(),
        fetchChunkStats(),
        fetchTokenizerInfo(),
        fetchEmbeddingStats(),
        fetchEmbeddingModelStatus(),
        fetchIndexStats(),
      ]);
      setDocStats(d.data);
      setChunkStats(c.data);
      setTokInfo(t.data);
      setEmbStats(e.data);
      setModelStatus(m.data);
      setIndexStats(i.data);
    } catch (err) {
      setError(err.message);
    }
  }, []);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  const stages = [
    {
      step: "01",
      title: "Ingestion & Validation",
      phase: "Phase 2",
      icon: UploadCloud,
      metric: `${docStats?.processed_count ?? "—"} / ${docStats?.total_documents ?? "—"} valid docs`,
      detail: "ai/ingestion/validators.py — PDF/DOCX/TXT/MD, 20 MB limit, safe filenames",
    },
    {
      step: "02",
      title: "SHA-256 Deduplication",
      phase: "Phase 2",
      icon: FileSearch,
      metric: `${docStats?.total_pages ?? "—"} PDF pages`,
      detail: "ai/ingestion/storage.py — immutable source originals, SQLite content hashes",
    },
    {
      step: "03",
      title: "NLP Preprocessing",
      phase: "Phase 2",
      icon: Sparkles,
      metric: `${docStats?.total_words?.toLocaleString() ?? "—"} cleaned words`,
      detail: "ai/ingestion/preprocessing.py — NFC normalization preserving numbers & negations",
      linkTo: "nlp-playground",
      linkLabel: "NLP Playground",
    },
    {
      step: "04",
      title: "WordPiece Tokenization",
      phase: "Phase 3",
      icon: Cpu,
      metric: tokInfo ? `${tokInfo.vocab_size.toLocaleString()} vocab • 256 limit` : "WordPiece Fast",
      detail: "ai/chunking/tokenizer.py — sentence-transformers/all-MiniLM-L6-v2 fast tokenizer",
      linkTo: "nlp-playground",
      linkLabel: "Tokenizer",
    },
    {
      step: "05",
      title: "Structure-Aware Chunking",
      phase: "Phase 3",
      icon: Scissors,
      metric: `${chunkStats?.active_chunks ?? "—"} active chunks`,
      detail: "ai/chunking/strategies/structure_aware.py — 200 tok budget / 30 overlap",
      linkTo: "nlp-playground",
      linkLabel: "Chunking Lab",
    },
    {
      step: "06",
      title: "Transformer Inference",
      phase: "Phase 4",
      icon: Cpu,
      metric: modelStatus
        ? `${(modelStatus.active_device || modelStatus.resolved_device || "cpu").toUpperCase()} • 22.71M params`
        : "all-MiniLM-L6-v2",
      detail: "ai/embeddings/model_loader.py & encoder.py — model.eval(), torch.inference_mode()",
      linkTo: "embedding-studio",
      linkLabel: "Embedding Studio",
    },
    {
      step: "07",
      title: "Mean Pooling & L2 Norm",
      phase: "Phase 4",
      icon: ShieldCheck,
      metric: `${embStats?.active_embeddings ?? "—"} unit vectors (384-d)`,
      detail: "ai/embeddings/pooling.py & normalization.py — attention-mask weighted FP32",
      linkTo: "embedding-studio",
      linkLabel: "Similarity",
    },
    {
      step: "08",
      title: "Embedding Registry",
      phase: "Phase 4",
      icon: Database,
      metric: embStats ? `${(embStats.raw_vector_bytes / 1024).toFixed(1)} KB raw float32` : "SQLite + .npy",
      detail: "ai/embeddings/storage.py — transactional BLOB + atomic allow_pickle=False .npy",
    },
    {
      step: "09",
      title: "ChromaDB Vector Index",
      phase: "Phase 5",
      icon: Database,
      metric: indexStats
        ? `${indexStats.chroma_indexed_vectors} / ${indexStats.sqlite_active_embeddings} vectors (${indexStats.in_sync ? "Synced" : "Pending"})`
        : "ChromaDB cosine",
      detail: "ai/retrieval/synchronization.py & index_manager.py — durable SQLite outbox",
      linkTo: "retrieval-lab",
      linkLabel: "Retrieval Lab",
    },
    {
      step: "10",
      title: "Semantic Search",
      phase: "Phase 5",
      icon: Search,
      metric: "Cosine HNSW + SQLite check",
      detail: "ai/retrieval/semantic_search.py — ranked source evidence without LLM fabrication",
      linkTo: "semantic-search",
      linkLabel: "Search Corpus",
    },
  ];

  const handleRunEndToEndSync = async () => {
    setBusyStage("sync");
    setActionMsg(null);
    setError(null);
    try {
      const c = await generateChunks({ strategy: "structure_aware" });
      const e = await generateCorpusEmbeddings({ inputMode: "heading_plus_text" });
      const s = await syncVectorIndex(null, "pipeline_reconcile");
      setActionMsg(
        `Pipeline reconciled cleanly: ${c.data.total_chunks} chunks → ${e.data.total_eligible_chunks} embeddings → ${s.data.chroma_vector_count} Chroma vectors.`
      );
      await loadAll();
    } catch (err) {
      setError(err.message);
    } finally {
      setBusyStage(null);
    }
  };

  return (
    <div className="space-y-6 animate-enter-up">
      {error && <ErrorBanner message={error} onRetry={loadAll} />}

      <Card>
        <CardHeader
          eyebrow="End-to-End Architecture Flow"
          title="Connected 10-Stage Intelligence Pipeline (Phases 1–5 Active)"
          subtitle="Verified data lineage from PDF bytes through ChromaDB cosine retrieval"
          action={
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => setShowTechDetails((v) => !v)}
                className="inline-flex items-center gap-1.5 rounded-md border border-line bg-elevated px-3 py-1.5 text-xs font-medium text-ink"
              >
                {showTechDetails ? (
                  <>
                    <ChevronUp className="h-3.5 w-3.5" /> Hide Module Paths
                  </>
                ) : (
                  <>
                    <ChevronDown className="h-3.5 w-3.5" /> Show Technical Modules
                  </>
                )}
              </button>
              <button
                type="button"
                onClick={handleRunEndToEndSync}
                disabled={busyStage === "sync"}
                className="inline-flex items-center gap-1.5 rounded-md bg-[#141714] px-3.5 py-1.5 font-display text-xs font-semibold text-[#C6F432] disabled:opacity-50 dark:bg-[#C6F432] dark:text-[#141714]"
              >
                <RefreshCw
                  className={`h-3.5 w-3.5 ${busyStage === "sync" ? "animate-spin" : ""}`}
                />
                {busyStage === "sync" ? "Reconciling..." : "Reconcile Full Pipeline"}
              </button>
            </div>
          }
        />

        <div className="space-y-4 p-5">
          {actionMsg && (
            <div className="rounded-md border border-emerald-600/30 bg-emerald-500/10 px-4 py-2.5 text-xs text-emerald-900 dark:text-emerald-200">
              {actionMsg}
            </div>
          )}

          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
            {stages.map((st) => {
              const Icon = st.icon;
              return (
                <div
                  key={st.step}
                  className="flex flex-col justify-between rounded-lg border border-line bg-elevated p-3.5 text-xs"
                >
                  <div>
                    <div className="flex items-center justify-between gap-1">
                      <span className="font-mono text-[11px] font-bold text-pine dark:text-[#C6F432]">
                        {st.step}
                      </span>
                      <Badge tone="neutral">{st.phase}</Badge>
                    </div>
                    <div className="mt-2 flex items-center gap-1.5">
                      <Icon className="h-3.5 w-3.5 shrink-0 text-ink" />
                      <h4 className="font-display font-semibold text-ink">{st.title}</h4>
                    </div>
                    <p className="mt-1.5 font-mono text-[11px] text-ink">{st.metric}</p>
                    {showTechDetails && (
                      <p className="mt-2 border-t border-line pt-2 font-mono text-[10px] leading-relaxed text-muted">
                        {st.detail}
                      </p>
                    )}
                  </div>
                  {st.linkTo && onNavigate && (
                    <button
                      type="button"
                      onClick={() => onNavigate(st.linkTo)}
                      className="mt-3 text-left font-mono text-[11px] font-medium text-pine hover:underline dark:text-[#C6F432]"
                    >
                      Open {st.linkLabel} →
                    </button>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      </Card>

      {/* Upcoming Phases 6-7 */}
      <Card>
        <CardHeader
          eyebrow="Future Work"
          title="Upcoming LLM Synthesis &amp; Enterprise Security (Phases 6–7)"
          action={<GitBranch className="h-4 w-4 text-muted" />}
        />
        <div className="grid gap-4 p-5 sm:grid-cols-2 text-xs">
          <div className="rounded-lg border border-dashed border-line bg-elevated p-4">
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-1.5 font-display font-semibold text-ink">
                <Bot className="h-4 w-4 text-muted" />
                Stage 11: Local LLM &amp; Grounded RAG
              </span>
              <Badge tone="neutral">Phase 6</Badge>
            </div>
            <p className="mt-1.5 leading-relaxed text-muted">
              Open-source local LLM synthesis using retrieved ChromaDB passages, mandatory citations, and unanswerable refusal.
            </p>
          </div>
          <div className="rounded-lg border border-dashed border-line bg-elevated p-4">
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-1.5 font-display font-semibold text-ink">
                <ShieldCheck className="h-4 w-4 text-muted" />
                Stage 12: Auth, RBAC &amp; Guardrails
              </span>
              <Badge tone="neutral">Phase 7</Badge>
            </div>
            <p className="mt-1.5 leading-relaxed text-muted">
              Prompt-injection defense, user authorization beyond metadata filters, and PII redaction.
            </p>
          </div>
        </div>
      </Card>
    </div>
  );
}
