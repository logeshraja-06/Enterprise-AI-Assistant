import React, { memo, useCallback, useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  BookOpen,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Copy,
  Edit3,
  ExternalLink,
  HelpCircle,
  Loader2,
  MessageSquarePlus,
  PanelLeft,
  RefreshCw,
  RotateCcw,
  Send,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Square,
  Trash2,
  Zap,
} from "lucide-react";
import {
  clearAllConversations,
  createConversation,
  deleteConversation,
  fetchConversationDetail,
  fetchConversations,
  fetchLLMStatus,
  fetchRAGStatus,
  loadLLMModel,
  renameOrUpdateConversation,
  streamLLMChat,
  streamRAGChat,
} from "../api/client";
import { MarkdownMessage } from "../components/llm/MarkdownMessage";
import { Badge } from "../components/ui/Badge";
import { ErrorBanner } from "../components/ui/StateViews";

const RAG_STARTER_PROMPTS = [
  {
    label: "PTO & Carryover Rules",
    text: "How many Paid Time Off (PTO) days do full-time Nexora employees receive per calendar year, and how many unused days can carry over?",
  },
  {
    label: "Gift Card Exception",
    text: "Are employees allowed to accept gift cards from a vendor if the value is under $75?",
  },
  {
    label: "Ambiguous Clarification",
    text: "What is the daily meal allowance when traveling for Nexora?",
  },
  {
    label: "Abstention (Out-of-Scope)",
    text: "Does Nexora Technologies offer paid pet bereavement leave if an employee's dog passes away?",
  },
];

const CHAT_STARTER_PROMPTS = [
  {
    label: "Decoder vs. Encoder",
    text: "Explain the architectural difference between MiniLM (encoder embedding model) and Qwen2.5 (decoder LLM) in 3 crisp bullet points.",
  },
  {
    label: "KV Cache & VRAM",
    text: "Why does increasing the context window size increase GPU VRAM usage during autoregressive token generation?",
  },
  {
    label: "JSON Schema Format",
    text: "Return valid JSON with keys `quantization`, `bits_per_weight`, and `benefit` explaining Q4_K_M quantization.",
  },
  {
    label: "Ungrounded Limitation Check",
    text: "How many Paid Time Off days does Nexora Technologies offer per year? (Ungrounded model check)",
  },
];

function StatusPill({ ragStatus, verified }) {
  if (!ragStatus) return null;
  if (ragStatus === "answered" && verified) {
    return (
      <Badge tone="emerald">
        <ShieldCheck className="mr-1 h-3 w-3 inline" /> Verified Grounded
      </Badge>
    );
  }
  if (ragStatus === "insufficient_evidence") {
    return (
      <Badge tone="amber">
        <ShieldAlert className="mr-1 h-3 w-3 inline" /> Insufficient Policy Evidence
      </Badge>
    );
  }
  if (ragStatus === "clarification_required") {
    return (
      <Badge tone="pine">
        <HelpCircle className="mr-1 h-3 w-3 inline" /> Clarification Requested
      </Badge>
    );
  }
  if (ragStatus === "conflicting_evidence") {
    return (
      <Badge tone="amber">
        <AlertTriangle className="mr-1 h-3 w-3 inline" /> Policy Excerpt Conflict
      </Badge>
    );
  }
  return (
    <Badge tone="rose">
      <ShieldAlert className="mr-1 h-3 w-3 inline" /> Unverified / Validation Failed
    </Badge>
  );
}

const CitationCards = memo(function CitationCards({ citations, onOpenDocument }) {
  const [expanded, setExpanded] = useState({});
  if (!citations || citations.length === 0) return null;

  return (
    <div className="mt-3 space-y-2 border-t border-line pt-2.5">
      <p className="font-mono text-[10px] uppercase tracking-wider text-muted">
        Authoritative Policy Citations ({citations.length})
      </p>
      <div className="grid gap-2">
        {citations.map((cit, idx) => {
          const key = `${cit.evidence_id}_${cit.chunk_id}_${idx}`;
          const isOpen = !!expanded[key];
          const statusChanged = cit.source_status && cit.source_status !== "verified_active";
          return (
            <div
              key={key}
              className="rounded-lg border border-line bg-elevated px-3 py-2 text-xs"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-1.5 font-mono text-[11px]">
                  <span className="rounded bg-pine/15 px-1.5 py-0.5 font-semibold text-pine dark:bg-[#C6F432]/15 dark:text-[#C6F432]">
                    [{cit.evidence_id}]
                  </span>
                  <span className="font-semibold text-ink">
                    {cit.policy_id || cit.document_id}
                  </span>
                  <span className="text-muted">
                    • Page {cit.source_page_numbers?.length ? cit.source_page_numbers.join(", ") : "?"}
                  </span>
                  {cit.policy_version && (
                    <span className="text-muted">• {cit.policy_version}</span>
                  )}
                  {statusChanged && (
                    <Badge tone="amber">
                      {cit.source_status === "source_deleted"
                        ? "Source Deleted Since Answer"
                        : "Source Modified Since Answer"}
                    </Badge>
                  )}
                </div>

                <div className="flex items-center gap-2">
                  <span className="font-mono text-[10px] text-muted">
                    Cosine Sim {Number(cit.cosine_similarity || 0).toFixed(3)}
                  </span>
                  <button
                    type="button"
                    onClick={() => setExpanded((p) => ({ ...p, [key]: !p[key] }))}
                    className="inline-flex items-center gap-1 font-mono text-[10.5px] text-muted hover:text-ink"
                  >
                    {isOpen ? (
                      <>
                        <ChevronUp className="h-3 w-3" /> Hide Excerpt
                      </>
                    ) : (
                      <>
                        <ChevronDown className="h-3 w-3" /> Excerpt
                      </>
                    )}
                  </button>
                  {onOpenDocument && !statusChanged && (
                    <button
                      type="button"
                      onClick={() => onOpenDocument("knowledge-base", cit.document_id)}
                      className="inline-flex items-center gap-1 rounded border border-line bg-surface px-2 py-0.5 font-mono text-[10px] text-ink hover:border-pine dark:hover:border-[#C6F432]"
                    >
                      <BookOpen className="h-2.5 w-2.5" /> Open Policy
                    </button>
                  )}
                </div>
              </div>

              <p className="mt-1 truncate text-[11px] text-muted">
                {cit.policy_title} — {cit.section_heading || "Policy Excerpt"}
              </p>

              {isOpen && (
                <div className="mt-2 rounded border border-line bg-surface p-2.5 font-mono text-[11px] leading-relaxed text-ink whitespace-pre-wrap">
                  {cit.excerpt}
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
});

const MessageBubble = memo(function MessageBubble({
  msg,
  isStreamingThis,
  streamingStageLabel,
  onCopy,
  onRegenerate,
  onOpenDocument,
  copiedId,
  disabledActions,
}) {
  const isUser = msg.role === "user";
  const isCancelled = msg.completion_status === "cancelled";
  const isError = msg.completion_status === "error";
  const ragMeta = msg.rag;

  return (
    <div className={`flex ${isUser ? "justify-end" : "justify-start"}`}>
      <div
        className={`max-w-[92%] rounded-xl px-4 py-3 sm:max-w-[84%] ${
          isUser
            ? "bg-[#141714] text-[#F1F4ED] dark:bg-[#C6F432] dark:text-[#141714]"
            : "border border-line bg-surface text-ink"
        }`}
      >
        <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2 font-mono text-[10px] uppercase tracking-wider opacity-85">
          <span>
            {isUser
              ? "You"
              : `${ragMeta ? "Nexora Policy RAG" : "Local Chat"} • ${msg.model_id || "qwen2.5:3b"}`}
          </span>
          <div className="flex flex-wrap items-center gap-1.5">
            {isCancelled && (
              <span className="rounded bg-amber-500/20 px-1.5 py-0.5 text-[9.5px] font-semibold text-amber-600 dark:text-amber-300">
                Stopped
              </span>
            )}
            {isError && (
              <span className="rounded bg-rose-500/20 px-1.5 py-0.5 text-[9.5px] font-semibold text-rose-600 dark:text-rose-300">
                Error
              </span>
            )}
            {isStreamingThis && (
              <span className="inline-flex items-center gap-1 text-amber-600 dark:text-amber-300">
                <Loader2 className="h-2.5 w-2.5 animate-spin" />
                {streamingStageLabel || "Streaming provisional response (verifying upon completion)"}
              </span>
            )}
            {!isUser && !isStreamingThis && ragMeta && (
              <StatusPill ragStatus={ragMeta.rag_status} verified={ragMeta.rag_verified} />
            )}
          </div>
        </div>

        {isUser ? (
          <p className="whitespace-pre-wrap text-[13.5px] leading-relaxed">{msg.content}</p>
        ) : (
          <MarkdownMessage content={msg.content || (isStreamingThis ? "..." : "")} />
        )}

        {!isUser && !isStreamingThis && ragMeta?.was_rewritten && ragMeta?.retrieval_query && (
          <p className="mt-2 font-mono text-[10px] text-muted">
            Follow-up retrieval query: &ldquo;{ragMeta.retrieval_query}&rdquo;
          </p>
        )}

        {!isUser && !isStreamingThis && ragMeta?.citations?.length > 0 && (
          <CitationCards citations={ragMeta.citations} onOpenDocument={onOpenDocument} />
        )}

        {!isUser && !isStreamingThis && (
          <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-line pt-2 font-mono text-[10.5px] text-muted">
            <div className="flex flex-wrap items-center gap-2.5">
              {msg.usage?.eval_count != null && <span>{msg.usage.eval_count} tok</span>}
              {msg.usage?.generation_tokens_per_sec != null && (
                <span>{msg.usage.generation_tokens_per_sec} tok/s</span>
              )}
              {ragMeta?.latency_breakdown_ms?.end_to_end_ms != null && (
                <span>RAG {Math.round(ragMeta.latency_breakdown_ms.end_to_end_ms)} ms</span>
              )}
            </div>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => onCopy(msg.message_id, msg.content)}
                className="inline-flex items-center gap-1 rounded border border-line bg-elevated px-2 py-0.5 text-ink hover:border-muted"
                aria-label="Copy response"
              >
                {copiedId === msg.message_id ? (
                  <>
                    <Check className="h-3 w-3 text-emerald-500" /> Copied
                  </>
                ) : (
                  <>
                    <Copy className="h-3 w-3" /> Copy
                  </>
                )}
              </button>
              {onRegenerate && (
                <button
                  type="button"
                  disabled={disabledActions}
                  onClick={() => onRegenerate(msg)}
                  className="inline-flex items-center gap-1 rounded border border-line bg-elevated px-2 py-0.5 text-ink hover:border-muted disabled:opacity-40"
                  aria-label="Regenerate response"
                >
                  <RotateCcw className="h-3 w-3" /> Regenerate
                </button>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
});

export function AssistantPage({ onNavigate }) {
  const [assistantMode, setAssistantMode] = useState("rag_policy");
  const [retrievalMode, setRetrievalMode] = useState("hybrid_reranked");
  const [llmStatus, setLlmStatus] = useState(null);
  const [ragStatus, setRagStatus] = useState(null);
  const [conversations, setConversations] = useState([]);
  const [activeConvId, setActiveConvId] = useState(null);
  const [messages, setMessages] = useState([]);
  const [selectedModel, setSelectedModel] = useState("qwen2.5:3b");

  const [composerText, setComposerText] = useState("");
  const [streaming, setStreaming] = useState(false);
  const [streamStage, setStreamStage] = useState(null);
  const [warmingUp, setWarmingUp] = useState(false);
  const [loadingConv, setLoadingConv] = useState(false);
  const [error, setError] = useState(null);
  const [lastFailedInput, setLastFailedInput] = useState(null);

  const [copiedId, setCopiedId] = useState(null);
  const [editingId, setEditingId] = useState(null);
  const [editTitle, setEditTitle] = useState("");
  const [deleteConfirmId, setDeleteConfirmId] = useState(null);
  const [clearConfirm, setClearConfirm] = useState(false);
  const [showHistoryMobile, setShowHistoryMobile] = useState(false);

  const abortCtrlRef = useRef(null);
  const scrollContainerRef = useRef(null);
  const isNearBottomRef = useRef(true);
  const textareaRef = useRef(null);

  const loadInitialState = useCallback(async () => {
    try {
      const [stRes, ragRes, convRes] = await Promise.all([
        fetchLLMStatus(),
        fetchRAGStatus().catch(() => ({ data: null })),
        fetchConversations(1, 50),
      ]);
      setLlmStatus(stRes.data);
      if (ragRes.data) setRagStatus(ragRes.data);
      if (stRes.data?.default_model) {
        setSelectedModel(stRes.data.default_model);
      }
      setConversations(convRes.data?.items || []);
    } catch (err) {
      setError(err.message || "Failed to initialize Nexora AI assistant.");
    }
  }, []);

  useEffect(() => {
    loadInitialState();
    return () => {
      abortCtrlRef.current?.abort();
    };
  }, [loadInitialState]);

  const handleSelectConversation = async (convId) => {
    if (streaming) return;
    setActiveConvId(convId);
    setShowHistoryMobile(false);
    setError(null);
    setLoadingConv(true);
    try {
      const res = await fetchConversationDetail(convId);
      setMessages(res.data?.messages || []);
      if (res.data?.model_id) setSelectedModel(res.data.model_id);
      if (res.data?.template_id === "rag_policy_assistant") {
        setAssistantMode("rag_policy");
      } else if (res.data?.template_id === "general_assistant") {
        setAssistantMode("local_chat");
      }
      isNearBottomRef.current = true;
    } catch (err) {
      setError(err.message);
    } finally {
      setLoadingConv(false);
    }
  };

  const handleNewConversation = () => {
    if (streaming) return;
    setActiveConvId(null);
    setMessages([]);
    setError(null);
    setLastFailedInput(null);
    setShowHistoryMobile(false);
  };

  const handleScroll = () => {
    const el = scrollContainerRef.current;
    if (!el) return;
    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    isNearBottomRef.current = distanceFromBottom < 96;
  };

  useEffect(() => {
    const el = scrollContainerRef.current;
    if (el && isNearBottomRef.current) {
      el.scrollTop = el.scrollHeight;
    }
  }, [messages]);

  useEffect(() => {
    const ta = textareaRef.current;
    if (!ta) return;
    ta.style.height = "auto";
    ta.style.height = `${Math.min(160, Math.max(44, ta.scrollHeight))}px`;
  }, [composerText]);

  const handleWarmUp = async () => {
    setWarmingUp(true);
    setError(null);
    try {
      await loadLLMModel(selectedModel, "5m", 4096);
      const [st, rg] = await Promise.all([
        fetchLLMStatus(),
        fetchRAGStatus().catch(() => ({ data: ragStatus })),
      ]);
      setLlmStatus(st.data);
      if (rg.data) setRagStatus(rg.data);
    } catch (err) {
      setError(err.message);
    } finally {
      setWarmingUp(false);
    }
  };

  const sendOrRegenerate = async ({ text, regenerateMsg = null }) => {
    const cleanText = (text || "").trim();
    if (!cleanText && !regenerateMsg) return;
    if (streaming) return;

    const useRag =
      assistantMode === "rag_policy" || Boolean(regenerateMsg?.rag);

    setError(null);
    setLastFailedInput(null);
    setStreamStage(useRag ? "Starting policy retrieval..." : "Generating response...");
    let targetConvId = activeConvId;

    try {
      if (!targetConvId) {
        const created = await createConversation({
          model_id: selectedModel,
          template_id: useRag ? "rag_policy_assistant" : "general_assistant",
        });
        targetConvId = created.data.conversation_id;
        setActiveConvId(targetConvId);
      }
    } catch (err) {
      setError(err.message);
      return;
    }

    const tempAssistantId = `temp_asst_${Date.now()}`;
    if (regenerateMsg) {
      setMessages((prev) =>
        prev.map((m) =>
          m.message_id === regenerateMsg.message_id
            ? { ...m, content: "", completion_status: "streaming", usage: null, rag: null }
            : m
        )
      );
    } else {
      const tempUser = {
        message_id: `temp_user_${Date.now()}`,
        role: "user",
        content: cleanText,
        completion_status: "completed",
      };
      const tempAsst = {
        message_id: tempAssistantId,
        role: "assistant",
        content: "",
        model_id: selectedModel,
        completion_status: "streaming",
      };
      setMessages((prev) => [...prev, tempUser, tempAsst]);
      setComposerText("");
    }

    isNearBottomRef.current = true;
    setStreaming(true);
    const ctrl = new AbortController();
    abortCtrlRef.current = ctrl;
    const activeTargetId = regenerateMsg ? regenerateMsg.message_id : tempAssistantId;

    try {
      if (useRag) {
        await streamRAGChat({
          signal: ctrl.signal,
          payload: {
            question: regenerateMsg ? "Regenerate" : cleanText,
            conversation_id: targetConvId,
            regenerate_message_id: regenerateMsg ? regenerateMsg.message_id : null,
            model_id: selectedModel,
            top_k: 5,
            temperature: 0.1,
            top_p: 0.9,
            top_k_sampling: 20,
            max_output_tokens: 512,
            context_length: 4096,
            retrieval_mode: retrievalMode,
            enable_decomposition: true,
            enable_multi_hop: true,
            enable_compression: true,
          },
          onEvent: (eventName, data) => {
            if (eventName === "stage") {
              setStreamStage(data?.label || data?.stage);
            } else if (eventName === "delta" && data?.text) {
              setMessages((prev) =>
                prev.map((m) =>
                  m.message_id === activeTargetId
                    ? { ...m, content: (m.content || "") + data.text }
                    : m
                )
              );
            } else if (eventName === "completed" && data) {
              setStreamStage(null);
              setMessages((prev) =>
                prev.map((m) =>
                  m.message_id === activeTargetId
                    ? {
                        ...m,
                        content: data.answer || m.content,
                        rag: {
                          rag_run_id: data.run_id,
                          rag_status: data.status,
                          rag_verified: data.verified,
                          citations: data.citations || [],
                          was_rewritten: data.query_analysis?.was_rewritten,
                          retrieval_query: data.query_analysis?.retrieval_query,
                          latency_breakdown_ms: data.latency_breakdown_ms,
                        },
                      }
                    : m
                )
              );
            } else if (eventName === "error") {
              setError(data?.message || "RAG streaming error occurred.");
            }
          },
        });
      } else {
        await streamLLMChat({
          signal: ctrl.signal,
          payload: {
            message: regenerateMsg ? "Regenerate" : cleanText,
            conversation_id: targetConvId,
            regenerate_message_id: regenerateMsg ? regenerateMsg.message_id : null,
            model_id: selectedModel,
            template_id: "general_assistant",
            params: {
              temperature: 0.2,
              top_p: 0.9,
              top_k: 40,
              max_tokens: 512,
              context_length: 4096,
              repeat_penalty: 1.1,
              keep_alive: "5m",
            },
          },
          onEvent: (eventName, data) => {
            if (eventName === "delta" && data?.text) {
              setMessages((prev) =>
                prev.map((m) =>
                  m.message_id === activeTargetId
                    ? { ...m, content: (m.content || "") + data.text }
                    : m
                )
              );
            } else if (eventName === "metrics") {
              setMessages((prev) =>
                prev.map((m) =>
                  m.message_id === activeTargetId ? { ...m, usage: data.metrics } : m
                )
              );
            } else if (eventName === "error") {
              setError(data?.message || "Generation error occurred.");
            }
          },
        });
      }

      const [detailRes, listRes, stRes, rgRes] = await Promise.all([
        fetchConversationDetail(targetConvId),
        fetchConversations(1, 50),
        fetchLLMStatus(),
        fetchRAGStatus().catch(() => ({ data: ragStatus })),
      ]);
      setMessages(detailRes.data?.messages || []);
      setConversations(listRes.data?.items || []);
      setLlmStatus(stRes.data);
      if (rgRes.data) setRagStatus(rgRes.data);
    } catch (err) {
      if (err.isCanceled) {
        try {
          const [detailRes, listRes] = await Promise.all([
            fetchConversationDetail(targetConvId),
            fetchConversations(1, 50),
          ]);
          setMessages(detailRes.data?.messages || []);
          setConversations(listRes.data?.items || []);
        } catch {
          // Keep current partial bubble
        }
      } else {
        setError(err.message || "Streaming generation failed.");
        setLastFailedInput(cleanText);
        setMessages((prev) =>
          prev.map((m) =>
            m.message_id === activeTargetId
              ? {
                  ...m,
                  content: m.content || `[Error: ${err.message}]`,
                  completion_status: "error",
                }
              : m
          )
        );
      }
    } finally {
      setStreaming(false);
      setStreamStage(null);
      abortCtrlRef.current = null;
    }
  };

  const handleStop = () => abortCtrlRef.current?.abort();

  const handleCopy = (id, text) => {
    navigator.clipboard?.writeText(text || "").then(() => {
      setCopiedId(id);
      setTimeout(() => setCopiedId(null), 1600);
    });
  };

  const handleRenameSubmit = async (convId) => {
    if (!editTitle.trim()) {
      setEditingId(null);
      return;
    }
    try {
      await renameOrUpdateConversation(convId, { title: editTitle.trim() });
      const res = await fetchConversations(1, 50);
      setConversations(res.data?.items || []);
    } catch (err) {
      setError(err.message);
    } finally {
      setEditingId(null);
    }
  };

  const handleDeleteConversation = async (convId) => {
    try {
      await deleteConversation(convId);
      if (activeConvId === convId) {
        setActiveConvId(null);
        setMessages([]);
      }
      const res = await fetchConversations(1, 50);
      setConversations(res.data?.items || []);
    } catch (err) {
      setError(err.message);
    } finally {
      setDeleteConfirmId(null);
    }
  };

  const handleClearAll = async () => {
    try {
      await clearAllConversations();
      setConversations([]);
      setActiveConvId(null);
      setMessages([]);
    } catch (err) {
      setError(err.message);
    } finally {
      setClearConfirm(false);
    }
  };

  const installedModels = llmStatus?.installed_model_ids?.length
    ? llmStatus.installed_model_ids
    : ["qwen2.5:3b"];
  const isOllamaReady = Boolean(llmStatus?.available && llmStatus?.default_model_installed);
  const runningModels = llmStatus?.running_models || [];
  const activeLoadedInfo = runningModels.find((r) => r.name === selectedModel);
  const isRagMode = assistantMode === "rag_policy";
  const starterPrompts = isRagMode ? RAG_STARTER_PROMPTS : CHAT_STARTER_PROMPTS;

  return (
    <div className="flex flex-col gap-4 animate-enter-up">
      {/* Mode Banner & Switcher */}
      <div
        className={`flex flex-col gap-3 rounded-[10px] border px-4 py-2.5 text-xs sm:flex-row sm:items-center sm:justify-between ${
          isRagMode
            ? "border-emerald-600/30 bg-emerald-500/10 text-emerald-950 dark:text-emerald-200"
            : "border-amber-600/30 bg-amber-500/10 text-amber-950 dark:text-amber-200"
        }`}
      >
        <div className="flex items-start gap-2.5 sm:flex-1 sm:items-center">
          {isRagMode ? (
            <>
              <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600 dark:text-[#C6F432] sm:mt-0" />
              <span className="leading-relaxed">
                <strong>Company Policy Assistant (RAG Grounded Mode)</strong> — Answers cite retrieved Nexora evidence from {ragStatus?.indexed_vectors ?? 54} active policy vectors and abstain when evidence is insufficient.
              </span>
            </>
          ) : (
            <>
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600 dark:text-amber-400 sm:mt-0" />
              <span className="leading-relaxed">
                <strong>Local LLM Chat (Ungrounded Playground)</strong> — Generates strictly from local Qwen2.5 weights without searching Nexora policies. Not authoritative.
              </span>
            </>
          )}
        </div>

        <div className="flex shrink-0 flex-wrap items-center gap-1.5 self-start sm:self-auto rounded-lg border border-line bg-surface p-1">
          {isRagMode && (
            <select
              value={retrievalMode}
              disabled={streaming}
              onChange={(e) => setRetrievalMode(e.target.value)}
              aria-label="RAG Retrieval Mode"
              className="rounded-md border border-line bg-elevated px-2 py-1 font-mono text-[10.5px] text-ink"
            >
              <option value="hybrid_reranked">Hybrid + Rerank (Default)</option>
              <option value="hybrid_rrf">Hybrid RRF</option>
              <option value="sparse_only">BM25 Sparse</option>
              <option value="dense_only">Dense Chroma</option>
            </select>
          )}
          <button
            type="button"
            disabled={streaming}
            onClick={() => setAssistantMode("rag_policy")}
            className={`rounded-md px-2.5 py-1 font-mono text-[11px] font-medium transition ${
              isRagMode
                ? "bg-[#141714] text-[#C6F432] dark:bg-[#C6F432] dark:text-[#141714]"
                : "text-muted hover:text-ink"
            }`}
          >
            Company Policy RAG
          </button>
          <button
            type="button"
            disabled={streaming}
            onClick={() => setAssistantMode("local_chat")}
            className={`rounded-md px-2.5 py-1 font-mono text-[11px] font-medium transition ${
              !isRagMode
                ? "bg-amber-600 text-white"
                : "text-muted hover:text-ink"
            }`}
          >
            Local LLM Chat
          </button>
        </div>
      </div>

      {/* Main Split Chat Container */}
      <div className="grid min-h-[640px] overflow-hidden rounded-[12px] border border-line bg-surface lg:grid-cols-12">
        {/* Conversation History Sidebar */}
        <aside
          className={`${
            showHistoryMobile ? "flex" : "hidden"
          } flex-col border-b border-line bg-elevated lg:col-span-3 lg:flex lg:border-b-0 lg:border-r`}
        >
          <div className="flex items-center justify-between gap-2 border-b border-line p-3.5">
            <button
              type="button"
              onClick={handleNewConversation}
              disabled={streaming}
              className="inline-flex flex-1 items-center justify-center gap-1.5 rounded-[7px] bg-[#141714] px-3 py-2 font-display text-xs font-semibold text-[#C6F432] transition hover:opacity-90 disabled:opacity-40 dark:bg-[#C6F432] dark:text-[#141714]"
            >
              <MessageSquarePlus className="h-3.5 w-3.5" /> New Conversation
            </button>
            {conversations.length > 0 && (
              <button
                type="button"
                onClick={() => setClearConfirm(true)}
                title="Clear all conversations"
                aria-label="Clear all conversations"
                className="rounded-[7px] border border-line bg-surface p-2 text-muted hover:text-rose-600"
              >
                <Trash2 className="h-3.5 w-3.5" />
              </button>
            )}
          </div>

          {clearConfirm && (
            <div className="border-b border-line bg-rose-500/10 p-3 text-xs">
              <p className="font-medium text-ink">Delete all conversation history?</p>
              <div className="mt-2 flex gap-2">
                <button
                  type="button"
                  onClick={handleClearAll}
                  className="rounded bg-rose-600 px-2.5 py-1 font-medium text-white"
                >
                  Confirm Clear
                </button>
                <button
                  type="button"
                  onClick={() => setClearConfirm(false)}
                  className="rounded border border-line bg-surface px-2.5 py-1 text-ink"
                >
                  Cancel
                </button>
              </div>
            </div>
          )}

          <div className="flex-1 space-y-1 overflow-y-auto p-2.5 max-h-[540px]">
            {conversations.length === 0 ? (
              <p className="px-2 py-8 text-center text-xs text-muted">
                No conversations saved yet. Ask a Nexora policy question to start.
              </p>
            ) : (
              conversations.map((conv) => {
                const isActive = conv.conversation_id === activeConvId;
                return (
                  <div
                    key={conv.conversation_id}
                    className={`group rounded-lg border px-2.5 py-2 text-xs transition ${
                      isActive
                        ? "border-pine bg-surface dark:border-[#C6F432]"
                        : "border-transparent hover:border-line hover:bg-surface/60"
                    }`}
                  >
                    {editingId === conv.conversation_id ? (
                      <div className="flex items-center gap-1">
                        <input
                          type="text"
                          value={editTitle}
                          onChange={(e) => setEditTitle(e.target.value)}
                          onKeyDown={(e) => {
                            if (e.key === "Enter") handleRenameSubmit(conv.conversation_id);
                            if (e.key === "Escape") setEditingId(null);
                          }}
                          autoFocus
                          className="w-full rounded border border-line bg-elevated px-2 py-1 text-xs text-ink"
                        />
                        <button
                          type="button"
                          onClick={() => handleRenameSubmit(conv.conversation_id)}
                          aria-label="Save title"
                          className="rounded bg-pine px-2 py-1 text-[10px] text-white dark:bg-[#C6F432] dark:text-[#141714]"
                        >
                          Save
                        </button>
                      </div>
                    ) : (
                      <div className="flex items-start justify-between gap-2">
                        <button
                          type="button"
                          onClick={() => handleSelectConversation(conv.conversation_id)}
                          className="min-w-0 flex-1 text-left"
                        >
                          <p className="truncate font-medium text-ink">{conv.title}</p>
                          <p className="mt-0.5 font-mono text-[10px] text-muted">
                            {conv.template_id === "rag_policy_assistant" ? "RAG Policy" : "Chat"} •{" "}
                            {conv.message_count ?? 0} msg
                          </p>
                        </button>
                        <div className="flex shrink-0 items-center gap-1 opacity-100 lg:opacity-0 lg:group-hover:opacity-100">
                          <button
                            type="button"
                            aria-label="Rename conversation"
                            onClick={() => {
                              setEditingId(conv.conversation_id);
                              setEditTitle(conv.title);
                            }}
                            className="rounded p-1 text-muted hover:text-ink"
                          >
                            <Edit3 className="h-3 w-3" />
                          </button>
                          <button
                            type="button"
                            aria-label="Delete conversation"
                            onClick={() => setDeleteConfirmId(conv.conversation_id)}
                            className="rounded p-1 text-muted hover:text-rose-600"
                          >
                            <Trash2 className="h-3 w-3" />
                          </button>
                        </div>
                      </div>
                    )}

                    {deleteConfirmId === conv.conversation_id && (
                      <div className="mt-2 flex items-center justify-between gap-2 rounded border border-rose-500/30 bg-rose-500/10 px-2 py-1.5">
                        <span className="text-[11px] text-ink">Delete?</span>
                        <div className="flex gap-1.5">
                          <button
                            type="button"
                            onClick={() => handleDeleteConversation(conv.conversation_id)}
                            className="rounded bg-rose-600 px-2 py-0.5 text-[10px] text-white"
                          >
                            Delete
                          </button>
                          <button
                            type="button"
                            onClick={() => setDeleteConfirmId(null)}
                            className="rounded border border-line bg-surface px-2 py-0.5 text-[10px] text-ink"
                          >
                            Cancel
                          </button>
                        </div>
                      </div>
                    )}
                  </div>
                );
              })
            )}
          </div>
        </aside>

        {/* Main Chat Area */}
        <section className="flex flex-col lg:col-span-9">
          {/* Top Model & Residency Bar */}
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line bg-elevated px-4 py-2.5 text-xs">
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => setShowHistoryMobile((v) => !v)}
                className="inline-flex items-center gap-1 rounded border border-line bg-surface px-2 py-1 text-xs text-ink lg:hidden"
              >
                <PanelLeft className="h-3.5 w-3.5" /> History ({conversations.length})
              </button>

              <select
                value={selectedModel}
                onChange={(e) => setSelectedModel(e.target.value)}
                disabled={streaming}
                aria-label="Select local LLM model"
                className="rounded-[7px] border border-line bg-surface px-2.5 py-1 font-mono text-xs text-ink"
              >
                {installedModels.map((m) => (
                  <option key={m} value={m}>
                    {m}
                  </option>
                ))}
              </select>

              <Badge tone={isOllamaReady ? "emerald" : "rose"}>
                {llmStatus?.available
                  ? activeLoadedInfo
                    ? `Warm (${activeLoadedInfo.placement.toUpperCase()})`
                    : "Ollama Ready (Cold)"
                  : "Ollama Offline"}
              </Badge>
              {isRagMode && (
                <Badge tone={ragStatus?.index_ready ? "pine" : "amber"}>
                  {ragStatus?.index_ready
                    ? `Index Synced (${ragStatus.indexed_vectors} vectors)`
                    : "Index Checking..."}
                </Badge>
              )}
            </div>

            <div className="flex items-center gap-2">
              {onNavigate && (
                <button
                  type="button"
                  onClick={() => onNavigate("retrieval-lab")}
                  className="hidden sm:inline-flex items-center gap-1 rounded-[7px] border border-line bg-surface px-2.5 py-1 font-mono text-[11px] text-ink hover:border-pine dark:hover:border-[#C6F432]"
                >
                  <ExternalLink className="h-3 w-3" /> RAG Studio
                </button>
              )}
              <button
                type="button"
                onClick={handleWarmUp}
                disabled={warmingUp || streaming || !llmStatus?.available}
                className="inline-flex items-center gap-1.5 rounded-[7px] border border-line bg-surface px-2.5 py-1 font-mono text-[11px] text-ink hover:border-pine disabled:opacity-40 dark:hover:border-[#C6F432]"
              >
                {warmingUp ? (
                  <RefreshCw className="h-3 w-3 animate-spin" />
                ) : (
                  <Zap className="h-3 w-3 text-pine dark:text-[#C6F432]" />
                )}
                {warmingUp ? "Warming..." : activeLoadedInfo ? "Model Warm" : "Warm Up"}
              </button>
            </div>
          </div>

          {error && (
            <div className="p-3">
              <ErrorBanner
                title="Assistant Runtime Error"
                message={error}
                onRetry={
                  lastFailedInput
                    ? () => sendOrRegenerate({ text: lastFailedInput })
                    : loadInitialState
                }
              />
            </div>
          )}

          {/* Message Feed */}
          <div
            ref={scrollContainerRef}
            onScroll={handleScroll}
            className="flex flex-1 flex-col space-y-4 overflow-y-auto p-4 sm:p-6 min-h-[340px] lg:max-h-[540px]"
          >
            {loadingConv ? (
              <div className="my-auto py-12 text-center text-xs text-muted">
                Loading conversation history...
              </div>
            ) : messages.length === 0 ? (
              <div className="mx-auto flex w-full max-w-2xl flex-col items-center py-6 sm:my-auto sm:py-8 text-center">
                <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-[#141714] text-[#C6F432] dark:bg-[#C6F432] dark:text-[#141714]">
                  {isRagMode ? <ShieldCheck className="h-5 w-5" /> : <Sparkles className="h-5 w-5" />}
                </div>
                <h3 className="mt-3.5 font-display text-lg sm:text-xl font-bold text-ink">
                  {isRagMode
                    ? "Nexora Policy RAG Assistant"
                    : "Local Streaming LLM Chat"}
                </h3>
                <p className="mt-1.5 max-w-lg text-xs leading-relaxed text-muted">
                  {isRagMode
                    ? "Ask questions across 8 Nexora company policies. Retrieves ChromaDB & SQLite evidence, verifies numeric/citation consistency via Qwen2.5, and abstains when evidence is lacking."
                    : "General ungrounded experimentation with local Ollama Qwen2.5 weights and persistent SQLite conversation history."}
                </p>

                <div className="mt-5 grid w-full gap-2.5 text-left sm:grid-cols-2">
                  {starterPrompts.map((sp) => (
                    <button
                      key={sp.label}
                      type="button"
                      onClick={() => sendOrRegenerate({ text: sp.text })}
                      disabled={streaming || !llmStatus?.available}
                      className="rounded-lg border border-line bg-elevated p-3 text-xs transition hover:border-pine disabled:opacity-40 dark:hover:border-[#C6F432]"
                    >
                      <span className="font-mono text-[10.5px] font-semibold uppercase text-pine dark:text-[#C6F432]">
                        {sp.label}
                      </span>
                      <p className="mt-1 line-clamp-2 text-ink">{sp.text}</p>
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              messages.map((msg, idx) => (
                <MessageBubble
                  key={msg.message_id}
                  msg={msg}
                  isStreamingThis={
                    streaming && idx === messages.length - 1 && msg.role === "assistant"
                  }
                  streamingStageLabel={streamStage}
                  onCopy={handleCopy}
                  onOpenDocument={onNavigate}
                  copiedId={copiedId}
                  disabledActions={streaming}
                  onRegenerate={
                    msg.role === "assistant" && !msg.message_id.startsWith("temp_")
                      ? (target) => sendOrRegenerate({ text: "", regenerateMsg: target })
                      : null
                  }
                />
              ))
            )}
          </div>

          {/* Composer */}
          <div className="border-t border-line bg-elevated p-3 sm:p-4">
            <form
              onSubmit={(e) => {
                e.preventDefault();
                sendOrRegenerate({ text: composerText });
              }}
              className="flex items-end gap-2.5"
            >
              <textarea
                ref={textareaRef}
                rows={1}
                value={composerText}
                onChange={(e) => setComposerText(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    sendOrRegenerate({ text: composerText });
                  }
                }}
                placeholder={
                  isRagMode
                    ? "Ask a Nexora company policy question (e.g., PTO, meal limits, security)..."
                    : "Ask a general ungrounded question..."
                }
                aria-label="Assistant message input"
                disabled={streaming}
                className="flex-1 resize-none rounded-lg border border-line bg-surface px-3.5 py-2.5 text-sm text-ink placeholder:text-muted focus:border-pine focus:outline-none dark:focus:border-[#C6F432]"
              />
              {streaming ? (
                <button
                  type="button"
                  onClick={handleStop}
                  className="inline-flex h-[42px] shrink-0 items-center gap-1.5 rounded-lg bg-rose-600 px-4 font-display text-xs font-semibold text-white hover:bg-rose-500"
                >
                  <Square className="h-3.5 w-3.5 fill-current" /> Stop
                </button>
              ) : (
                <button
                  type="submit"
                  disabled={!composerText.trim() || !llmStatus?.available}
                  className="inline-flex h-[42px] shrink-0 items-center gap-1.5 rounded-lg bg-[#141714] px-4 font-display text-xs font-semibold text-[#C6F432] transition hover:opacity-90 disabled:opacity-40 dark:bg-[#C6F432] dark:text-[#141714]"
                >
                  <Send className="h-3.5 w-3.5" /> Send
                </button>
              )}
            </form>
          </div>
        </section>
      </div>
    </div>
  );
}
