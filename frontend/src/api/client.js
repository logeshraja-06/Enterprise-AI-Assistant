const DEFAULT_API_BASE = "http://127.0.0.1:8000";

export const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || DEFAULT_API_BASE
).replace(/\/+$/, "");

async function apiRequest(path, options = {}, timeoutMs = 15000) {
  const controller = new AbortController();
  const externalSignal = options.signal;
  const onExternalAbort = () => controller.abort();
  if (externalSignal) {
    if (externalSignal.aborted) {
      controller.abort();
    } else {
      externalSignal.addEventListener("abort", onExternalAbort, { once: true });
    }
  }
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  const startedAt = performance.now();

  try {
    const response = await fetch(`${API_BASE_URL}${path}`, {
      headers: {
        Accept: "application/json",
        ...(options.headers || {}),
      },
      ...options,
      signal: controller.signal,
    });

    const latencyMs = Math.round(performance.now() - startedAt);
    const payload = await response.json().catch(() => null);

    if (!response.ok) {
      const message =
        payload?.error?.message ||
        payload?.detail ||
        `Request failed with HTTP ${response.status}`;
      const error = new Error(message);
      error.status = response.status;
      error.code = payload?.error?.code || `HTTP_${response.status}`;
      throw error;
    }

    return { data: payload, latencyMs };
  } catch (err) {
    if (err.name === "AbortError") {
      if (externalSignal?.aborted) {
        const cancelErr = new Error("Search superseded.");
        cancelErr.isCanceled = true;
        throw cancelErr;
      }
      throw new Error("Backend request timed out.");
    }
    throw err;
  } finally {
    clearTimeout(timer);
    if (externalSignal) {
      externalSignal.removeEventListener("abort", onExternalAbort);
    }
  }
}

export function fetchHealth() {
  return apiRequest("/api/health", { method: "GET" }, 5000);
}

export function fetchSystemInfo() {
  return apiRequest("/api/system/info", { method: "GET" }, 5000);
}

export function fetchPolicies() {
  return apiRequest("/api/policies", { method: "GET" }, 5000);
}

export function fetchPolicyDetail(policyId) {
  return apiRequest(
    `/api/policies/${encodeURIComponent(policyId)}`,
    { method: "GET" },
    5000
  );
}

export function fetchEvaluationQuestions() {
  return apiRequest("/api/evaluation/questions", { method: "GET" }, 5000);
}

// ---------------------------------------------------------------------------
// Phase 2 Document Ingestion & NLP Preprocessing APIs
// ---------------------------------------------------------------------------

export function fetchDocuments({
  page = 1,
  pageSize = 20,
  search = "",
  status = "",
  fileType = "",
  sourceType = "",
} = {}) {
  const params = new URLSearchParams();
  params.set("page", String(page));
  params.set("page_size", String(pageSize));
  if (search) params.set("search", search);
  if (status) params.set("status", status);
  if (fileType) params.set("file_type", fileType);
  if (sourceType) params.set("source_type", sourceType);
  return apiRequest(`/api/documents?${params.toString()}`, { method: "GET" });
}

export function fetchDocumentStats() {
  return apiRequest("/api/documents/stats", { method: "GET" });
}

export function fetchDocumentDetail(documentId) {
  return apiRequest(`/api/documents/${encodeURIComponent(documentId)}`, {
    method: "GET",
  });
}

export function fetchDocumentContent(documentId, view = "both", page = null) {
  const params = new URLSearchParams({ view });
  if (page !== null && page !== undefined) params.set("page", String(page));
  return apiRequest(
    `/api/documents/${encodeURIComponent(documentId)}/content?${params.toString()}`,
    { method: "GET" }
  );
}

export function fetchDocumentPreview(documentId) {
  return apiRequest(
    `/api/documents/${encodeURIComponent(documentId)}/preview`,
    { method: "GET" }
  );
}

export function reprocessDocument(documentId) {
  return apiRequest(
    `/api/documents/${encodeURIComponent(documentId)}/reprocess`,
    { method: "POST" },
    30000
  );
}

export function deleteDocument(documentId) {
  return apiRequest(
    `/api/documents/${encodeURIComponent(documentId)}`,
    { method: "DELETE" }
  );
}

export function ingestSamplePolicies() {
  return apiRequest(
    "/api/documents/ingest-samples",
    { method: "POST" },
    30000
  );
}

/**
 * Upload one or more files using XMLHttpRequest to emit real upload progress.
 */
export function uploadDocumentsWithProgress(files, onProgress) {
  return new Promise((resolve, reject) => {
    const formData = new FormData();
    Array.from(files).forEach((file) => {
      formData.append("files", file);
    });

    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${API_BASE_URL}/api/documents/upload`, true);
    xhr.setRequestHeader("Accept", "application/json");

    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && typeof onProgress === "function") {
        const pct = Math.round((event.loaded / event.total) * 100);
        onProgress(pct);
      }
    };

    xhr.onload = () => {
      let payload = null;
      try {
        payload = JSON.parse(xhr.responseText);
      } catch {
        payload = null;
      }

      if (xhr.status >= 200 && xhr.status < 300) {
        resolve(payload);
      } else {
        const message =
          payload?.error?.message ||
          payload?.detail ||
          `Upload failed with HTTP ${xhr.status}`;
        const err = new Error(message);
        err.status = xhr.status;
        err.code = payload?.error?.code || `HTTP_${xhr.status}`;
        reject(err);
      }
    };

    xhr.onerror = () => {
      reject(
        new Error(
          "Network error during file upload. Verify FastAPI backend is running on port 8000."
        )
      );
    };

    xhr.send(formData);
  });
}

export function runNLPPreprocess(text, simulatePdfMode = false) {
  return apiRequest(
    "/api/nlp/preprocess",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text,
        simulate_pdf_mode: simulatePdfMode,
      }),
    },
    10000
  );
}

// ---------------------------------------------------------------------------
// Phase 3 Tokenization & Text Chunking APIs
// ---------------------------------------------------------------------------

export function fetchTokenizerInfo() {
  return apiRequest("/api/nlp/tokenizer/info", { method: "GET" }, 15000);
}

export function runTokenize(
  text,
  {
    includeSpecialTokens = false,
    includePaddingTruncationDemo = true,
    demoMaxLength = 12,
  } = {}
) {
  return apiRequest(
    "/api/nlp/tokenize",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text,
        include_special_tokens: includeSpecialTokens,
        include_padding_truncation_demo: includePaddingTruncationDemo,
        demo_max_length: demoMaxLength,
      }),
    },
    15000
  );
}

export function previewChunks({
  text,
  title = null,
  strategy = "structure_aware",
  chunkSizeTokens = 200,
  chunkOverlapTokens = 30,
  minChunkTokens = 40,
}) {
  return apiRequest(
    "/api/chunks/preview",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text,
        title,
        strategy,
        chunk_size_tokens: Number(chunkSizeTokens),
        chunk_overlap_tokens: Number(chunkOverlapTokens),
        min_chunk_tokens: Number(minChunkTokens),
      }),
    },
    15000
  );
}

export function generateChunks({
  strategy = "structure_aware",
  chunkSizeTokens = 200,
  chunkOverlapTokens = 30,
  minChunkTokens = 40,
  documentIds = null,
  forceRegenerate = false,
} = {}) {
  return apiRequest(
    "/api/chunks/generate",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        strategy,
        chunk_size_tokens: Number(chunkSizeTokens),
        chunk_overlap_tokens: Number(chunkOverlapTokens),
        min_chunk_tokens: Number(minChunkTokens),
        document_ids: documentIds,
        force_regenerate: forceRegenerate,
      }),
    },
    60000
  );
}

export function fetchChunkStats() {
  return apiRequest("/api/chunks/stats", { method: "GET" }, 10000);
}

export function fetchChunks({
  page = 1,
  pageSize = 20,
  documentId = "",
  policyId = "",
  strategy = "",
  search = "",
} = {}) {
  const params = new URLSearchParams({
    page: String(page),
    page_size: String(pageSize),
  });
  if (documentId) params.set("document_id", documentId);
  if (policyId) params.set("policy_id", policyId);
  if (strategy) params.set("strategy", strategy);
  if (search) params.set("search", search);
  return apiRequest(`/api/chunks?${params.toString()}`, { method: "GET" }, 10000);
}

export function fetchDocumentChunks(documentId) {
  return apiRequest(
    `/api/documents/${encodeURIComponent(documentId)}/chunks`,
    { method: "GET" },
    10000
  );
}

export function regenerateDocumentChunks(
  documentId,
  {
    strategy = "structure_aware",
    chunkSizeTokens = 200,
    chunkOverlapTokens = 30,
    minChunkTokens = 40,
  } = {}
) {
  return apiRequest(
    `/api/documents/${encodeURIComponent(documentId)}/chunks/regenerate`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        strategy,
        chunk_size_tokens: Number(chunkSizeTokens),
        chunk_overlap_tokens: Number(chunkOverlapTokens),
        min_chunk_tokens: Number(minChunkTokens),
      }),
    },
    30000
  );
}

export function compareChunkingStrategies({
  chunkSizeTokens = 200,
  chunkOverlapTokens = 30,
  minChunkTokens = 40,
  documentId = null,
} = {}) {
  return apiRequest(
    "/api/chunks/compare-strategies",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        chunk_size_tokens: Number(chunkSizeTokens),
        chunk_overlap_tokens: Number(chunkOverlapTokens),
        min_chunk_tokens: Number(minChunkTokens),
        document_id: documentId,
      }),
    },
    60000
  );
}

// ---------------------------------------------------------------------------
// Phase 4 Pretrained Embeddings, Transformer Inspection & Similarity APIs
// ---------------------------------------------------------------------------

export function fetchEmbeddingModelStatus() {
  return apiRequest("/api/embeddings/model/status", { method: "GET" }, 10000);
}

export function fetchEmbeddingModelInfo(load = false) {
  return apiRequest(
    `/api/embeddings/model/info?load=${load ? "true" : "false"}`,
    { method: "GET" },
    60000
  );
}

export function loadEmbeddingModel(devicePreference = "auto") {
  return apiRequest(
    "/api/embeddings/model/load",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ device_preference: devicePreference }),
    },
    120000
  );
}

export function encodeUserTexts({
  texts,
  devicePreference = "auto",
  batchSize = 16,
  normalizeEmbeddings = true,
  includeFullVectors = true,
}) {
  return apiRequest(
    "/api/embeddings/encode",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        texts,
        device_preference: devicePreference,
        batch_size: Number(batchSize),
        normalize_embeddings: normalizeEmbeddings,
        include_full_vectors: includeFullVectors,
      }),
    },
    60000
  );
}

export function inspectTransformerForward(text, devicePreference = "auto") {
  return apiRequest(
    "/api/embeddings/inspect",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, device_preference: devicePreference }),
    },
    60000
  );
}

export function comparePairwiseTexts(
  textA,
  textB,
  devicePreference = "auto"
) {
  return apiRequest(
    "/api/embeddings/compare",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text_a: textA,
        text_b: textB,
        device_preference: devicePreference,
      }),
    },
    60000
  );
}

export function generateCorpusEmbeddings({
  devicePreference = "auto",
  batchSize = 16,
  inputMode = "heading_plus_text",
  normalizeEmbeddings = true,
  forceRegenerate = false,
} = {}) {
  return apiRequest(
    "/api/embeddings/generate",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        device_preference: devicePreference,
        batch_size: Number(batchSize),
        input_mode: inputMode,
        normalize_embeddings: normalizeEmbeddings,
        force_regenerate: forceRegenerate,
      }),
    },
    120000
  );
}

export function fetchEmbeddingStats() {
  return apiRequest("/api/embeddings/stats", { method: "GET" }, 10000);
}

export function fetchDocumentEmbeddings(documentId) {
  return apiRequest(
    `/api/documents/${encodeURIComponent(documentId)}/embeddings`,
    { method: "GET" },
    10000
  );
}

export function regenerateDocumentEmbeddings(
  documentId,
  { devicePreference = "auto", batchSize = 16, inputMode = "heading_plus_text" } = {}
) {
  return apiRequest(
    `/api/documents/${encodeURIComponent(documentId)}/embeddings/regenerate`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        device_preference: devicePreference,
        batch_size: Number(batchSize),
        input_mode: inputMode,
        normalize_embeddings: true,
        force_regenerate: true,
      }),
    },
    60000
  );
}

export function fetchEmbeddingsPCA() {
  return apiRequest("/api/embeddings/visualization", { method: "GET" }, 15000);
}

export function runEmbeddingsBenchmark(
  arg1 = 5,
  arg2 = true
) {
  const repetitions =
    typeof arg1 === "object" && arg1 !== null ? arg1.repetitions ?? 5 : arg1;
  const includeFp16Cuda =
    typeof arg1 === "object" && arg1 !== null
      ? arg1.includeFp16IfCuda ?? arg1.includeFp16Cuda ?? true
      : arg2;
  return apiRequest(
    "/api/embeddings/benchmark",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        repetitions: Number(repetitions),
        include_fp16_cuda: Boolean(includeFp16Cuda),
      }),
    },
    120000
  );
}

// ---------------------------------------------------------------------------
// Phase 5 Vector Database (ChromaDB), Semantic Search & Evaluation APIs
// ---------------------------------------------------------------------------

export function fetchRetrievalStatus() {
  return apiRequest("/api/retrieval/status", { method: "GET" }, 10000);
}

export function fetchRetrievalCollections() {
  return apiRequest("/api/retrieval/collections", { method: "GET" }, 10000);
}

export function fetchIndexStats() {
  return apiRequest("/api/retrieval/index/stats", { method: "GET" }, 15000);
}

export function syncVectorIndex(documentId = null, jobType = "manual_sync") {
  return apiRequest(
    "/api/retrieval/index/sync",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ document_id: documentId, job_type: jobType }),
    },
    60000
  );
}

export function rebuildVectorIndex() {
  return apiRequest(
    "/api/retrieval/index/rebuild",
    { method: "POST" },
    60000
  );
}

export function runSemanticSearch(
  {
    query,
    topK = 5,
    filters = null,
    similarityThreshold = null,
    devicePreference = "auto",
  },
  signal = undefined
) {
  return apiRequest(
    "/api/retrieval/search",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal,
      body: JSON.stringify({
        query,
        top_k: Number(topK),
        filters,
        similarity_threshold:
          similarityThreshold !== null && similarityThreshold !== ""
            ? Number(similarityThreshold)
            : null,
        device_preference: devicePreference,
      }),
    },
    60000
  );
}

export function runExactSearch(
  {
    query,
    topK = 5,
    filters = null,
    similarityThreshold = null,
    devicePreference = "auto",
  },
  signal = undefined
) {
  return apiRequest(
    "/api/retrieval/exact-search",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal,
      body: JSON.stringify({
        query,
        top_k: Number(topK),
        filters,
        similarity_threshold:
          similarityThreshold !== null && similarityThreshold !== ""
            ? Number(similarityThreshold)
            : null,
        device_preference: devicePreference,
      }),
    },
    60000
  );
}

export function compareRetrievalMethods(
  {
    query,
    topK = 5,
    filters = null,
    similarityThreshold = null,
    devicePreference = "auto",
  },
  signal = undefined
) {
  return apiRequest(
    "/api/retrieval/compare",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal,
      body: JSON.stringify({
        query,
        top_k: Number(topK),
        filters,
        similarity_threshold:
          similarityThreshold !== null && similarityThreshold !== ""
            ? Number(similarityThreshold)
            : null,
        device_preference: devicePreference,
      }),
    },
    60000
  );
}

export function fetchRetrievalEvalQuestions() {
  return apiRequest("/api/retrieval/evaluation/questions", { method: "GET" }, 10000);
}

export function fetchRetrievalEvalResults() {
  return apiRequest("/api/retrieval/evaluation/results", { method: "GET" }, 10000);
}

export function runRetrievalEvaluation({
  ks = [1, 3, 5, 10],
  includeChunkingAblation = false,
} = {}) {
  return apiRequest(
    "/api/retrieval/evaluation/run",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        ks,
        include_chunking_ablation: Boolean(includeChunkingAblation),
      }),
    },
    180000
  );
}

export function runRetrievalBenchmarks({
  repetitions = 5,
  includeSyntheticScaling = true,
  syntheticSizes = [1000, 10000],
} = {}) {
  return apiRequest(
    "/api/retrieval/benchmark",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        repetitions: Number(repetitions),
        include_synthetic_scaling: Boolean(includeSyntheticScaling),
        synthetic_sizes: syntheticSizes,
      }),
    },
    180000
  );
}

// =========================================================================
// Phase 6: Local LLM, Streaming Chat, Conversations & Benchmarks
// =========================================================================

export function fetchLLMStatus() {
  return apiRequest("/api/llm/status", { method: "GET" }, 10000);
}

export function fetchLLMModels() {
  return apiRequest("/api/llm/models", { method: "GET" }, 12000);
}

export function fetchLLMModelDetail(modelId) {
  return apiRequest(
    `/api/llm/models/${encodeURIComponent(modelId)}`,
    { method: "GET" },
    15000
  );
}

export function loadLLMModel(modelId, keepAlive = "5m", contextLength = 4096) {
  return apiRequest(
    "/api/llm/models/load",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model_id: modelId,
        keep_alive: keepAlive,
        context_length: Number(contextLength),
      }),
    },
    180000
  );
}

export function unloadLLMModel(modelId) {
  return apiRequest(
    "/api/llm/models/unload",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model_id: modelId }),
    },
    30000
  );
}

export function fetchPromptTemplates() {
  return apiRequest("/api/llm/templates", { method: "GET" }, 5000);
}

export function calculateQuantizationMemory(payload) {
  return apiRequest(
    "/api/llm/quantization/calculate",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    },
    5000
  );
}

export function runLLMGenerate(payload) {
  return apiRequest(
    "/api/llm/generate",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    },
    120000
  );
}

export function runLLMChatNonStreaming(payload) {
  return apiRequest(
    "/api/llm/chat",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    },
    120000
  );
}

export function cancelLLMRun(runId) {
  return apiRequest(
    `/api/llm/generation/${encodeURIComponent(runId)}/cancel`,
    { method: "POST" },
    5000
  );
}

async function _streamSSEEndpoint(endpointPath, cancelFn, { payload, signal, onEvent }) {
  const response = await fetch(`${API_BASE_URL}${endpointPath}`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "text/event-stream",
    },
    body: JSON.stringify(payload),
    signal,
  });

  if (!response.ok) {
    const errBody = await response.json().catch(() => null);
    const err = new Error(
      errBody?.error?.message ||
        errBody?.detail ||
        `Streaming request failed (HTTP ${response.status})`
    );
    err.status = response.status;
    err.code = errBody?.error?.code || `HTTP_${response.status}`;
    throw err;
  }

  if (!response.body) {
    throw new Error("Streaming response body is unavailable in this browser.");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8", { fatal: false });
  let buffer = "";
  let activeRunId = null;

  const dispatchBlock = (rawBlock) => {
    const lines = rawBlock.split(/\r?\n/);
    let eventName = "message";
    const dataLines = [];
    for (const line of lines) {
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trimStart());
      }
    }
    if (dataLines.length === 0) return;
    const rawJson = dataLines.join("\n");
    try {
      const parsed = JSON.parse(rawJson);
      if (parsed?.run_id) activeRunId = parsed.run_id;
      onEvent?.(eventName, parsed);
    } catch {
      // Ignore malformed trailing heartbeat if incomplete
    }
  };

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split(/\r?\n\r?\n/);
      buffer = parts.pop() || "";
      for (const block of parts) {
        if (block.trim()) dispatchBlock(block);
      }
    }
    buffer += decoder.decode(new Uint8Array(), { stream: false });
    if (buffer.trim()) {
      dispatchBlock(buffer);
    }
  } catch (err) {
    if (err.name === "AbortError") {
      if (activeRunId && cancelFn) {
        cancelFn(activeRunId).catch(() => {});
      }
      const cancelErr = new Error("Generation stopped by user.");
      cancelErr.isCanceled = true;
      cancelErr.runId = activeRunId;
      throw cancelErr;
    }
    throw err;
  } finally {
    reader.releaseLock();
  }
}

export function streamLLMChat(opts) {
  return _streamSSEEndpoint("/api/llm/chat/stream", cancelLLMRun, opts);
}

export function fetchConversations(page = 1, pageSize = 50) {
  return apiRequest(
    `/api/conversations?page=${page}&page_size=${pageSize}`,
    { method: "GET" },
    10000
  );
}

export function createConversation(payload = {}) {
  return apiRequest(
    "/api/conversations",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    },
    10000
  );
}

export function fetchConversationDetail(conversationId) {
  return apiRequest(
    `/api/conversations/${encodeURIComponent(conversationId)}`,
    { method: "GET" },
    10000
  );
}

export function renameOrUpdateConversation(conversationId, payload) {
  return apiRequest(
    `/api/conversations/${encodeURIComponent(conversationId)}`,
    {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    },
    10000
  );
}

export function deleteConversation(conversationId) {
  return apiRequest(
    `/api/conversations/${encodeURIComponent(conversationId)}`,
    { method: "DELETE" },
    10000
  );
}

export function clearAllConversations() {
  return apiRequest("/api/conversations", { method: "DELETE" }, 10000);
}

export function fetchLLMDiagnostics() {
  return apiRequest("/api/llm/diagnostics", { method: "GET" }, 12000);
}

export function runLLMBenchmarks(modelId = null, testMinilmCoexistence = true) {
  return apiRequest(
    "/api/llm/benchmark",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model_id: modelId,
        test_minilm_coexistence: Boolean(testMinilmCoexistence),
      }),
    },
    240000
  );
}

export function runLLMEvaluation({ modelId = null, maxPrompts = null } = {}) {
  return apiRequest(
    "/api/llm/evaluation/run",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model_id: modelId,
        max_prompts: maxPrompts,
      }),
    },
    300000
  );
}

export function fetchLLMEvaluationResults() {
  return apiRequest("/api/llm/evaluation/results", { method: "GET" }, 10000);
}

// =========================================================================
// Phase 7: Grounded Company Policy RAG, Citations & Evaluation
// =========================================================================

export function fetchRAGStatus() {
  return apiRequest("/api/rag/status", { method: "GET" }, 10000);
}

export function fetchRAGConfig() {
  return apiRequest("/api/rag/config", { method: "GET" }, 10000);
}

export function previewRAGPipeline({
  question,
  topK = 5,
  filters = null,
  similarityThreshold = null,
  history = [],
  allowConversationalRewrite = true,
}) {
  return apiRequest(
    "/api/rag/preview",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        top_k: Number(topK),
        filters,
        similarity_threshold:
          similarityThreshold !== null && similarityThreshold !== ""
            ? Number(similarityThreshold)
            : null,
        history,
        allow_conversational_rewrite: Boolean(allowConversationalRewrite),
      }),
    },
    60000
  );
}

export function askRAG(payload) {
  return apiRequest(
    "/api/rag/ask",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    },
    120000
  );
}

export function cancelRAGRun(runId) {
  return apiRequest(
    `/api/rag/runs/${encodeURIComponent(runId)}/cancel`,
    { method: "POST" },
    5000
  );
}

export function streamRAGChat(opts) {
  return _streamSSEEndpoint("/api/rag/ask/stream", cancelRAGRun, opts);
}

export function fetchRAGRuns(page = 1, pageSize = 20) {
  return apiRequest(
    `/api/rag/runs?page=${page}&page_size=${pageSize}`,
    { method: "GET" },
    10000
  );
}

export function fetchRAGRunDetail(runId) {
  return apiRequest(
    `/api/rag/runs/${encodeURIComponent(runId)}`,
    { method: "GET" },
    10000
  );
}

export function fetchRAGEvalQuestions() {
  return apiRequest("/api/rag/evaluation/questions", { method: "GET" }, 10000);
}

export function runRAGEvaluation({
  topK = 5,
  includeChallenge = true,
  includeThreeWayComparison = true,
} = {}) {
  return apiRequest(
    "/api/rag/evaluation/run",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        top_k: Number(topK),
        include_challenge: Boolean(includeChallenge),
        include_three_way_comparison: Boolean(includeThreeWayComparison),
      }),
    },
    480000
  );
}

export function fetchRAGEvalResults() {
  return apiRequest("/api/rag/evaluation/results", { method: "GET" }, 10000);
}

export function runRAGBenchmark({ warmIterations = 5, testContext2048 = true } = {}) {
  return apiRequest(
    "/api/rag/benchmark",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        warm_iterations: Number(warmIterations),
        test_context_2048: Boolean(testContext2048),
      }),
    },
    240000
  );
}

// =========================================================================
// Phase 8: Advanced RAG (Sparse BM25, Hybrid RRF, Cross-Encoder, HNSW, Ablation)
// =========================================================================

export function fetchAdvancedRetrievalStatus() {
  return apiRequest("/api/retrieval/advanced/status", { method: "GET" }, 10000);
}

export function fetchAdvancedRetrievalConfig() {
  return apiRequest("/api/retrieval/advanced/config", { method: "GET" }, 10000);
}

export function searchSparseBM25({ query, topK = 10, k1 = 1.5, b = 0.75, filters = null, useCache = true }) {
  return apiRequest(
    "/api/retrieval/sparse/search",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query,
        top_k: Number(topK),
        k1: Number(k1),
        b: Number(b),
        filters,
        use_cache: Boolean(useCache),
      }),
    },
    30000
  );
}

export function searchHybridRetrieval({
  query,
  mode = "hybrid_reranked",
  topK = 5,
  rrfK = 60,
  filters = null,
  enableMMR = false,
  mmrLambda = 0.7,
  rerankDevice = "auto",
  useCache = true,
}) {
  return apiRequest(
    "/api/retrieval/hybrid/search",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query,
        mode,
        top_k: Number(topK),
        rrf_k: Number(rrfK),
        filters,
        enable_mmr: Boolean(enableMMR),
        mmr_lambda: Number(mmrLambda),
        rerank_device: rerankDevice,
        use_cache: Boolean(useCache),
      }),
    },
    60000
  );
}

export function rerankRetrievalCandidates({
  query,
  topK = 5,
  sourceMode = "hybrid_rrf",
  candidateLimit = 15,
  filters = null,
  device = "auto",
}) {
  return apiRequest(
    "/api/retrieval/rerank",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query,
        top_k: Number(topK),
        source_mode: sourceMode,
        candidate_limit: Number(candidateLimit),
        filters,
        device,
      }),
    },
    60000
  );
}

export function compareAdvancedRetrievalModes({
  query,
  topK = 5,
  rrfK = 60,
  filters = null,
  enableMMR = false,
  rerankDevice = "auto",
}) {
  return apiRequest(
    "/api/retrieval/advanced/compare",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query,
        top_k: Number(topK),
        rrf_k: Number(rrfK),
        filters,
        enable_mmr: Boolean(enableMMR),
        rerank_device: rerankDevice,
      }),
    },
    90000
  );
}

export function runHNSWBenchmark({
  vectorCount = 1000,
  distribution = "clustered",
  querySampleCount = 12,
  topK = 5,
} = {}) {
  return apiRequest(
    "/api/retrieval/hnsw/benchmark",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        vector_count: Number(vectorCount),
        distribution,
        query_sample_count: Number(querySampleCount),
        top_k: Number(topK),
      }),
    },
    180000
  );
}

export function fetchRetrievalCacheStats() {
  return apiRequest("/api/retrieval/cache/stats", { method: "GET" }, 10000);
}

export function clearRetrievalCaches() {
  return apiRequest("/api/retrieval/cache/clear", { method: "POST" }, 10000);
}

export function decomposeRAGQuery(question, maxSubqueries = 3) {
  return apiRequest(
    "/api/rag/query/decompose",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, max_subqueries: Number(maxSubqueries) }),
    },
    20000
  );
}

export function previewAdvancedRAG({
  question,
  retrievalMode = "hybrid_reranked",
  topK = 5,
  rrfK = 60,
  enableMMR = false,
  enableDecomposition = true,
  enableMultiHop = true,
  enableCompression = true,
  rerankDevice = "auto",
  filters = null,
  useCache = true,
}) {
  return apiRequest(
    "/api/rag/advanced/preview",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        retrieval_mode: retrievalMode,
        top_k: Number(topK),
        rrf_k: Number(rrfK),
        enable_mmr: Boolean(enableMMR),
        enable_decomposition: Boolean(enableDecomposition),
        enable_multi_hop: Boolean(enableMultiHop),
        enable_compression: Boolean(enableCompression),
        rerank_device: rerankDevice,
        filters,
        use_cache: Boolean(useCache),
      }),
    },
    90000
  );
}

export function runAdvancedRAGEvaluation({
  split = "development",
  retrievalOnly = true,
  configIds = null,
  rerankDevice = "auto",
} = {}) {
  return apiRequest(
    "/api/rag/advanced/evaluation/run",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        split,
        retrieval_only: Boolean(retrievalOnly),
        config_ids: configIds,
        rerank_device: rerankDevice,
      }),
    },
    480000
  );
}

export function fetchAdvancedRAGEvaluationResults() {
  return apiRequest("/api/rag/advanced/evaluation/results", { method: "GET" }, 15000);
}
