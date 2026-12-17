import {
  Activity,
  BookOpenCheck,
  ClipboardCheck,
  Cpu,
  FlaskConical,
  GitBranch,
  LayoutDashboard,
  MessageSquareText,
  SearchCode,
  Settings,
  Sliders,
  Sparkles,
} from "lucide-react";

export const NAV_GROUPS = [
  {
    group: "Workspace",
    items: [
      {
        id: "overview",
        label: "Overview",
        description: "Editorial intelligence dashboard, index health, and verified dataset metrics",
        icon: LayoutDashboard,
        phase: "Active",
        available: true,
      },
      {
        id: "knowledge-base",
        label: "Knowledge Base",
        description: "Unified document corpus, multi-format uploads, and 6-tab inspection workspace",
        icon: BookOpenCheck,
        phase: "Active",
        available: true,
      },
      {
        id: "semantic-search",
        label: "Semantic Search",
        description: "Primary ChromaDB cosine policy search with SQLite source traceability",
        icon: SearchCode,
        phase: "Phase 5",
        available: true,
      },
      {
        id: "assistant",
        label: "AI Assistant",
        description: "Company Policy Assistant (Phase 8 Hybrid RAG + Reranking + Citations) & local chat",
        icon: MessageSquareText,
        phase: "Phase 8",
        available: true,
      },
    ],
  },
  {
    group: "AI Studio",
    items: [
      {
        id: "pipeline",
        label: "AI Pipeline",
        description: "Connected 10-stage workflow from raw ingestion through vector indexing",
        icon: GitBranch,
        phase: "Active",
        available: true,
      },
      {
        id: "nlp-playground",
        label: "NLP Playground",
        description: "Rule-based text normalization, WordPiece tokenization, and chunking strategies",
        icon: Sliders,
        phase: "Phase 2–3",
        available: true,
      },
      {
        id: "embedding-studio",
        label: "Embedding Studio",
        description: "384-d Transformer inference, layer inspection, similarity geometry & 2D PCA",
        icon: Sparkles,
        phase: "Phase 4",
        available: true,
      },
      {
        id: "retrieval-lab",
        label: "Retrieval & RAG Lab",
        description: "Phase 8 Hybrid BM25 + RRF + Cross-Encoder, RAG Studio inspector, Chroma vs Exact & HNSW lab",
        icon: FlaskConical,
        phase: "Phase 5–8",
        available: true,
      },
      {
        id: "llm-studio",
        label: "LLM Studio",
        description: "Prompt templates, sampling controls, KV cache & quantization education",
        icon: Sliders,
        phase: "Phase 6",
        available: true,
      },
      {
        id: "llm-models",
        label: "LLM Models",
        description: "Local Ollama runtime, GGUF metadata, VRAM placement & speed benchmarks",
        icon: Cpu,
        phase: "Phase 6",
        available: true,
      },
      {
        id: "evaluation",
        label: "Evaluation",
        description: "Phase 5 retrieval, Phase 6 LLM eval, Phase 7 grounded RAG & Phase 8 7-config ablation",
        icon: ClipboardCheck,
        phase: "Phase 5–8",
        available: true,
      },
    ],
  },
  {
    group: "System",
    items: [
      {
        id: "settings",
        label: "Settings",
        description: "API endpoints, CORS boundaries, theme preferences, and future RAG controls",
        icon: Settings,
        phase: "Active",
        available: true,
      },
      {
        id: "diagnostics",
        label: "System Diagnostics",
        description: "Live CPU vs. CUDA hardware telemetry and ChromaDB scaling benchmarks",
        icon: Cpu,
        phase: "Active",
        available: true,
      },
    ],
  },
];

export const NAV_ITEMS = NAV_GROUPS.flatMap((g) => g.items);

export const PHASE_ROADMAP = [
  {
    phase: "Phase 1",
    title: "Project Foundation",
    status: "completed",
    summary:
      "FastAPI runtime, strict local CORS diagnostics, 8 Nexora Technologies policy PDFs/Markdown, and 36-question benchmark suite.",
  },
  {
    phase: "Phase 2",
    title: "Document Ingestion & NLP Preprocessing",
    status: "completed",
    summary:
      "PDF/DOCX/TXT/MD validation, SHA-256 deduplication, page-preserving parsing, and lossless rule-based NFC cleaning.",
  },
  {
    phase: "Phase 3",
    title: "Text Chunking & Tokenization",
    status: "completed",
    summary:
      "MiniLM WordPiece tokenizer integration, structure-aware default chunking (54 chunks), and SQLite span persistence.",
  },
  {
    phase: "Phase 4",
    title: "Embeddings & Neural Inference",
    status: "completed",
    summary:
      "PyTorch CUDA 12.6 + all-MiniLM-L6-v2, mask-aware mean pooling, L2 norm, and 54 validated 384-d float32 vectors.",
  },
  {
    phase: "Phase 5",
    title: "Vector Database, Retrieval & UI Redesign",
    status: "completed",
    summary:
      "Persistent ChromaDB cosine HNSW index, durable outbox sync, exact NumPy verification, IR evaluation, and NEXORA UI.",
  },
  {
    phase: "Phase 6",
    title: "Local LLM, Streaming & Conversations",
    status: "completed",
    summary:
      "Local Ollama qwen2.5:3b (Q4_K_M), SSE token streaming with cancellation, SQLite history, and LLM studio.",
  },
  {
    phase: "Phase 7",
    title: "Grounded Policy RAG Pipeline",
    status: "completed",
    summary:
      "ChromaDB retrieval + SQLite evidence selection + Qwen2.5 grounded prompts, citations, validation & abstention.",
  },
  {
    phase: "Phase 8",
    title: "Advanced RAG, Hybrid Search & Optimization",
    status: "completed",
    summary:
      "Okapi BM25 sparse search, RRF fusion, CUDA Cross-Encoder reranking, selective decomposition/multi-hop, extractive compression, HNSW scaling study & retrieval caching.",
  },
  {
    phase: "Phase 9",
    title: "AI Security, Guardrails & Auth/RBAC",
    status: "upcoming",
    summary:
      "Authentication, role-based access control, PII redaction, prompt-injection hardening & enterprise deployment controls.",
  },
];
