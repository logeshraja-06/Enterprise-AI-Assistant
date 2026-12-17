import React, { lazy, Suspense, useCallback, useEffect, useState } from "react";
import {
  fetchChunkStats,
  fetchDocumentStats,
  fetchEmbeddingModelStatus,
  fetchEmbeddingStats,
  fetchEvaluationQuestions,
  fetchHealth,
  fetchPolicies,
  fetchRetrievalEvalResults,
  fetchRetrievalStatus,
  fetchSystemInfo,
} from "./api/client";
import { Sidebar } from "./components/layout/Sidebar";
import { TopHeader } from "./components/layout/TopHeader";
import { LoadingSpinner } from "./components/ui/StateViews";
import { ThemeProvider } from "./context/ThemeContext";
import { NAV_GROUPS } from "./data/navigation";

// Route-level code splitting for lean initial JS payload
const OverviewPage = lazy(() =>
  import("./pages/OverviewPage").then((m) => ({ default: m.OverviewPage }))
);
const KnowledgeBasePage = lazy(() =>
  import("./pages/KnowledgeBasePage").then((m) => ({
    default: m.KnowledgeBasePage,
  }))
);
const SemanticSearchPage = lazy(() =>
  import("./pages/SemanticSearchPage").then((m) => ({
    default: m.SemanticSearchPage,
  }))
);
const RetrievalLabPage = lazy(() =>
  import("./pages/RetrievalLabPage").then((m) => ({
    default: m.RetrievalLabPage,
  }))
);
const LLMStudioPage = lazy(() =>
  import("./pages/LLMStudioPage").then((m) => ({
    default: m.LLMStudioPage,
  }))
);
const LLMModelsPage = lazy(() =>
  import("./pages/LLMModelsPage").then((m) => ({
    default: m.LLMModelsPage,
  }))
);
const AIPipelinePage = lazy(() =>
  import("./pages/AIPipelinePage").then((m) => ({ default: m.AIPipelinePage }))
);
const NLPPlaygroundPage = lazy(() =>
  import("./pages/NLPPlaygroundPage").then((m) => ({
    default: m.NLPPlaygroundPage,
  }))
);
const EmbeddingStudioPage = lazy(() =>
  import("./pages/EmbeddingStudioPage").then((m) => ({
    default: m.EmbeddingStudioPage,
  }))
);
const ModelEvaluationPage = lazy(() =>
  import("./pages/ModelEvaluationPage").then((m) => ({
    default: m.ModelEvaluationPage,
  }))
);
const AssistantPage = lazy(() =>
  import("./pages/AssistantPage").then((m) => ({ default: m.AssistantPage }))
);
const SettingsPage = lazy(() =>
  import("./pages/SettingsPage").then((m) => ({ default: m.SettingsPage }))
);
const SystemDiagnosticsPage = lazy(() =>
  import("./pages/SystemDiagnosticsPage").then((m) => ({
    default: m.SystemDiagnosticsPage,
  }))
);

function findNavMeta(pageId) {
  for (const grp of NAV_GROUPS) {
    const found = grp.items.find((it) => it.id === pageId);
    if (found) return { group: grp.group, item: found };
  }
  return { group: "Workspace", item: NAV_GROUPS[0].items[0] };
}

function DashboardShell() {
  const [activePage, setActivePage] = useState("overview");
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);

  const [pendingSearchQuery, setPendingSearchQuery] = useState("");
  const [pendingInspectorDocId, setPendingInspectorDocId] = useState(null);

  const [backendStatus, setBackendStatus] = useState({
    state: "checking",
    latencyMs: null,
  });
  const [healthData, setHealthData] = useState(null);
  const [systemInfo, setSystemInfo] = useState(null);
  const [policiesData, setPoliciesData] = useState(null);
  const [evalData, setEvalData] = useState(null);
  const [evalResults, setEvalResults] = useState(null);
  const [docStats, setDocStats] = useState(null);
  const [chunkStats, setChunkStats] = useState(null);
  const [embeddingStats, setEmbeddingStats] = useState(null);
  const [modelStatus, setModelStatus] = useState(null);
  const [retrievalStatus, setRetrievalStatus] = useState(null);

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const loadBackendData = useCallback(async () => {
    setBackendStatus((prev) => ({ ...prev, state: "checking" }));
    setError(null);

    try {
      const healthRes = await fetchHealth();
      setHealthData(healthRes.data);
      setBackendStatus({
        state: "connected",
        latencyMs: healthRes.latencyMs,
      });

      const [
        sysRes,
        polRes,
        evalRes,
        evalResLatest,
        statsRes,
        chkStatsRes,
        embStatsRes,
        modStatusRes,
        retStatusRes,
      ] = await Promise.all([
        fetchSystemInfo(),
        fetchPolicies(),
        fetchEvaluationQuestions(),
        fetchRetrievalEvalResults(),
        fetchDocumentStats(),
        fetchChunkStats(),
        fetchEmbeddingStats(),
        fetchEmbeddingModelStatus(),
        fetchRetrievalStatus(),
      ]);

      setSystemInfo(sysRes.data);
      setPoliciesData(polRes.data);
      setEvalData(evalRes.data);
      setEvalResults(evalResLatest.data);
      setDocStats(statsRes.data);
      setChunkStats(chkStatsRes.data);
      setEmbeddingStats(embStatsRes.data);
      setModelStatus(modStatusRes.data);
      setRetrievalStatus(retStatusRes.data);
    } catch (err) {
      setBackendStatus({ state: "disconnected", latencyMs: null });
      setError(err.message || "Failed to connect to FastAPI backend.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadBackendData();
    const interval = setInterval(() => {
      fetchHealth()
        .then((res) => {
          setHealthData(res.data);
          setBackendStatus({ state: "connected", latencyMs: res.latencyMs });
        })
        .catch(() => {
          setBackendStatus({ state: "disconnected", latencyMs: null });
        });
    }, 30000);
    return () => clearInterval(interval);
  }, [loadBackendData]);

  const handleGlobalSearch = (q) => {
    setPendingSearchQuery(q);
    setActivePage("semantic-search");
  };

  const handleOpenDocument = (documentId) => {
    setPendingInspectorDocId(documentId);
    setActivePage("knowledge-base");
  };

  const { group, item: currentNav } = findNavMeta(activePage);

  const renderPage = () => {
    switch (activePage) {
      case "overview":
        return (
          <OverviewPage
            healthData={healthData}
            systemInfo={systemInfo}
            docStats={docStats}
            chunkStats={chunkStats}
            embeddingStats={embeddingStats}
            modelStatus={modelStatus}
            retrievalStatus={retrievalStatus}
            evalResults={evalResults}
            loading={loading}
            error={error}
            onRetry={loadBackendData}
            onNavigate={setActivePage}
            onRunSearch={handleGlobalSearch}
          />
        );
      case "knowledge-base":
        return (
          <KnowledgeBasePage
            onDocumentsChanged={loadBackendData}
            initialDocumentId={pendingInspectorDocId}
            onClearInitialDocument={() => setPendingInspectorDocId(null)}
          />
        );
      case "semantic-search":
        return (
          <SemanticSearchPage
            policiesData={policiesData}
            initialQuery={pendingSearchQuery}
            onClearInitialQuery={() => setPendingSearchQuery("")}
            onOpenDocumentById={handleOpenDocument}
          />
        );
      case "retrieval-lab":
        return (
          <RetrievalLabPage
            policiesData={policiesData}
            onIndexUpdated={loadBackendData}
          />
        );
      case "llm-studio":
        return <LLMStudioPage />;
      case "llm-models":
        return <LLMModelsPage />;
      case "pipeline":
        return <AIPipelinePage onNavigate={setActivePage} />;
      case "nlp-playground":
        return <NLPPlaygroundPage />;
      case "embedding-studio":
        return <EmbeddingStudioPage />;
      case "evaluation":
        return (
          <ModelEvaluationPage
            evalData={evalData}
            loading={loading}
            error={error}
            onRetry={loadBackendData}
          />
        );
      case "assistant":
        return <AssistantPage onNavigate={setActivePage} />;
      case "settings":
        return (
          <SettingsPage
            backendStatus={backendStatus}
            systemInfo={systemInfo}
            retrievalStatus={retrievalStatus}
            error={error}
            onRetry={loadBackendData}
          />
        );
      case "diagnostics":
        return (
          <SystemDiagnosticsPage
            systemInfo={systemInfo}
            modelStatus={modelStatus}
            retrievalStatus={retrievalStatus}
          />
        );
      default:
        return null;
    }
  };

  return (
    <div className="flex min-h-screen bg-canvas text-ink transition-colors duration-200">
      <Sidebar
        activePage={activePage}
        onSelectPage={setActivePage}
        mobileOpen={mobileMenuOpen}
        onCloseMobile={() => setMobileMenuOpen(false)}
        collapsed={sidebarCollapsed}
        onToggleCollapse={() => setSidebarCollapsed((c) => !c)}
        retrievalStatus={retrievalStatus}
      />

      <div className="flex min-w-0 flex-1 flex-col">
        <TopHeader
          group={group}
          title={currentNav.label}
          backendStatus={backendStatus}
          modelStatus={modelStatus}
          retrievalStatus={retrievalStatus}
          onOpenMobileMenu={() => setMobileMenuOpen(true)}
          onRefreshStatus={loadBackendData}
          onGlobalSearch={handleGlobalSearch}
        />

        <main className="mx-auto w-full max-w-[1400px] flex-1 px-4 py-6 sm:px-6 lg:px-8">
          <Suspense fallback={<LoadingSpinner label={`Loading ${currentNav.label}...`} />}>
            {renderPage()}
          </Suspense>
        </main>
      </div>
    </div>
  );
}

export default function App() {
  return (
    <ThemeProvider>
      <DashboardShell />
    </ThemeProvider>
  );
}
