import React, { lazy, Suspense, useState } from "react";
import { Cpu, GitCompare, ScatterChart, Sparkles } from "lucide-react";
import { LoadingSpinner } from "../components/ui/StateViews";

const EmbeddingPlaygroundPanel = lazy(() =>
  import("../components/embeddings/EmbeddingPlaygrounds").then((m) => ({
    default: m.EmbeddingPlaygroundPanel,
  }))
);
const TransformerInspectorPanel = lazy(() =>
  import("../components/embeddings/EmbeddingPlaygrounds").then((m) => ({
    default: m.TransformerInspectorPanel,
  }))
);
const SimilarityPlaygroundPanel = lazy(() =>
  import("../components/embeddings/EmbeddingPlaygrounds").then((m) => ({
    default: m.SimilarityPlaygroundPanel,
  }))
);
const PCAVisualizationPanel = lazy(() =>
  import("../components/embeddings/EmbeddingPlaygrounds").then((m) => ({
    default: m.PCAVisualizationPanel,
  }))
);

export function EmbeddingStudioPage() {
  const [tab, setTab] = useState("encode");

  return (
    <div className="space-y-6 animate-enter-up">
      <div className="flex flex-wrap gap-2 border-b border-line pb-3">
        {[
          { id: "encode", label: "Embedding Playground", icon: Sparkles },
          { id: "inspector", label: "Transformer Inspector", icon: Cpu },
          { id: "similarity", label: "Pairwise Similarity", icon: GitCompare },
          { id: "pca", label: "2D PCA Projection", icon: ScatterChart },
        ].map((t) => {
          const Icon = t.icon;
          const active = tab === t.id;
          return (
            <button
              key={t.id}
              type="button"
              onClick={() => setTab(t.id)}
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

      <Suspense fallback={<LoadingSpinner label="Loading interactive studio view..." />}>
        {tab === "encode" && <EmbeddingPlaygroundPanel />}
        {tab === "inspector" && <TransformerInspectorPanel />}
        {tab === "similarity" && <SimilarityPlaygroundPanel />}
        {tab === "pca" && <PCAVisualizationPanel />}
      </Suspense>
    </div>
  );
}

