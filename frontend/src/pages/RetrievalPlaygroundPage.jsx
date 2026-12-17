import React from "react";
import { Lock, SearchCode, SlidersHorizontal } from "lucide-react";
import { Badge } from "../components/ui/Badge";
import { Card, CardHeader } from "../components/ui/Card";
import { EmptyState, UpcomingFeatureBanner } from "../components/ui/StateViews";

export function RetrievalPlaygroundPage() {
  return (
    <div className="space-y-6 animate-fade-slide-up">
      <UpcomingFeatureBanner
        phase="Phase 2 & Phase 3"
        title="Semantic Retrieval Playground Is Upcoming"
        description="Vector embeddings and vector database indexing are intentionally not implemented in Phase 1. Once Phase 2 indexes Nexora's policies and Phase 3 exposes semantic search, this playground will let you inspect raw retrieved chunks and similarity scores."
        plannedItems={[
          "Query vectorization with local open-source embeddings",
          "Top-k cosine similarity inspection without LLM masking",
          "Metadata filtering by Policy ID, category, and version",
          "Side-by-side chunk size & overlap comparison",
        ]}
      />

      <div className="grid gap-6 lg:grid-cols-3">
        <Card className="lg:col-span-1">
          <CardHeader
            title="Retrieval Parameters"
            subtitle="Locked until Phase 2-3"
            action={
              <Badge tone="amber">
                <Lock className="h-3 w-3" />
                Locked
              </Badge>
            }
          />
          <div className="space-y-4 p-5 text-xs">
            <div>
              <label className="block font-medium text-slate-600">
                Test Query
              </label>
              <input
                type="text"
                disabled
                placeholder="Unlocks in Phase 3..."
                className="mt-1.5 w-full cursor-not-allowed rounded-lg border border-slate-200 bg-slate-100 px-3 py-2 text-slate-400"
              />
            </div>
            <div>
              <label className="block font-medium text-slate-600">
                Top-K Chunks
              </label>
              <div className="mt-1.5 flex items-center justify-between rounded-lg border border-slate-200 bg-slate-100 px-3 py-2 text-slate-400">
                <span>5 (planned default)</span>
                <SlidersHorizontal className="h-3.5 w-3.5" />
              </div>
            </div>
            <div>
              <label className="block font-medium text-slate-600">
                Vector Store
              </label>
              <div className="mt-1.5 rounded-lg border border-slate-200 bg-slate-100 px-3 py-2 font-mono text-slate-400">
                storage/vector_db/ (empty)
              </div>
            </div>
          </div>
        </Card>

        <div className="lg:col-span-2">
          <EmptyState
            icon={SearchCode}
            title="No Vector Index Available Yet"
            description="No fake retrieval results or fabricated similarity scores are shown in Phase 1. Build the Phase 2 embedding and indexing pipeline to inspect real chunk matches here."
          />
        </div>
      </div>
    </div>
  );
}

