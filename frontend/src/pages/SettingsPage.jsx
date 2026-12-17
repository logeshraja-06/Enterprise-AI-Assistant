import React from "react";
import { Lock, Moon, Server, Shield, Sun } from "lucide-react";
import { API_BASE_URL } from "../api/client";
import { useTheme } from "../context/ThemeContext";
import { Badge } from "../components/ui/Badge";
import { Card, CardHeader } from "../components/ui/Card";
import { ErrorBanner } from "../components/ui/StateViews";

export function SettingsPage({ backendStatus, systemInfo, retrievalStatus, error, onRetry }) {
  const { theme, toggleTheme } = useTheme();

  return (
    <div className="space-y-6 animate-enter-up">
      {error && <ErrorBanner message={error} onRetry={onRetry} />}

      <div className="grid gap-6 lg:grid-cols-2">
        <Card>
          <CardHeader
            eyebrow="Workspace Preferences & API"
            title="Interface, Theme &amp; CORS Boundaries"
            action={
              <button
                type="button"
                onClick={toggleTheme}
                className="inline-flex items-center gap-1.5 rounded-md border border-line bg-elevated px-3 py-1.5 text-xs font-medium text-ink"
              >
                {theme === "dark" ? <Sun className="h-3.5 w-3.5 text-[#C6F432]" /> : <Moon className="h-3.5 w-3.5" />}
                Theme: {theme === "dark" ? "Dark" : "Light"}
              </button>
            }
          />
          <div className="divide-y divide-line px-5 py-2 text-xs">
            <div className="flex items-center justify-between py-3">
              <span className="text-muted">Frontend API Base URL</span>
              <span className="font-mono text-ink">{API_BASE_URL}</span>
            </div>
            <div className="flex items-center justify-between py-3">
              <span className="text-muted">Backend Port &amp; Status</span>
              <span className="font-mono text-ink">
                {systemInfo?.backend_port ?? 8000} ({backendStatus.state})
              </span>
            </div>
            <div className="flex items-start justify-between gap-4 py-3">
              <span className="text-muted">Allowed CORS Origins</span>
              <div className="space-y-1 text-right font-mono text-ink">
                {(systemInfo?.cors_allowed_origins || []).map((origin) => (
                  <div key={origin}>{origin}</div>
                ))}
              </div>
            </div>
            <div className="flex items-center justify-between py-3">
              <span className="text-muted">Swagger / OpenAPI Docs</span>
              <a
                href={`${API_BASE_URL}/docs`}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1 font-medium text-pine hover:underline dark:text-[#C6F432]"
              >
                <Server className="h-3.5 w-3.5" />
                Open /docs
              </a>
            </div>
          </div>
        </Card>

        <Card>
          <CardHeader
            eyebrow="Active & Upcoming Subsystems"
            title="AI Pipeline &amp; Vector Store Config"
            action={<Badge tone="pine">Phase 5 Active</Badge>}
          />
          <div className="divide-y divide-line px-5 py-2 text-xs">
            <div className="flex items-center justify-between py-3">
              <span className="text-muted">Embedding Model</span>
              <span className="font-mono text-ink">all-MiniLM-L6-v2 (384-d)</span>
            </div>
            <div className="flex items-center justify-between py-3">
              <span className="text-muted">Vector Database</span>
              <span className="font-mono text-ink">
                ChromaDB ({retrievalStatus?.distance_space || "cosine"})
              </span>
            </div>
            <div className="flex items-center justify-between py-3">
              <span className="text-muted">Local LLM &amp; RAG Generation</span>
              <Badge tone="neutral">
                <Lock className="h-3 w-3" /> Upcoming (Phase 6)
              </Badge>
            </div>
            <div className="flex items-center justify-between py-3">
              <span className="text-muted">Auth / RBAC Access Control</span>
              <Badge tone="neutral">
                <Shield className="h-3 w-3" /> Upcoming (Phase 7)
              </Badge>
            </div>
          </div>
        </Card>
      </div>
    </div>
  );
}
