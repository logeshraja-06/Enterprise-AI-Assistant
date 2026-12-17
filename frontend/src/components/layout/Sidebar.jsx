import React from "react";
import { PanelLeftClose, PanelLeftOpen, X } from "lucide-react";
import { NAV_GROUPS } from "../../data/navigation";
import { NexoraWordmark } from "./NexoraWordmark";

export function Sidebar({
  activePage,
  onSelectPage,
  mobileOpen,
  onCloseMobile,
  collapsed,
  onToggleCollapse,
  retrievalStatus,
}) {
  const navContent = (
    <div className="flex h-full flex-col bg-sidebar text-[#F1F4ED]">
      {/* Brand Header */}
      <div className="flex items-center justify-between border-b border-[#252B23] px-4 py-4">
        <NexoraWordmark compact={collapsed} />
        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={onToggleCollapse}
            aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
            className="hidden rounded-md p-1.5 text-[#A0AA9D] transition hover:bg-[#20251F] hover:text-[#F1F4ED] lg:inline-flex"
          >
            {collapsed ? (
              <PanelLeftOpen className="h-4 w-4" />
            ) : (
              <PanelLeftClose className="h-4 w-4" />
            )}
          </button>
          <button
            type="button"
            onClick={onCloseMobile}
            aria-label="Close navigation menu"
            className="rounded-md p-1.5 text-[#A0AA9D] hover:bg-[#20251F] hover:text-[#F1F4ED] lg:hidden"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
      </div>

      {/* Grouped Navigation */}
      <nav
        aria-label="Primary Sidebar"
        className="flex-1 space-y-5 overflow-y-auto px-3 py-4"
      >
        {NAV_GROUPS.map((section) => (
          <div key={section.group}>
            {!collapsed && (
              <p className="mb-1.5 px-2.5 font-mono text-[10px] font-semibold uppercase tracking-[0.16em] text-[#777D75]">
                {section.group}
              </p>
            )}
            <div className="space-y-0.5">
              {section.items.map((item) => {
                const Icon = item.icon;
                const isActive = activePage === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    title={collapsed ? item.label : undefined}
                    onClick={() => {
                      onSelectPage(item.id);
                      onCloseMobile();
                    }}
                    className={`group flex w-full items-center justify-between rounded-[7px] px-2.5 py-2 text-left text-[13px] font-medium transition-colors duration-150 ${
                      isActive
                        ? "bg-[#20251F] text-[#F1F4ED] shadow-[inset_2px_0_0_0_#C6F432]"
                        : "text-[#A0AA9D] hover:bg-[#1A1F19] hover:text-[#F1F4ED]"
                    }`}
                  >
                    <span className="flex min-w-0 items-center gap-2.5">
                      <Icon
                        className={`h-4 w-4 shrink-0 ${
                          isActive
                            ? "text-[#C6F432]"
                            : "text-[#777D75] group-hover:text-[#F1F4ED]"
                        }`}
                      />
                      {!collapsed && <span className="truncate">{item.label}</span>}
                    </span>
                    {!collapsed && !item.available && (
                      <span className="shrink-0 rounded border border-[#30382E] bg-[#181C17] px-1.5 py-0.5 font-mono text-[9.5px] text-[#777D75]">
                        {item.phase}
                      </span>
                    )}
                  </button>
                );
              })}
            </div>
          </div>
        ))}
      </nav>

      {/* Bottom Index Telemetry Footer */}
      {!collapsed && (
        <div className="border-t border-[#252B23] p-3.5">
          <div className="rounded-[8px] border border-[#2C332A] bg-[#181C17] p-3">
            <div className="flex items-center justify-between font-mono text-[10px] uppercase tracking-wider">
              <span className="text-[#A0AA9D]">Vector Index</span>
              <span
                className={
                  retrievalStatus?.in_sync
                    ? "text-[#C6F432]"
                    : "text-amber-400"
                }
              >
                {retrievalStatus?.in_sync ? "SYNCED" : "CHECK"}
              </span>
            </div>
            <p className="mt-1 font-mono text-xs text-[#F1F4ED]">
              {retrievalStatus
                ? `${retrievalStatus.chroma_indexed_vectors} / ${retrievalStatus.sqlite_active_embeddings} vectors`
                : "ChromaDB local"}
            </p>
            <p className="mt-0.5 truncate font-mono text-[10px] text-[#777D75]">
              Cosine HNSW • Phase 5 Active
            </p>
          </div>
        </div>
      )}
    </div>
  );

  return (
    <>
      <aside
        className={`hidden shrink-0 border-r border-[#252B23] transition-[width] duration-200 lg:block ${
          collapsed ? "w-[68px]" : "w-[248px]"
        }`}
      >
        <div className="sticky top-0 h-screen">{navContent}</div>
      </aside>

      {mobileOpen && (
        <div
          className="fixed inset-0 z-50 flex lg:hidden"
          role="dialog"
          aria-modal="true"
          aria-label="Mobile Navigation"
        >
          <div
            className="fixed inset-0 bg-black/60 backdrop-blur-[2px]"
            onClick={onCloseMobile}
          />
          <aside className="relative z-10 w-[264px] shadow-2xl">{navContent}</aside>
        </div>
      )}
    </>
  );
}
