import React from "react";

export function Card({ children, className = "" }) {
  return (
    <section
      className={`nx-card transition-colors duration-200 ${className}`}
    >
      {children}
    </section>
  );
}

export function CardHeader({ title, subtitle, action, eyebrow }) {
  return (
    <div className="flex flex-wrap items-start justify-between gap-3 border-b border-line px-5 py-4">
      <div className="min-w-0">
        {eyebrow && (
          <p className="mb-1 font-mono text-[10.5px] uppercase tracking-[0.14em] text-muted">
            {eyebrow}
          </p>
        )}
        <h3 className="font-display text-[15px] font-semibold text-ink">
          {title}
        </h3>
        {subtitle && (
          <p className="mt-0.5 text-xs leading-relaxed text-muted">{subtitle}</p>
        )}
      </div>
      {action && <div className="shrink-0">{action}</div>}
    </div>
  );
}

export function MetricTile({
  label,
  value,
  hint,
  icon: Icon,
  accent = "pine",
}) {
  const accentStrip =
    accent === "lime"
      ? "bg-[#C6F432]"
      : accent === "emerald"
      ? "bg-[#244C3A] dark:bg-[#4EA17E]"
      : accent === "amber"
      ? "bg-amber-600"
      : "bg-[#141714] dark:bg-[#A0AA9D]";

  return (
    <div className="nx-card relative overflow-hidden p-4 transition-colors duration-150">
      <div className={`absolute left-0 top-0 h-full w-1 ${accentStrip}`} />
      <div className="flex items-start justify-between gap-2 pl-2">
        <div className="min-w-0">
          <p className="font-mono text-[10.5px] uppercase tracking-[0.1em] text-muted">
            {label}
          </p>
          <p className="mt-1.5 font-display text-2xl font-bold tracking-tight text-ink">
            {value}
          </p>
        </div>
        {Icon && (
          <div className="rounded-md border border-line bg-elevated p-2 text-muted">
            <Icon className="h-4 w-4" />
          </div>
        )}
      </div>
      {hint && <p className="mt-2 pl-2 text-[11.5px] text-muted">{hint}</p>}
    </div>
  );
}
