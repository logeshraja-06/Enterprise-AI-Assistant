import React from "react";

const TONE_CLASSES = {
  neutral:
    "bg-[#EAEDE6] text-[#353B34] border-[#DFE3DA] dark:bg-[#20251F] dark:text-[#D5DCD2] dark:border-[#30382E]",
  pine:
    "bg-[#244C3A]/10 text-[#244C3A] border-[#244C3A]/25 dark:bg-[#C6F432]/15 dark:text-[#C6F432] dark:border-[#C6F432]/30",
  limeSolid:
    "bg-[#C6F432] text-[#141714] border-[#B2DE24] font-semibold",
  emerald:
    "bg-emerald-500/10 text-emerald-800 border-emerald-600/25 dark:bg-emerald-500/15 dark:text-emerald-300 dark:border-emerald-400/30",
  amber:
    "bg-amber-500/10 text-amber-900 border-amber-600/25 dark:bg-amber-500/15 dark:text-amber-300 dark:border-amber-400/30",
  rose:
    "bg-rose-500/10 text-rose-800 border-rose-600/25 dark:bg-rose-500/15 dark:text-rose-300 dark:border-rose-400/30",
  // Legacy tone aliases for zero-breakage migration across subcomponents
  slate:
    "bg-[#EAEDE6] text-[#454C44] border-[#DFE3DA] dark:bg-[#20251F] dark:text-[#A0AA9D] dark:border-[#30382E]",
  indigo:
    "bg-[#244C3A]/10 text-[#244C3A] border-[#244C3A]/25 dark:bg-[#C6F432]/15 dark:text-[#C6F432] dark:border-[#C6F432]/30",
};

export function Badge({ children, tone = "neutral", className = "" }) {
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-[5px] border px-2 py-0.5 font-mono text-[11px] font-medium leading-tight tracking-tight ${
        TONE_CLASSES[tone] || TONE_CLASSES.neutral
      } ${className}`}
    >
      {children}
    </span>
  );
}
