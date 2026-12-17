import React from "react";

export function NexoraWordmark({ compact = false }) {
  return (
    <div className="flex items-center gap-2.5 select-none">
      <svg
        width="26"
        height="26"
        viewBox="0 0 32 32"
        fill="none"
        aria-hidden="true"
        className="shrink-0"
      >
        <rect
          width="32"
          height="32"
          rx="6"
          fill="#20251F"
          stroke="#C6F432"
          strokeWidth="1.5"
        />
        <path
          d="M9 23V9h3.1l7.7 9.4V9H23v14h-3.1L12.1 13.6V23H9Z"
          fill="#C6F432"
        />
      </svg>
      {!compact && (
        <div className="leading-none">
          <div className="font-display text-[13px] font-bold tracking-[0.14em] text-[#F1F4ED]">
            NEXORA <span className="text-[#C6F432]">/</span>
          </div>
          <div className="mt-0.5 font-mono text-[9.5px] uppercase tracking-[0.18em] text-[#A0AA9D]">
            Intelligence
          </div>
        </div>
      )}
    </div>
  );
}

