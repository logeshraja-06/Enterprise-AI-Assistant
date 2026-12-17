import React, { useState } from "react";
import { Check, Copy } from "lucide-react";

function sanitizeUrl(url) {
  try {
    const u = new URL(url);
    return u.protocol === "https:" || u.protocol === "http:" ? url : null;
  } catch {
    return null;
  }
}

function renderInline(text) {
  if (!text) return null;
  // Tokenize inline code, bold, italic, and safe markdown links without raw HTML execution
  const tokenRegex = /(`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*|\[[^\]]+\]\([^)]+\))/g;
  const parts = text.split(tokenRegex);

  return parts.map((part, idx) => {
    if (!part) return null;
    if (part.startsWith("`") && part.endsWith("`") && part.length >= 2) {
      return (
        <code
          key={idx}
          className="rounded border border-line bg-elevated px-1.5 py-0.5 font-mono text-[11.5px] text-pine dark:text-[#C6F432]"
        >
          {part.slice(1, -1)}
        </code>
      );
    }
    if (part.startsWith("**") && part.endsWith("**") && part.length >= 4) {
      return (
        <strong key={idx} className="font-semibold text-ink">
          {part.slice(2, -2)}
        </strong>
      );
    }
    if (part.startsWith("*") && part.endsWith("*") && part.length >= 2) {
      return (
        <em key={idx} className="italic">
          {part.slice(1, -1)}
        </em>
      );
    }
    const linkMatch = part.match(/^\[([^\]]+)\]\(([^)]+)\)$/);
    if (linkMatch) {
      const safe = sanitizeUrl(linkMatch[2]);
      if (!safe) return <span key={idx}>{linkMatch[1]}</span>;
      return (
        <a
          key={idx}
          href={safe}
          target="_blank"
          rel="noopener noreferrer"
          className="underline decoration-pine/60 underline-offset-2 hover:text-pine dark:decoration-[#C6F432]/60 dark:hover:text-[#C6F432]"
        >
          {linkMatch[1]}
        </a>
      );
    }
    return <React.Fragment key={idx}>{part}</React.Fragment>;
  });
}

function CodeBlock({ language, code }) {
  const [copied, setCopied] = useState(false);

  const handleCopy = () => {
    navigator.clipboard?.writeText(code).then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 1600);
    });
  };

  return (
    <div className="my-3 overflow-hidden rounded-lg border border-line bg-[#141714] text-[#F1F4ED]">
      <div className="flex items-center justify-between border-b border-[#252B23] bg-[#1A1F19] px-3.5 py-1.5 font-mono text-[10.5px] text-[#A0AA9D]">
        <span className="uppercase">{language || "code"}</span>
        <button
          type="button"
          onClick={handleCopy}
          className="inline-flex items-center gap-1 rounded px-2 py-0.5 text-[10.5px] text-[#F1F4ED] transition hover:bg-[#252B23]"
        >
          {copied ? (
            <>
              <Check className="h-3 w-3 text-[#C6F432]" /> Copied
            </>
          ) : (
            <>
              <Copy className="h-3 w-3" /> Copy
            </>
          )}
        </button>
      </div>
      <pre className="overflow-x-auto p-3.5 font-mono text-[12px] leading-relaxed">
        <code>{code}</code>
      </pre>
    </div>
  );
}

/**
 * Pure React JSX Markdown renderer — strictly escapes HTML entities (zero dangerouslySetInnerHTML).
 */
export function MarkdownMessage({ content }) {
  if (!content) return null;

  const segments = [];
  const fenceRegex = /```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g;
  let lastIndex = 0;
  let match;

  while ((match = fenceRegex.exec(content)) !== null) {
    if (match.index > lastIndex) {
      segments.push({ type: "text", value: content.slice(lastIndex, match.index) });
    }
    segments.push({ type: "code", language: match[1], value: match[2].replace(/\n$/, "") });
    lastIndex = match.index + match[0].length;
  }
  if (lastIndex < content.length) {
    segments.push({ type: "text", value: content.slice(lastIndex) });
  }

  return (
    <div className="space-y-2 text-[13.5px] leading-relaxed text-ink">
      {segments.map((seg, idx) => {
        if (seg.type === "code") {
          return <CodeBlock key={idx} language={seg.language} code={seg.value} />;
        }

        const blocks = seg.value.split(/\n{2,}/);
        return (
          <React.Fragment key={idx}>
            {blocks.map((block, bIdx) => {
              const trimmed = block.trim();
              if (!trimmed) return null;

              // Headings
              const hMatch = trimmed.match(/^(#{1,3})\s+(.+)$/);
              if (hMatch) {
                const level = hMatch[1].length;
                return (
                  <p
                    key={bIdx}
                    className={`font-display font-semibold text-ink ${
                      level === 1 ? "text-base" : level === 2 ? "text-sm" : "text-[13.5px]"
                    }`}
                  >
                    {renderInline(hMatch[2])}
                  </p>
                );
              }

              // Bullet or numbered list
              const lines = trimmed.split("\n");
              const isBulletList = lines.every((l) => /^\s*[-*]\s+/.test(l));
              const isNumList = lines.every((l) => /^\s*\d+\.\s+/.test(l));
              if (isBulletList) {
                return (
                  <ul key={bIdx} className="list-disc space-y-1 pl-5">
                    {lines.map((l, lIdx) => (
                      <li key={lIdx}>{renderInline(l.replace(/^\s*[-*]\s+/, ""))}</li>
                    ))}
                  </ul>
                );
              }
              if (isNumList) {
                return (
                  <ol key={bIdx} className="list-decimal space-y-1 pl-5">
                    {lines.map((l, lIdx) => (
                      <li key={lIdx}>{renderInline(l.replace(/^\s*\d+\.\s+/, ""))}</li>
                    ))}
                  </ol>
                );
              }

              return (
                <p key={bIdx} className="whitespace-pre-wrap">
                  {renderInline(trimmed)}
                </p>
              );
            })}
          </React.Fragment>
        );
      })}
    </div>
  );
}

