# `NEXORA / INTELLIGENCE` UI/UX Design System

## 1. Visual Direction & Palette Tokens

Phase 5 replaces the default Phase 1–4 slate-and-indigo scaffold with an editorial **Editorial Intelligence (`NEXORA / INTELLIGENCE`)** design system built on CSS custom properties (`frontend/src/index.css`) mapped directly into `frontend/tailwind.config.js` (`darkMode: "class"`).

| Token | Light Mode Value | Dark Mode Value | Role |
|---|---|---|---|
| `--bg-canvas` (`bg-canvas`) | `#F5F5F0` | `#10130F` | Main page workspace background |
| `--bg-surface` (`bg-surface`) | `#FFFFFF` | `#181C17` | Primary cards, top header, modals |
| `--bg-elevated` (`bg-elevated`) | `#FAFAF6` | `#20251F` | Secondary panels, stat wells, code previews |
| `--bg-sidebar` (`bg-sidebar`) | `#141714` | `#0D100C` | Persistent dark navigation rail |
| `--text-primary` (`text-ink`) | `#141714` | `#F1F4ED` | Primary headings & body copy |
| `--text-secondary` (`text-muted`) | `#5B615A` | `#A0AA9D` | Descriptions, table headers, labels |
| `--accent-primary` (`bg-accent`) | `#C6F432` | `#C6F432` | Active sidebar highlight & electric lime brand dot |
| `--accent-secondary` (`text-pine`) | `#244C3A` | `#4EA17E` | Primary CTA buttons (Light) & active tabs |
| `--border-subtle` (`border-line`) | `#DFE3DA` | `#30382E` | Crisp 1px hairlines across cards & tables |

## 2. Typography & Local Font Assets

All web fonts are bundled locally inside `frontend/node_modules/@fontsource/` (`latin` subset `.woff2` + `.woff` fallback)—zero external Google Fonts network requests:
- **Headings (`font-display`):** `Space Grotesk` (`500`, `600`, `700`)
- **UI Body (`font-sans`):** `Manrope` (`400`, `500`, `600`, `700`)
- **Telemetry / Metrics / Code (`font-mono`):** `IBM Plex Mono` (`400`, `500`, `600`)

## 3. Navigation Architecture & Route Bundle Splitting

- **Top-Level IA (`frontend/src/data/navigation.js`):**
  - *Workspace:* Overview, Knowledge Base, Semantic Search, AI Assistant *(Phase 6)*
  - *AI Studio:* AI Pipeline, NLP Playground, Embedding Studio, Retrieval Lab, Evaluation
  - *System:* System Diagnostics, Settings
- **Code Splitting (`frontend/src/App.jsx`):** All 11 routes use `React.lazy(...)` + `<Suspense>`, reducing initial main entry JavaScript from **`317.39 kB` (`85.09 kB` gzip)** to **`185.16 kB` (`58.21 kB` gzip)** and CSS from `76.61 kB` (`23.31 kB` gzip) to **`39.99 kB` (`7.70 kB` gzip)**.
- **Accessibility & Motion:** High-contrast `--shadow-focus` focus rings, keyboard `Escape` modal closure, `Ctrl+K` global semantic search bar shortcut in `TopHeader`, responsive `390px` mobile slide-out drawer, and `@media (prefers-reduced-motion: reduce)` handling.

