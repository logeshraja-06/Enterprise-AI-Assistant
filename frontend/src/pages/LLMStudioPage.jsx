import React, { useEffect, useRef, useState } from "react";
import { Play, Sliders, Square } from "lucide-react";
import {
  fetchLLMStatus,
  fetchPromptTemplates,
  runLLMGenerate,
  streamLLMChat,
} from "../api/client";
import {
  QuantizationMemoryCalculator,
  SamplingEducationalVisualizer,
} from "../components/llm/LLMEducationalSimulators";
import { MarkdownMessage } from "../components/llm/MarkdownMessage";
import { Badge } from "../components/ui/Badge";
import { Card, CardHeader } from "../components/ui/Card";
import { ErrorBanner } from "../components/ui/StateViews";

export function LLMStudioPage() {
  const [templates, setTemplates] = useState([]);
  const [selectedTemplate, setSelectedTemplate] = useState("general_assistant");
  const [systemPrompt, setSystemPrompt] = useState("");
  const [userPrompt, setUserPrompt] = useState(
    "Compare MiniLM (encoder embedding model) and Qwen2.5 (decoder LLM) cleanly."
  );
  const [manualContext, setManualContext] = useState("");
  const [modelId, setModelId] = useState("qwen2.5:3b");
  const [availableModels, setAvailableModels] = useState(["qwen2.5:3b"]);

  // Validated generation controls
  const [temperature, setTemperature] = useState(0.2);
  const [topK, setTopK] = useState(40);
  const [topP, setTopP] = useState(0.9);
  const [maxTokens, setMaxTokens] = useState(512);
  const [contextLength, setContextLength] = useState(4096);
  const [repeatPenalty, setRepeatPenalty] = useState(1.1);
  const [stopSeqText, setStopSeqText] = useState("");
  const [streamMode, setStreamMode] = useState(true);

  const [outputText, setOutputText] = useState("");
  const [runMetrics, setRunMetrics] = useState(null);
  const [ctxReport, setCtxReport] = useState(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState(null);
  const abortRef = useRef(null);

  useEffect(() => {
    Promise.all([fetchPromptTemplates(), fetchLLMStatus()])
      .then(([tplRes, stRes]) => {
        const list = tplRes.data?.templates || [];
        setTemplates(list);
        const initial = list.find((t) => t.id === "general_assistant");
        if (initial) setSystemPrompt(initial.system_prompt);
        if (stRes.data?.installed_model_ids?.length) {
          setAvailableModels(stRes.data.installed_model_ids);
          setModelId(stRes.data.default_model || stRes.data.installed_model_ids[0]);
        }
      })
      .catch((err) => setError(err.message));
  }, []);

  const handleTemplateChange = (id) => {
    setSelectedTemplate(id);
    const found = templates.find((t) => t.id === id);
    if (found) setSystemPrompt(found.system_prompt);
  };

  const handleRun = async (e) => {
    e.preventDefault();
    if (!userPrompt.trim() || running) return;
    setRunning(true);
    setError(null);
    setOutputText("");
    setRunMetrics(null);
    setCtxReport(null);

    const stopList = stopSeqText
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);

    const params = {
      temperature: Number(temperature),
      top_k: Number(topK),
      top_p: Number(topP),
      max_tokens: Number(maxTokens),
      context_length: Number(contextLength),
      repeat_penalty: Number(repeatPenalty),
      stop_sequences: stopList,
      keep_alive: "5m",
    };

    try {
      if (streamMode) {
        const ctrl = new AbortController();
        abortRef.current = ctrl;
        await streamLLMChat({
          signal: ctrl.signal,
          payload: {
            message: userPrompt,
            model_id: modelId,
            template_id: selectedTemplate,
            system_prompt: systemPrompt,
            manual_context: manualContext || null,
            params,
          },
          onEvent: (ev, data) => {
            if (ev === "started" && data?.context_report) {
              setCtxReport(data.context_report);
            } else if (ev === "delta" && data?.text) {
              setOutputText((prev) => prev + data.text);
            } else if (ev === "metrics") {
              setRunMetrics(data.metrics);
              if (data.context_report) setCtxReport(data.context_report);
            } else if (ev === "error") {
              setError(data?.message || "Streaming error.");
            }
          },
        });
      } else {
        const res = await runLLMGenerate({
          prompt: userPrompt,
          system_prompt: systemPrompt,
          template_id: selectedTemplate,
          manual_context: manualContext || null,
          model_id: modelId,
          params,
        });
        setOutputText(res.data.content);
        setRunMetrics(res.data.metrics);
        setCtxReport(res.data.context_report);
      }
    } catch (err) {
      if (!err.isCanceled) setError(err.message);
    } finally {
      setRunning(false);
      abortRef.current = null;
    }
  };

  return (
    <div className="space-y-6 animate-enter-up">
      {error && <ErrorBanner message={error} />}

      <Card>
        <CardHeader
          eyebrow="Phase 6 Prompt Engineering & Sampling Sandbox"
          title="LLM Parameter & Prompt Studio"
          subtitle="Experiment directly with system prompts, manual context text, sampling parameters, and real Ollama runtime latency telemetry"
          action={<Badge tone="pine">No Auto RAG</Badge>}
        />
        <form onSubmit={handleRun} className="grid gap-6 p-5 lg:grid-cols-12">
          {/* Prompt Inputs */}
          <div className="space-y-4 lg:col-span-7">
            <div className="grid gap-3 sm:grid-cols-2">
              <label className="block text-xs">
                <span className="font-mono text-[10.5px] uppercase text-muted">
                  Prompt Template
                </span>
                <select
                  value={selectedTemplate}
                  onChange={(e) => handleTemplateChange(e.target.value)}
                  className="mt-1 w-full rounded-[7px] border border-line bg-elevated px-3 py-2 text-xs text-ink"
                >
                  {templates.map((t) => (
                    <option key={t.id} value={t.id}>
                      {t.name}
                    </option>
                  ))}
                </select>
              </label>

              <label className="block text-xs">
                <span className="font-mono text-[10.5px] uppercase text-muted">Model</span>
                <select
                  value={modelId}
                  onChange={(e) => setModelId(e.target.value)}
                  className="mt-1 w-full rounded-[7px] border border-line bg-elevated px-3 py-2 font-mono text-xs text-ink"
                >
                  {availableModels.map((m) => (
                    <option key={m} value={m}>
                      {m}
                    </option>
                  ))}
                </select>
              </label>
            </div>

            <label className="block text-xs">
              <span className="font-mono text-[10.5px] uppercase text-muted">
                System Prompt
              </span>
              <textarea
                rows={3}
                value={systemPrompt}
                onChange={(e) => setSystemPrompt(e.target.value)}
                className="mt-1 w-full rounded-lg border border-line bg-elevated p-3 font-mono text-xs text-ink"
              />
            </label>

            <label className="block text-xs">
              <span className="font-mono text-[10.5px] uppercase text-muted">
                User Prompt
              </span>
              <textarea
                rows={3}
                value={userPrompt}
                onChange={(e) => setUserPrompt(e.target.value)}
                className="mt-1 w-full rounded-lg border border-line bg-elevated p-3 text-xs text-ink"
              />
            </label>

            <label className="block text-xs">
              <span className="font-mono text-[10.5px] uppercase text-muted">
                Optional Manual Reference Text (Manual Context-Only Experiment — Never Auto ChromaDB)
              </span>
              <textarea
                rows={2}
                value={manualContext}
                onChange={(e) => setManualContext(e.target.value)}
                placeholder="Paste excerpt manually to compare ungrounded vs. context-only answers..."
                className="mt-1 w-full rounded-lg border border-line bg-elevated p-2.5 text-xs text-ink placeholder:text-muted"
              />
            </label>
          </div>

          {/* Sampling Controls */}
          <div className="space-y-3 rounded-xl border border-line bg-elevated p-4 text-xs lg:col-span-5">
            <p className="flex items-center gap-1.5 font-display text-xs font-semibold text-ink">
              <Sliders className="h-3.5 w-3.5 text-pine dark:text-[#C6F432]" />
              Generation &amp; Decoding Controls
            </p>

            <label className="block">
              <div className="flex justify-between font-mono text-[11px]">
                <span>Temperature</span>
                <strong>{temperature}</strong>
              </div>
              <input
                type="range"
                min={0}
                max={2}
                step={0.05}
                value={temperature}
                onChange={(e) => setTemperature(Number(e.target.value))}
                className="w-full accent-[#244C3A] dark:accent-[#C6F432]"
              />
            </label>

            <div className="grid grid-cols-2 gap-3">
              <label className="block">
                <span className="font-mono text-[10.5px] text-muted">Top-K Sampling</span>
                <input
                  type="number"
                  min={1}
                  max={200}
                  value={topK}
                  onChange={(e) => setTopK(Number(e.target.value))}
                  className="mt-1 w-full rounded border border-line bg-surface px-2.5 py-1.5 font-mono text-xs text-ink"
                />
              </label>
              <label className="block">
                <span className="font-mono text-[10.5px] text-muted">Top-P</span>
                <input
                  type="number"
                  min={0.05}
                  max={1}
                  step={0.05}
                  value={topP}
                  onChange={(e) => setTopP(Number(e.target.value))}
                  className="mt-1 w-full rounded border border-line bg-surface px-2.5 py-1.5 font-mono text-xs text-ink"
                />
              </label>
              <label className="block">
                <span className="font-mono text-[10.5px] text-muted">Max Output Tokens</span>
                <input
                  type="number"
                  min={16}
                  max={2048}
                  step={16}
                  value={maxTokens}
                  onChange={(e) => setMaxTokens(Number(e.target.value))}
                  className="mt-1 w-full rounded border border-line bg-surface px-2.5 py-1.5 font-mono text-xs text-ink"
                />
              </label>
              <label className="block">
                <span className="font-mono text-[10.5px] text-muted">Context Length</span>
                <select
                  value={contextLength}
                  onChange={(e) => setContextLength(Number(e.target.value))}
                  className="mt-1 w-full rounded border border-line bg-surface px-2 py-1.5 font-mono text-xs text-ink"
                >
                  <option value={2048}>2048</option>
                  <option value={4096}>4096</option>
                </select>
              </label>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <label className="block">
                <span className="font-mono text-[10.5px] text-muted">Repeat Penalty</span>
                <input
                  type="number"
                  min={0.8}
                  max={1.8}
                  step={0.05}
                  value={repeatPenalty}
                  onChange={(e) => setRepeatPenalty(Number(e.target.value))}
                  className="mt-1 w-full rounded border border-line bg-surface px-2.5 py-1.5 font-mono text-xs text-ink"
                />
              </label>
              <label className="block">
                <span className="font-mono text-[10.5px] text-muted">Stop Sequences (csv)</span>
                <input
                  type="text"
                  value={stopSeqText}
                  onChange={(e) => setStopSeqText(e.target.value)}
                  placeholder="###, END"
                  className="mt-1 w-full rounded border border-line bg-surface px-2.5 py-1.5 font-mono text-xs text-ink"
                />
              </label>
            </div>

            <div className="flex items-center justify-between pt-2">
              <label className="inline-flex cursor-pointer items-center gap-2 text-xs text-ink">
                <input
                  type="checkbox"
                  checked={streamMode}
                  onChange={(e) => setStreamMode(e.target.checked)}
                  className="h-4 w-4 accent-[#244C3A] dark:accent-[#C6F432]"
                />
                <span>SSE Token Streaming</span>
              </label>

              {running && streamMode ? (
                <button
                  type="button"
                  onClick={() => abortRef.current?.abort()}
                  className="inline-flex items-center gap-1.5 rounded-[7px] bg-rose-600 px-4 py-2 font-display text-xs font-semibold text-white"
                >
                  <Square className="h-3.5 w-3.5 fill-current" /> Stop
                </button>
              ) : (
                <button
                  type="submit"
                  disabled={running}
                  className="inline-flex items-center gap-1.5 rounded-[7px] bg-[#141714] px-4 py-2 font-display text-xs font-semibold text-[#C6F432] disabled:opacity-50 dark:bg-[#C6F432] dark:text-[#141714]"
                >
                  <Play className="h-3.5 w-3.5" />
                  {running ? "Generating..." : "Run Prompt"}
                </button>
              )}
            </div>
          </div>
        </form>

        {/* Output & Real Timing Telemetry */}
        {(outputText || runMetrics || ctxReport) && (
          <div className="space-y-4 border-t border-line bg-elevated p-5">
            {runMetrics && (
              <div className="grid gap-3 sm:grid-cols-3 lg:grid-cols-6 font-mono text-xs">
                <div className="rounded-lg border border-line bg-surface p-2.5">
                  <span className="text-[10px] uppercase text-muted">TTFT</span>
                  <p className="font-semibold text-ink">
                    {runMetrics.time_to_first_token_ms != null
                      ? `${runMetrics.time_to_first_token_ms} ms`
                      : "Non-stream"}
                  </p>
                </div>
                <div className="rounded-lg border border-line bg-surface p-2.5">
                  <span className="text-[10px] uppercase text-muted">Speed</span>
                  <p className="font-semibold text-pine dark:text-[#C6F432]">
                    {runMetrics.generation_tokens_per_sec ?? "—"} tok/s
                  </p>
                </div>
                <div className="rounded-lg border border-line bg-surface p-2.5">
                  <span className="text-[10px] uppercase text-muted">Prompt Tokens</span>
                  <p className="font-semibold text-ink">{runMetrics.prompt_eval_count ?? "—"}</p>
                </div>
                <div className="rounded-lg border border-line bg-surface p-2.5">
                  <span className="text-[10px] uppercase text-muted">Generated Tokens</span>
                  <p className="font-semibold text-ink">{runMetrics.eval_count ?? "—"}</p>
                </div>
                <div className="rounded-lg border border-line bg-surface p-2.5">
                  <span className="text-[10px] uppercase text-muted">Load Time</span>
                  <p className="font-semibold text-ink">{runMetrics.load_duration_ms ?? 0} ms</p>
                </div>
                <div className="rounded-lg border border-line bg-surface p-2.5">
                  <span className="text-[10px] uppercase text-muted">Total Duration</span>
                  <p className="font-semibold text-ink">{runMetrics.total_duration_ms ?? "—"} ms</p>
                </div>
              </div>
            )}

            {ctxReport && (
              <div className="rounded-lg border border-line bg-surface px-3.5 py-2 font-mono text-[11px] text-muted">
                Context Budget ({ctxReport.accounting_method}): est. prompt {ctxReport.estimated_prompt_tokens} +{" "}
                {ctxReport.reserved_output_tokens} reserved / {ctxReport.context_limit_tokens} total (
                {(ctxReport.utilization_ratio * 100).toFixed(1)}% capacity)
              </div>
            )}

            <div className="rounded-xl border border-line bg-surface p-4">
              <MarkdownMessage content={outputText} />
            </div>
          </div>
        )}
      </Card>

      <SamplingEducationalVisualizer />
      <QuantizationMemoryCalculator />
    </div>
  );
}

