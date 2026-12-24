import React, { useCallback, useEffect, useState } from "react";
import type { BridgeClient } from "../lib/bridge";
import { MarkdownView } from "../lib/markdown";
import type {
  AnalysisModuleMeta,
  OllamaModelsResponse,
  OverlayConfig,
  SpeakerInfo,
} from "../types";
import { IconCopy, IconDownload, IconRefresh, IconSpark } from "./Icons";

interface AnalyzerTabProps {
  client: BridgeClient;
  config: OverlayConfig;
  modulesMeta: AnalysisModuleMeta[];
  speakers: SpeakerInfo[];
  transcriptCount: number;
  running: boolean;
  statusText: string;
  markdown: string;
  errorText: string;
  onPatchConfig: (patch: Partial<OverlayConfig>) => void;
  onStartAnalyze: (params: Record<string, unknown>) => Promise<void>;
  onCancelAnalyze: () => Promise<void>;
  onNotify: (msg: string) => void;
}

export function AnalyzerTab({
  client,
  config,
  modulesMeta,
  speakers,
  transcriptCount,
  running,
  statusText,
  markdown,
  errorText,
  onPatchConfig,
  onStartAnalyze,
  onCancelAnalyze,
  onNotify,
}: AnalyzerTabProps): React.ReactElement {
  const [ollamaInfo, setOllamaInfo] = useState<OllamaModelsResponse | null>(null);
  const [loadingModels, setLoadingModels] = useState(false);
  const [speakerFocus, setSpeakerFocus] = useState("");
  const [isolateSpeaker, setIsolateSpeaker] = useState(false);
  const [customPrompt, setCustomPrompt] = useState("");
  const [viewMode, setViewMode] = useState<"rendered" | "raw">("rendered");
  const [baseUrlDraft, setBaseUrlDraft] = useState(config.summary_base_url);
  const [apiKeyEnvDraft, setApiKeyEnvDraft] = useState(config.summary_api_key_env);

  useEffect(() => {
    setBaseUrlDraft(config.summary_base_url);
  }, [config.summary_base_url]);

  useEffect(() => {
    setApiKeyEnvDraft(config.summary_api_key_env);
  }, [config.summary_api_key_env]);

  const refreshModels = useCallback(async () => {
    setLoadingModels(true);
    try {
      const res = await client.fetchOllamaModels({
        provider: config.summary_provider,
        base_url: config.summary_base_url,
        api_key_env: config.summary_api_key_env,
      });
      setOllamaInfo(res);
    } catch {
      setOllamaInfo(null);
    } finally {
      setLoadingModels(false);
    }
  }, [client, config.summary_api_key_env, config.summary_base_url, config.summary_provider]);

  useEffect(() => {
    void refreshModels();
  }, [refreshModels]);

  const toggleModule = (key: string) => {
    const next = { ...config.summary_modules, [key]: !config.summary_modules[key] };
    onPatchConfig({ summary_modules: next });
  };

  const setAllModules = (enabled: boolean) => {
    const next: Record<string, boolean> = {};
    for (const m of modulesMeta) {
      next[m.key] = enabled;
    }
    onPatchConfig({ summary_modules: next });
  };

  const handleGenerate = () => {
    void onStartAnalyze({
      provider: config.summary_provider,
      model: config.summary_model,
      base_url: config.summary_base_url,
      api_key_env: config.summary_api_key_env,
      fast_no_think: config.summary_fast_no_think,
      unload_asr_gpu: config.summary_unload_asr_gpu,
      modules: config.summary_modules,
      speaker_focus: speakerFocus,
      isolate_speaker: isolateSpeaker,
      custom_prompt: customPrompt,
    });
  };

  const copyMarkdown = async () => {
    if (!markdown) return;
    try {
      await navigator.clipboard.writeText(markdown);
      onNotify("Copied analysis Markdown to clipboard.");
    } catch {
      onNotify("Clipboard permission blocked by browser.");
    }
  };

  const downloadMarkdown = () => {
    if (!markdown) return;
    const blob = new Blob([markdown], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `rhythm-asr-analysis-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-")}.md`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const modelList = ollamaInfo?.models || [];

  return (
    <section className="panel" aria-label="Transcript analyzer">
      <h2 className="panel-heading">Transcript analyzer (local proxy)</h2>

      <div className="setting-row">
        <div className="setting-meta">
          <label className="setting-label" htmlFor="an-provider">
            LLM backend
          </label>
          <span className="setting-sub">
            Proxied through local Rhythm-ASR bridge (never calls port 11434 directly from browser)
          </span>
        </div>
        <div className="setting-ctrl setting-ctrl-wide">
          <select
            id="an-provider"
            className="select"
            value={config.summary_provider}
            onChange={(e) =>
              onPatchConfig({
                summary_provider: e.target.value as OverlayConfig["summary_provider"],
              })
            }
          >
            <option value="ollama">Ollama (Local)</option>
            <option value="lmstudio">LM Studio (Local)</option>
            <option value="openai_compat">OpenAI-Compatible (Env key)</option>
          </select>
        </div>
      </div>

      <div className="setting-row">
        <div className="setting-meta">
          <label className="setting-label" htmlFor="an-model">
            Model
          </label>
          <span className="setting-sub">
            {ollamaInfo?.recommendation
              ? ollamaInfo.recommendation.recommended_model
                ? `Suggested for ${Math.round((ollamaInfo.vram_mb || 0) / 1024)} GB VRAM: ${ollamaInfo.recommendation.recommended_model}`
                : ollamaInfo.recommendation.note
              : "Click Refresh to detect local Ollama models"}
          </span>
        </div>
        <div className="setting-ctrl" style={{ flexWrap: "wrap", justifyContent: "flex-end" }}>
          {modelList.length > 0 ? (
            <select
              id="an-model"
              className="select"
              style={{ width: 200 }}
              value={modelList.includes(config.summary_model) ? config.summary_model : ""}
              onChange={(e) => {
                if (e.target.value) onPatchConfig({ summary_model: e.target.value });
              }}
            >
              {!modelList.includes(config.summary_model) ? (
                <option value="">Custom: {config.summary_model}</option>
              ) : null}
              {modelList.map((m) => (
                <option key={m} value={m}>
                  {m}
                </option>
              ))}
            </select>
          ) : (
            <input
              id="an-model"
              className="input"
              style={{ width: 200 }}
              type="text"
              value={config.summary_model}
              onChange={(e) => onPatchConfig({ summary_model: e.target.value })}
            />
          )}
          <button
            className="btn"
            type="button"
            disabled={loadingModels}
            onClick={() => void refreshModels()}
          >
            <IconRefresh />
            {loadingModels ? "Checking..." : "Models"}
          </button>
        </div>
      </div>

      {config.summary_provider !== "ollama" ? (
        <div className="setting-row">
          <div className="setting-meta">
            <label className="setting-label" htmlFor="an-base-url">
              Endpoint URL and API key env var
            </label>
            <span className="setting-sub">
              Optional http(s) base URL and environment variable name (never enter raw API keys)
            </span>
          </div>
          <div className="setting-ctrl" style={{ flexWrap: "wrap", justifyContent: "flex-end" }}>
            <input
              id="an-base-url"
              className="input"
              style={{ width: 210 }}
              type="url"
              value={baseUrlDraft}
              onChange={(e) => setBaseUrlDraft(e.target.value)}
              onBlur={() => {
                if (baseUrlDraft !== config.summary_base_url) {
                  onPatchConfig({ summary_base_url: baseUrlDraft });
                }
              }}
              placeholder="http://127.0.0.1:1234/v1"
            />
            {config.summary_provider === "openai_compat" ? (
              <input
                aria-label="API key environment variable name"
                className="input"
                style={{ width: 170 }}
                type="text"
                value={apiKeyEnvDraft}
                onChange={(e) => setApiKeyEnvDraft(e.target.value)}
                onBlur={() => {
                  if (apiKeyEnvDraft !== config.summary_api_key_env) {
                    onPatchConfig({ summary_api_key_env: apiKeyEnvDraft });
                  }
                }}
                placeholder="OPENAI_API_KEY"
              />
            ) : null}
          </div>
        </div>
      ) : null}

      <div className="setting-row">
        <div className="setting-meta">
          <span className="setting-label">Fast mode (disable thinking tokens)</span>
        </div>
        <button
          type="button"
          role="switch"
          aria-label="Fast mode (disable thinking tokens)"
          aria-checked={config.summary_fast_no_think}
          className="switch-btn"
          onClick={() =>
            onPatchConfig({ summary_fast_no_think: !config.summary_fast_no_think })
          }
        >
          <span className="switch-thumb" />
        </button>
      </div>

      <div className="setting-row">
        <div className="setting-meta">
          <span className="setting-label">Unload ASR GPU models before Ollama run</span>
          <span className="setting-sub">
            Frees VRAM during local summarization and releases Ollama via keep_alive=0
          </span>
        </div>
        <button
          type="button"
          role="switch"
          aria-label="Unload ASR GPU models before Ollama run"
          aria-checked={config.summary_unload_asr_gpu}
          className="switch-btn"
          onClick={() =>
            onPatchConfig({ summary_unload_asr_gpu: !config.summary_unload_asr_gpu })
          }
        >
          <span className="switch-thumb" />
        </button>
      </div>

      <div className="section-block">
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 8,
            flexWrap: "wrap",
          }}
        >
          <h3 className="section-title" style={{ margin: 0 }}>
            Analysis modules (all toggle-able)
          </h3>
          <div style={{ display: "flex", gap: 6 }}>
            <button className="btn" type="button" onClick={() => setAllModules(true)}>
              All
            </button>
            <button className="btn" type="button" onClick={() => setAllModules(false)}>
              None
            </button>
          </div>
        </div>

        <div className="module-grid">
          {modulesMeta.map((m) => {
            const checked = Boolean(config.summary_modules[m.key]);
            return (
              <label key={m.key} className="module-check" data-checked={checked ? "true" : "false"}>
                <input
                  type="checkbox"
                  checked={checked}
                  onChange={() => toggleModule(m.key)}
                />
                <span>
                  <span className="module-name">{m.label}</span>
                  <span className="module-desc">{m.description}</span>
                </span>
              </label>
            );
          })}
        </div>

        <div className="form-grid" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))" }}>
          <div>
            <label className="field-label" htmlFor="an-speaker-focus">
              Speaker focus
            </label>
            <select
              id="an-speaker-focus"
              className="select"
              value={speakerFocus}
              onChange={(e) => setSpeakerFocus(e.target.value)}
            >
              <option value="">All speakers</option>
              {speakers.map((sp) => (
                <option key={sp.id} value={sp.label}>
                  {sp.label}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="field-label" htmlFor="an-custom-prompt">
              Custom prompt (optional)
            </label>
            <input
              id="an-custom-prompt"
              className="input"
              type="text"
              value={customPrompt}
              onChange={(e) => setCustomPrompt(e.target.value)}
              placeholder="e.g. Summarize key disagreements and dates"
            />
          </div>
        </div>

        {speakerFocus ? (
          <div className="setting-row" style={{ marginTop: 8 }}>
            <div className="setting-meta">
              <span className="setting-label">Isolate focused speaker lines only</span>
            </div>
            <button
              type="button"
              role="switch"
              aria-label="Isolate focused speaker lines only"
              aria-checked={isolateSpeaker}
              className="switch-btn"
              onClick={() => setIsolateSpeaker((v) => !v)}
            >
              <span className="switch-thumb" />
            </button>
          </div>
        ) : null}

        <div
          style={{
            marginTop: 14,
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 10,
            flexWrap: "wrap",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
            <button
              className="btn btn-primary"
              type="button"
              disabled={running || transcriptCount === 0}
              onClick={handleGenerate}
            >
              <IconSpark />
              {running ? "Analyzing..." : "Generate analysis"}
            </button>
            {running ? (
              <button
                className="btn btn-danger"
                type="button"
                onClick={() => void onCancelAnalyze()}
              >
                Cancel
              </button>
            ) : null}
            {statusText ? (
              <span style={{ fontSize: "var(--text-sm)", color: "var(--text-muted)" }}>
                {statusText}
              </span>
            ) : null}
          </div>

          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <div className="segmented" role="group" aria-label="Markdown display mode">
              <button
                type="button"
                aria-pressed={viewMode === "rendered"}
                onClick={() => setViewMode("rendered")}
              >
                Rendered
              </button>
              <button
                type="button"
                aria-pressed={viewMode === "raw"}
                onClick={() => setViewMode("raw")}
              >
                Raw
              </button>
            </div>
            <button className="btn" type="button" disabled={!markdown} onClick={copyMarkdown}>
              <IconCopy />
              Copy
            </button>
            <button className="btn" type="button" disabled={!markdown} onClick={downloadMarkdown}>
              <IconDownload />
              Save .md
            </button>
          </div>
        </div>

        {errorText ? (
          <div className="notice-bar notice-err" role="alert">
            {errorText}
          </div>
        ) : null}

        <div className="analyzer-output" aria-live="polite">
          {!markdown ? (
            <p style={{ margin: 0, color: "var(--text-muted)" }}>
              {transcriptCount === 0
                ? "Capture transcript lines first, then run Generate analysis."
                : "Select any modules above and click Generate analysis to stream results here."}
            </p>
          ) : viewMode === "rendered" ? (
            <MarkdownView markdown={markdown} />
          ) : (
            <pre className="md-pre" style={{ margin: 0, whiteSpace: "pre-wrap" }}>
              {markdown}
            </pre>
          )}
        </div>
      </div>
    </section>
  );
}
