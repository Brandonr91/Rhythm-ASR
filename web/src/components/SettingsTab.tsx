import React, { useEffect, useState } from "react";
import {
  getBrowserKeywordNotifyPref,
  parseKeywordWatchTerms,
  setBrowserKeywordNotifyPref,
} from "../lib/keywordWatch";
import { SOURCE_LANG_OPTIONS, SUBTITLE_LANG_OPTIONS } from "../lib/languages";
import { SPEAKER_MODEL_OPTIONS } from "../lib/speakerModels";
import type { OverlayConfig, UiMode, VocabPackMeta } from "../types";

interface SettingsTabProps {
  config: OverlayConfig;
  lookPresets: string[];
  modelPresets: string[];
  devices: string[];
  activeDeviceLabel?: string;
  vocabPacks: VocabPackMeta[];
  bridgeUrl: string;
  onPatchConfig: (patch: Partial<OverlayConfig>) => void;
  onAction: (action: string, params?: Record<string, unknown>) => Promise<void>;
  onCopyObsUrl: () => void;
  onOpenWizard: () => void;
  onDisconnect: () => void;
}

const SETTINGS_SUBTABS = [
  { id: "general", label: "General & Layout" },
  { id: "engine", label: "Audio & Engine" },
  { id: "translation", label: "Translation" },
  { id: "speakers", label: "Speakers" },
  { id: "vocab", label: "Vocab & Alerts" },
  { id: "power", label: "Power & Debug" },
] as const;

type SettingsSubTab = (typeof SETTINGS_SUBTABS)[number]["id"];

const SETTINGS_SUBTAB_STORAGE_KEY = "rhythm_asr_settings_subtab_v1";

function loadSavedSettingsSubTab(): SettingsSubTab {
  try {
    const raw = window.sessionStorage.getItem(SETTINGS_SUBTAB_STORAGE_KEY);
    if (raw && SETTINGS_SUBTABS.some((t) => t.id === raw)) {
      return raw as SettingsSubTab;
    }
  } catch {
    // ignore storage errors
  }
  return "general";
}

const REFINER_PRECISION_SPEC: Record<
  string,
  { allowed: ("fp32" | "q4f16" | "int8")[]; defaultPrec: "fp32" | "q4f16" | "int8" }
> = {
  "cohere-2b": { allowed: ["q4f16", "fp32"], defaultPrec: "q4f16" },
  "cohere-nano": { allowed: ["fp32", "q4f16"], defaultPrec: "fp32" },
  "tdt-v3": { allowed: ["fp32", "int8"], defaultPrec: "fp32" },
  "tdt-v2": { allowed: ["fp32", "int8"], defaultPrec: "fp32" },
  "canary-1b": { allowed: ["fp32"], defaultPrec: "fp32" },
};

function NumericConfigInput({
  id,
  ariaLabel,
  value,
  min,
  max,
  fallback,
  step = 1,
  decimals = 0,
  width = 80,
  disabled = false,
  onCommit,
}: {
  id?: string;
  ariaLabel?: string;
  value: number;
  min: number;
  max: number;
  fallback: number;
  step?: number;
  decimals?: number;
  width?: number;
  disabled?: boolean;
  onCommit: (next: number) => void;
}): React.ReactElement {
  const formatVal = (v: number): string =>
    decimals > 0 ? Number(v).toFixed(decimals) : String(Math.round(v));

  const [draft, setDraft] = useState(() => formatVal(value));

  useEffect(() => {
    setDraft(formatVal(value));
  }, [value, decimals]);

  const commit = () => {
    const parsed = Number(draft);
    const valid = Number.isFinite(parsed) && draft.trim() !== "";
    const rawVal = valid ? parsed : fallback;
    const bounded = Math.max(min, Math.min(max, rawVal));
    const clamped =
      decimals > 0 ? Number(bounded.toFixed(decimals)) : Math.round(bounded);
    setDraft(formatVal(clamped));
    if (Math.abs(clamped - value) > 1e-9) {
      onCommit(clamped);
    }
  };

  const resolvedName =
    id ||
    (ariaLabel
      ? `cfg-${ariaLabel.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "")}`
      : undefined);

  return (
    <input
      id={id || resolvedName}
      name={resolvedName}
      aria-label={ariaLabel}
      className="input tabular"
      type="number"
      min={min}
      max={max}
      step={step}
      style={{ width }}
      disabled={disabled}
      value={draft}
      onChange={(e) => setDraft(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => {
        if (e.key === "Enter") {
          e.currentTarget.blur();
        }
      }}
    />
  );
}

export const SettingsTab = React.memo(function SettingsTab({
  config,
  lookPresets,
  modelPresets,
  devices,
  activeDeviceLabel,
  vocabPacks,
  bridgeUrl,
  onPatchConfig,
  onAction,
  onCopyObsUrl,
  onOpenWizard,
  onDisconnect,
}: SettingsTabProps): React.ReactElement {
  const [selectedLook, setSelectedLook] = useState(lookPresets[0] || "OLED Soft White");
  const [selectedModel, setSelectedModel] = useState(config.model_preset);
  const [vocabDraft, setVocabDraft] = useState(config.custom_vocab);
  const [kwDraft, setKwDraft] = useState(config.keyword_watch_terms || "");
  const [browserKwNotify, setBrowserKwNotify] = useState<boolean>(() =>
    getBrowserKeywordNotifyPref()
  );
  const [notifPerm, setNotifPerm] = useState<string>(() =>
    typeof window !== "undefined" && "Notification" in window ? Notification.permission : "unsupported"
  );

  useEffect(() => {
    setSelectedModel(config.model_preset);
  }, [config.model_preset]);

  useEffect(() => {
    setVocabDraft(config.custom_vocab);
  }, [config.custom_vocab]);

  useEffect(() => {
    setKwDraft(config.keyword_watch_terms || "");
  }, [config.keyword_watch_terms]);

  const handleToggleBrowserKwNotify = async () => {
    if (typeof window === "undefined" || !("Notification" in window)) return;
    const isCurrentlyActive = browserKwNotify && Notification.permission === "granted";
    if (!isCurrentlyActive) {
      let perm = Notification.permission;
      if (perm === "default") {
        try {
          perm = await Notification.requestPermission();
        } catch {
          perm = Notification.permission;
        }
      }
      setNotifPerm(perm);
      if (perm === "granted") {
        setBrowserKeywordNotifyPref(true);
        setBrowserKwNotify(true);
      } else {
        setBrowserKeywordNotifyPref(false);
        setBrowserKwNotify(false);
      }
    } else {
      setBrowserKeywordNotifyPref(false);
      setBrowserKwNotify(false);
    }
  };

  const [activeSubTab, setActiveSubTab] = useState<SettingsSubTab>(() => loadSavedSettingsSubTab());

  const selectSubTab = (tab: SettingsSubTab) => {
    setActiveSubTab(tab);
    try {
      window.sessionStorage.setItem(SETTINGS_SUBTAB_STORAGE_KEY, tab);
    } catch {
      // ignore storage errors
    }
  };

  const handleSubTabKeyDown = (e: React.KeyboardEvent<HTMLButtonElement>, idx: number) => {
    let nextIdx = -1;
    if (e.key === "ArrowRight") {
      nextIdx = (idx + 1) % SETTINGS_SUBTABS.length;
    } else if (e.key === "ArrowLeft") {
      nextIdx = (idx - 1 + SETTINGS_SUBTABS.length) % SETTINGS_SUBTABS.length;
    } else if (e.key === "Home") {
      nextIdx = 0;
    } else if (e.key === "End") {
      nextIdx = SETTINGS_SUBTABS.length - 1;
    }
    if (nextIdx >= 0) {
      e.preventDefault();
      const nextTab = SETTINGS_SUBTABS[nextIdx];
      selectSubTab(nextTab.id);
      const el = document.getElementById(`settings-subtab-${nextTab.id}`);
      el?.focus();
    }
  };

  const toggleVocabPack = (packId: string) => {
    const cur = new Set(config.enabled_vocab_packs);
    if (cur.has(packId)) {
      cur.delete(packId);
    } else {
      cur.add(packId);
    }
    onPatchConfig({ enabled_vocab_packs: Array.from(cur) });
  };

  return (
    <div className="settings-shell">
      <nav className="settings-subnav" aria-label="Settings categories">
        <div className="settings-subtabs" role="tablist" aria-label="Settings categories">
          {SETTINGS_SUBTABS.map((tab, idx) => {
            const selected = activeSubTab === tab.id;
            return (
              <button
                key={tab.id}
                id={`settings-subtab-${tab.id}`}
                type="button"
                role="tab"
                aria-selected={selected}
                aria-controls={`settings-panel-${tab.id}`}
                tabIndex={selected ? 0 : -1}
                onClick={() => selectSubTab(tab.id)}
                onKeyDown={(e) => handleSubTabKeyDown(e, idx)}
              >
                {tab.label}
              </button>
            );
          })}
        </div>
      </nav>

      <section
        className="panel"
        role="tabpanel"
        id={`settings-panel-${activeSubTab}`}
        aria-labelledby={`settings-subtab-${activeSubTab}`}
      >
      {activeSubTab === "general" ? (
      <>
      <div className="section-block">
        <h2 className="panel-heading">Interface mode and connection</h2>
        <div className="setting-row">
          <div className="setting-meta">
            <span className="setting-label">Preferred interface mode</span>
            <span className="setting-sub">
              Native desktop Settings always remain accessible from the system tray regardless of
              this selection.
            </span>
          </div>
          <div className="segmented" role="group" aria-label="Interface mode">
            {(
              [
                ["native_gui", "Native GUI"],
                ["local_web", "Local Web"],
                ["hosted_pwa", "Hosted PWA"],
              ] as [UiMode, string][]
            ).map(([val, label]) => (
              <button
                key={val}
                type="button"
                aria-pressed={config.ui_mode === val}
                onClick={() => onPatchConfig({ ui_mode: val })}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <div className="setting-row">
          <div className="setting-meta">
            <span className="setting-label">Connected bridge</span>
            <span className="setting-sub">
              <code>{bridgeUrl}</code> | OBS Browser Source: <code>{bridgeUrl}/obs</code> (1200 x 240)
            </span>
          </div>
          <div className="setting-ctrl">
            <button className="btn" type="button" onClick={onCopyObsUrl}>
              Copy OBS URL
            </button>
            <button className="btn" type="button" onClick={onOpenWizard}>
              Setup wizard
            </button>
            <button className="btn btn-danger" type="button" onClick={onDisconnect}>
              Unpair
            </button>
          </div>
        </div>
      </div>

      <div className="section-block">
        <h3 className="section-title">Look and overlay layout</h3>

        <div className="setting-row">
          <div className="setting-meta">
            <label className="setting-label" htmlFor="set-look-preset">
              Look preset
            </label>
          </div>
          <div className="setting-ctrl">
            <select
              id="set-look-preset"
              className="select"
              style={{ width: 190 }}
              value={selectedLook}
              onChange={(e) => setSelectedLook(e.target.value)}
            >
              {lookPresets.map((p) => (
                <option key={p} value={p}>
                  {p}
                </option>
              ))}
            </select>
            <button
              className="btn"
              type="button"
              onClick={() => void onAction("apply_look_preset", { name: selectedLook })}
            >
              Apply
            </button>
          </div>
        </div>

        <div className="setting-row">
          <div className="setting-meta">
            <label className="setting-label" htmlFor="set-font-size">
              Caption font size (12 to 120 px)
            </label>
          </div>
          <div className="setting-ctrl">
            <NumericConfigInput
              id="set-font-size"
              value={config.font_size}
              min={12}
              max={120}
              fallback={36}
              width={92}
              onCommit={(n) => onPatchConfig({ font_size: n })}
            />
          </div>
        </div>

        <div className="setting-row">
          <div className="setting-meta">
            <span className="setting-label">Caption flow and alignment</span>
          </div>
          <div className="setting-ctrl" style={{ flexWrap: "wrap" }}>
            <div className="segmented" role="group" aria-label="Caption flow">
              <button
                type="button"
                aria-pressed={config.flow_mode === "rollup"}
                onClick={() => onPatchConfig({ flow_mode: "rollup" })}
              >
                Roll-up
              </button>
              <button
                type="button"
                aria-pressed={config.flow_mode === "pop"}
                onClick={() => onPatchConfig({ flow_mode: "pop" })}
              >
                Pop-in
              </button>
            </div>
            <div className="segmented" role="group" aria-label="Text alignment">
              {(["left", "center", "right"] as const).map((al) => (
                <button
                  key={al}
                  type="button"
                  aria-pressed={config.align === al}
                  onClick={() => onPatchConfig({ align: al })}
                >
                  {al[0].toUpperCase() + al.slice(1)}
                </button>
              ))}
            </div>
          </div>
        </div>

        <div className="setting-row">
          <div className="setting-meta">
            <span className="setting-label">Max lines / max characters / width</span>
          </div>
          <div className="setting-ctrl" style={{ flexWrap: "wrap" }}>
            <NumericConfigInput
              ariaLabel="Max lines"
              value={config.max_lines}
              min={1}
              max={12}
              fallback={3}
              width={72}
              onCommit={(n) => onPatchConfig({ max_lines: n })}
            />
            <NumericConfigInput
              ariaLabel="Max chars"
              value={config.max_chars}
              min={20}
              max={240}
              fallback={80}
              width={78}
              onCommit={(n) => onPatchConfig({ max_chars: n })}
            />
            <NumericConfigInput
              ariaLabel="Overlay width px"
              value={config.width}
              min={240}
              max={5120}
              fallback={960}
              width={92}
              onCommit={(n) => onPatchConfig({ width: n })}
            />
          </div>
        </div>

        <div className="setting-row">
          <div className="setting-meta">
            <span className="setting-label">Show desktop overlay (Ctrl+Alt+H)</span>
          </div>
          <button
            type="button"
            role="switch"
            aria-label="Show desktop overlay"
            aria-checked={config.visible}
            className="switch-btn"
            onClick={() => onPatchConfig({ visible: !config.visible })}
          >
            <span className="switch-thumb" />
          </button>
        </div>

        <details className="adv-disclosure" style={{ marginTop: 10 }}>
          <summary className="adv-disclosure-summary">
            <span>Live word highlights (overlay &amp; /obs)</span>
            <span className="adv-disclosure-badge tabular">
              {[
                config.overlay_highlight_entities ? "Entities" : "",
                config.overlay_highlight_nouns ? "Nouns" : "",
                config.overlay_highlight_keywords ? "Keywords" : "",
              ]
                .filter(Boolean)
                .join(" + ") || "OFF"}
            </span>
          </summary>
          <div className="adv-disclosure-body">
            <div className="setting-row">
              <div className="setting-meta">
                <span className="setting-label">Stackable modes</span>
                <span className="setting-sub">
                  Toggle individually or all three at once (priority: Keyword &gt; Entity &gt; Noun)
                </span>
              </div>
              <div className="setting-ctrl">
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() =>
                    onPatchConfig({
                      overlay_highlight_entities: true,
                      overlay_highlight_nouns: true,
                      overlay_highlight_keywords: true,
                    })
                  }
                >
                  All On
                </button>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() =>
                    onPatchConfig({
                      overlay_highlight_entities: false,
                      overlay_highlight_nouns: false,
                      overlay_highlight_keywords: false,
                    })
                  }
                >
                  All Off
                </button>
              </div>
            </div>

            <div className="setting-row">
              <div className="setting-meta">
                <span className="setting-label">Entities, proper nouns &amp; vocab</span>
                <span className="setting-sub">
                  Names, acronyms, numbers, and matched vocab pack terms
                </span>
              </div>
              <div className="setting-ctrl">
                <input
                  type="color"
                  aria-label="Entity highlight color"
                  value={`#${(config.overlay_highlight_entity_color || "#FF7DD3FC").replace(/^#/, "").slice(-6).toLowerCase()}`}
                  onChange={(e) =>
                    onPatchConfig({
                      overlay_highlight_entity_color: `#FF${e.target.value.replace(/^#/, "").toUpperCase()}`,
                    })
                  }
                  style={{ width: 28, height: 26, border: "none", background: "transparent", cursor: "pointer" }}
                />
                <button
                  type="button"
                  role="switch"
                  aria-label="Highlight entities, proper nouns, and vocab"
                  aria-checked={Boolean(config.overlay_highlight_entities)}
                  className="switch-btn"
                  onClick={() =>
                    onPatchConfig({
                      overlay_highlight_entities: !config.overlay_highlight_entities,
                    })
                  }
                >
                  <span className="switch-thumb" />
                </button>
              </div>
            </div>

            <div className="setting-row">
              <div className="setting-meta">
                <span className="setting-label">Subtle Bionic noun contrast</span>
                <span className="setting-sub">
                  Keeps settled English nouns crisp while softly muting connective words
                </span>
              </div>
              <button
                type="button"
                role="switch"
                aria-label="Enable subtle Bionic noun contrast"
                aria-checked={Boolean(config.overlay_highlight_nouns)}
                className="switch-btn"
                onClick={() =>
                  onPatchConfig({
                    overlay_highlight_nouns: !config.overlay_highlight_nouns,
                  })
                }
              >
                <span className="switch-thumb" />
              </button>
            </div>

            <div className="setting-row">
              <div className="setting-meta">
                <span className="setting-label">Keyword Watch on overlay</span>
                <span className="setting-sub">
                  Highlights your Keyword Watch list directly on live captions
                </span>
              </div>
              <div className="setting-ctrl">
                <input
                  type="color"
                  aria-label="Keyword highlight color"
                  value={`#${(config.overlay_highlight_keyword_color || "#FFFFB84D").replace(/^#/, "").slice(-6).toLowerCase()}`}
                  onChange={(e) =>
                    onPatchConfig({
                      overlay_highlight_keyword_color: `#FF${e.target.value.replace(/^#/, "").toUpperCase()}`,
                    })
                  }
                  style={{ width: 28, height: 26, border: "none", background: "transparent", cursor: "pointer" }}
                />
                <button
                  type="button"
                  role="switch"
                  aria-label="Highlight Keyword Watch terms on overlay"
                  aria-checked={Boolean(config.overlay_highlight_keywords)}
                  className="switch-btn"
                  onClick={() =>
                    onPatchConfig({
                      overlay_highlight_keywords: !config.overlay_highlight_keywords,
                    })
                  }
                >
                  <span className="switch-thumb" />
                </button>
              </div>
            </div>
          </div>
        </details>
      </div>
      </>
      ) : null}

      {activeSubTab === "engine" ? (
      <div className="section-block">
        <h2 className="panel-heading">Audio and ASR engine</h2>

        <div className="setting-row">
          <div className="setting-meta">
            <label className="setting-label" htmlFor="set-model-preset">
              Model preset
            </label>
          </div>
          <div className="setting-ctrl">
            <select
              id="set-model-preset"
              className="select"
              style={{ width: 230 }}
              value={selectedModel}
              onChange={(e) => setSelectedModel(e.target.value)}
            >
              {modelPresets.map((p) => (
                <option key={p} value={p}>
                  {p}
                </option>
              ))}
            </select>
            <button
              className="btn"
              type="button"
              onClick={() => void onAction("apply_model_preset", { name: selectedModel })}
            >
              Apply
            </button>
          </div>
        </div>

        <div className="setting-row">
          <div className="setting-meta">
            <label className="setting-label" htmlFor="set-device">
              Audio output loopback (WASAPI)
            </label>
          </div>
          <div className="setting-ctrl setting-ctrl-wide">
            <select
              id="set-device"
              name="set-device"
              className="select"
              value={config.device}
              onChange={(e) => onPatchConfig({ device: e.target.value })}
            >
              <option value="">
                {activeDeviceLabel && !config.device
                  ? `Default: ${activeDeviceLabel}`
                  : "Windows Default Output"}
              </option>
              {devices.map((d) => (
                <option key={d} value={d}>
                  {d}
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="setting-row">
          <div className="setting-meta">
            <span className="setting-label">Engine compute provider</span>
            <span className="setting-sub">
              Pass 1 streaming Parakeet 0.6B (FP32 ONNX) and speaker/refiner execution target
            </span>
          </div>
          <div className="segmented" role="group" aria-label="Engine compute provider">
            {(
              [
                ["cuda", "GPU (CUDA)"],
                ["cpu", "CPU"],
              ] as ["cuda" | "cpu", string][]
            ).map(([val, label]) => (
              <button
                key={val}
                type="button"
                aria-pressed={config.provider === val}
                onClick={() => onPatchConfig({ provider: val })}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <div className="setting-row">
          <div className="setting-meta">
            <label className="setting-label" htmlFor="set-step-chunks">
              Streaming step latency and lookahead
            </label>
            <span className="setting-sub">
              Lower step and lookahead cut live caption delay; higher values stabilize noisy audio
            </span>
          </div>
          <div className="setting-ctrl" style={{ flexWrap: "wrap" }}>
            <select
              id="set-step-chunks"
              className="select"
              aria-label="GPU step latency"
              style={{ width: 170 }}
              value={config.step_chunks}
              onChange={(e) =>
                onPatchConfig({
                  step_chunks: [1, 2, 3].includes(Number(e.target.value))
                    ? Number(e.target.value)
                    : 1,
                })
              }
            >
              <option value={1}>80 ms Ultra-Fast</option>
              <option value={2}>160 ms Fast</option>
              <option value={3}>240 ms Balanced</option>
            </select>
            <div className="segmented" role="group" aria-label="Model lookahead">
              {(
                [
                  [8, "80 ms lookahead"],
                  [16, "160 ms lookahead"],
                ] as [number, string][]
              ).map(([rf, label]) => {
                const activeRf = config.right_frames < 12 ? 8 : 16;
                return (
                  <button
                    key={rf}
                    type="button"
                    aria-pressed={activeRf === rf}
                    onClick={() => onPatchConfig({ right_frames: rf })}
                  >
                    {label}
                  </button>
                );
              })}
            </div>
          </div>
        </div>

        <div className="setting-row">
          <div className="setting-meta">
            <span className="setting-label">WASAPI capture block and auto-gain (AGC)</span>
            <span className="setting-sub">
              Native 10 ms capture block recommended; AGC lifts quiet X Spaces and YouTube voices
            </span>
          </div>
          <div className="setting-ctrl" style={{ flexWrap: "wrap" }}>
            <div className="segmented" role="group" aria-label="WASAPI capture block size">
              {(
                [
                  [5, "5 ms"],
                  [10, "10 ms"],
                  [25, "25 ms"],
                ] as [number, string][]
              ).map(([ms, label]) => (
                <button
                  key={ms}
                  type="button"
                  aria-pressed={config.capture_block_ms === ms}
                  onClick={() => onPatchConfig({ capture_block_ms: ms })}
                >
                  {label}
                </button>
              ))}
            </div>
            <button
              type="button"
              role="switch"
              aria-label="Enable audio auto-gain leveler"
              aria-checked={config.use_agc}
              className="switch-btn"
              title="Audio Auto-Gain Leveler (AGC)"
              onClick={() => onPatchConfig({ use_agc: !config.use_agc })}
            >
              <span className="switch-thumb" />
            </button>
          </div>
        </div>

        <div className="setting-row">
          <div className="setting-meta">
            <span className="setting-label">2nd-pass GPU refiner</span>
            <span className="setting-sub">
              Polishes finished sentences asynchronously without blocking live captions
            </span>
          </div>
          <button
            type="button"
            role="switch"
            aria-label="Enable 2nd-pass GPU refiner"
            aria-checked={config.refiner_enabled}
            className="switch-btn"
            onClick={() => onPatchConfig({ refiner_enabled: !config.refiner_enabled })}
          >
            <span className="switch-thumb" />
          </button>
        </div>

        <div className="setting-row">
          <div className="setting-meta">
            <label className="setting-label" htmlFor="set-refiner-model">
              Refiner model and quantization
            </label>
            <span className="setting-sub">
              Cohere supports Q4F16/FP32; Parakeet TDT supports FP32/INT8; Canary 1B uses FP32
            </span>
          </div>
          <div className="setting-ctrl" style={{ flexWrap: "wrap" }}>
            <select
              id="set-refiner-model"
              className="select"
              style={{ width: 205 }}
              disabled={!config.refiner_enabled}
              value={config.refiner_model}
              onChange={(e) => {
                const nextModel = e.target.value;
                const spec = REFINER_PRECISION_SPEC[nextModel] || {
                  allowed: ["fp32", "q4f16", "int8"],
                  defaultPrec: "fp32",
                };
                const curPrec = config.refiner_precision as "fp32" | "q4f16" | "int8";
                if (spec.allowed.includes(curPrec)) {
                  onPatchConfig({ refiner_model: nextModel });
                } else {
                  onPatchConfig({
                    refiner_model: nextModel,
                    refiner_precision: spec.defaultPrec,
                  });
                }
              }}
            >
              <option value="cohere-2b">Cohere 2B (Multi)</option>
              <option value="cohere-nano">Cohere Nano (Multi)</option>
              <option value="tdt-v3">Parakeet TDT v3 (0.6B Multi)</option>
              <option value="tdt-v2">Parakeet TDT v2 (0.6B EN)</option>
              <option value="canary-1b">Canary 1B v2 (Multi)</option>
            </select>
            <div className="segmented" role="group" aria-label="Refiner quantization">
              {(
                [
                  ["fp32", "FP32"],
                  ["q4f16", "Q4F16"],
                  ["int8", "INT8"],
                ] as ["fp32" | "q4f16" | "int8", string][]
              ).map(([prec, label]) => {
                const spec = REFINER_PRECISION_SPEC[config.refiner_model] || {
                  allowed: ["fp32", "q4f16", "int8"],
                  defaultPrec: "fp32",
                };
                const supported = spec.allowed.includes(prec);
                return (
                  <button
                    key={prec}
                    type="button"
                    disabled={!config.refiner_enabled || !supported}
                    aria-pressed={config.refiner_precision === prec}
                    title={
                      supported
                        ? `Use ${label} precision for ${config.refiner_model}`
                        : `${label} quantization is not available for ${config.refiner_model}`
                    }
                    onClick={() => onPatchConfig({ refiner_precision: prec })}
                  >
                    {label}
                  </button>
                );
              })}
            </div>
          </div>
        </div>

        <div className="setting-row">
          <div className="setting-meta">
            <span className="setting-label">Retroactive overlay polish</span>
            <span className="setting-sub">
              Refines finished sentences in place on the desktop overlay and web caption preview
            </span>
          </div>
          <button
            type="button"
            role="switch"
            aria-label="Enable retroactive overlay polish"
            aria-checked={config.overlay_polish_enabled}
            disabled={!config.refiner_enabled}
            className="switch-btn"
            onClick={() =>
              onPatchConfig({ overlay_polish_enabled: !config.overlay_polish_enabled })
            }
          >
            <span className="switch-thumb" />
          </button>
        </div>

        <details className="adv-disclosure">
          <summary className="adv-disclosure-summary">
            <span>Advanced Pass 2 &amp; Pass 3 refiner</span>
            <span className="adv-disclosure-badge tabular">
              {config.refiner_timeout_s.toFixed(1)}s ·{" "}
              {config.refiner_min_word_retention.toFixed(2)} ret ·{" "}
              {(config.pass3_acoustic_redecode_enabled && config.refiner_enabled) ||
              (config.pass3_speaker_recluster_enabled && config.speaker_id_enabled) ||
              config.pass3_refiner_enabled
                ? `Pass ${[
                    config.pass3_acoustic_redecode_enabled && config.refiner_enabled
                      ? `3A b${config.pass3_beam_size ?? 3}`
                      : "",
                    config.pass3_speaker_recluster_enabled && config.speaker_id_enabled
                      ? config.pass3_speaker_ensemble_enabled
                        ? "3B+B6"
                        : "3B"
                      : "",
                    config.pass3_refiner_enabled ? `3C ${config.pass3_window_s ?? 45}s` : "",
                  ]
                    .filter(Boolean)
                    .join(" & ")}`
                : "Pass 3 OFF"}
            </span>
          </summary>
          <div className="adv-disclosure-body">
            <div className="setting-row">
              <div className="setting-meta">
                <label className="setting-label" htmlFor="set-refiner-timeout">
                  Pass 2 timeout ceiling (1.0 to 20.0 s)
                </label>
                <span className="setting-sub">
                  Cooperative latency budget before falling back cleanly to Pass 1 text
                </span>
              </div>
              <div className="setting-ctrl">
                <NumericConfigInput
                  id="set-refiner-timeout"
                  ariaLabel="Pass 2 timeout ceiling seconds"
                  value={config.refiner_timeout_s}
                  min={1.0}
                  max={20.0}
                  fallback={6.0}
                  step={0.5}
                  decimals={1}
                  width={88}
                  disabled={!config.refiner_enabled}
                  onCommit={(n) => onPatchConfig({ refiner_timeout_s: n })}
                />
              </div>
            </div>

            <div className="setting-row">
              <div className="setting-meta">
                <label className="setting-label" htmlFor="set-refiner-retention">
                  Minimum Pass 1 word retention (0.00 to 0.85)
                </label>
                <span className="setting-sub">
                  Diff-guard floor preventing Pass 2 over-rewriting or truncating spoken content
                </span>
              </div>
              <div className="setting-ctrl">
                <NumericConfigInput
                  id="set-refiner-retention"
                  ariaLabel="Minimum Pass 1 word retention ratio"
                  value={config.refiner_min_word_retention}
                  min={0.0}
                  max={0.85}
                  fallback={0.4}
                  step={0.05}
                  decimals={2}
                  width={88}
                  disabled={!config.refiner_enabled}
                  onCommit={(n) => onPatchConfig({ refiner_min_word_retention: n })}
                />
              </div>
            </div>

            <div className="setting-row">
              <div className="setting-meta">
                <span className="setting-label">3rd-pass context copy-editor (Pass 3C)</span>
                <span className="setting-sub">
                  Opt-in 5-min context LLM copy-editor backed by a bounded 5 x 60 s RAM audio ring
                  (~9.2 MB RAM, 0 MB extra VRAM when LLM is warm)
                </span>
              </div>
              <button
                type="button"
                role="switch"
                aria-label="Enable 3rd-pass context copy-editor"
                aria-checked={Boolean(config.pass3_refiner_enabled)}
                className="switch-btn"
                onClick={() =>
                  onPatchConfig({ pass3_refiner_enabled: !config.pass3_refiner_enabled })
                }
              >
                <span className="switch-thumb" />
              </button>
            </div>

            <div className="setting-row">
              <div className="setting-meta">
                <label className="setting-label" htmlFor="set-pass3-window">
                  Pass 3 lookback window (30 to 60 s)
                </label>
                <span className="setting-sub">
                  Contiguous settled same-speaker block span polished after 20 s settle delay
                </span>
              </div>
              <div className="setting-ctrl" style={{ flexWrap: "wrap" }}>
                <div className="segmented" role="group" aria-label="Pass 3 lookback window presets">
                  {([30, 45, 60] as const).map((sec) => (
                    <button
                      key={sec}
                      type="button"
                      disabled={!config.pass3_refiner_enabled}
                      aria-pressed={(config.pass3_window_s ?? 45) === sec}
                      onClick={() => onPatchConfig({ pass3_window_s: sec })}
                    >
                      {sec}s
                    </button>
                  ))}
                </div>
                <NumericConfigInput
                  id="set-pass3-window"
                  ariaLabel="Pass 3 lookback window seconds"
                  value={config.pass3_window_s ?? 45}
                  min={30}
                  max={60}
                  fallback={45}
                  step={5}
                  decimals={0}
                  width={76}
                  disabled={!config.pass3_refiner_enabled}
                  onCommit={(n) => onPatchConfig({ pass3_window_s: n })}
                />
              </div>
            </div>

            <div className="setting-row">
              <div className="setting-meta">
                <label className="setting-label" htmlFor="set-pass3-retention">
                  Pass 3 minimum token retention (0.60 to 0.95)
                </label>
                <span className="setting-sub">
                  Fail-closed verbatim diff-guard floor rejecting summaries, omissions, or inventions
                </span>
              </div>
              <div className="setting-ctrl">
                <NumericConfigInput
                  id="set-pass3-retention"
                  ariaLabel="Pass 3 minimum token retention ratio"
                  value={config.pass3_min_token_retention ?? 0.78}
                  min={0.6}
                  max={0.95}
                  fallback={0.78}
                  step={0.02}
                  decimals={2}
                  width={88}
                  disabled={!config.pass3_refiner_enabled}
                  onCommit={(n) => onPatchConfig({ pass3_min_token_retention: n })}
                />
              </div>
            </div>

            <div className="setting-row">
              <div className="setting-meta">
                <span className="setting-label">5-min speaker re-clustering (Pass 3B)</span>
                <span className="setting-sub">
                  Retroactively collapses ghost speaker splits &amp; fixes turn labels over the 5 x
                  60 s RAM ring (+0 MB VRAM using resident speaker model)
                </span>
              </div>
              <button
                type="button"
                role="switch"
                aria-label="Enable 5-min speaker re-clustering"
                aria-checked={Boolean(config.pass3_speaker_recluster_enabled)}
                disabled={!config.speaker_id_enabled}
                className="switch-btn"
                onClick={() =>
                  onPatchConfig({
                    pass3_speaker_recluster_enabled: !config.pass3_speaker_recluster_enabled,
                  })
                }
              >
                <span className="switch-thumb" />
              </button>
            </div>

            <div className="setting-row">
              <div className="setting-meta">
                <span className="setting-label">Pass 3B dual-model ensemble (ReDimNet2-B6)</span>
                <span className="setting-sub">
                  Opt-in ReDimNet2+ &amp; ReDimNet2-B6 consensus (+0.9 GB VRAM when ReDimNet2B6.onnx
                  is installed; falls back cleanly if absent)
                </span>
              </div>
              <button
                type="button"
                role="switch"
                aria-label="Enable Pass 3B dual-model speaker ensemble"
                aria-checked={Boolean(config.pass3_speaker_ensemble_enabled)}
                disabled={!config.speaker_id_enabled || !config.pass3_speaker_recluster_enabled}
                className="switch-btn"
                onClick={() =>
                  onPatchConfig({
                    pass3_speaker_ensemble_enabled: !config.pass3_speaker_ensemble_enabled,
                  })
                }
              >
                <span className="switch-thumb" />
              </button>
            </div>

            <div className="setting-row">
              <div className="setting-meta">
                <span className="setting-label">30s acoustic beam re-decode (Pass 3A)</span>
                <span className="setting-sub">
                  Re-decodes unbroken 25-35 s same-speaker spans from the 5 x 60 s RAM ring with
                  beam search and automatic Pass 2 preemption (~15-25 MB transient KV cache)
                </span>
              </div>
              <button
                type="button"
                role="switch"
                aria-label="Enable 30s acoustic beam re-decode"
                aria-checked={Boolean(config.pass3_acoustic_redecode_enabled)}
                disabled={!config.refiner_enabled}
                className="switch-btn"
                onClick={() =>
                  onPatchConfig({
                    pass3_acoustic_redecode_enabled: !config.pass3_acoustic_redecode_enabled,
                  })
                }
              >
                <span className="switch-thumb" />
              </button>
            </div>

            <div className="setting-row">
              <div className="setting-meta">
                <span className="setting-label">Pass 3A beam width (2 to 4)</span>
                <span className="setting-sub">
                  Cohere beam search width (single-encode shared KV; non-Cohere refiners run a clean
                  unbroken single pass)
                </span>
              </div>
              <div className="setting-ctrl">
                <div className="segmented" role="group" aria-label="Pass 3A beam width">
                  {([2, 3, 4] as const).map((bw) => (
                    <button
                      key={bw}
                      type="button"
                      disabled={!config.refiner_enabled || !config.pass3_acoustic_redecode_enabled}
                      aria-pressed={(config.pass3_beam_size ?? 3) === bw}
                      onClick={() => onPatchConfig({ pass3_beam_size: bw })}
                    >
                      Beam {bw}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            <div className="adv-disclosure-footer">
              <button
                type="button"
                className="btn btn-ghost"
                disabled={
                  !config.refiner_enabled &&
                  !config.pass3_refiner_enabled &&
                  !config.pass3_speaker_recluster_enabled &&
                  !config.pass3_speaker_ensemble_enabled &&
                  !config.pass3_acoustic_redecode_enabled
                }
                onClick={() =>
                  onPatchConfig({
                    refiner_timeout_s: 6.0,
                    refiner_min_word_retention: 0.4,
                    pass3_window_s: 45,
                    pass3_min_token_retention: 0.78,
                    pass3_speaker_recluster_enabled: false,
                    pass3_speaker_ensemble_enabled: false,
                    pass3_acoustic_redecode_enabled: false,
                    pass3_beam_size: 3,
                  })
                }
              >
                Reset to calibrated defaults
              </button>
            </div>
          </div>
        </details>
      </div>
      ) : null}

      {activeSubTab === "translation" ? (
      <div className="section-block">
        <h2 className="panel-heading">Languages and live dual subtitles</h2>
        <div className="setting-row">
          <div className="setting-meta">
            <label className="setting-label" htmlFor="set-source-lang">
              Spoken source language
            </label>
            <span className="setting-sub">
              Guides multilingual Pass 2 transcription on Cohere 2B/Nano and Canary 1B
            </span>
          </div>
          <div className="setting-ctrl">
            <select
              id="set-source-lang"
              className="select"
              style={{ width: 225 }}
              value={config.source_language || "en"}
              onChange={(e) => onPatchConfig({ source_language: e.target.value })}
            >
              {SOURCE_LANG_OPTIONS.map(([code, name]) => (
                <option key={code} value={code}>
                  {name} ({code})
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="setting-row">
          <div className="setting-meta">
            <span className="setting-label">Live translation</span>
            <span className="setting-sub">
              Translates all incoming speech into your chosen target language (shown in a dedicated
              translated block above the spoken backlog and live line)
            </span>
          </div>
          <button
            type="button"
            role="switch"
            aria-label="Enable live translation"
            aria-checked={config.dual_subtitles_enabled}
            className="switch-btn"
            onClick={() =>
              onPatchConfig({ dual_subtitles_enabled: !config.dual_subtitles_enabled })
            }
          >
            <span className="switch-thumb" />
          </button>
        </div>

        <div className="setting-row">
          <div className="setting-meta">
            <label className="setting-label" htmlFor="set-target-lang">
              Target language and translator
            </label>
            <span className="setting-sub">
              {config.dual_subtitles_enabled &&
              config.dual_translator === "canary_ast" &&
              (!config.refiner_enabled || config.refiner_model !== "canary-1b")
                ? "Requires 2nd-pass GPU refiner enabled with Canary 1B v2 (Multi)"
                : "Translates all incoming spoken languages into your chosen target language; Local LLM handles all 16 languages"}
            </span>
          </div>
          <div className="setting-ctrl" style={{ flexWrap: "wrap" }}>
            <select
              id="set-target-lang"
              name="set-target-lang"
              className="select"
              aria-label="Target subtitle language"
              style={{ width: 175 }}
              disabled={!config.dual_subtitles_enabled}
              value={config.target_language || "en"}
              onChange={(e) => onPatchConfig({ target_language: e.target.value })}
            >
              {SUBTITLE_LANG_OPTIONS.map(([code, name]) => (
                <option key={code} value={code}>
                  {name} ({code})
                </option>
              ))}
            </select>
            <select
              id="set-dual-translator"
              name="set-dual-translator"
              className="select"
              aria-label="Subtitle translator engine"
              style={{ width: 225 }}
              disabled={!config.dual_subtitles_enabled}
              value={config.dual_translator || "auto"}
              onChange={(e) =>
                onPatchConfig({
                  dual_translator: e.target.value as OverlayConfig["dual_translator"],
                })
              }
            >
              <option value="auto">Auto (Canary AST / Local LLM)</option>
              <option value="canary_ast">Canary-1B-v2 Native Speech AST</option>
              <option value="local_llm">Local / Configured LLM</option>
            </select>
          </div>
        </div>

        <div className="setting-row">
          <div className="setting-meta">
            <span className="setting-label">Translation display view</span>
            <span className="setting-sub">
              Choose Per-Turn (Original + Translation paragraphs), Translation Only, Split Docs
              (two stacked time-tagged documents), or Original Only
            </span>
          </div>
          <div className="setting-ctrl">
            <div className="segmented" role="group" aria-label="Translation display view">
              {(
                [
                  ["per_turn", "Per-Turn"],
                  ["translation_only", "Translation"],
                  ["split_docs", "Split Docs"],
                  ["original", "Original"],
                ] as const
              ).map(([val, lbl]) => (
                <button
                  key={val}
                  type="button"
                  disabled={!config.dual_subtitles_enabled}
                  aria-pressed={(config.translation_view || "per_turn") === val}
                  onClick={() => onPatchConfig({ translation_view: val })}
                >
                  {lbl}
                </button>
              ))}
            </div>
          </div>
        </div>

        <div className="setting-row">
          <div className="setting-meta">
            <span className="setting-label">Save separate translation document</span>
            <span className="setting-sub">
              Writes two clean time-tagged files on Save .txt / autosave: session.txt (Original
              Master) and session.&lt;lang&gt;.txt (Translation Doc with same-language pass-through)
            </span>
          </div>
          <button
            type="button"
            role="switch"
            aria-label="Log translations in saved transcript"
            aria-checked={config.dual_log_translations}
            disabled={!config.dual_subtitles_enabled}
            className="switch-btn"
            onClick={() =>
              onPatchConfig({ dual_log_translations: !config.dual_log_translations })
            }
          >
            <span className="switch-thumb" />
          </button>
        </div>

        <details className="adv-disclosure">
          <summary className="adv-disclosure-summary">
            <span>Advanced dual-subtitle timing and context</span>
            <span className="adv-disclosure-badge tabular">
              {config.dual_flush_gap_s.toFixed(2)}s gap · {config.dual_context_lines} ctx ·{" "}
              {config.dual_vocab_hints_enabled ? "Vocab locks ON" : "Vocab locks OFF"}
            </span>
          </summary>
          <div className="adv-disclosure-body">
            <div className="setting-row">
              <div className="setting-meta">
                <label className="setting-label" htmlFor="set-dual-flush-gap">
                  Utterance pause flush gap (0.50 to 3.00 s)
                </label>
                <span className="setting-sub">
                  Pause duration that emits an utterance for translation without slicing clauses
                </span>
              </div>
              <div className="setting-ctrl">
                <NumericConfigInput
                  id="set-dual-flush-gap"
                  ariaLabel="Dual subtitle utterance flush gap seconds"
                  value={config.dual_flush_gap_s}
                  min={0.5}
                  max={3.0}
                  fallback={1.15}
                  step={0.05}
                  decimals={2}
                  width={88}
                  disabled={!config.dual_subtitles_enabled}
                  onCommit={(n) => onPatchConfig({ dual_flush_gap_s: n })}
                />
              </div>
            </div>

            <div className="setting-row">
              <div className="setting-meta">
                <label className="setting-label" htmlFor="set-dual-context-lines">
                  Rolling LLM context utterances (0 to 4)
                </label>
                <span className="setting-sub">
                  Read-only prior turns supplied to Local LLM subtitle translator for coherence
                </span>
              </div>
              <div className="setting-ctrl">
                <NumericConfigInput
                  id="set-dual-context-lines"
                  ariaLabel="Rolling LLM context utterances"
                  value={config.dual_context_lines}
                  min={0}
                  max={4}
                  fallback={2}
                  width={88}
                  disabled={!config.dual_subtitles_enabled}
                  onCommit={(n) => onPatchConfig({ dual_context_lines: n })}
                />
              </div>
            </div>

            <div className="setting-row">
              <div className="setting-meta">
                <span className="setting-label">Preserve vocab-pack canonical spellings</span>
                <span className="setting-sub">
                  Passes matched .vocab domain terms as spelling hints during subtitle translation
                </span>
              </div>
              <button
                type="button"
                role="switch"
                aria-label="Preserve vocab-pack canonical spellings in subtitles"
                aria-checked={config.dual_vocab_hints_enabled}
                disabled={!config.dual_subtitles_enabled}
                className="switch-btn"
                onClick={() =>
                  onPatchConfig({
                    dual_vocab_hints_enabled: !config.dual_vocab_hints_enabled,
                  })
                }
              >
                <span className="switch-thumb" />
              </button>
            </div>

            <div className="adv-disclosure-footer">
              <button
                type="button"
                className="btn btn-ghost"
                disabled={!config.dual_subtitles_enabled}
                onClick={() =>
                  onPatchConfig({
                    dual_flush_gap_s: 1.15,
                    dual_context_lines: 2,
                    dual_vocab_hints_enabled: true,
                  })
                }
              >
                Reset to calibrated defaults
              </button>
            </div>
          </div>
        </details>
      </div>
      ) : null}

      {activeSubTab === "power" ? (
      <div className="section-block">
        <h2 className="panel-heading">Idle power and live capture tools</h2>
        <div className="setting-row">
          <div className="setting-meta">
            <span className="setting-label">Auto-stop after inactivity</span>
            <span className="setting-sub">
              Pauses capture after {config.auto_stop_idle_min} min of silence
            </span>
          </div>
          <div className="setting-ctrl">
            <NumericConfigInput
              ariaLabel="Idle timeout minutes"
              value={config.auto_stop_idle_min}
              min={1}
              max={60}
              fallback={5}
              width={76}
              onCommit={(n) => onPatchConfig({ auto_stop_idle_min: n })}
            />
            <button
              type="button"
              role="switch"
              aria-label="Auto-stop after inactivity"
              aria-checked={config.auto_stop_idle_enabled}
              className="switch-btn"
              onClick={() =>
                onPatchConfig({ auto_stop_idle_enabled: !config.auto_stop_idle_enabled })
              }
            >
              <span className="switch-thumb" />
            </button>
          </div>
        </div>

        <div className="setting-row">
          <div className="setting-meta">
            <span className="setting-label">0-VRAM standby audio reminder</span>
            <span className="setting-sub">
              Alerts after {config.standby_audio_remind_s}s of sustained audio while paused
            </span>
          </div>
          <button
            type="button"
            role="switch"
            aria-label="Enable 0-VRAM standby audio reminder"
            aria-checked={config.standby_audio_remind_enabled}
            className="switch-btn"
            onClick={() =>
              onPatchConfig({
                standby_audio_remind_enabled: !config.standby_audio_remind_enabled,
              })
            }
          >
            <span className="switch-thumb" />
          </button>
        </div>

        <div className="setting-row">
          <div className="setting-meta">
            <span className="setting-label">ShadowPlay RAM replay buffer (Ctrl+Alt+K)</span>
            <span className="setting-sub">
              Opt-in rolling audio buffer (~1.8 MB RAM at 60 s, 0 MB VRAM, cleared on stop)
            </span>
          </div>
          <div className="setting-ctrl">
            <NumericConfigInput
              ariaLabel="Replay buffer seconds"
              value={config.replay_buffer_seconds}
              min={15}
              max={120}
              fallback={60}
              width={76}
              disabled={!config.replay_buffer_enabled}
              onCommit={(n) => onPatchConfig({ replay_buffer_seconds: n })}
            />
            <button
              type="button"
              role="switch"
              aria-label="Enable ShadowPlay RAM replay buffer"
              aria-checked={config.replay_buffer_enabled}
              className="switch-btn"
              onClick={() =>
                onPatchConfig({
                  replay_buffer_enabled: !config.replay_buffer_enabled,
                })
              }
            >
              <span className="switch-thumb" />
            </button>
          </div>
        </div>

        <div className="setting-row">
          <div className="setting-meta">
            <span className="setting-label">Catch Me Up recap window (Ctrl+Alt+R)</span>
            <span className="setting-sub">
              Minutes of recent speech summarized into 3 bullets without pausing (1 to 30 min)
            </span>
          </div>
          <div className="setting-ctrl">
            <NumericConfigInput
              ariaLabel="Catch Me Up window minutes"
              value={config.recap_window_min}
              min={1}
              max={30}
              fallback={5}
              width={76}
              onCommit={(n) => onPatchConfig({ recap_window_min: n })}
            />
          </div>
        </div>
      </div>
      ) : null}

      {activeSubTab === "speakers" ? (
      <div className="section-block">
        <h2 className="panel-heading">Speaker detection tuning</h2>

        <div className="setting-row">
          <div className="setting-meta">
            <span className="setting-label">Enable local speaker ID</span>
            <span className="setting-sub">
              Identifies voices locally with ReDimNet2+, ReDimNet2-B6, ResNet293-LM, or CAM++
            </span>
          </div>
          <button
            type="button"
            role="switch"
            aria-label="Enable local speaker ID"
            aria-checked={config.speaker_id_enabled}
            className="switch-btn"
            onClick={() => onPatchConfig({ speaker_id_enabled: !config.speaker_id_enabled })}
          >
            <span className="switch-thumb" />
          </button>
        </div>

        <div className="setting-row">
          <div className="setting-meta">
            <label className="setting-label" htmlFor="sp-model-sel">
              Speaker embedding model
            </label>
          </div>
          <div className="setting-ctrl setting-ctrl-wide">
            <select
              id="sp-model-sel"
              name="sp-model-sel"
              className="select"
              disabled={!config.speaker_id_enabled}
              value={config.speaker_model || "redimnet2_plus"}
              onChange={(e) => onPatchConfig({ speaker_model: e.target.value })}
            >
              {SPEAKER_MODEL_OPTIONS.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="setting-row">
          <div className="setting-meta">
            <label className="setting-label" htmlFor="sp-thresh">
              Speaker match threshold
            </label>
            <span className="setting-sub">
              Lower merges echoes more aggressively; higher separates similar voices
            </span>
          </div>
          <div className="setting-ctrl setting-ctrl-wide">
            <input
              id="sp-thresh"
              type="range"
              min="0.35"
              max="0.80"
              step="0.01"
              disabled={!config.speaker_id_enabled}
              value={config.speaker_threshold}
              onChange={(e) =>
                onPatchConfig({ speaker_threshold: Number(e.target.value) })
              }
              style={{ flex: 1 }}
            />
            <span className="tabular" style={{ width: 42, textAlign: "right" }}>
              {config.speaker_threshold.toFixed(2)}
            </span>
          </div>
        </div>

        <div className="setting-row">
          <div className="setting-meta">
            <label className="setting-label" htmlFor="sp-max">
              Maximum guest speakers (2 to 50)
            </label>
            <span className="setting-sub">
              Active unnamed guest slots before LRU recycling (saved voiceprints never count
              against this cap; guest IDs keep incrementing after merges or recycles)
            </span>
          </div>
          <div className="setting-ctrl">
            <NumericConfigInput
              id="sp-max"
              value={config.speaker_max_count}
              min={2}
              max={50}
              fallback={8}
              width={90}
              disabled={!config.speaker_id_enabled}
              onCommit={(n) => onPatchConfig({ speaker_max_count: n })}
            />
          </div>
        </div>

        <div className="setting-row">
          <div className="setting-meta">
            <span className="setting-label">Silero VAD + overlap guard</span>
            <span className="setting-sub">
              Skips silence and overlapping crosstalk so voice profiles stay clean and unblended
            </span>
          </div>
          <button
            type="button"
            role="switch"
            aria-label="Silero VAD and overlap guard"
            aria-checked={config.speaker_use_vad}
            disabled={!config.speaker_id_enabled}
            className="switch-btn"
            onClick={() => onPatchConfig({ speaker_use_vad: !config.speaker_use_vad })}
          >
            <span className="switch-thumb" />
          </button>
        </div>

        <div className="setting-row">
          <div className="setting-meta">
            <span className="setting-label">Show speaker names on overlay</span>
          </div>
          <button
            type="button"
            role="switch"
            aria-label="Show speaker names on overlay"
            aria-checked={config.speaker_show_on_overlay}
            disabled={!config.speaker_id_enabled}
            className="switch-btn"
            onClick={() =>
              onPatchConfig({ speaker_show_on_overlay: !config.speaker_show_on_overlay })
            }
          >
            <span className="switch-thumb" />
          </button>
        </div>

        <div className="setting-row">
          <div className="setting-meta">
            <span className="setting-label">Color-code speakers</span>
          </div>
          <button
            type="button"
            role="switch"
            aria-label="Color-code speakers"
            aria-checked={config.speaker_colors_enabled}
            disabled={!config.speaker_id_enabled}
            className="switch-btn"
            onClick={() =>
              onPatchConfig({ speaker_colors_enabled: !config.speaker_colors_enabled })
            }
          >
            <span className="switch-thumb" />
          </button>
        </div>

        <details className="adv-disclosure">
          <summary className="adv-disclosure-summary">
            <span>Advanced diarization and calibration</span>
            <span className="adv-disclosure-badge tabular">
              {config.speaker_asnorm_enabled ? "AS-Norm ON" : "AS-Norm OFF"} ·{" "}
              {config.speaker_collar_ms}ms collar · {config.speaker_min_turn_s.toFixed(2)}s turn
            </span>
          </summary>
          <div className="adv-disclosure-body">
            <div className="setting-row">
              <div className="setting-meta">
                <span className="setting-label">Adaptive Score Normalization (AS-Norm)</span>
                <span className="setting-sub">
                  Balances voice similarity scores across mixed mics and X Spaces audio when a
                  local calibration cohort is installed
                </span>
              </div>
              <button
                type="button"
                role="switch"
                aria-label="Enable Adaptive Score Normalization"
                aria-checked={config.speaker_asnorm_enabled}
                disabled={!config.speaker_id_enabled}
                className="switch-btn"
                onClick={() =>
                  onPatchConfig({
                    speaker_asnorm_enabled: !config.speaker_asnorm_enabled,
                  })
                }
              >
                <span className="switch-thumb" />
              </button>
            </div>

            <div className="setting-row">
              <div className="setting-meta">
                <label className="setting-label" htmlFor="sp-ambig-margin">
                  Top-1 / Top-2 ambiguity margin (0.000 to 0.250)
                </label>
                <span className="setting-sub">
                  Holds centroid updates when two speakers score within this similarity margin
                </span>
              </div>
              <div className="setting-ctrl">
                <NumericConfigInput
                  id="sp-ambig-margin"
                  ariaLabel="Speaker ambiguity margin"
                  value={config.speaker_ambiguity_margin}
                  min={0.0}
                  max={0.25}
                  fallback={0.035}
                  step={0.005}
                  decimals={3}
                  width={92}
                  disabled={!config.speaker_id_enabled}
                  onCommit={(n) => onPatchConfig({ speaker_ambiguity_margin: n })}
                />
              </div>
            </div>

            <div className="setting-row">
              <div className="setting-meta">
                <label className="setting-label" htmlFor="sp-enroll-qual">
                  Minimum enrollment quality (0.20 to 0.95)
                </label>
                <span className="setting-sub">
                  SNR and cleanliness floor required before updating speaker voiceprint centroids
                </span>
              </div>
              <div className="setting-ctrl">
                <NumericConfigInput
                  id="sp-enroll-qual"
                  ariaLabel="Speaker enrollment minimum quality"
                  value={config.speaker_enroll_min_quality}
                  min={0.2}
                  max={0.95}
                  fallback={0.52}
                  step={0.02}
                  decimals={2}
                  width={92}
                  disabled={!config.speaker_id_enabled}
                  onCommit={(n) => onPatchConfig({ speaker_enroll_min_quality: n })}
                />
              </div>
            </div>

            <div className="setting-row">
              <div className="setting-meta">
                <label className="setting-label" htmlFor="sp-collar-ms">
                  Segmentation collar smoothing (0 to 400 ms)
                </label>
                <span className="setting-sub">
                  Temporal collar smoothing applied to pyannote speaker masks to reduce micro-splits
                </span>
              </div>
              <div className="setting-ctrl">
                <NumericConfigInput
                  id="sp-collar-ms"
                  ariaLabel="Speaker segmentation collar milliseconds"
                  value={config.speaker_collar_ms}
                  min={0}
                  max={400}
                  fallback={120}
                  step={10}
                  width={92}
                  disabled={!config.speaker_id_enabled}
                  onCommit={(n) => onPatchConfig({ speaker_collar_ms: n })}
                />
              </div>
            </div>

            <div className="setting-row">
              <div className="setting-meta">
                <label className="setting-label" htmlFor="sp-min-turn-s">
                  Minimum turn switch duration (0.20 to 2.00 s)
                </label>
                <span className="setting-sub">
                  Contiguous clean speech required before committing a live speaker switch
                </span>
              </div>
              <div className="setting-ctrl">
                <NumericConfigInput
                  id="sp-min-turn-s"
                  ariaLabel="Minimum speaker turn duration seconds"
                  value={config.speaker_min_turn_s}
                  min={0.2}
                  max={2.0}
                  fallback={0.45}
                  step={0.05}
                  decimals={2}
                  width={92}
                  disabled={!config.speaker_id_enabled}
                  onCommit={(n) => onPatchConfig({ speaker_min_turn_s: n })}
                />
              </div>
            </div>

            <div className="setting-row">
              <div className="setting-meta">
                <span className="setting-label">Strict CUDA fail-closed guard</span>
                <span className="setting-sub">
                  Stops instead of silently falling back to slow CPU speaker ID when GPU mode is
                  selected
                </span>
              </div>
              <button
                type="button"
                role="switch"
                aria-label="Enable strict CUDA fail-closed speaker guard"
                aria-checked={config.speaker_strict_cuda}
                disabled={!config.speaker_id_enabled}
                className="switch-btn"
                onClick={() =>
                  onPatchConfig({
                    speaker_strict_cuda: !config.speaker_strict_cuda,
                  })
                }
              >
                <span className="switch-thumb" />
              </button>
            </div>

            <div className="adv-disclosure-footer">
              <button
                type="button"
                className="btn btn-ghost"
                disabled={!config.speaker_id_enabled}
                onClick={() =>
                  onPatchConfig({
                    speaker_asnorm_enabled: true,
                    speaker_ambiguity_margin: 0.035,
                    speaker_enroll_min_quality: 0.52,
                    speaker_collar_ms: 120,
                    speaker_min_turn_s: 0.45,
                    speaker_strict_cuda: true,
                  })
                }
              >
                Reset to calibrated defaults
              </button>
            </div>
          </div>
        </details>
      </div>
      ) : null}

      {activeSubTab === "vocab" ? (
      <>
      <div className="section-block">
        <h2 className="panel-heading">Community vocab packs and personal rules</h2>
        <div className="module-grid">
          {vocabPacks.map((pk) => {
            const active = config.enabled_vocab_packs.includes(pk.pack_id);
            const pkId = `set-vocab-pack-${pk.pack_id}`;
            return (
              <label key={pk.pack_id} htmlFor={pkId} className="module-check" data-checked={active ? "true" : "false"}>
                <input
                  id={pkId}
                  name={pkId}
                  type="checkbox"
                  checked={active}
                  onChange={() => toggleVocabPack(pk.pack_id)}
                />
                <span>
                  <span className="module-name">
                    {pk.title} ({pk.rule_count})
                  </span>
                  <span className="module-desc">{pk.description}</span>
                </span>
              </label>
            );
          })}
        </div>

        <div style={{ marginTop: 12 }}>
          <label className="field-label" htmlFor="set-custom-vocab">
            Personal rules (heard =&gt; Replacement, overrides enabled packs)
          </label>
          <textarea
            id="set-custom-vocab"
            className="textarea"
            value={vocabDraft}
            onChange={(e) => setVocabDraft(e.target.value)}
            placeholder={"in video => NVIDIA\nantigravity => Antigravity"}
          />
          <div style={{ marginTop: 8 }}>
            <button
              className="btn btn-primary"
              type="button"
              disabled={vocabDraft === config.custom_vocab}
              onClick={() => onPatchConfig({ custom_vocab: vocabDraft })}
            >
              Save personal vocab
            </button>
          </div>
        </div>
      </div>

      <div className="section-block">
        <h3 className="section-title">Keyword Watch and Mention Pings</h3>
        <div className="setting-row">
          <div className="setting-meta">
            <span className="setting-label">Enable live keyword watch</span>
            <span className="setting-sub">
              Highlights matching turns in Live Log and alerts on spoken trigger words (
              {parseKeywordWatchTerms(kwDraft).length} active terms)
            </span>
          </div>
          <button
            type="button"
            role="switch"
            aria-label="Enable live keyword watch"
            aria-checked={config.keyword_watch_enabled}
            className="switch-btn"
            onClick={() =>
              onPatchConfig({
                keyword_watch_enabled: !config.keyword_watch_enabled,
              })
            }
          >
            <span className="switch-thumb" />
          </button>
        </div>

        <div className="setting-row">
          <div className="setting-meta">
            <span className="setting-label">Desktop tray alert and per-keyword cooldown</span>
            <span className="setting-sub">
              Prevents duplicate pings across Pass 1 to Pass 2 polish and repeated mentions (5 to 300 s)
            </span>
          </div>
          <div className="setting-ctrl">
            <NumericConfigInput
              ariaLabel="Keyword cooldown seconds"
              value={config.keyword_watch_cooldown_s}
              min={5}
              max={300}
              fallback={30}
              width={76}
              disabled={!config.keyword_watch_enabled}
              onCommit={(n) => onPatchConfig({ keyword_watch_cooldown_s: n })}
            />
            <button
              type="button"
              role="switch"
              aria-label="Desktop tray alert on keyword match"
              aria-checked={config.keyword_watch_notify_tray}
              disabled={!config.keyword_watch_enabled}
              className="switch-btn"
              onClick={() =>
                onPatchConfig({
                  keyword_watch_notify_tray: !config.keyword_watch_notify_tray,
                })
              }
            >
              <span className="switch-thumb" />
            </button>
          </div>
        </div>

        {notifPerm !== "unsupported" ? (
          <div className="setting-row">
            <div className="setting-meta">
              <span className="setting-label">Browser desktop notifications (opt-in)</span>
              <span className="setting-sub">
                {notifPerm === "denied"
                  ? "Blocked by browser site permissions"
                  : browserKwNotify && notifPerm === "granted"
                    ? "Enabled for this browser when a watched keyword fires"
                    : "Optional OS notification from this PWA tab when a keyword fires"}
              </span>
            </div>
            <button
              type="button"
              className={browserKwNotify && notifPerm === "granted" ? "btn btn-primary" : "btn"}
              disabled={notifPerm === "denied"}
              onClick={() => void handleToggleBrowserKwNotify()}
            >
              {browserKwNotify && notifPerm === "granted" ? "Browser alerts ON" : "Enable browser alerts"}
            </button>
          </div>
        ) : null}

        <div style={{ marginTop: 12 }}>
          <label className="field-label" htmlFor="set-kw-watch">
            Watched keywords (comma or newline separated, # comments ignored)
          </label>
          <textarea
            id="set-kw-watch"
            className="textarea"
            value={kwDraft}
            onChange={(e) => setKwDraft(e.target.value)}
            placeholder={"@handle, $NVDA, NVIDIA\nproject name"}
          />
          <div style={{ marginTop: 8 }}>
            <button
              className="btn btn-primary"
              type="button"
              disabled={kwDraft === (config.keyword_watch_terms || "")}
              onClick={() =>
                onPatchConfig({
                  keyword_watch_terms: kwDraft,
                  keyword_watch_enabled:
                    parseKeywordWatchTerms(kwDraft).length > 0
                      ? true
                      : config.keyword_watch_enabled,
                })
              }
            >
              Save watched keywords
            </button>
          </div>
        </div>
      </div>
      </>
      ) : null}

      {activeSubTab === "power" ? (
      <div className="section-block">
        <h3 className="section-title">Diagnostics and Debug</h3>
        <div className="setting-row">
          <div className="setting-meta">
            <span className="setting-label">Diagnostic Telemetry (.jsonl)</span>
            <span className="setting-sub">
              Opt-in background JSONL log in telemetry/ (speaker scores, Pass 2 diffs, latency, 30 s RSS/VRAM)
            </span>
          </div>
          <button
            type="button"
            role="switch"
            aria-label="Diagnostic Telemetry"
            aria-checked={config.telemetry_enabled}
            className="switch-btn"
            onClick={() =>
              onPatchConfig({
                telemetry_enabled: !config.telemetry_enabled,
              })
            }
          >
            <span className="switch-thumb" />
          </button>
        </div>

        <div className="setting-row">
          <div className="setting-meta">
            <span className="setting-label">Audit speaker and translation attribution</span>
            <span className="setting-sub">
              Correlates turn boundaries, speaker flips, translation layers, live captions, and browser rows by entry_idx
            </span>
          </div>
          <button
            type="button"
            role="switch"
            aria-label="Audit speaker and translation attribution"
            aria-checked={config.debug_attribution_trace}
            className="switch-btn"
            onClick={() => {
              const next = !config.debug_attribution_trace;
              onPatchConfig(
                next
                  ? { debug_attribution_trace: true, telemetry_enabled: true }
                  : { debug_attribution_trace: false }
              );
            }}
          >
            <span className="switch-thumb" />
          </button>
        </div>

        <div className="setting-row">
          <div className="setting-meta">
            <span className="setting-label">Extended soak metrics (1h+ runs)</span>
            <span className="setting-sub">
              Logs 5-minute health watermarks for multi-hour runs with automatic 50 MB log rotation
            </span>
          </div>
          <button
            type="button"
            role="switch"
            aria-label="Extended soak metrics"
            aria-checked={config.debug_soak_metrics}
            className="switch-btn"
            onClick={() => {
              const next = !config.debug_soak_metrics;
              onPatchConfig(
                next
                  ? { debug_soak_metrics: true, telemetry_enabled: true }
                  : { debug_soak_metrics: false }
              );
            }}
          >
            <span className="switch-thumb" />
          </button>
        </div>
      </div>
      ) : null}
      </section>
    </div>
  );
});
