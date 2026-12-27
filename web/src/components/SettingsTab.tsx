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

const REFINER_SHORT_LABELS: Record<string, string> = {
  "cohere-2b": "Cohere 2B",
  "cohere-nano": "Cohere Nano",
  "tdt-v3": "TDT v3",
  "tdt-v2": "TDT v2",
  "canary-1b": "Canary 1B",
};

const SPEAKER_SHORT_LABELS: Record<string, string> = {
  redimnet2_plus: "ReDimNet2+",
  redimnet2_b6: "ReDimNet2-B6",
  resnet293: "ResNet293-LM",
  campplus: "CAM++",
};

const VIEW_SHORT_LABELS: Record<string, string> = {
  per_turn: "Per-Turn",
  translation_only: "Translation",
  split_docs: "Split Docs",
  original: "Original",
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
  width?: number | string;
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

  // Live section summary readouts
  const activeHighlights = [
    config.overlay_highlight_entities ? "Entities" : "",
    config.overlay_highlight_nouns ? "Nouns" : "",
    config.overlay_highlight_keywords ? "Keywords" : "",
  ].filter(Boolean);
  const customColorCount =
    ((config.text_color || "#FFEAEAEA").toUpperCase() !== "#FFEAEAEA" ? 1 : 0) +
    (config.transcript_text_color ? 1 : 0) +
    (config.translation_text_color ? 1 : 0);
  const autoColorCount = 3 - customColorCount;

  const stepMs = config.step_chunks === 3 ? 240 : config.step_chunks === 2 ? 160 : 80;
  const lookaheadMs = config.right_frames < 12 ? 80 : 160;
  const refinerLabel = REFINER_SHORT_LABELS[config.refiner_model] || config.refiner_model;
  const refinerPrecLabel = (config.refiner_precision || "fp32").toUpperCase();
  const modelPresetShort = (config.model_preset || "Best").split("·")[0].trim();

  const srcLangCode = (config.source_language || "auto").toLowerCase();
  const srcLangLabel =
    srcLangCode === "auto"
      ? "Auto"
      : SOURCE_LANG_OPTIONS.find(([c]) => c === srcLangCode)?.[1] || srcLangCode.toUpperCase();
  const tgtLangCode = (config.target_language || "en").toLowerCase();
  const tgtLangLabel =
    SUBTITLE_LANG_OPTIONS.find(([c]) => c === tgtLangCode)?.[1] || tgtLangCode.toUpperCase();
  const viewShort = VIEW_SHORT_LABELS[config.translation_view || "per_turn"] || "Per-Turn";

  const speakerShort = SPEAKER_SHORT_LABELS[config.speaker_model || "redimnet2_plus"] || "ReDimNet2+";
  const enabledPackSet = new Set(config.enabled_vocab_packs);
  const enabledPackRules = vocabPacks.reduce(
    (sum, pk) => sum + (enabledPackSet.has(pk.pack_id) ? pk.rule_count : 0),
    0
  );
  const activeKwCount = parseKeywordWatchTerms(kwDraft).length;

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
        <span className="settings-sync-note">
          Changes sync automatically to your paired local bridge
        </span>
      </nav>

      <div
        className="settings-tab-stack"
        role="tabpanel"
        id={`settings-panel-${activeSubTab}`}
        aria-labelledby={`settings-subtab-${activeSubTab}`}
      >
        {activeSubTab === "general" ? (
          <>
            <section className="settings-group-card">
              <div className="settings-group-head">
                <h2 className="panel-heading">Interface mode and connection</h2>
                <span className="settings-group-meta settings-group-meta-ok">Bridge connected</span>
              </div>

              <div className="setting-row">
                <div className="setting-meta">
                  <span className="setting-label">Preferred interface mode</span>
                  <span className="setting-sub">
                    Native desktop Settings always remain accessible from the system tray regardless
                    of this selection.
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
                    <code>{bridgeUrl}</code> | OBS Browser Source: <code>{bridgeUrl}/obs</code>{" "}
                    (1200 x 240)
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
            </section>

            <section className="settings-group-card">
              <div className="settings-group-head">
                <h2 className="panel-heading">Look and overlay layout</h2>
                <span className="settings-group-meta tabular">
                  {selectedLook} · {config.font_size} px · Overlay {config.visible ? "ON" : "OFF"}
                </span>
              </div>

              <div className="settings-bento-grid">
                <div className="settings-subcard">
                  <div className="settings-subcard-head">
                    <h3 className="settings-subcard-title">Overlay Preset &amp; Typography</h3>
                    <span className="settings-subcard-meta tabular">
                      {config.font_size} px · {config.flow_mode === "rollup" ? "Roll-up" : "Pop-in"}{" "}
                      · {config.align[0].toUpperCase() + config.align.slice(1)}
                    </span>
                  </div>
                  <div className="settings-subcard-body">
                    <div className="setting-row setting-row-stacked">
                      <div className="setting-meta">
                        <label className="setting-label" htmlFor="set-look-preset">
                          Look preset
                        </label>
                        <span className="setting-sub">
                          Controls desktop overlay background opacity, contrast, and text rendering.
                        </span>
                      </div>
                      <div className="setting-ctrl">
                        <select
                          id="set-look-preset"
                          className="select"
                          style={{ width: 200 }}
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
                        <span className="setting-sub">
                          Applies to both the floating desktop overlay and the OBS browser source.
                        </span>
                      </div>
                      <div className="setting-ctrl">
                        <NumericConfigInput
                          id="set-font-size"
                          value={config.font_size}
                          min={12}
                          max={120}
                          fallback={36}
                          width={84}
                          onCommit={(n) => onPatchConfig({ font_size: n })}
                        />
                      </div>
                    </div>

                    <div className="setting-row setting-row-stacked">
                      <div className="setting-meta">
                        <span className="setting-label">Caption flow and alignment</span>
                        <span className="setting-sub">
                          Choose scroll behavior and horizontal anchor inside the overlay frame.
                        </span>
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
                  </div>
                </div>

                <div className="settings-subcard">
                  <div className="settings-subcard-head">
                    <h3 className="settings-subcard-title">Overlay Window &amp; Bounds</h3>
                    <span className="settings-subcard-meta tabular">
                      {config.max_lines} lines · {config.max_chars} chars · {config.width} px
                    </span>
                  </div>
                  <div className="settings-subcard-body">
                    <div className="setting-row">
                      <div className="setting-meta">
                        <span className="setting-label">Show desktop overlay (Ctrl+Alt+H)</span>
                        <span className="setting-sub">
                          Displays the always-on-top caption window on your primary monitor.
                        </span>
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

                    <div className="setting-row setting-row-stacked">
                      <div className="setting-meta">
                        <span className="setting-label">Max lines / max characters / width</span>
                        <span className="setting-sub">
                          Bounds vertical line count, character wrap, and container pixel width.
                        </span>
                      </div>
                      <div className="settings-field-grid-3">
                        <div className="settings-field-col">
                          <label className="settings-mini-label" htmlFor="cfg-max-lines">
                            Max lines
                          </label>
                          <NumericConfigInput
                            id="cfg-max-lines"
                            ariaLabel="Max lines"
                            value={config.max_lines}
                            min={1}
                            max={12}
                            fallback={3}
                            width="100%"
                            onCommit={(n) => onPatchConfig({ max_lines: n })}
                          />
                        </div>
                        <div className="settings-field-col">
                          <label className="settings-mini-label" htmlFor="cfg-max-chars">
                            Max chars
                          </label>
                          <NumericConfigInput
                            id="cfg-max-chars"
                            ariaLabel="Max chars"
                            value={config.max_chars}
                            min={20}
                            max={240}
                            fallback={80}
                            width="100%"
                            onCommit={(n) => onPatchConfig({ max_chars: n })}
                          />
                        </div>
                        <div className="settings-field-col">
                          <label className="settings-mini-label" htmlFor="cfg-overlay-width-px">
                            Width (px)
                          </label>
                          <NumericConfigInput
                            id="cfg-overlay-width-px"
                            ariaLabel="Overlay width px"
                            value={config.width}
                            min={240}
                            max={5120}
                            fallback={960}
                            width="100%"
                            onCommit={(n) => onPatchConfig({ width: n })}
                          />
                        </div>
                      </div>
                    </div>
                  </div>
                </div>

                <div className="settings-subcard">
                  <div className="settings-subcard-head">
                    <h3 className="settings-subcard-title">Text &amp; Accent Colors</h3>
                    <span className="settings-subcard-meta tabular">
                      {customColorCount} custom · {autoColorCount} auto
                    </span>
                  </div>
                  <div className="settings-subcard-body">
                    <div className="setting-row">
                      <div className="setting-meta">
                        <label className="setting-label" htmlFor="set-caption-text-color">
                          Main caption window text color
                        </label>
                        <span className="setting-sub">
                          Text color for the floating desktop caption overlay and OBS /obs
                        </span>
                      </div>
                      <div className="setting-ctrl">
                        <input
                          id="set-caption-text-color"
                          type="color"
                          className="color-chip-input"
                          aria-label="Main caption window text color"
                          value={`#${(config.text_color || "#FFEAEAEA").replace(/^#/, "").slice(-6).toLowerCase()}`}
                          onChange={(e) =>
                            onPatchConfig({
                              text_color: `#FF${e.target.value.replace(/^#/, "").toUpperCase()}`,
                            })
                          }
                        />
                        <button
                          type="button"
                          className="btn btn-sm"
                          disabled={(config.text_color || "#FFEAEAEA").toUpperCase() === "#FFEAEAEA"}
                          onClick={() => onPatchConfig({ text_color: "#FFEAEAEA" })}
                        >
                          Reset
                        </button>
                      </div>
                    </div>

                    <div className="setting-row">
                      <div className="setting-meta">
                        <label className="setting-label" htmlFor="set-transcript-text-color">
                          Main transcript box text color
                        </label>
                        <span className="setting-sub">
                          Body text color for the main transcript log and live capture bar (Auto
                          follows theme)
                        </span>
                      </div>
                      <div className="setting-ctrl">
                        <input
                          id="set-transcript-text-color"
                          type="color"
                          className="color-chip-input"
                          aria-label="Main transcript box text color"
                          value={
                            config.transcript_text_color
                              ? `#${config.transcript_text_color.replace(/^#/, "").slice(-6).toLowerCase()}`
                              : config.ui_theme === "Light"
                                ? "#141925"
                                : "#e8ecf5"
                          }
                          onChange={(e) =>
                            onPatchConfig({
                              transcript_text_color: `#FF${e.target.value.replace(/^#/, "").toUpperCase()}`,
                            })
                          }
                        />
                        <button
                          type="button"
                          className="btn btn-sm"
                          disabled={!config.transcript_text_color}
                          onClick={() => onPatchConfig({ transcript_text_color: "" })}
                        >
                          Auto
                        </button>
                      </div>
                    </div>

                    <div className="setting-row">
                      <div className="setting-meta">
                        <label className="setting-label" htmlFor="set-translation-text-color">
                          Translation text color
                        </label>
                        <span className="setting-sub">
                          Text and accent color for Live Translation, Per-Turn, Split Docs, overlay,
                          and OBS /obs
                        </span>
                      </div>
                      <div className="setting-ctrl">
                        <input
                          id="set-translation-text-color"
                          type="color"
                          className="color-chip-input"
                          aria-label="Translation text color"
                          value={
                            config.translation_text_color
                              ? `#${config.translation_text_color.replace(/^#/, "").slice(-6).toLowerCase()}`
                              : config.ui_theme === "Light"
                                ? "#92400e"
                                : "#f5c35b"
                          }
                          onChange={(e) =>
                            onPatchConfig({
                              translation_text_color: `#FF${e.target.value.replace(/^#/, "").toUpperCase()}`,
                            })
                          }
                        />
                        <button
                          type="button"
                          className="btn btn-sm"
                          disabled={!config.translation_text_color}
                          onClick={() => onPatchConfig({ translation_text_color: "" })}
                        >
                          Auto
                        </button>
                      </div>
                    </div>
                  </div>
                </div>

                <div className="settings-subcard">
                  <div className="settings-subcard-head">
                    <h3 className="settings-subcard-title">
                      Live Word Highlights (Overlay &amp; /obs)
                    </h3>
                    <span className="settings-subcard-meta tabular">
                      {activeHighlights.length > 0 ? `${activeHighlights.join(" + ")} ON` : "OFF"}
                    </span>
                  </div>
                  <div className="settings-subcard-body">
                    <div className="setting-row">
                      <div className="setting-meta">
                        <span className="setting-label">Stackable modes</span>
                        <span className="setting-sub">
                          Toggle individually or all three at once (priority: Keyword &gt; Entity
                          &gt; Noun)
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
                          Highlights names, acronyms, numbers, and matched vocab pack terms.
                        </span>
                      </div>
                      <div className="setting-ctrl">
                        <input
                          type="color"
                          className="color-chip-input"
                          aria-label="Entity highlight color"
                          value={`#${(config.overlay_highlight_entity_color || "#FF7DD3FC").replace(/^#/, "").slice(-6).toLowerCase()}`}
                          onChange={(e) =>
                            onPatchConfig({
                              overlay_highlight_entity_color: `#FF${e.target.value.replace(/^#/, "").toUpperCase()}`,
                            })
                          }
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
                          Keeps settled English nouns crisp while softly muting connective words.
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
                          Highlights your Keyword Watch list directly on live captions.
                        </span>
                      </div>
                      <div className="setting-ctrl">
                        <input
                          type="color"
                          className="color-chip-input"
                          aria-label="Keyword highlight color"
                          value={`#${(config.overlay_highlight_keyword_color || "#FFFFB84D").replace(/^#/, "").slice(-6).toLowerCase()}`}
                          onChange={(e) =>
                            onPatchConfig({
                              overlay_highlight_keyword_color: `#FF${e.target.value.replace(/^#/, "").toUpperCase()}`,
                            })
                          }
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
                </div>
              </div>
            </section>
          </>
        ) : null}

        {activeSubTab === "engine" ? (
          <section className="settings-group-card">
            <div className="settings-group-head">
              <h2 className="panel-heading">Audio and ASR engine</h2>
              <span className="settings-group-meta tabular">
                {config.provider.toUpperCase()} ·{" "}
                {config.refiner_enabled ? `${refinerLabel} (${refinerPrecLabel})` : "Pass 1 Only"}
              </span>
            </div>

            <div className="settings-bento-grid">
              <div className="settings-subcard">
                <div className="settings-subcard-head">
                  <h3 className="settings-subcard-title">Model Preset &amp; Compute</h3>
                  <span className="settings-subcard-meta tabular">
                    {config.provider.toUpperCase()} · {modelPresetShort} Preset
                  </span>
                </div>
                <div className="settings-subcard-body">
                  <div className="setting-row">
                    <div className="setting-meta">
                      <label className="setting-label" htmlFor="set-model-preset">
                        Model preset
                      </label>
                      <span className="setting-sub">
                        Selects Pass 1 streaming model, Pass 2 refiner, and calibrated resets.
                      </span>
                    </div>
                    <div className="setting-ctrl">
                      <select
                        id="set-model-preset"
                        className="select"
                        style={{ width: 215 }}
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
                      <span className="setting-label">Engine compute provider</span>
                      <span className="setting-sub">
                        Pass 1 streaming Parakeet 0.6B (FP32 ONNX) and speaker/refiner execution
                        target.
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
                </div>
              </div>

              <div className="settings-subcard">
                <div className="settings-subcard-head">
                  <h3 className="settings-subcard-title">Audio Capture (WASAPI)</h3>
                  <span className="settings-subcard-meta tabular">
                    {config.capture_block_ms} ms · AGC {config.use_agc ? "ON" : "OFF"}
                  </span>
                </div>
                <div className="settings-subcard-body">
                  <div className="setting-row setting-row-stacked">
                    <div className="setting-meta">
                      <label className="setting-label" htmlFor="set-device">
                        Audio output loopback (WASAPI)
                      </label>
                      <span className="setting-sub">
                        Captures system playback audio directly from your selected Windows output
                        endpoint.
                      </span>
                    </div>
                    <div className="setting-ctrl">
                      <select
                        id="set-device"
                        name="set-device"
                        className="select"
                        style={{ width: "100%" }}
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

                  <div className="setting-row setting-row-stacked">
                    <div
                      style={{
                        display: "flex",
                        alignItems: "center",
                        justifyContent: "space-between",
                        gap: 12,
                      }}
                    >
                      <div className="setting-meta">
                        <span className="setting-label">
                          WASAPI capture block and auto-gain (AGC)
                        </span>
                        <span className="setting-sub">
                          Native 10 ms capture block recommended; AGC lifts quiet X Spaces and
                          YouTube voices.
                        </span>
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
                    <div className="setting-ctrl">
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
                    </div>
                  </div>
                </div>
              </div>

              <div className="settings-subcard">
                <div className="settings-subcard-head">
                  <h3 className="settings-subcard-title">Pass 1 · Live Streaming</h3>
                  <span className="settings-subcard-meta tabular">
                    {stepMs} ms · {lookaheadMs} ms lookahead
                  </span>
                </div>
                <div className="settings-subcard-body">
                  <div className="setting-row">
                    <div className="setting-meta">
                      <label className="setting-label" htmlFor="set-step-chunks">
                        Streaming step latency
                      </label>
                      <span className="setting-sub">
                        Lower step cuts live caption delay; higher values stabilize noisy audio.
                      </span>
                    </div>
                    <div className="setting-ctrl">
                      <select
                        id="set-step-chunks"
                        className="select"
                        aria-label="GPU step latency"
                        style={{ width: 165 }}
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
                    </div>
                  </div>

                  <div className="setting-row">
                    <div className="setting-meta">
                      <span className="setting-label">Streaming lookahead window</span>
                      <span className="setting-sub">
                        Extra acoustic context buffered before committing Pass 1 tokens.
                      </span>
                    </div>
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
              </div>

              <div className="settings-subcard">
                <div className="settings-subcard-head">
                  <h3 className="settings-subcard-title">Pass 2 · Async GPU Refiner</h3>
                  <span className="settings-subcard-meta tabular">
                    {config.refiner_enabled ? `${refinerLabel} · ${refinerPrecLabel}` : "OFF"}
                  </span>
                </div>
                <div className="settings-subcard-body">
                  <div className="setting-row">
                    <div className="setting-meta">
                      <span className="setting-label">2nd-pass GPU refiner</span>
                      <span className="setting-sub">
                        Polishes finished sentences asynchronously without blocking live captions.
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

                  <div className="setting-row setting-row-stacked">
                    <div className="setting-meta">
                      <label className="setting-label" htmlFor="set-refiner-model">
                        Refiner model and quantization
                      </label>
                      <span className="setting-sub">
                        Cohere supports Q4F16/FP32; Parakeet TDT supports FP32/INT8; Canary 1B uses
                        FP32.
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
                        Refines finished sentences in place on the desktop overlay and web caption
                        preview.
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
                </div>
              </div>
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
                <div className="settings-bento-grid settings-adv-grid">
                  <div className="settings-subcard">
                    <div className="settings-subcard-head">
                      <h3 className="settings-subcard-title">Pass 2 · Sentence Refiner</h3>
                      <span className="settings-subcard-meta tabular">
                        {config.refiner_timeout_s.toFixed(1)}s ·{" "}
                        {config.refiner_min_word_retention.toFixed(2)} ret
                      </span>
                    </div>
                    <div className="settings-subcard-body">
                      <div className="setting-row">
                        <div className="setting-meta">
                          <label className="setting-label" htmlFor="set-refiner-timeout">
                            Pass 2 timeout ceiling (1.0 to 20.0 s)
                          </label>
                          <span className="setting-sub">
                            Cooperative latency budget before falling back cleanly to Pass 1 text.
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
                            width={84}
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
                            Diff-guard floor preventing Pass 2 over-rewriting or truncating spoken
                            content.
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
                            width={84}
                            disabled={!config.refiner_enabled}
                            onCommit={(n) => onPatchConfig({ refiner_min_word_retention: n })}
                          />
                        </div>
                      </div>
                    </div>
                  </div>

                  <div className="settings-subcard">
                    <div className="settings-subcard-head">
                      <h3 className="settings-subcard-title">Pass 3A · Acoustic Beam Re-decode</h3>
                      <span className="settings-subcard-meta tabular">
                        {config.pass3_acoustic_redecode_enabled && config.refiner_enabled
                          ? `30s span · Beam ${config.pass3_beam_size ?? 3}`
                          : "OFF"}
                      </span>
                    </div>
                    <div className="settings-subcard-body">
                      <div className="setting-row">
                        <div className="setting-meta">
                          <span className="setting-label">
                            30s acoustic beam re-decode (Pass 3A)
                          </span>
                          <span className="setting-sub">
                            Re-decodes unbroken 25-35 s same-speaker spans from the 5 x 60 s RAM
                            ring with automatic Pass 2 preemption (~15-25 MB KV cache).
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
                              pass3_acoustic_redecode_enabled:
                                !config.pass3_acoustic_redecode_enabled,
                            })
                          }
                        >
                          <span className="switch-thumb" />
                        </button>
                      </div>

                      <div className="setting-row setting-row-stacked">
                        <div className="setting-meta">
                          <span className="setting-label">Pass 3A beam width (2 to 4)</span>
                          <span className="setting-sub">
                            Cohere beam search width (single-encode shared KV; non-Cohere refiners
                            run a single pass).
                          </span>
                        </div>
                        <div className="setting-ctrl">
                          <div className="segmented" role="group" aria-label="Pass 3A beam width">
                            {([2, 3, 4] as const).map((bw) => (
                              <button
                                key={bw}
                                type="button"
                                disabled={
                                  !config.refiner_enabled || !config.pass3_acoustic_redecode_enabled
                                }
                                aria-pressed={(config.pass3_beam_size ?? 3) === bw}
                                onClick={() => onPatchConfig({ pass3_beam_size: bw })}
                              >
                                Beam {bw}
                              </button>
                            ))}
                          </div>
                        </div>
                      </div>
                    </div>
                  </div>

                  <div className="settings-subcard">
                    <div className="settings-subcard-head">
                      <h3 className="settings-subcard-title">Pass 3B · Speaker Re-clustering</h3>
                      <span className="settings-subcard-meta tabular">
                        {config.pass3_speaker_recluster_enabled && config.speaker_id_enabled
                          ? `5-min ring · ReDimNet2-B6 ${config.pass3_speaker_ensemble_enabled ? "ON" : "OFF"}`
                          : "OFF"}
                      </span>
                    </div>
                    <div className="settings-subcard-body">
                      <div className="setting-row">
                        <div className="setting-meta">
                          <span className="setting-label">
                            5-min speaker re-clustering (Pass 3B)
                          </span>
                          <span className="setting-sub">
                            Retroactively collapses ghost speaker splits &amp; fixes turn labels
                            over the 5 x 60 s RAM ring (+0 MB VRAM).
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
                              pass3_speaker_recluster_enabled:
                                !config.pass3_speaker_recluster_enabled,
                            })
                          }
                        >
                          <span className="switch-thumb" />
                        </button>
                      </div>

                      <div className="setting-row">
                        <div className="setting-meta">
                          <span className="setting-label">
                            Pass 3B dual-model ensemble (ReDimNet2-B6)
                          </span>
                          <span className="setting-sub">
                            Opt-in ReDimNet2+ &amp; ReDimNet2-B6 consensus (+0.9 GB VRAM when
                            installed; falls back cleanly if absent).
                          </span>
                        </div>
                        <button
                          type="button"
                          role="switch"
                          aria-label="Enable Pass 3B dual-model speaker ensemble"
                          aria-checked={Boolean(config.pass3_speaker_ensemble_enabled)}
                          disabled={
                            !config.speaker_id_enabled || !config.pass3_speaker_recluster_enabled
                          }
                          className="switch-btn"
                          onClick={() =>
                            onPatchConfig({
                              pass3_speaker_ensemble_enabled:
                                !config.pass3_speaker_ensemble_enabled,
                            })
                          }
                        >
                          <span className="switch-thumb" />
                        </button>
                      </div>
                    </div>
                  </div>

                  <div className="settings-subcard">
                    <div className="settings-subcard-head">
                      <h3 className="settings-subcard-title">Pass 3C · Context Copy-Editor</h3>
                      <span className="settings-subcard-meta tabular">
                        {config.pass3_refiner_enabled
                          ? `${config.pass3_window_s ?? 45}s lookback · ${(config.pass3_min_token_retention ?? 0.78).toFixed(2)} ret`
                          : "OFF"}
                      </span>
                    </div>
                    <div className="settings-subcard-body">
                      <div className="setting-row">
                        <div className="setting-meta">
                          <span className="setting-label">
                            3rd-pass context copy-editor (Pass 3C)
                          </span>
                          <span className="setting-sub">
                            Opt-in 5-min context LLM copy-editor backed by a 5 x 60 s RAM ring
                            (~9.2 MB RAM, 0 MB extra VRAM when warm).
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

                      <div className="setting-row setting-row-stacked">
                        <div className="setting-meta">
                          <label className="setting-label" htmlFor="set-pass3-window">
                            Pass 3 lookback window (30 to 60 s)
                          </label>
                          <span className="setting-sub">
                            Contiguous settled same-speaker block span polished after 20 s settle
                            delay.
                          </span>
                        </div>
                        <div className="setting-ctrl" style={{ flexWrap: "wrap" }}>
                          <div
                            className="segmented"
                            role="group"
                            aria-label="Pass 3 lookback window presets"
                          >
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
                            width={74}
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
                            Fail-closed verbatim diff-guard floor rejecting summaries, omissions, or
                            inventions.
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
                            width={84}
                            disabled={!config.pass3_refiner_enabled}
                            onCommit={(n) => onPatchConfig({ pass3_min_token_retention: n })}
                          />
                        </div>
                      </div>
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
                        pass3_refiner_enabled: false,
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
          </section>
        ) : null}

        {activeSubTab === "translation" ? (
          <section className="settings-group-card">
            <div className="settings-group-head">
              <h2 className="panel-heading">Languages and live dual subtitles</h2>
              <span className="settings-group-meta tabular">
                {srcLangLabel} -&gt; {tgtLangLabel} · {viewShort} view
              </span>
            </div>

            <div className="settings-bento-grid">
              <div className="settings-subcard">
                <div className="settings-subcard-head">
                  <h3 className="settings-subcard-title">Source &amp; Target Languages</h3>
                  <span className="settings-subcard-meta tabular">
                    Live {config.dual_subtitles_enabled ? "ON" : "OFF"} · {srcLangLabel} -&gt;{" "}
                    {tgtLangCode}
                  </span>
                </div>
                <div className="settings-subcard-body">
                  <div className="setting-row">
                    <div className="setting-meta">
                      <span className="setting-label">Live translation</span>
                      <span className="setting-sub">
                        Translates all incoming speech into your chosen target language above the
                        spoken backlog and live line.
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
                      <label className="setting-label" htmlFor="set-source-lang">
                        Spoken source language
                      </label>
                      <span className="setting-sub">
                        Guides multilingual Pass 2 transcription on Cohere 2B/Nano and Canary 1B.
                      </span>
                    </div>
                    <div className="setting-ctrl">
                      <select
                        id="set-source-lang"
                        className="select"
                        style={{ width: 215 }}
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

                  <div className="setting-row setting-row-stacked">
                    <div className="setting-meta">
                      <label className="setting-label" htmlFor="set-target-lang">
                        Target language and translator
                      </label>
                      <span className="setting-sub">
                        {config.dual_subtitles_enabled &&
                        config.dual_translator === "canary_ast" &&
                        (!config.refiner_enabled || config.refiner_model !== "canary-1b")
                          ? "Requires 2nd-pass GPU refiner enabled with Canary 1B v2 (Multi)."
                          : "Local LLM handles all 16 languages when Canary AST is unavailable."}
                      </span>
                    </div>
                    <div className="setting-ctrl" style={{ flexWrap: "wrap" }}>
                      <select
                        id="set-target-lang"
                        name="set-target-lang"
                        className="select"
                        aria-label="Target subtitle language"
                        style={{ width: 170 }}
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
                        style={{ width: 220 }}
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
                </div>
              </div>

              <div className="settings-subcard">
                <div className="settings-subcard-head">
                  <h3 className="settings-subcard-title">Display &amp; Document Output</h3>
                  <span className="settings-subcard-meta tabular">
                    {viewShort} · {config.dual_log_translations ? "Dual .txt" : "Single .txt"}
                  </span>
                </div>
                <div className="settings-subcard-body">
                  <div className="setting-row setting-row-stacked">
                    <div className="setting-meta">
                      <span className="setting-label">Transcript display view</span>
                      <span className="setting-sub">
                        Choose Per-Turn, Translation Only, Split Docs, or Original Only.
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
                        Writes two time-tagged files on Save Transcript / autosave: session.txt
                        (Original Master) and session.&lt;lang&gt;.txt (Translation Doc).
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
                </div>
              </div>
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
                <div className="settings-bento-grid settings-adv-grid">
                  <div className="settings-subcard">
                    <div className="settings-subcard-head">
                      <h3 className="settings-subcard-title">Utterance Flush &amp; Context</h3>
                      <span className="settings-subcard-meta tabular">
                        {config.dual_flush_gap_s.toFixed(2)}s · {config.dual_context_lines} turns
                      </span>
                    </div>
                    <div className="settings-subcard-body">
                      <div className="setting-row">
                        <div className="setting-meta">
                          <label className="setting-label" htmlFor="set-dual-flush-gap">
                            Utterance pause flush gap (0.50 to 3.00 s)
                          </label>
                          <span className="setting-sub">
                            Pause duration that emits an utterance for translation without slicing
                            clauses.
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
                            width={84}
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
                            Read-only prior turns supplied to Local LLM subtitle translator for
                            coherence.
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
                            width={84}
                            disabled={!config.dual_subtitles_enabled}
                            onCommit={(n) => onPatchConfig({ dual_context_lines: n })}
                          />
                        </div>
                      </div>
                    </div>
                  </div>

                  <div className="settings-subcard">
                    <div className="settings-subcard-head">
                      <h3 className="settings-subcard-title">Domain Spelling Locks</h3>
                      <span className="settings-subcard-meta tabular">
                        Vocab {config.dual_vocab_hints_enabled ? "ON" : "OFF"}
                      </span>
                    </div>
                    <div className="settings-subcard-body">
                      <div className="setting-row">
                        <div className="setting-meta">
                          <span className="setting-label">
                            Preserve vocab-pack canonical spellings
                          </span>
                          <span className="setting-sub">
                            Passes matched .vocab domain terms as spelling hints during subtitle
                            translation.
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
                    </div>
                  </div>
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
          </section>
        ) : null}

        {activeSubTab === "speakers" ? (
          <section className="settings-group-card">
            <div className="settings-group-head">
              <h2 className="panel-heading">Speaker detection tuning</h2>
              <span className="settings-group-meta tabular">
                {config.speaker_id_enabled
                  ? `${speakerShort} · ${config.speaker_threshold.toFixed(2)} · ${config.speaker_max_count} guests`
                  : "Speaker ID OFF"}
              </span>
            </div>

            <div className="settings-bento-grid">
              <div className="settings-subcard">
                <div className="settings-subcard-head">
                  <h3 className="settings-subcard-title">Identification &amp; Embedding</h3>
                  <span className="settings-subcard-meta tabular">
                    {config.speaker_id_enabled ? `ON · ${speakerShort}` : "OFF"}
                  </span>
                </div>
                <div className="settings-subcard-body">
                  <div className="setting-row">
                    <div className="setting-meta">
                      <span className="setting-label">Enable local speaker ID</span>
                      <span className="setting-sub">
                        Identifies voices locally with ReDimNet2+, ReDimNet2-B6, ResNet293-LM, or
                        CAM++.
                      </span>
                    </div>
                    <button
                      type="button"
                      role="switch"
                      aria-label="Enable local speaker ID"
                      aria-checked={config.speaker_id_enabled}
                      className="switch-btn"
                      onClick={() =>
                        onPatchConfig({ speaker_id_enabled: !config.speaker_id_enabled })
                      }
                    >
                      <span className="switch-thumb" />
                    </button>
                  </div>

                  <div className="setting-row">
                    <div className="setting-meta">
                      <label className="setting-label" htmlFor="sp-model-sel">
                        Speaker embedding model
                      </label>
                      <span className="setting-sub">
                        Saved voiceprints are version-isolated per embedding model.
                      </span>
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
                </div>
              </div>

              <div className="settings-subcard">
                <div className="settings-subcard-head">
                  <h3 className="settings-subcard-title">Matching &amp; Guest Cap</h3>
                  <span className="settings-subcard-meta tabular">
                    {config.speaker_threshold.toFixed(2)} · Max {config.speaker_max_count}
                  </span>
                </div>
                <div className="settings-subcard-body">
                  <div className="setting-row">
                    <div className="setting-meta">
                      <label className="setting-label" htmlFor="sp-thresh">
                        Speaker match threshold
                      </label>
                      <span className="setting-sub">
                        Lower merges echoes; higher separates similar voices.
                      </span>
                    </div>
                    <div className="setting-ctrl" style={{ width: 190, maxWidth: "100%" }}>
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
                      <span className="tabular" style={{ width: 38, textAlign: "right" }}>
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
                        Active unnamed guest slots before LRU recycling (saved voiceprints never
                        count against this cap).
                      </span>
                    </div>
                    <div className="setting-ctrl">
                      <NumericConfigInput
                        id="sp-max"
                        value={config.speaker_max_count}
                        min={2}
                        max={50}
                        fallback={8}
                        width={84}
                        disabled={!config.speaker_id_enabled}
                        onCommit={(n) => onPatchConfig({ speaker_max_count: n })}
                      />
                    </div>
                  </div>
                </div>
              </div>

              <div className="settings-subcard">
                <div className="settings-subcard-head">
                  <h3 className="settings-subcard-title">Voice Activity &amp; Overlap</h3>
                  <span className="settings-subcard-meta tabular">
                    Silero VAD {config.speaker_use_vad ? "ON" : "OFF"}
                  </span>
                </div>
                <div className="settings-subcard-body">
                  <div className="setting-row">
                    <div className="setting-meta">
                      <span className="setting-label">Silero VAD + overlap guard</span>
                      <span className="setting-sub">
                        Skips silence and overlapping crosstalk so voice profiles stay clean and
                        unblended.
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
                </div>
              </div>

              <div className="settings-subcard">
                <div className="settings-subcard-head">
                  <h3 className="settings-subcard-title">Overlay &amp; Transcript Display</h3>
                  <span className="settings-subcard-meta tabular">
                    {[
                      config.speaker_show_on_overlay ? "Names" : "",
                      config.speaker_colors_enabled ? "Colors" : "",
                    ]
                      .filter(Boolean)
                      .join(" + ") || "OFF"}
                  </span>
                </div>
                <div className="settings-subcard-body">
                  <div className="setting-row">
                    <div className="setting-meta">
                      <span className="setting-label">Show speaker names on overlay</span>
                      <span className="setting-sub">
                        Prepends recognized speaker labels to live desktop and OBS captions.
                      </span>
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
                      <span className="setting-sub">
                        Assigns distinct accent colors to each speaker turn in the transcript and
                        overlay.
                      </span>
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
                </div>
              </div>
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
                <div className="settings-bento-grid settings-adv-grid">
                  <div className="settings-subcard">
                    <div className="settings-subcard-head">
                      <h3 className="settings-subcard-title">Score Normalization &amp; Enrollment</h3>
                      <span className="settings-subcard-meta tabular">
                        AS-Norm {config.speaker_asnorm_enabled ? "ON" : "OFF"} ·{" "}
                        {config.speaker_enroll_min_quality.toFixed(2)} min
                      </span>
                    </div>
                    <div className="settings-subcard-body">
                      <div className="setting-row">
                        <div className="setting-meta">
                          <span className="setting-label">
                            Adaptive Score Normalization (AS-Norm)
                          </span>
                          <span className="setting-sub">
                            Balances voice similarity scores across mixed mics and X Spaces audio
                            when a local calibration cohort is installed.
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
                            Holds centroid updates when two speakers score within this similarity
                            margin.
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
                            width={88}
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
                            SNR and cleanliness floor required before updating speaker voiceprint
                            centroids.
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
                            width={88}
                            disabled={!config.speaker_id_enabled}
                            onCommit={(n) => onPatchConfig({ speaker_enroll_min_quality: n })}
                          />
                        </div>
                      </div>
                    </div>
                  </div>

                  <div className="settings-subcard">
                    <div className="settings-subcard-head">
                      <h3 className="settings-subcard-title">Segmentation &amp; GPU Guard</h3>
                      <span className="settings-subcard-meta tabular">
                        {config.speaker_collar_ms}ms · {config.speaker_min_turn_s.toFixed(2)}s ·{" "}
                        {config.speaker_strict_cuda ? "CUDA strict" : "CPU fallback"}
                      </span>
                    </div>
                    <div className="settings-subcard-body">
                      <div className="setting-row">
                        <div className="setting-meta">
                          <label className="setting-label" htmlFor="sp-collar-ms">
                            Segmentation collar smoothing (0 to 400 ms)
                          </label>
                          <span className="setting-sub">
                            Temporal collar smoothing applied to pyannote speaker masks to reduce
                            micro-splits.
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
                            width={88}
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
                            Contiguous clean speech required before committing a live speaker
                            switch.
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
                            width={88}
                            disabled={!config.speaker_id_enabled}
                            onCommit={(n) => onPatchConfig({ speaker_min_turn_s: n })}
                          />
                        </div>
                      </div>

                      <div className="setting-row">
                        <div className="setting-meta">
                          <span className="setting-label">Strict CUDA fail-closed guard</span>
                          <span className="setting-sub">
                            Stops instead of silently falling back to slow CPU speaker ID when GPU
                            mode is selected.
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
                    </div>
                  </div>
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
          </section>
        ) : null}

        {activeSubTab === "vocab" ? (
          <>
            <section className="settings-group-card">
              <div className="settings-group-head">
                <h2 className="panel-heading">Community vocab packs and personal rules</h2>
                <span className="settings-group-meta tabular">
                  {config.enabled_vocab_packs.length} packs enabled · {enabledPackRules} terms
                </span>
              </div>

              <div className="module-grid">
                {vocabPacks.map((pk) => {
                  const active = config.enabled_vocab_packs.includes(pk.pack_id);
                  const pkId = `set-vocab-pack-${pk.pack_id}`;
                  return (
                    <label
                      key={pk.pack_id}
                      htmlFor={pkId}
                      className="module-check"
                      data-checked={active ? "true" : "false"}
                    >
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

              <div className="settings-subcard">
                <div className="settings-subcard-head">
                  <label className="settings-subcard-title" htmlFor="set-custom-vocab">
                    Personal Rules
                  </label>
                  <span className="settings-subcard-meta tabular">
                    heard =&gt; Replacement · overrides enabled packs
                  </span>
                </div>
                <div className="settings-subcard-body" style={{ paddingTop: 12, paddingBottom: 12 }}>
                  <textarea
                    id="set-custom-vocab"
                    className="textarea"
                    value={vocabDraft}
                    onChange={(e) => setVocabDraft(e.target.value)}
                    placeholder={"in video => NVIDIA\nantigravity => Antigravity"}
                  />
                  <div className="settings-subcard-actions">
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
            </section>

            <section className="settings-group-card">
              <div className="settings-group-head">
                <h2 className="panel-heading">Keyword Watch and Mention Pings</h2>
                <span className="settings-group-meta tabular">
                  Watch {config.keyword_watch_enabled ? "ON" : "OFF"} ·{" "}
                  {config.keyword_watch_cooldown_s}s cooldown · {activeKwCount} terms
                </span>
              </div>

              <div className="settings-bento-grid">
                <div className="settings-subcard">
                  <div className="settings-subcard-head">
                    <h3 className="settings-subcard-title">Alert Triggers &amp; Cooldown</h3>
                    <span className="settings-subcard-meta tabular">
                      Tray {config.keyword_watch_notify_tray ? "ON" : "OFF"} ·{" "}
                      {config.keyword_watch_cooldown_s}s
                    </span>
                  </div>
                  <div className="settings-subcard-body">
                    <div className="setting-row">
                      <div className="setting-meta">
                        <span className="setting-label">Enable live keyword watch</span>
                        <span className="setting-sub">
                          Highlights matching turns in Live Log and alerts on spoken trigger words (
                          {activeKwCount} active terms).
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
                        <span className="setting-label">
                          Desktop tray alert and per-keyword cooldown
                        </span>
                        <span className="setting-sub">
                          Prevents duplicate pings across Pass 1 to Pass 2 polish and repeated
                          mentions (5 to 300 s).
                        </span>
                        <div className="settings-inline-num">
                          <label className="settings-mini-label" htmlFor="cfg-keyword-cooldown-s">
                            Cooldown (s)
                          </label>
                          <NumericConfigInput
                            id="cfg-keyword-cooldown-s"
                            ariaLabel="Keyword cooldown seconds"
                            value={config.keyword_watch_cooldown_s}
                            min={5}
                            max={300}
                            fallback={30}
                            width={74}
                            disabled={!config.keyword_watch_enabled}
                            onCommit={(n) => onPatchConfig({ keyword_watch_cooldown_s: n })}
                          />
                        </div>
                      </div>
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

                    {notifPerm !== "unsupported" ? (
                      <div className="setting-row">
                        <div className="setting-meta">
                          <span className="setting-label">
                            Browser desktop notifications (opt-in)
                          </span>
                          <span className="setting-sub">
                            {notifPerm === "denied"
                              ? "Blocked by browser site permissions."
                              : browserKwNotify && notifPerm === "granted"
                                ? "Enabled for this browser when a watched keyword fires."
                                : "Optional OS notification from this PWA tab when a keyword fires."}
                          </span>
                        </div>
                        <button
                          type="button"
                          className={
                            browserKwNotify && notifPerm === "granted" ? "btn btn-primary" : "btn"
                          }
                          disabled={notifPerm === "denied"}
                          onClick={() => void handleToggleBrowserKwNotify()}
                        >
                          {browserKwNotify && notifPerm === "granted"
                            ? "Browser alerts ON"
                            : "Enable browser alerts"}
                        </button>
                      </div>
                    ) : null}
                  </div>
                </div>

                <div className="settings-subcard">
                  <div className="settings-subcard-head">
                    <label className="settings-subcard-title" htmlFor="set-kw-watch">
                      Watched Keywords
                    </label>
                    <span className="settings-subcard-meta tabular">
                      {activeKwCount} terms · comma or newline
                    </span>
                  </div>
                  <div className="settings-subcard-body" style={{ paddingTop: 12, paddingBottom: 12 }}>
                    <span className="setting-sub" style={{ marginBottom: 8 }}>
                      Comma or newline separated; lines starting with # are ignored.
                    </span>
                    <textarea
                      id="set-kw-watch"
                      className="textarea"
                      value={kwDraft}
                      onChange={(e) => setKwDraft(e.target.value)}
                      placeholder={"@handle, $NVDA, NVIDIA\nproject name"}
                    />
                    <div className="settings-subcard-actions">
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
              </div>
            </section>
          </>
        ) : null}

        {activeSubTab === "power" ? (
          <>
            <section className="settings-group-card">
              <div className="settings-group-head">
                <h2 className="panel-heading">Idle power and live capture tools</h2>
                <span className="settings-group-meta tabular">
                  {config.auto_stop_idle_enabled ? `${config.auto_stop_idle_min}m idle` : "Idle OFF"}{" "}
                  ·{" "}
                  {config.replay_buffer_enabled
                    ? `${config.replay_buffer_seconds}s RAM`
                    : "Replay OFF"}{" "}
                  · {config.recap_window_min}m recap
                </span>
              </div>

              <div className="settings-bento-grid">
                <div className="settings-subcard">
                  <div className="settings-subcard-head">
                    <h3 className="settings-subcard-title">Idle Power &amp; Standby</h3>
                    <span className="settings-subcard-meta tabular">
                      {config.auto_stop_idle_enabled ? `${config.auto_stop_idle_min}m` : "OFF"} ·
                      0-VRAM {config.standby_audio_remind_enabled ? "ON" : "OFF"}
                    </span>
                  </div>
                  <div className="settings-subcard-body">
                    <div className="setting-row">
                      <div className="setting-meta">
                        <span className="setting-label">Auto-stop after inactivity</span>
                        <span className="setting-sub">
                          Pauses capture after {config.auto_stop_idle_min} min of silence.
                        </span>
                        <div className="settings-inline-num">
                          <label className="settings-mini-label" htmlFor="cfg-idle-timeout-min">
                            Timeout (min)
                          </label>
                          <NumericConfigInput
                            id="cfg-idle-timeout-min"
                            ariaLabel="Idle timeout minutes"
                            value={config.auto_stop_idle_min}
                            min={1}
                            max={60}
                            fallback={5}
                            width={74}
                            onCommit={(n) => onPatchConfig({ auto_stop_idle_min: n })}
                          />
                        </div>
                      </div>
                      <button
                        type="button"
                        role="switch"
                        aria-label="Auto-stop after inactivity"
                        aria-checked={config.auto_stop_idle_enabled}
                        className="switch-btn"
                        onClick={() =>
                          onPatchConfig({
                            auto_stop_idle_enabled: !config.auto_stop_idle_enabled,
                          })
                        }
                      >
                        <span className="switch-thumb" />
                      </button>
                    </div>

                    <div className="setting-row">
                      <div className="setting-meta">
                        <span className="setting-label">0-VRAM standby audio reminder</span>
                        <span className="setting-sub">
                          Alerts after {config.standby_audio_remind_s}s of sustained audio while
                          paused.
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
                  </div>
                </div>

                <div className="settings-subcard">
                  <div className="settings-subcard-head">
                    <h3 className="settings-subcard-title">Replay Buffer &amp; Recap</h3>
                    <span className="settings-subcard-meta tabular">
                      {config.replay_buffer_enabled
                        ? `${config.replay_buffer_seconds}s RAM`
                        : "Replay OFF"}{" "}
                      · {config.recap_window_min}m
                    </span>
                  </div>
                  <div className="settings-subcard-body">
                    <div className="setting-row">
                      <div className="setting-meta">
                        <span className="setting-label">
                          ShadowPlay RAM replay buffer (Ctrl+Alt+K)
                        </span>
                        <span className="setting-sub">
                          Opt-in rolling audio buffer (~1.8 MB RAM at 60 s, 0 MB VRAM, cleared on
                          stop).
                        </span>
                        <div className="settings-inline-num">
                          <label className="settings-mini-label" htmlFor="cfg-replay-buffer-s">
                            Buffer (s)
                          </label>
                          <NumericConfigInput
                            id="cfg-replay-buffer-s"
                            ariaLabel="Replay buffer seconds"
                            value={config.replay_buffer_seconds}
                            min={15}
                            max={120}
                            fallback={60}
                            width={74}
                            disabled={!config.replay_buffer_enabled}
                            onCommit={(n) => onPatchConfig({ replay_buffer_seconds: n })}
                          />
                        </div>
                      </div>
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

                    <div className="setting-row">
                      <div className="setting-meta">
                        <label className="setting-label" htmlFor="cfg-recap-window-min">
                          Catch Me Up recap window (Ctrl+Alt+R)
                        </label>
                        <span className="setting-sub">
                          Minutes of recent speech summarized into 3 bullets without pausing (1 to
                          30 min).
                        </span>
                      </div>
                      <div className="setting-ctrl">
                        <NumericConfigInput
                          id="cfg-recap-window-min"
                          ariaLabel="Catch Me Up window minutes"
                          value={config.recap_window_min}
                          min={1}
                          max={30}
                          fallback={5}
                          width={74}
                          onCommit={(n) => onPatchConfig({ recap_window_min: n })}
                        />
                      </div>
                    </div>
                  </div>
                </div>
              </div>
            </section>

            <section className="settings-group-card">
              <div className="settings-group-head">
                <h2 className="panel-heading">Diagnostics and Debug</h2>
                <span className="settings-group-meta tabular">
                  JSONL {config.telemetry_enabled ? "ON" : "OFF"} · Audit{" "}
                  {config.debug_attribution_trace ? "ON" : "OFF"} · Soak{" "}
                  {config.debug_soak_metrics ? "ON" : "OFF"}
                </span>
              </div>

              <div className="settings-bento-grid">
                <div className="settings-subcard">
                  <div className="settings-subcard-head">
                    <h3 className="settings-subcard-title">Telemetry &amp; Attribution</h3>
                    <span className="settings-subcard-meta tabular">
                      {config.telemetry_enabled && config.debug_attribution_trace
                        ? "JSONL + Audit ON"
                        : config.telemetry_enabled
                          ? "JSONL ON"
                          : "OFF"}
                    </span>
                  </div>
                  <div className="settings-subcard-body">
                    <div className="setting-row">
                      <div className="setting-meta">
                        <span className="setting-label">Diagnostic Telemetry (.jsonl)</span>
                        <span className="setting-sub">
                          Opt-in background JSONL log in telemetry/ (speaker scores, Pass 2 diffs,
                          latency, 30 s RSS/VRAM).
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
                        <span className="setting-label">
                          Audit speaker and translation attribution
                        </span>
                        <span className="setting-sub">
                          Correlates turn boundaries, speaker flips, translation layers, live
                          captions, and browser rows by entry_idx.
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
                  </div>
                </div>

                <div className="settings-subcard">
                  <div className="settings-subcard-head">
                    <h3 className="settings-subcard-title">Long-Run Health</h3>
                    <span className="settings-subcard-meta tabular">50 MB rotation</span>
                  </div>
                  <div className="settings-subcard-body">
                    <div className="setting-row">
                      <div className="setting-meta">
                        <span className="setting-label">Extended soak metrics (1h+ runs)</span>
                        <span className="setting-sub">
                          Logs 5-minute health watermarks for multi-hour runs with automatic 50 MB
                          log rotation.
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
                </div>
              </div>
            </section>
          </>
        ) : null}
      </div>
    </div>
  );
});
