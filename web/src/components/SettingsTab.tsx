import React, { useEffect, useState } from "react";
import type { OverlayConfig, UiMode, VocabPackMeta } from "../types";

interface SettingsTabProps {
  config: OverlayConfig;
  lookPresets: string[];
  modelPresets: string[];
  devices: string[];
  vocabPacks: VocabPackMeta[];
  bridgeUrl: string;
  onPatchConfig: (patch: Partial<OverlayConfig>) => void;
  onAction: (action: string, params?: Record<string, unknown>) => Promise<void>;
  onCopyObsUrl: () => void;
  onOpenWizard: () => void;
  onDisconnect: () => void;
}

export function SettingsTab({
  config,
  lookPresets,
  modelPresets,
  devices,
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

  useEffect(() => {
    setSelectedModel(config.model_preset);
  }, [config.model_preset]);

  useEffect(() => {
    setVocabDraft(config.custom_vocab);
  }, [config.custom_vocab]);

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
    <section className="panel" aria-label="Settings">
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
            <input
              id="set-font-size"
              className="input tabular"
              type="number"
              min={12}
              max={120}
              style={{ width: 92 }}
              value={config.font_size}
              onChange={(e) =>
                onPatchConfig({
                  font_size: Math.max(12, Math.min(120, Number(e.target.value) || 36)),
                })
              }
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
            <input
              className="input tabular"
              aria-label="Max lines"
              type="number"
              min={1}
              max={12}
              style={{ width: 72 }}
              value={config.max_lines}
              onChange={(e) =>
                onPatchConfig({
                  max_lines: Math.max(1, Math.min(12, Number(e.target.value) || 3)),
                })
              }
            />
            <input
              className="input tabular"
              aria-label="Max chars"
              type="number"
              min={20}
              max={240}
              style={{ width: 78 }}
              value={config.max_chars}
              onChange={(e) =>
                onPatchConfig({
                  max_chars: Math.max(20, Math.min(240, Number(e.target.value) || 80)),
                })
              }
            />
            <input
              className="input tabular"
              aria-label="Overlay width px"
              type="number"
              min={240}
              max={5120}
              style={{ width: 92 }}
              value={config.width}
              onChange={(e) =>
                onPatchConfig({
                  width: Math.max(240, Math.min(5120, Number(e.target.value) || 960)),
                })
              }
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
      </div>

      <div className="section-block">
        <h3 className="section-title">Engine, audio and idle power</h3>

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
              className="select"
              value={config.device}
              onChange={(e) => onPatchConfig({ device: e.target.value })}
            >
              <option value="">Windows Default Output</option>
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
            <span className="setting-label">Auto-stop after inactivity</span>
            <span className="setting-sub">
              Pauses capture after {config.auto_stop_idle_min} min of silence
            </span>
          </div>
          <div className="setting-ctrl">
            <input
              className="input tabular"
              aria-label="Idle timeout minutes"
              type="number"
              min={1}
              max={60}
              style={{ width: 76 }}
              value={config.auto_stop_idle_min}
              onChange={(e) =>
                onPatchConfig({
                  auto_stop_idle_min: Math.max(1, Math.min(60, Number(e.target.value) || 5)),
                })
              }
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
            <input
              aria-label="Replay buffer seconds"
              className="input tabular"
              type="number"
              min={15}
              max={120}
              style={{ width: 76 }}
              disabled={!config.replay_buffer_enabled}
              value={config.replay_buffer_seconds}
              onChange={(e) =>
                onPatchConfig({
                  replay_buffer_seconds: Math.max(15, Math.min(120, Number(e.target.value) || 60)),
                })
              }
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
              Minutes of recent speech summarized into 3 bullets without pausing (1 to 15 min)
            </span>
          </div>
          <div className="setting-ctrl">
            <input
              aria-label="Catch Me Up window minutes"
              className="input tabular"
              type="number"
              min={1}
              max={15}
              style={{ width: 76 }}
              value={config.recap_window_min}
              onChange={(e) =>
                onPatchConfig({
                  recap_window_min: Math.max(1, Math.min(15, Number(e.target.value) || 5)),
                })
              }
            />
          </div>
        </div>
      </div>

      <div className="section-block">
        <h3 className="section-title">Community vocab packs and personal rules</h3>
        <div className="module-grid">
          {vocabPacks.map((pk) => {
            const active = config.enabled_vocab_packs.includes(pk.pack_id);
            return (
              <label key={pk.pack_id} className="module-check" data-checked={active ? "true" : "false"}>
                <input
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
    </section>
  );
}
