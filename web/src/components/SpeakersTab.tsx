import React, { useState } from "react";
import type { OverlayConfig, SpeakerInfo } from "../types";

interface SpeakersTabProps {
  speakers: SpeakerInfo[];
  savedVoiceprints: string[];
  config: OverlayConfig;
  onPatchConfig: (patch: Partial<OverlayConfig>) => void;
  onAction: (action: string, params?: Record<string, unknown>) => Promise<void>;
}

export function SpeakersTab({
  speakers,
  savedVoiceprints,
  config,
  onPatchConfig,
  onAction,
}: SpeakersTabProps): React.ReactElement {
  const [renameDrafts, setRenameDrafts] = useState<Record<string, string>>({});
  const [mergeTargets, setMergeTargets] = useState<Record<string, string>>({});

  return (
    <section className="panel" aria-label="Speakers and voiceprints">
      <div className="section-block">
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 10,
            marginBottom: 12,
            flexWrap: "wrap",
          }}
        >
          <h2 className="panel-heading" style={{ margin: 0 }}>
            Session speakers
          </h2>
          <button
            className="btn btn-danger"
            type="button"
            onClick={() => void onAction("reset_speakers")}
          >
            Reset session speakers
          </button>
        </div>

        {speakers.length === 0 ? (
          <p style={{ margin: 0, color: "var(--text-muted)" }}>
            No speakers detected in the current session yet.
          </p>
        ) : (
          <div className="speaker-list">
            {speakers.map((sp) => {
              const otherSpeakers = speakers.filter((o) => o.id !== sp.id);
              const draft = renameDrafts[sp.id] ?? "";
              const target = mergeTargets[sp.id] ?? otherSpeakers[0]?.id ?? "";
              return (
                <div key={sp.id} className="speaker-item">
                  <div className="speaker-identity">
                    <span
                      className="speaker-swatch"
                      style={{ backgroundColor: sp.color || "var(--primary)" }}
                    />
                    <div>
                      <div style={{ fontWeight: 600 }}>{sp.label}</div>
                      {sp.label !== sp.id ? (
                        <div style={{ fontSize: "var(--text-sm)", color: "var(--text-muted)" }}>
                          {sp.id}
                        </div>
                      ) : null}
                    </div>
                  </div>

                  <div className="speaker-actions">
                    <input
                      className="input"
                      type="text"
                      style={{ width: 170 }}
                      aria-label={`Rename ${sp.label}`}
                      value={draft}
                      onChange={(e) =>
                        setRenameDrafts((prev) => ({ ...prev, [sp.id]: e.target.value }))
                      }
                      placeholder="Rename speaker"
                    />
                    <button
                      className="btn"
                      type="button"
                      disabled={!draft.trim()}
                      onClick={() => {
                        const clean = draft.trim();
                        if (!clean) return;
                        void onAction("rename_speaker", {
                          speaker_id: sp.id,
                          new_name: clean,
                        }).then(() =>
                          setRenameDrafts((prev) => ({ ...prev, [sp.id]: "" }))
                        );
                      }}
                    >
                      Rename
                    </button>

                    {otherSpeakers.length > 0 ? (
                      <>
                        <select
                          className="select"
                          style={{ width: 140 }}
                          aria-label={`Merge ${sp.label} into`}
                          value={target}
                          onChange={(e) =>
                            setMergeTargets((prev) => ({ ...prev, [sp.id]: e.target.value }))
                          }
                        >
                          {otherSpeakers.map((o) => (
                            <option key={o.id} value={o.id}>
                              {o.label}
                            </option>
                          ))}
                        </select>
                        <button
                          className="btn"
                          type="button"
                          onClick={() => {
                            if (target) {
                              void onAction("merge_speakers", {
                                source_id: sp.id,
                                target_id: target,
                              });
                            }
                          }}
                        >
                          Merge
                        </button>
                      </>
                    ) : null}

                    <button
                      className="btn btn-primary"
                      type="button"
                      onClick={() => void onAction("save_voiceprint", { speaker_id: sp.id })}
                    >
                      Save voiceprint
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>

      <div className="section-block">
        <h3 className="section-title">Saved voiceprints</h3>
        {savedVoiceprints.length === 0 ? (
          <p style={{ margin: 0, color: "var(--text-muted)" }}>
            No persistent voiceprints saved yet.
          </p>
        ) : (
          <div className="speaker-list">
            {savedVoiceprints.map((name) => (
              <div key={name} className="speaker-item">
                <span style={{ fontWeight: 600 }}>{name}</span>
                <button
                  className="btn btn-danger"
                  type="button"
                  onClick={() => void onAction("delete_voiceprint", { name })}
                >
                  Delete
                </button>
              </div>
            ))}
          </div>
        )}
      </div>

      <div className="section-block">
        <h3 className="section-title">Speaker detection tuning</h3>

        <div className="setting-row">
          <div className="setting-meta">
            <span className="setting-label">Enable local speaker ID</span>
            <span className="setting-sub">
              Identifies voices locally with ReDimNet2-B6, ResNet293-LM, or CAM++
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
              className="select"
              value={config.speaker_model}
              onChange={(e) => onPatchConfig({ speaker_model: e.target.value })}
            >
              <option value="redimnet2_b6">ReDimNet2-B6 (GPU, best)</option>
              <option value="resnet293">ResNet293-LM (GPU)</option>
              <option value="campplus">CAM++ (CPU lightweight)</option>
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
              Maximum session speakers (2 to 25)
            </label>
          </div>
          <div className="setting-ctrl">
            <input
              id="sp-max"
              className="input tabular"
              type="number"
              min={2}
              max={25}
              style={{ width: 90 }}
              value={config.speaker_max_count}
              onChange={(e) => {
                const n = Math.max(2, Math.min(25, Number(e.target.value) || 8));
                onPatchConfig({ speaker_max_count: n });
              }}
            />
          </div>
        </div>

        <div className="setting-row">
          <div className="setting-meta">
            <span className="setting-label">Silero VAD + overlap guard</span>
          </div>
          <button
            type="button"
            role="switch"
            aria-label="Silero VAD and overlap guard"
            aria-checked={config.speaker_use_vad}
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
            className="switch-btn"
            onClick={() =>
              onPatchConfig({ speaker_colors_enabled: !config.speaker_colors_enabled })
            }
          >
            <span className="switch-thumb" />
          </button>
        </div>
      </div>
    </section>
  );
}
