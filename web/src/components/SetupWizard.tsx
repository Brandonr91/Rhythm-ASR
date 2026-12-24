import React, { useEffect, useState } from "react";
import type { BridgeClient } from "../lib/bridge";
import type { OllamaModelsResponse, OverlayConfig, UiMode } from "../types";

interface SetupWizardProps {
  client: BridgeClient;
  config: OverlayConfig;
  devices: string[];
  modelPresets: string[];
  onPatchConfig: (patch: Partial<OverlayConfig>) => void;
  onAction: (action: string, params?: Record<string, unknown>) => Promise<void>;
  onClose: () => void;
}

export function SetupWizard({
  client,
  config,
  devices,
  modelPresets,
  onPatchConfig,
  onAction,
  onClose,
}: SetupWizardProps): React.ReactElement {
  const [step, setStep] = useState(0);
  const [ollama, setOllama] = useState<OllamaModelsResponse | null>(null);

  useEffect(() => {
    void client
      .fetchOllamaModels()
      .then(setOllama)
      .catch(() => setOllama(null));
  }, [client]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const vramGb = ollama?.vram_mb ? Math.round(ollama.vram_mb / 1024) : 0;

  return (
    <div className="modal-backdrop" role="presentation" onClick={onClose}>
      <div
        className="modal-sheet"
        role="dialog"
        aria-modal="true"
        aria-labelledby="wizard-title"
        onClick={(e) => e.stopPropagation()}
      >
        <h2 id="wizard-title" className="panel-heading">
          First-run setup ({step + 1} of 4)
        </h2>

        {step === 0 ? (
          <div>
            <p style={{ marginTop: 0, color: "var(--text-muted)" }}>
              Choose the Windows audio output device Rhythm-ASR listens to, then send a test
              caption to verify your overlay.
            </p>
            <label className="field-label" htmlFor="wiz-dev">
              Audio output loopback
            </label>
            <select
              id="wiz-dev"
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
            <div style={{ marginTop: 12 }}>
              <button
                className="btn"
                type="button"
                onClick={() => void onAction("test_caption")}
              >
                Send test caption
              </button>
            </div>
          </div>
        ) : null}

        {step === 1 ? (
          <div>
            <p style={{ marginTop: 0, color: "var(--text-muted)" }}>
              {vramGb > 0
                ? `Detected approximately ${vramGb} GB GPU VRAM. Pick a speech accuracy preset:`
                : "Select a speech accuracy preset matching your GPU or CPU hardware:"}
            </p>
            <label className="field-label" htmlFor="wiz-preset">
              ASR model preset
            </label>
            <select
              id="wiz-preset"
              className="select"
              value={config.model_preset}
              onChange={(e) => void onAction("apply_model_preset", { name: e.target.value })}
            >
              {modelPresets.map((p) => (
                <option key={p} value={p}>
                  {p}
                </option>
              ))}
            </select>
          </div>
        ) : null}

        {step === 2 ? (
          <div>
            <p style={{ marginTop: 0, color: "var(--text-muted)" }}>
              Local Ollama detection runs through your local bridge so private summaries never send
              transcripts off your PC.
            </p>
            {ollama?.ok && ollama.models.length > 0 ? (
              <div className="notice-bar notice-ok">
                Ollama detected ({ollama.models.length} models installed). Recommended:{" "}
                <strong>{ollama.recommendation.recommended_model || "Speaker Talk Stats ($0)"}</strong>
              </div>
            ) : (
              <div className="notice-bar notice-info">
                Ollama not running yet. You can still use $0 Speaker Talk Stats or install Ollama
                later ({ollama?.recommendation?.note || "optional local summarization"}).
              </div>
            )}
          </div>
        ) : null}

        {step === 3 ? (
          <div>
            <p style={{ marginTop: 0, color: "var(--text-muted)" }}>
              Choose how you prefer to open Rhythm-ASR settings. Native desktop Settings always
              stay available from the system tray.
            </p>
            <div className="segmented" role="group" aria-label="Preferred UI mode">
              {(
                [
                  ["native_gui", "Native GUI"],
                  ["local_web", "Local Web (127.0.0.1)"],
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
        ) : null}

        <div className="modal-footer">
          <button className="btn btn-ghost" type="button" onClick={onClose}>
            Skip
          </button>
          <div style={{ display: "flex", gap: 8 }}>
            {step > 0 ? (
              <button className="btn" type="button" onClick={() => setStep((s) => s - 1)}>
                Back
              </button>
            ) : null}
            {step < 3 ? (
              <button
                className="btn btn-primary"
                type="button"
                onClick={() => setStep((s) => s + 1)}
              >
                Next
              </button>
            ) : (
              <button className="btn btn-primary" type="button" onClick={onClose}>
                Finish setup
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
