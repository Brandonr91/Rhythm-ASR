import React, { useEffect, useState } from "react";
import type { HealthResponse } from "../types";
import { IconDownload, IconRefresh } from "./Icons";

interface LandingPairViewProps {
  mode: "probing" | "offline" | "unpaired";
  isHostedOrigin: boolean;
  bridgeUrl: string;
  health: HealthResponse | null;
  errorMsg: string;
  onRetryProbe: (url?: string) => void;
  onPairSubmit: (url: string, token: string) => void;
}

export function LandingPairView({
  mode,
  isHostedOrigin,
  bridgeUrl,
  health,
  errorMsg,
  onRetryProbe,
  onPairSubmit,
}: LandingPairViewProps): React.ReactElement {
  const [urlInput, setUrlInput] = useState(bridgeUrl);
  const [tokenInput, setTokenInput] = useState("");
  const [showAdvanced, setShowAdvanced] = useState(mode === "unpaired");

  useEffect(() => {
    setUrlInput(bridgeUrl);
  }, [bridgeUrl]);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!tokenInput.trim()) return;
    onPairSubmit(urlInput, tokenInput.trim());
  };

  if (mode === "probing") {
    return (
      <main className="landing-wrap">
        <h1 className="landing-title">Checking local Rhythm-ASR engine</h1>
        <p className="landing-copy">
          Looking for your local bridge at <code>{bridgeUrl}</code>. Allow browser Local Network
          Access if prompted.
        </p>
      </main>
    );
  }

  if (mode === "unpaired") {
    return (
      <main className="landing-wrap">
        <h1 className="landing-title">Pair with your local engine</h1>
        <p className="landing-copy">
          Rhythm-ASR {health?.engine_version || "v2"} is running on <code>{bridgeUrl}</code>.
          Right-click the system tray icon and choose Open Web UI to pair in one click, or paste
          your pairing token below.
        </p>

        <section className="landing-panel" aria-label="Pair with local engine">
          <form className="form-grid" onSubmit={handleSubmit}>
            <div>
              <label className="field-label" htmlFor="pair-url">
                Local bridge address
              </label>
              <input
                id="pair-url"
                className="input"
                type="url"
                value={urlInput}
                onChange={(e) => setUrlInput(e.target.value)}
                placeholder="http://127.0.0.1:8765"
                required
              />
            </div>

            <div>
              <label className="field-label" htmlFor="pair-token">
                Pairing token (Tray -&gt; Copy Web Pairing Token)
              </label>
              <input
                id="pair-token"
                className="input"
                type="password"
                autoComplete="off"
                value={tokenInput}
                onChange={(e) => setTokenInput(e.target.value)}
                placeholder="Paste 256-bit bearer token from bridge_token.secret"
                required
              />
            </div>

            <div className="landing-primary-row">
              <button className="btn btn-primary" type="submit">
                Connect dashboard
              </button>
              <button
                className="btn"
                type="button"
                onClick={() => onRetryProbe(urlInput)}
              >
                <IconRefresh />
                Re-check bridge
              </button>
            </div>
          </form>

          {errorMsg ? (
            <div className="notice-bar notice-err" role="alert">
              {errorMsg}
            </div>
          ) : null}
        </section>
      </main>
    );
  }

  return (
    <main className="landing-wrap">
      <h1 className="landing-title">Local GPU captions on your own PC</h1>
      <p className="landing-copy">
        Sub-100 ms speech recognition, speaker ID, and private local Ollama summaries with zero
        cloud audio uploads.
      </p>

      <div className="landing-primary-row">
        {isHostedOrigin ? (
          <>
            <a
              className="btn btn-primary"
              href="https://github.com/Brandonr91/Rhythm-ASR/releases"
              target="_blank"
              rel="noopener noreferrer"
            >
              <IconDownload />
              Download for Windows
            </a>
            <a
              className="landing-link"
              href="https://github.com/Brandonr91/Rhythm-ASR/blob/main/AGENT_INSTALL.md"
              target="_blank"
              rel="noopener noreferrer"
            >
              Git / Agent setup guide
            </a>
          </>
        ) : (
          <button
            className="btn btn-primary"
            type="button"
            onClick={() => onRetryProbe(urlInput)}
          >
            <IconRefresh />
            Retry local engine
          </button>
        )}
      </div>

      <section className="landing-panel" aria-label="Engine connection">
        <div className="setting-row">
          <div className="setting-meta">
            <span className="setting-label">Local engine status</span>
            <span className="setting-sub">
              No active Rhythm-ASR bridge responded at <code>{bridgeUrl}</code>. Start Rhythm-ASR on
              your computer, then click Retry.
            </span>
          </div>
          <div className="setting-ctrl">
            <button
              className="btn"
              type="button"
              onClick={() => onRetryProbe(urlInput)}
            >
              <IconRefresh />
              Retry
            </button>
            <button
              className="btn btn-ghost"
              type="button"
              onClick={() => setShowAdvanced((v) => !v)}
            >
              {showAdvanced ? "Hide manual connect" : "Connect manually"}
            </button>
          </div>
        </div>

        {errorMsg ? (
          <div className="notice-bar notice-info" role="status">
            {errorMsg}
          </div>
        ) : null}

        {showAdvanced ? (
          <form className="form-grid" onSubmit={handleSubmit}>
            <div>
              <label className="field-label" htmlFor="manual-url">
                Bridge URL (localhost or Tailscale host)
              </label>
              <input
                id="manual-url"
                className="input"
                type="url"
                value={urlInput}
                onChange={(e) => setUrlInput(e.target.value)}
                placeholder="http://127.0.0.1:8765"
                required
              />
            </div>

            <div>
              <label className="field-label" htmlFor="manual-token">
                Pairing token
              </label>
              <input
                id="manual-token"
                className="input"
                type="password"
                autoComplete="off"
                value={tokenInput}
                onChange={(e) => setTokenInput(e.target.value)}
                placeholder="Paste bearer token from Rhythm-ASR tray"
                required
              />
            </div>

            <div>
              <button className="btn btn-primary" type="submit">
                Save and connect
              </button>
            </div>
          </form>
        ) : null}
      </section>
    </main>
  );
}
