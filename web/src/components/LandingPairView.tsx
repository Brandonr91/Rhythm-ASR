import React, { useCallback, useEffect, useRef, useState } from "react";
import { BridgeApiError, BridgeClient } from "../lib/bridge";
import type { HealthResponse } from "../types";
import { IconDownload, IconRefresh } from "./Icons";

interface LandingPairViewProps {
  mode: "probing" | "offline" | "unpaired";
  isHostedOrigin: boolean;
  bridgeUrl: string;
  health: HealthResponse | null;
  errorMsg: string;
  onRetryProbe: (url?: string, silent?: boolean) => void;
  onPairSubmit: (url: string, token: string) => void;
}

type PairPhase = "idle" | "requesting" | "waiting";

interface ActivePairRef {
  url: string;
  requestId: string;
  pollSecret: string;
  gen: number;
}

const DEFAULT_LOCAL_BRIDGE = "http://127.0.0.1:8765";

export function LandingPairView({
  mode,
  isHostedOrigin,
  bridgeUrl,
  health,
  errorMsg,
  onRetryProbe,
  onPairSubmit,
}: LandingPairViewProps): React.ReactElement {
  const [urlInput, setUrlInput] = useState(
    bridgeUrl === DEFAULT_LOCAL_BRIDGE ? "" : bridgeUrl
  );
  const [tokenInput, setTokenInput] = useState("");
  const [showRemote, setShowRemote] = useState(false);
  const [pairPhase, setPairPhase] = useState<PairPhase>("idle");
  const [expiresIn, setExpiresIn] = useState(60);
  const [pairNotice, setPairNotice] = useState<{ kind: "info" | "err"; text: string } | null>(null);

  const activePairRef = useRef<ActivePairRef | null>(null);
  const pollTimerRef = useRef<number | null>(null);
  const pairGenRef = useRef(0);
  const mountedRef = useRef(true);

  useEffect(() => {
    setUrlInput(bridgeUrl === DEFAULT_LOCAL_BRIDGE ? "" : bridgeUrl);
  }, [bridgeUrl]);

  const stopPolling = useCallback((notifyServer: boolean) => {
    pairGenRef.current += 1;
    if (pollTimerRef.current !== null) {
      window.clearTimeout(pollTimerRef.current);
      pollTimerRef.current = null;
    }
    const active = activePairRef.current;
    activePairRef.current = null;
    if (notifyServer && active) {
      const cancelClient = new BridgeClient(active.url, "");
      void cancelClient.cancelPairing(active.requestId, active.pollSecret).catch(() => {
        // Ignore teardown network errors
      });
    }
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      stopPolling(true);
    };
  }, [stopPolling]);

  useEffect(() => {
    if (mode !== "unpaired") {
      stopPolling(true);
      setPairPhase("idle");
      setPairNotice(null);
    }
  }, [mode, stopPolling]);

  // Quietly re-check for local Rhythm-ASR every 3s while on the offline landing view
  useEffect(() => {
    if (mode !== "offline" || showRemote) return;
    const id = window.setInterval(() => {
      if (!document.hidden) {
        onRetryProbe(undefined, true);
      }
    }, 3000);
    return () => window.clearInterval(id);
  }, [mode, onRetryProbe, showRemote]);

  const schedulePoll = useCallback(
    (pair: ActivePairRef) => {
      pollTimerRef.current = window.setTimeout(async () => {
        pollTimerRef.current = null;
        if (!mountedRef.current || pairGenRef.current !== pair.gen) return;
        const current = activePairRef.current;
        if (!current || current.requestId !== pair.requestId) return;

        const pollClient = new BridgeClient(pair.url, "");
        try {
          const res = await pollClient.pollPairing(pair.requestId, pair.pollSecret);
          if (!mountedRef.current || pairGenRef.current !== pair.gen) return;
          if (!activePairRef.current || activePairRef.current.requestId !== pair.requestId) {
            return;
          }
          if (res.status === "pending") {
            if (typeof res.expires_in === "number") {
              setExpiresIn(res.expires_in);
            }
            schedulePoll(pair);
            return;
          }
          activePairRef.current = null;
          setPairPhase("idle");
          if (res.status === "approved" && res.token) {
            setPairNotice(null);
            onPairSubmit(pair.url, res.token);
          } else if (res.status === "denied") {
            setPairNotice({
              kind: "err",
              text: "Connection was denied on your desktop. Click Connect Rhythm-ASR to try again.",
            });
          } else if (res.status === "expired") {
            setPairNotice({
              kind: "info",
              text: "The desktop approval prompt expired. Click Connect Rhythm-ASR to try again.",
            });
          }
        } catch (err) {
          if (!mountedRef.current || pairGenRef.current !== pair.gen) return;
          if (!activePairRef.current || activePairRef.current.requestId !== pair.requestId) {
            return;
          }
          activePairRef.current = null;
          setPairPhase("idle");
          if (err instanceof BridgeApiError && err.status === 404) {
            setPairNotice({
              kind: "info",
              text: "The connection request expired. Click Connect Rhythm-ASR to try again.",
            });
          } else {
            onRetryProbe(pair.url);
          }
        }
      }, 700);
    },
    [onPairSubmit, onRetryProbe]
  );

  const handleStartPair = async () => {
    setPairNotice(null);
    if (health && health.interactive_pair === false) {
      setPairNotice({
        kind: "info",
        text: "Restart Rhythm-ASR once to enable 1-click browser pairing, or right-click the Rhythm-ASR tray icon and choose Open Web UI.",
      });
      return;
    }

    stopPolling(true);
    const gen = ++pairGenRef.current;
    setPairPhase("requesting");
    const pairClient = new BridgeClient(bridgeUrl, "");
    try {
      const res = await pairClient.requestPairing();
      if (!mountedRef.current || pairGenRef.current !== gen) {
        void pairClient.cancelPairing(res.request_id, res.poll_secret).catch(() => {
          // Ignore best-effort cleanup on unmount or mode transition
        });
        return;
      }
      const active: ActivePairRef = {
        url: bridgeUrl,
        requestId: res.request_id,
        pollSecret: res.poll_secret,
        gen,
      };
      activePairRef.current = active;
      setExpiresIn(res.expires_in || 60);
      setPairPhase("waiting");
      schedulePoll(active);
    } catch (err) {
      if (!mountedRef.current || pairGenRef.current !== gen) return;
      setPairPhase("idle");
      if (err instanceof BridgeApiError) {
        if (err.status === 404 || err.status === 501) {
          setPairNotice({
            kind: "info",
            text: "Restart Rhythm-ASR once to enable 1-click browser pairing, or right-click the Rhythm-ASR tray icon and choose Open Web UI.",
          });
        } else if (err.status === 409) {
          setPairNotice({
            kind: "info",
            text: "An approval window is already open on your desktop. Click Allow in Rhythm-ASR, or wait a moment and try again.",
          });
        } else if (err.status === 429) {
          setPairNotice({
            kind: "info",
            text: "Please wait a few seconds before sending another connection request.",
          });
        } else if (err.status === 403) {
          setPairNotice({
            kind: "err",
            text: "This browser address is not allowed by your local Rhythm-ASR settings.",
          });
        } else {
          setPairNotice({
            kind: "err",
            text: "Could not start desktop approval. Right-click the Rhythm-ASR tray icon and choose Open Web UI.",
          });
        }
      } else {
        onRetryProbe(bridgeUrl);
      }
    }
  };

  const handleCancelPair = () => {
    stopPolling(true);
    setPairPhase("idle");
    setPairNotice(null);
  };

  const handleManualSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!tokenInput.trim()) return;
    stopPolling(true);
    setPairPhase("idle");
    onPairSubmit(urlInput, tokenInput.trim());
  };

  const remoteSection = (
    <div className="landing-remote-block">
      <button
        className="landing-text-toggle"
        type="button"
        aria-expanded={showRemote}
        onClick={() => setShowRemote((v) => !v)}
      >
        {showRemote ? "Hide remote connection" : "Connect to another PC (Tailscale)"}
      </button>

      {showRemote ? (
        <section className="landing-panel" aria-label="Connect to another PC">
          <form className="form-grid" onSubmit={handleManualSubmit}>
            <div>
              <label className="field-label" htmlFor="remote-url">
                Computer address
              </label>
              <input
                id="remote-url"
                className="input"
                type="url"
                value={urlInput}
                onChange={(e) => setUrlInput(e.target.value)}
                placeholder="https://my-pc.ts.net:8765"
                required
              />
            </div>

            <div>
              <label className="field-label" htmlFor="remote-key">
                Pairing key (from Rhythm-ASR tray menu)
              </label>
              <input
                id="remote-key"
                className="input"
                type="password"
                autoComplete="off"
                value={tokenInput}
                onChange={(e) => setTokenInput(e.target.value)}
                placeholder="Paste pairing key from Rhythm-ASR"
                required
              />
            </div>

            <div className="landing-primary-row">
              <button className="btn btn-primary" type="submit">
                Connect
              </button>
            </div>
          </form>
        </section>
      ) : null}
    </div>
  );

  if (mode === "probing") {
    return (
      <main className="landing-wrap">
        <h1 className="landing-title">Looking for Rhythm-ASR</h1>
        <p className="landing-copy">
          Checking for the desktop app on this PC. If your browser asks for local network access,
          click Allow.
        </p>
      </main>
    );
  }

  if (mode === "unpaired") {
    const activeNotice =
      pairNotice || (errorMsg ? { kind: "err" as const, text: errorMsg } : null);

    return (
      <main className="landing-wrap">
        <h1 className="landing-title">Rhythm-ASR is ready on this PC</h1>
        <p className="landing-copy">
          Connect this browser to control live captions, speaker labels, and local summaries.
        </p>

        <section className="landing-panel" aria-label="Connect to Rhythm-ASR">
          {pairPhase === "waiting" ? (
            <div className="pair-waiting">
              <div className="pair-waiting-head">
                <div className="status-inline">
                  <span className="status-dot" data-state="loading" aria-hidden="true" />
                  <span className="setting-label">Waiting for approval on your desktop</span>
                </div>
                <span className="pair-countdown tabular">{expiresIn}s left</span>
              </div>
              <p className="setting-sub">
                Click Allow in the Rhythm-ASR window on your PC to open the live dashboard.
              </p>
              <div className="landing-primary-row">
                <button className="btn" type="button" onClick={handleCancelPair}>
                  Cancel
                </button>
              </div>
            </div>
          ) : (
            <div className="pair-ready">
              <div className="landing-primary-row" style={{ marginTop: 0 }}>
                <button
                  className="btn btn-primary btn-lg"
                  type="button"
                  disabled={pairPhase === "requesting"}
                  onClick={() => void handleStartPair()}
                >
                  {pairPhase === "requesting" ? "Sending request..." : "Connect Rhythm-ASR"}
                </button>
              </div>
              <p className="setting-sub" style={{ marginTop: 12 }}>
                Clicking Connect opens a quick Allow prompt on your desktop so only sites you
                approve can access your transcripts.
              </p>
            </div>
          )}

          {activeNotice ? (
            <div
              className={`notice-bar ${activeNotice.kind === "err" ? "notice-err" : "notice-info"}`}
              role={activeNotice.kind === "err" ? "alert" : "status"}
            >
              {activeNotice.text}
            </div>
          ) : null}
        </section>

        {remoteSection}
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
              className="btn btn-primary btn-lg"
              href="https://github.com/Brandonr91/Rhythm-ASR/releases/latest/download/Rhythm-ASR-WebSetup.exe"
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
            className="btn btn-primary btn-lg"
            type="button"
            onClick={() => onRetryProbe(undefined)}
          >
            <IconRefresh />
            Check for Rhythm-ASR
          </button>
        )}
      </div>

      <section className="landing-panel" aria-label="Desktop app status">
        <div className="setting-row">
          <div className="setting-meta">
            <span className="setting-label">Waiting for Rhythm-ASR on this PC</span>
            <span className="setting-sub">
              Start Rhythm-ASR on your computer and this page will connect automatically. If your
              browser asks for local network access, click Allow.
            </span>
          </div>
          <div className="setting-ctrl">
            <button
              className="btn"
              type="button"
              onClick={() => onRetryProbe(undefined)}
            >
              <IconRefresh />
              Check now
            </button>
          </div>
        </div>

        {errorMsg ? (
          <div className="notice-bar notice-info" role="status">
            {errorMsg}
          </div>
        ) : null}
      </section>

      {remoteSection}
    </main>
  );
}
