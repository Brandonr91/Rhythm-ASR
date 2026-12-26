import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { maybeFireBrowserKeywordNotification } from "./lib/keywordWatch";
import { SUBTITLE_LANG_OPTIONS } from "./lib/languages";
import { MarkdownView } from "./lib/markdown";
import { BrandMark, IconLock, IconPause, IconPlay } from "./components/Icons";
import { LandingPairView } from "./components/LandingPairView";
import { VirtualLog, type VirtualLogViewCache } from "./components/VirtualLog";

const LazyAnalyzerTab = React.lazy(() =>
  import("./components/AnalyzerTab").then((m) => ({ default: m.AnalyzerTab }))
);
const LazySettingsTab = React.lazy(() =>
  import("./components/SettingsTab").then((m) => ({ default: m.SettingsTab }))
);
const LazySetupWizard = React.lazy(() =>
  import("./components/SetupWizard").then((m) => ({ default: m.SetupWizard }))
);
const LazySpeakersTab = React.lazy(() =>
  import("./components/SpeakersTab").then((m) => ({ default: m.SpeakersTab }))
);
import {
  BridgeApiError,
  BridgeClient,
  buildObsBrowserSourceUrl,
  consumeUrlPairHash,
  copyTextToClipboard,
  createManagedWebSocket,
  getDefaultBridgeUrl,
  getInitialUrlPairHash,
  getStoredToken,
  isLocalLoopbackHost,
  isWizardDone,
  markWizardDone,
  normalizeBridgeUrl,
  saveBridgeUrl,
  saveStoredToken,
} from "./lib/bridge";
import type {
  CaptionBlockLine,
  CaptionBlocks,
  CaptionLine,
  CaptionTurnBlock,
  HealthResponse,
  OverlayConfig,
  SpeakerInfo,
  StateSnapshot,
  TranscriptDelta,
  TranslationView,
  UiTheme,
  WsEnvelope,
} from "./types";

type ConnectionMode = "probing" | "offline" | "unpaired" | "connected";
type WorkspaceTab = "transcript" | "speakers" | "analyzer" | "settings";

const VALID_WORKSPACE_TABS = new Set<WorkspaceTab>([
  "transcript",
  "speakers",
  "analyzer",
  "settings",
]);

function parseWorkspaceTabFromLocation(): WorkspaceTab {
  const hash = (window.location.hash || "").replace(/^#/, "").trim().toLowerCase();
  if (hash && !hash.includes("pair=") && VALID_WORKSPACE_TABS.has(hash as WorkspaceTab)) {
    return hash as WorkspaceTab;
  }
  const seg = (window.location.pathname || "").replace(/^\/+|\/+$/g, "").toLowerCase();
  if (seg && VALID_WORKSPACE_TABS.has(seg as WorkspaceTab)) {
    return seg as WorkspaceTab;
  }
  return "transcript";
}

const RECAP_PRESET_MINUTES = [5, 10, 15, 20, 30] as const;
const CAPTION_SENTENCE_END_RE = /[.!?]['")\]]*$/;

/**
 * Re-merge consecutive desktop-wrapped continuation lines into continuous paragraphs
 * so the narrower in-browser preview card wraps naturally without mid-sentence orphan breaks.
 */
function reflowPreviewCaptionLines(
  lines: CaptionLine[],
  sentenceBreaks: boolean
): CaptionLine[] {
  if (lines.length <= 1) return lines;
  const merged: CaptionLine[] = [];
  for (const ln of lines) {
    const prev = merged[merged.length - 1];
    const sameKind =
      prev !== undefined && Boolean(prev.is_translation) === Boolean(ln.is_translation);
    const sameSpeaker =
      prev !== undefined && (prev.speaker_id || "") === (ln.speaker_id || "");
    const endsSentence =
      sentenceBreaks &&
      prev !== undefined &&
      !prev.is_translation &&
      CAPTION_SENTENCE_END_RE.test(prev.text.trim());
    if (prev && sameKind && sameSpeaker && !ln.speaker_prefix && !endsSentence) {
      const nextText = ln.text.trim();
      if (nextText) {
        prev.text = prev.text ? `${prev.text} ${nextText}` : nextText;
      }
    } else {
      merged.push({ ...ln });
    }
  }
  return merged;
}

const THEME_META_COLORS: Record<UiTheme, string> = {
  Dark: "#0B0E15",
  OLED: "#000000",
  Light: "#F2F2F7",
};

function applyThemeToDocument(theme: UiTheme): void {
  document.documentElement.dataset.theme = theme;
  const meta = document.querySelector('meta[name="theme-color"]');
  if (meta) {
    meta.setAttribute("content", THEME_META_COLORS[theme] || "#0B0E15");
  }
}

export function App(): React.ReactElement {
  const isHostedOrigin = !isLocalLoopbackHost(window.location.hostname);
  // Cached once outside render so React.StrictMode double-invocation never drops #pair=<token>.
  const initialPair = getInitialUrlPairHash();
  const initialAutoBridge =
    initialPair && !initialPair.isRemoteBridge
      ? initialPair.bridgeUrl
        ? normalizeBridgeUrl(initialPair.bridgeUrl)
        : isHostedOrigin
          ? "http://127.0.0.1:8765"
          : getDefaultBridgeUrl()
      : getDefaultBridgeUrl();
  const resolvedInitBridge = initialAutoBridge;
  const resolvedInitToken =
    (initialPair && !initialPair.isRemoteBridge ? initialPair.token : "") ||
    getStoredToken(resolvedInitBridge);

  const [bridgeUrl, setBridgeUrl] = useState(resolvedInitBridge);
  const [token, setToken] = useState(resolvedInitToken);
  const [connMode, setConnMode] = useState<ConnectionMode>("probing");
  const [wsReconnecting, setWsReconnecting] = useState(false);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [connError, setConnError] = useState("");
  const [snapshot, setSnapshot] = useState<StateSnapshot | null>(null);
  const [captions, setCaptions] = useState<CaptionLine[]>([]);
  const [captionBlocks, setCaptionBlocks] = useState<CaptionBlocks | null>(null);
  const [pendingTranscriptLine, setPendingTranscriptLine] = useState("");
  const [transcriptDelta, setTranscriptDelta] = useState<TranscriptDelta | null>(null);
  const [transcriptRev, setTranscriptRev] = useState(0);
  const deltaSeqRef = useRef(0);
  const wsHelloSeenRef = useRef(false);
  const lastFetchedCountRef = useRef<number | null>(null);
  const [activeTab, setActiveTab] = useState<WorkspaceTab>(() => parseWorkspaceTabFromLocation());
  const [obsRouteDismissed, setObsRouteDismissed] = useState(false);
  const [localTheme, setLocalTheme] = useState<UiTheme>("Dark");
  const [showWizard, setShowWizard] = useState(false);
  const [toast, setToast] = useState("");

  // Transcript search/filter/scroll persistence across tab switches (#22)
  const [logQuery, setLogQuery] = useState("");
  const [logSpeakerFilterId, setLogSpeakerFilterId] = useState("");
  const [logMatchesOnly, setLogMatchesOnly] = useState(false);
  const logViewCacheRef = useRef<VirtualLogViewCache | null>(null);
  const [speakerFocusReq, setSpeakerFocusReq] = useState<{
    focusId?: string;
    mergeId?: string;
  }>({});

  // Analyzer live WS stream & form state (persists across tab switches)
  const [anRunning, setAnRunning] = useState(false);
  const [anStatus, setAnStatus] = useState("");
  const [anMarkdown, setAnMarkdown] = useState("");
  const [anError, setAnError] = useState("");
  const [anSpeakerFocusId, setAnSpeakerFocusId] = useState("");
  const [anIsolateSpeaker, setAnIsolateSpeaker] = useState(false);
  const [anCustomPrompt, setAnCustomPrompt] = useState("");
  const anJobIdRef = useRef<number | null>(null);

  // Catch Me Up live recap WS stream state (#5, always visible side-by-side on Transcript)
  const [recapRunning, setRecapRunning] = useState(false);
  const [recapStatus, setRecapStatus] = useState("");
  const [recapMarkdown, setRecapMarkdown] = useState("");
  const [recapError, setRecapError] = useState("");
  const [recapMeta, setRecapMeta] = useState<{ windowMin: number; span: string; turnCount: number }>({
    windowMin: 0,
    span: "",
    turnCount: 0,
  });
  const recapJobIdRef = useRef<number | null>(null);

  const toastTimerRef = useRef<number | null>(null);
  const anChunkBufRef = useRef("");
  const anChunkRafRef = useRef<number | null>(null);
  const recapChunkBufRef = useRef("");
  const recapChunkRafRef = useRef<number | null>(null);
  const probeSeqRef = useRef(0);
  const remotePairPromptedRef = useRef(false);
  const captionStageRef = useRef<HTMLDivElement | null>(null);
  const capTrBlockRef = useRef<HTMLDivElement | null>(null);
  const capNativeBlockRef = useRef<HTMLDivElement | null>(null);
  const client = useMemo(() => new BridgeClient(bridgeUrl, token), [bridgeUrl, token]);

  const flushAnChunks = useCallback(() => {
    if (anChunkRafRef.current !== null) {
      window.cancelAnimationFrame(anChunkRafRef.current);
      anChunkRafRef.current = null;
    }
    const pending = anChunkBufRef.current;
    if (pending) {
      anChunkBufRef.current = "";
      setAnMarkdown((prev) => prev + pending);
    }
  }, []);

  const resetAnChunks = useCallback(() => {
    if (anChunkRafRef.current !== null) {
      window.cancelAnimationFrame(anChunkRafRef.current);
      anChunkRafRef.current = null;
    }
    anChunkBufRef.current = "";
  }, []);

  const flushRecapChunks = useCallback(() => {
    if (recapChunkRafRef.current !== null) {
      window.cancelAnimationFrame(recapChunkRafRef.current);
      recapChunkRafRef.current = null;
    }
    const pending = recapChunkBufRef.current;
    if (pending) {
      recapChunkBufRef.current = "";
      setRecapMarkdown((prev) => prev + pending);
    }
  }, []);

  const resetRecapChunks = useCallback(() => {
    if (recapChunkRafRef.current !== null) {
      window.cancelAnimationFrame(recapChunkRafRef.current);
      recapChunkRafRef.current = null;
    }
    recapChunkBufRef.current = "";
  }, []);

  useEffect(() => {
    return () => {
      if (toastTimerRef.current !== null) {
        window.clearTimeout(toastTimerRef.current);
        toastTimerRef.current = null;
      }
      if (anChunkRafRef.current !== null) {
        window.cancelAnimationFrame(anChunkRafRef.current);
        anChunkRafRef.current = null;
      }
      if (recapChunkRafRef.current !== null) {
        window.cancelAnimationFrame(recapChunkRafRef.current);
        recapChunkRafRef.current = null;
      }
    };
  }, []);

  useEffect(() => {
    if (!initialPair?.token) return;
    if (initialPair.isRemoteBridge && initialPair.bridgeUrl) {
      if (remotePairPromptedRef.current) return;
      remotePairPromptedRef.current = true;
      const ok = window.confirm(
        `Connect Rhythm-ASR Web UI to remote (non-local) bridge?\n\n${initialPair.bridgeUrl}\n\nOnly click OK if you trust this Tailscale or LAN host.`
      );
      if (ok) {
        const norm = saveBridgeUrl(initialPair.bridgeUrl);
        saveStoredToken(norm, initialPair.token);
        setBridgeUrl(norm);
        setToken(initialPair.token);
      }
      return;
    }
    saveBridgeUrl(resolvedInitBridge);
    saveStoredToken(resolvedInitBridge, initialPair.token);
  }, [initialPair, resolvedInitBridge]);

  const notify = useCallback((msg: string) => {
    setToast(msg);
    if (toastTimerRef.current !== null) {
      window.clearTimeout(toastTimerRef.current);
    }
    toastTimerRef.current = window.setTimeout(() => setToast(""), 3200);
  }, []);

  const currentTheme: UiTheme = snapshot?.config.ui_theme || localTheme;
  useEffect(() => {
    applyThemeToDocument(currentTheme);
  }, [currentTheme]);

  const probeAndConnect = useCallback(
    async (targetUrl: string, targetToken: string, opts?: { silent?: boolean }) => {
      const seq = ++probeSeqRef.current;
      const normUrl = saveBridgeUrl(targetUrl);
      const probeClient = new BridgeClient(normUrl, targetToken);
      if (!opts?.silent) {
        setConnMode("probing");
        setConnError("");
      }
      try {
        const h = await probeClient.fetchHealth();
        if (seq !== probeSeqRef.current) return;
        setHealth(h);
        if (!targetToken || !h.paired) {
          setConnMode("unpaired");
          if (targetToken && !h.paired) {
            setConnError("Your previous connection expired. Click Connect Rhythm-ASR to reconnect.");
          } else {
            setConnError("");
          }
          return;
        }
        setConnError("");
        const st = await probeClient.fetchState();
        if (seq !== probeSeqRef.current) return;
        lastFetchedCountRef.current =
          typeof st.transcript_count === "number" ? st.transcript_count : null;
        wsHelloSeenRef.current = false;
        setSnapshot(st);
        setPendingTranscriptLine(
          typeof st.pending_transcript_line === "string" ? st.pending_transcript_line : ""
        );
        setConnMode("connected");
        if (!isWizardDone()) {
          setShowWizard(true);
        }
      } catch (err) {
        if (seq !== probeSeqRef.current) return;
        if (err instanceof BridgeApiError && err.status === 401) {
          setConnMode("unpaired");
          setConnError("Connection could not be verified. Click Connect Rhythm-ASR to pair again.");
        } else if (err instanceof BridgeApiError && err.status === 403) {
          setConnMode("offline");
          setConnError("This browser address is not allowed by your local Rhythm-ASR settings.");
        } else {
          setConnMode("offline");
          if (!opts?.silent) {
            let isLoopbackTarget = false;
            try {
              isLoopbackTarget = isLocalLoopbackHost(new URL(normUrl).hostname);
            } catch {
              isLoopbackTarget = false;
            }
            if (isHostedOrigin && isLoopbackTarget && err instanceof TypeError) {
              setConnError(
                "Could not reach Rhythm-ASR on this PC. If it is already running, check Chrome's address bar for a blocked Local Network Access prompt and click Allow, or open http://127.0.0.1:8765 directly."
              );
            } else {
              setConnError("");
            }
          }
        }
      }
    },
    [isHostedOrigin]
  );

  const navigateTab = useCallback((nextTab: WorkspaceTab) => {
    setActiveTab(nextTab);
    const desiredHash = `#${nextTab}`;
    if (window.location.hash !== desiredHash) {
      try {
        window.history.pushState(null, "", `${window.location.pathname}${window.location.search}${desiredHash}`);
      } catch {
        // Ignore restricted history API contexts
      }
    }
  }, []);

  useEffect(() => {
    const syncTabFromUrl = () => {
      const hash = window.location.hash || "";
      if (hash.includes("pair=")) return;
      setActiveTab(parseWorkspaceTabFromLocation());
    };
    window.addEventListener("popstate", syncTabFromUrl);
    window.addEventListener("hashchange", syncTabFromUrl);
    return () => {
      window.removeEventListener("popstate", syncTabFromUrl);
      window.removeEventListener("hashchange", syncTabFromUrl);
    };
  }, []);

  useEffect(() => {
    void probeAndConnect(bridgeUrl, token);
  }, [bridgeUrl, probeAndConnect, token]);

  useEffect(() => {
    const onHashChange = () => {
      const paired = consumeUrlPairHash();
      if (!paired) return;
      if (paired.isRemoteBridge && paired.bridgeUrl) {
        const ok = window.confirm(
          `Connect Rhythm-ASR Web UI to remote (non-local) bridge?\n\n${paired.bridgeUrl}\n\nOnly click OK if you trust this Tailscale or LAN host.`
        );
        if (!ok) return;
      }
      const targetUrl = paired.bridgeUrl
        ? saveBridgeUrl(paired.bridgeUrl)
        : isHostedOrigin
          ? saveBridgeUrl("http://127.0.0.1:8765")
          : bridgeUrl;
      saveStoredToken(targetUrl, paired.token);
      if (targetUrl === bridgeUrl && paired.token === token) {
        void probeAndConnect(targetUrl, paired.token);
      } else {
        setBridgeUrl(targetUrl);
        setToken(paired.token);
      }
    };
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
  }, [bridgeUrl, isHostedOrigin, probeAndConnect, token]);

  useEffect(() => {
    if (connMode !== "connected") {
      setWsReconnecting(false);
      return;
    }
    let consecutiveCloses = 0;
    const dispose = createManagedWebSocket(client, {
      onOpen: () => {
        consecutiveCloses = 0;
        setWsReconnecting(false);
      },
      onClose: (code: number) => {
        if (code === 1000) return;
        consecutiveCloses += 1;
        setWsReconnecting(true);
        if (consecutiveCloses >= 3) {
          void probeAndConnect(bridgeUrl, token);
        }
      },
      onMessage: (ev: WsEnvelope) => {
        const data = (ev.data || {}) as Record<string, unknown>;
        switch (ev.type) {
          case "hello": {
            if (data.state && typeof data.state === "object") {
              const st = data.state as StateSnapshot;
              setSnapshot((prev) => ({
                ...(prev || ({} as StateSnapshot)),
                ...st,
              }));
              if (typeof st.analysis_running === "boolean") {
                setAnRunning(st.analysis_running);
                if (!st.analysis_running) {
                  anJobIdRef.current = null;
                }
              }
              if (typeof st.recap_running === "boolean") {
                setRecapRunning(st.recap_running);
                if (!st.recap_running) {
                  recapJobIdRef.current = null;
                }
              }
              setPendingTranscriptLine(
                typeof st.pending_transcript_line === "string" ? st.pending_transcript_line : ""
              );
              if (st.caption_blocks && typeof st.caption_blocks === "object") {
                setCaptionBlocks(st.caption_blocks);
              }
            }
            if (Array.isArray(data.captions)) {
              setCaptions(data.captions as CaptionLine[]);
            }
            const helloCount =
              data.state && typeof (data.state as StateSnapshot).transcript_count === "number"
                ? (data.state as StateSnapshot).transcript_count
                : null;
            const isReconnect = wsHelloSeenRef.current;
            wsHelloSeenRef.current = true;
            const countChanged =
              helloCount !== null &&
              lastFetchedCountRef.current !== null &&
              helloCount !== lastFetchedCountRef.current;
            if (helloCount !== null) {
              lastFetchedCountRef.current = helloCount;
            }
            if (isReconnect || countChanged) {
              setTranscriptDelta(null);
              setTranscriptRev((r) => r + 1);
            }
            break;
          }
          case "caption": {
            if (Array.isArray(data.lines)) {
              setCaptions(data.lines as CaptionLine[]);
            }
            if (typeof data.pending_line === "string") {
              setPendingTranscriptLine(data.pending_line);
            }
            if (data.caption_blocks && typeof data.caption_blocks === "object") {
              setCaptionBlocks(data.caption_blocks as CaptionBlocks);
            }
            break;
          }
          case "transcript_line": {
            const action = typeof data.action === "string" ? data.action : "update";
            const count = typeof data.count === "number" ? data.count : undefined;
            const boundFn = typeof data.bound_filename === "string" ? data.bound_filename : undefined;
            const hasUns = typeof data.has_unsaved === "boolean" ? data.has_unsaved : undefined;
            if (typeof data.pending_line === "string") {
              setPendingTranscriptLine(data.pending_line);
            }
            if (count !== undefined || boundFn !== undefined || hasUns !== undefined) {
              setSnapshot((prev) =>
                prev
                  ? {
                      ...prev,
                      transcript_count: count !== undefined ? count : prev.transcript_count,
                      bound_filename: boundFn !== undefined ? boundFn : prev.bound_filename,
                      has_unsaved: hasUns !== undefined ? hasUns : prev.has_unsaved,
                    }
                  : prev
              );
            }
            if (
              action !== "remap" &&
              typeof count === "number" &&
              typeof data.tail_offset === "number" &&
              Array.isArray(data.tail_lines)
            ) {
              const tailLines = (data.tail_lines as unknown[]).filter(
                (x): x is string => typeof x === "string"
              );
              setTranscriptDelta({
                seq: ++deltaSeqRef.current,
                action,
                count,
                tailOffset: data.tail_offset,
                tailLines,
              });
            } else {
              setTranscriptDelta(null);
              setTranscriptRev((r) => r + 1);
            }
            break;
          }
          case "speaker_update": {
            setSnapshot((prev) =>
              prev
                ? {
                    ...prev,
                    speakers: Array.isArray(data.speakers)
                      ? (data.speakers as SpeakerInfo[])
                      : prev.speakers,
                    saved_voiceprints: Array.isArray(data.saved_voiceprints)
                      ? (data.saved_voiceprints as string[])
                      : prev.saved_voiceprints,
                    saved_voiceprints_meta: Array.isArray(data.saved_voiceprints_meta)
                      ? (data.saved_voiceprints_meta as StateSnapshot["saved_voiceprints_meta"])
                      : prev.saved_voiceprints_meta,
                  }
                : prev
            );
            if (data.transcript_changed === true) {
              setTranscriptDelta(null);
              setTranscriptRev((r) => r + 1);
            }
            break;
          }
          case "status": {
            setSnapshot((prev) =>
              prev
                ? {
                    ...prev,
                    state: (data.state as StateSnapshot["state"]) || prev.state,
                    status: typeof data.detail === "string" ? data.detail : prev.status,
                    running: typeof data.running === "boolean" ? data.running : prev.running,
                    has_loaded_gpu_models:
                      typeof data.has_loaded_gpu_models === "boolean"
                        ? data.has_loaded_gpu_models
                        : prev.has_loaded_gpu_models,
                  }
                : prev
            );
            break;
          }
          case "config_updated": {
            if (data.config && typeof data.config === "object") {
              const cfg = data.config as OverlayConfig;
              setSnapshot((prev) =>
                prev
                  ? {
                      ...prev,
                      config: cfg,
                      logging_enabled: Boolean(cfg.transcript_logging_enabled),
                    }
                  : prev
              );
            }
            break;
          }
          case "analyzer_status": {
            const jid = typeof data.job_id === "number" ? data.job_id : null;
            if (jid !== null && anJobIdRef.current !== null && jid < anJobIdRef.current) {
              break;
            }
            if (jid !== null && anJobIdRef.current !== jid) {
              anJobIdRef.current = jid;
              resetAnChunks();
              setAnMarkdown("");
              setAnError("");
            }
            setAnRunning(true);
            if (typeof data.message === "string") setAnStatus(data.message);
            break;
          }
          case "analyzer_chunk": {
            const jid = typeof data.job_id === "number" ? data.job_id : null;
            if (jid !== null && anJobIdRef.current !== null && jid !== anJobIdRef.current) {
              break;
            }
            if (typeof data.token === "string" && data.token.length > 0) {
              anChunkBufRef.current += data.token;
              if (anChunkRafRef.current === null) {
                anChunkRafRef.current = window.requestAnimationFrame(() => {
                  anChunkRafRef.current = null;
                  const chunk = anChunkBufRef.current;
                  if (chunk) {
                    anChunkBufRef.current = "";
                    setAnMarkdown((prev) => prev + chunk);
                  }
                });
              }
            }
            break;
          }
          case "analyzer_done": {
            const jid = typeof data.job_id === "number" ? data.job_id : null;
            if (jid !== null && anJobIdRef.current !== null && jid !== anJobIdRef.current) {
              break;
            }
            setAnRunning(false);
            setAnStatus("Analysis complete");
            if (typeof data.markdown === "string") {
              resetAnChunks();
              setAnMarkdown(data.markdown);
            } else {
              flushAnChunks();
            }
            break;
          }
          case "analyzer_error": {
            const jid = typeof data.job_id === "number" ? data.job_id : null;
            if (jid !== null && anJobIdRef.current !== null && jid !== anJobIdRef.current) {
              break;
            }
            flushAnChunks();
            setAnRunning(false);
            const cancelled = Boolean(data.cancelled);
            setAnStatus(cancelled ? "Cancelled" : "Failed");
            setAnError(
              cancelled ? "" : typeof data.error === "string" ? data.error : "Analysis failed"
            );
            break;
          }
          case "recap_status": {
            const jid = typeof data.job_id === "number" ? data.job_id : null;
            const cur = recapJobIdRef.current;
            if (jid !== null && cur !== null && Math.sign(jid) === Math.sign(cur) && Math.abs(jid) < Math.abs(cur)) {
              break;
            }
            if (jid !== null && cur !== jid) {
              recapJobIdRef.current = jid;
              resetRecapChunks();
              setRecapMarkdown("");
              setRecapError("");
            }
            setRecapRunning(true);
            if (typeof data.message === "string") setRecapStatus(data.message);
            setRecapMeta((prev) => ({
              windowMin: typeof data.window_min === "number" ? data.window_min : prev.windowMin,
              span: typeof data.span === "string" ? data.span : prev.span,
              turnCount: typeof data.turn_count === "number" ? data.turn_count : prev.turnCount,
            }));
            break;
          }
          case "recap_chunk": {
            const jid = typeof data.job_id === "number" ? data.job_id : null;
            if (jid !== null && recapJobIdRef.current !== null && jid !== recapJobIdRef.current) {
              break;
            }
            if (typeof data.token === "string" && data.token.length > 0) {
              recapChunkBufRef.current += data.token;
              if (recapChunkRafRef.current === null) {
                recapChunkRafRef.current = window.requestAnimationFrame(() => {
                  recapChunkRafRef.current = null;
                  const chunk = recapChunkBufRef.current;
                  if (chunk) {
                    recapChunkBufRef.current = "";
                    setRecapMarkdown((prev) => prev + chunk);
                  }
                });
              }
            }
            break;
          }
          case "recap_done": {
            const jid = typeof data.job_id === "number" ? data.job_id : null;
            if (jid !== null && recapJobIdRef.current !== null && jid !== recapJobIdRef.current) {
              break;
            }
            setRecapRunning(false);
            setRecapStatus("Recap ready");
            if (typeof data.markdown === "string") {
              resetRecapChunks();
              setRecapMarkdown(data.markdown);
            } else {
              flushRecapChunks();
            }
            setRecapMeta((prev) => ({
              windowMin: typeof data.window_min === "number" ? data.window_min : prev.windowMin,
              span: typeof data.span === "string" ? data.span : prev.span,
              turnCount: typeof data.turn_count === "number" ? data.turn_count : prev.turnCount,
            }));
            break;
          }
          case "recap_error": {
            const jid = typeof data.job_id === "number" ? data.job_id : null;
            if (jid !== null && jid !== 0 && recapJobIdRef.current !== null && jid !== recapJobIdRef.current) {
              break;
            }
            flushRecapChunks();
            setRecapRunning(false);
            if (typeof data.window_min === "number") {
              const wm = data.window_min;
              setRecapMeta((prev) => ({ ...prev, windowMin: wm }));
            }
            const cancelled = Boolean(data.cancelled);
            setRecapStatus(cancelled ? "Recap cancelled" : "Unable to generate recap");
            setRecapError(
              cancelled ? "" : typeof data.error === "string" ? data.error : "Recap failed"
            );
            break;
          }
          case "keyword_alert": {
            const kws = Array.isArray(data.keywords)
              ? data.keywords.filter((x): x is string => typeof x === "string")
              : [];
            const line = typeof data.line === "string" ? data.line : "";
            if (kws.length > 0) {
              const shortLine = line.length > 110 ? `${line.slice(0, 107)}...` : line;
              notify(`Keyword match (${kws.join(", ")}): ${shortLine}`);
              maybeFireBrowserKeywordNotification(kws, line);
            }
            break;
          }
          default:
            break;
        }
      },
    });
    return dispose;
  }, [
    bridgeUrl,
    client,
    connMode,
    flushAnChunks,
    flushRecapChunks,
    notify,
    probeAndConnect,
    resetAnChunks,
    resetRecapChunks,
    token,
  ]);

  const handlePatchConfig = useCallback(
    async (patch: Partial<OverlayConfig>) => {
      try {
        const res = await client.patchConfig(patch);
        setSnapshot((prev) =>
          prev
            ? {
                ...prev,
                config: res.config,
                logging_enabled: Boolean(res.config.transcript_logging_enabled),
              }
            : prev
        );
      } catch (err) {
        const msg =
          err instanceof BridgeApiError && err.details?.length
            ? err.details.join("; ")
            : err instanceof Error
              ? err.message
              : "Config update failed";
        notify(msg);
      }
    },
    [client, notify]
  );

  const handleAction = useCallback(
    async (action: string, params: Record<string, unknown> = {}) => {
      try {
        const res = await client.runAction(action, params);
        if (action === "save_transcript" && typeof res.filename === "string") {
          const trFn =
            typeof res.translation_filename === "string" && res.translation_filename
              ? res.translation_filename
              : "";
          notify(
            trFn
              ? `Saved Original Master (${res.filename}) + Translation Doc (${trFn})`
              : `Saved transcript to ${res.filename}`
          );
          setSnapshot((prev) =>
            prev ? { ...prev, bound_filename: res.filename as string, has_unsaved: false } : prev
          );
        } else if (action === "save_replay_clip" && typeof res.wav_file === "string") {
          const dur = typeof res.duration_s === "number" ? `${res.duration_s.toFixed(1)}s` : "";
          const lns = typeof res.transcript_lines === "number" ? res.transcript_lines : 0;
          notify(`Saved ${dur} replay clip to ${res.wav_file} (${lns} transcript lines).`);
        } else if (action === "apply_look_preset" || action === "apply_model_preset") {
          if (res.config && typeof res.config === "object") {
            setSnapshot((prev) =>
              prev ? { ...prev, config: res.config as OverlayConfig } : prev
            );
          }
          notify(`Applied preset ${String(params.name || "")}`);
        } else if (action === "save_voiceprint") {
          notify(res.ok ? "Voiceprint saved." : "Could not save voiceprint yet (needs speech).");
        } else if (action === "merge_speakers") {
          notify(res.ok ? "Speakers merged." : "Could not merge selected speakers.");
        }
      } catch (err) {
        notify(err instanceof Error ? err.message : "Action failed");
      }
    },
    [client, notify]
  );

  const handleStartAnalyze = useCallback(
    async (params: Record<string, unknown>) => {
      resetAnChunks();
      setAnError("");
      setAnMarkdown("");
      setAnStatus("Starting analysis...");
      setAnRunning(true);
      try {
        const res = await client.runAction("analyze", params);
        if (typeof res.job_id === "number") {
          anJobIdRef.current = res.job_id;
        }
      } catch (err) {
        setAnRunning(false);
        setAnStatus("");
        setAnError(err instanceof Error ? err.message : "Failed to start analysis");
      }
    },
    [client, resetAnChunks]
  );

  const handleCancelAnalyze = useCallback(async () => {
    try {
      await client.runAction("cancel_analyze");
    } catch {
      // Ignore
    }
  }, [client]);

  const handleThemeSelect = (theme: UiTheme) => {
    setLocalTheme(theme);
    if (connMode === "connected") {
      void handlePatchConfig({ ui_theme: theme });
    }
  };

  const handlePairSubmit = (nextUrl: string, nextToken: string) => {
    const norm = saveBridgeUrl(nextUrl);
    saveStoredToken(norm, nextToken);
    if (norm === bridgeUrl && nextToken === token) {
      void probeAndConnect(norm, nextToken);
    } else {
      setBridgeUrl(norm);
      setToken(nextToken);
    }
  };

  const handleRetryProbe = useCallback(
    (nextUrl?: string, silent?: boolean) => {
      const target = nextUrl ? normalizeBridgeUrl(nextUrl) : bridgeUrl;
      if (target !== bridgeUrl) {
        setBridgeUrl(target);
      } else {
        void probeAndConnect(target, token, { silent });
      }
    },
    [bridgeUrl, probeAndConnect, token]
  );

  const handleDisconnect = useCallback(() => {
    saveStoredToken(bridgeUrl, "");
    setToken("");
    setSnapshot(null);
    setCaptions([]);
    setPendingTranscriptLine("");
    setTranscriptDelta(null);
    logViewCacheRef.current = null;
    setLogQuery("");
    setLogSpeakerFilterId("");
    setLogMatchesOnly(false);
    resetAnChunks();
    setAnRunning(false);
    setAnStatus("");
    setAnMarkdown("");
    setAnError("");
    anJobIdRef.current = null;
    resetRecapChunks();
    setRecapRunning(false);
    setRecapStatus("");
    setRecapMarkdown("");
    setRecapError("");
    recapJobIdRef.current = null;
    setConnMode("unpaired");
    notify("Disconnected from Rhythm-ASR.");
  }, [bridgeUrl, notify, resetAnChunks, resetRecapChunks]);

  const handlePatchConfigVoid = useCallback(
    (patch: Partial<OverlayConfig>) => {
      void handlePatchConfig(patch);
    },
    [handlePatchConfig]
  );

  const handleToggleLogging = useCallback(() => {
    void handleAction("toggle_logging");
  }, [handleAction]);

  const handleSaveTranscript = useCallback(
    (fn: string) => {
      void handleAction("save_transcript", { filename: fn });
    },
    [handleAction]
  );

  const handleClearTranscript = useCallback(() => {
    void handleAction("clear_transcript");
  }, [handleAction]);

  const handleOpenWizard = useCallback(() => {
    setShowWizard(true);
  }, []);

  const handleCloseWizard = useCallback(() => {
    markWizardDone();
    setShowWizard(false);
  }, []);

  const handleCopyObsUrl = useCallback(async () => {
    const url = buildObsBrowserSourceUrl(bridgeUrl, token);
    const ok = await copyTextToClipboard(url);
    if (ok) {
      notify("Copied OBS Browser Source URL (recommended size: 1200 x 240).");
    } else {
      notify("Could not access clipboard. Use Copy OBS URL from the Rhythm-ASR tray menu.");
    }
  }, [bridgeUrl, notify, token]);

  const handleStartRecap = useCallback(
    async (overrideMin?: number) => {
      const rawMin =
        typeof overrideMin === "number" && Number.isFinite(overrideMin)
          ? overrideMin
          : Number(snapshot?.config.recap_window_min) || 5;
      const winMin = Math.max(1, Math.min(30, Math.round(rawMin) || 5));
      resetRecapChunks();
      setRecapRunning(true);
      setRecapError("");
      setRecapMarkdown("");
      setRecapStatus(`Recapping last ${winMin} min...`);
      setRecapMeta({ windowMin: winMin, span: "", turnCount: 0 });
      try {
        const res = await client.runAction("catch_me_up", { window_min: winMin });
        if (typeof res.job_id === "number") {
          recapJobIdRef.current = res.job_id;
        }
        if (typeof res.span === "string" || typeof res.turn_count === "number") {
          setRecapMeta({
            windowMin: typeof res.window_min === "number" ? res.window_min : winMin,
            span: typeof res.span === "string" ? res.span : "",
            turnCount: typeof res.turn_count === "number" ? res.turn_count : 0,
          });
        }
      } catch (err) {
        setRecapRunning(false);
        const msg = err instanceof Error ? err.message : String(err);
        setRecapStatus("Unable to generate recap");
        setRecapError(msg);
      }
    },
    [client, resetRecapChunks, snapshot?.config.recap_window_min]
  );

  const handleRecapWindowSelect = useCallback(
    (nextMin: number) => {
      const clamped = Math.max(1, Math.min(30, Math.round(nextMin) || 5));
      void handlePatchConfig({ recap_window_min: clamped });
      if (!recapRunning) {
        void handleStartRecap(clamped);
      }
    },
    [handlePatchConfig, handleStartRecap, recapRunning]
  );

  const handleCancelRecap = useCallback(async () => {
    try {
      await client.runAction("cancel_recap");
    } catch {
      /* ignore cancel error */
    }
  }, [client]);

  const handleCopyRecap = useCallback(async () => {
    const text = recapMarkdown.trim();
    if (!text) return;
    const ok = await copyTextToClipboard(text);
    notify(ok ? "Copied Catch Me Up recap to clipboard." : "Could not access clipboard.");
  }, [notify, recapMarkdown]);

  const handleJumpToTimestamp = useCallback(
    (ts: string) => {
      logViewCacheRef.current = null;
      setLogSpeakerFilterId("");
      setLogMatchesOnly(false);
      setLogQuery(ts);
      navigateTab("transcript");
    },
    [navigateTab]
  );

  const handleOpenSpeakerInTab = useCallback(
    (speakerId: string, openMerge?: boolean) => {
      setSpeakerFocusReq(openMerge ? { mergeId: speakerId } : { focusId: speakerId });
      navigateTab("speakers");
    },
    [navigateTab]
  );

  const handleClearSpeakerFocus = useCallback(() => {
    setSpeakerFocusReq({});
  }, []);

  const isTranscriptFit = connMode === "connected" && Boolean(snapshot) && activeTab === "transcript";

  const captionView = useMemo(() => {
    const cfg = snapshot?.config;
    const rawFontSize = Math.max(12, Math.min(120, Number(cfg?.font_size) || 32));
    // Default desktop overlay font (32px) maps to 13px (matching --text-sm in the transcript box below)
    const fontSize = Math.max(12, Math.min(20, Math.round(13 + (rawFontSize - 32) * 0.25)));
    const lineHeight = Math.max(1.2, Math.min(2.2, Number(cfg?.line_spacing) || 1.45));
    const translateOn = Boolean(cfg?.dual_subtitles_enabled);
    const rawTrView = cfg?.translation_view;
    const translationView: TranslationView =
      rawTrView === "translation_only" ||
      rawTrView === "split_docs" ||
      rawTrView === "original" ||
      rawTrView === "per_turn"
        ? rawTrView
        : "per_turn";
    const minCapLines =
      translateOn && (translationView === "per_turn" || translationView === "split_docs") ? 2 : 1;
    const maxLines = Math.max(minCapLines, Math.min(12, Math.round(Number(cfg?.max_lines) || 3)));
    const boxWidth = Math.max(240, Math.min(5120, Math.round(Number(cfg?.width) || 960)));
    const textOpacity = Math.max(0.1, Math.min(1, (Number(cfg?.text_opacity) || 100) / 100));
    const align: "left" | "center" | "right" =
      cfg?.align === "center" || cfg?.align === "right" ? cfg.align : "left";
    const safeFont = (cfg?.font_family || "").replace(/["\\;{}\x00-\x1f\x7f]/g, "").trim();
    const fontFamily = safeFont ? `"${safeFont}", var(--font-sans)` : "var(--font-sans)";
    const reservedPx = Math.max(
      44,
      Math.round(maxLines * fontSize * lineHeight + Math.max(0, maxLines - 1) * 4 + 10)
    );
    const animateRollup = (cfg?.flow_mode || "rollup") === "rollup" && cfg?.animate_rollup !== false;
    const flowMode: "rollup" | "pop" = cfg?.flow_mode === "pop" ? "pop" : "rollup";
    const marginLeft = align === "left" ? "0" : "auto";
    const marginRight = align === "right" ? "0" : "auto";
    const marginInline = `0 ${marginRight} 0 ${marginLeft}`;
    const linesMargin = `${flowMode === "rollup" ? "auto" : "0"} ${marginRight} 0 ${marginLeft}`;
    const visibleLines = reflowPreviewCaptionLines(
      captions.slice(-maxLines),
      Boolean(cfg?.sentence_breaks)
    );
    const tgtCode = (cfg?.target_language || "en").toLowerCase();
    const tgtEntry = SUBTITLE_LANG_OPTIONS.find(([c]) => c === tgtCode);
    const targetLangLabel = tgtEntry
      ? `${tgtEntry[1]} (${tgtCode.toUpperCase()})`
      : tgtCode.toUpperCase();

    // Live-capture blocks mirroring the selected translation view mode:
    // per_turn | translation_only | split_docs | original (+ bottom LIVE spoken line)
    let stackedTurns: CaptionTurnBlock[] = [];
    let stackedTranslated: CaptionBlockLine[] = [];
    let stackedNative: CaptionBlockLine[] = [];
    let stackedLive: CaptionBlockLine | null = null;
    if (translateOn) {
      if (
        captionBlocks &&
        ((captionBlocks.turns && captionBlocks.turns.length > 0) ||
          captionBlocks.translated.length > 0 ||
          captionBlocks.native.length > 0 ||
          captionBlocks.live !== null)
      ) {
        stackedTurns = captionBlocks.turns || [];
        stackedTranslated = captionBlocks.translated;
        stackedNative = captionBlocks.native;
        stackedLive = captionBlocks.live;
      } else {
        stackedTranslated = reflowPreviewCaptionLines(
          captions.filter((c) => Boolean(c.is_translation)),
          false
        );
        stackedNative = reflowPreviewCaptionLines(
          captions.filter((c) => !c.is_translation),
          false
        );
        stackedTurns = stackedNative.map((nat, i) => ({
          speaker_id: nat.speaker_id,
          speaker_label: nat.speaker_label,
          speaker_prefix: nat.speaker_prefix,
          color: nat.color,
          speaker_color: nat.speaker_color,
          native: nat.text,
          translated: stackedTranslated[i]?.text || "",
        }));
      }
      if (!stackedLive && pendingTranscriptLine.trim()) {
        const stripped = pendingTranscriptLine.replace(/^\[\d{2}:\d{2}:\d{2}\]\s*/, "");
        const spMatch = /^([^:\[\]\r\n]{1,48}:\s*)(.*)$/.exec(stripped);
        stackedLive = {
          speaker_id: "",
          speaker_prefix: spMatch ? spMatch[1] : "",
          text: spMatch ? spMatch[2] : stripped,
          color: "",
        };
      }
    }

    return {
      fontSize,
      lineHeight,
      maxLines,
      boxWidth,
      textOpacity,
      align,
      fontFamily,
      reservedPx,
      animateRollup,
      marginInline,
      linesMargin,
      bold: cfg ? Boolean(cfg.bold) : false,
      italic: Boolean(cfg?.italic),
      uppercase: Boolean(cfg?.uppercase),
      showSpeaker: cfg ? Boolean(cfg.speaker_show_on_overlay) : true,
      useSpeakerColors: cfg ? Boolean(cfg.speaker_colors_enabled) : true,
      flowMode,
      translateOn,
      translationView,
      targetLangLabel,
      stackedTurns,
      stackedTranslated,
      stackedNative,
      stackedLive,
      visibleLines,
    };
  }, [captionBlocks, captions, pendingTranscriptLine, snapshot?.config]);

  useEffect(() => {
    const el = captionStageRef.current;
    if (el && captionView.flowMode === "rollup") {
      el.scrollTop = el.scrollHeight;
    }
    if (capTrBlockRef.current) {
      capTrBlockRef.current.scrollTop = capTrBlockRef.current.scrollHeight;
    }
    if (capNativeBlockRef.current) {
      capNativeBlockRef.current.scrollTop = capNativeBlockRef.current.scrollHeight;
    }
  }, [
    captionView.flowMode,
    captionView.stackedNative,
    captionView.stackedTranslated,
    captionView.stackedTurns,
    captionView.translationView,
    captionView.visibleLines,
  ]);

  const topbarStatus = useMemo(() => {
    if (!snapshot) {
      return { prefix: "", activeDeviceLabel: "", metaSuffix: "" };
    }
    const raw = snapshot.status || "";
    const liveMatch = /^Listening:\s+(.+?)\s+(\((?:GPU|CPU)\b[^)]*\))$/.exec(raw);
    if (liveMatch) {
      return {
        prefix: "Listening:",
        activeDeviceLabel: liveMatch[1].trim(),
        metaSuffix: liveMatch[2].trim(),
      };
    }
    if (raw.startsWith("Listening:")) {
      return {
        prefix: "Listening:",
        activeDeviceLabel: raw.slice("Listening:".length).trim(),
        metaSuffix: "",
      };
    }
    const trailingParen = /^(.+?)\s+(\([^()]+\))$/.exec(raw);
    if (trailingParen) {
      return {
        prefix: trailingParen[1].trim(),
        activeDeviceLabel: "",
        metaSuffix: trailingParen[2].trim(),
      };
    }
    return {
      prefix: raw || (snapshot.running ? "Listening:" : "Paused"),
      activeDeviceLabel: "",
      metaSuffix: "",
    };
  }, [snapshot?.running, snapshot?.status]);

  const snapDevices = snapshot?.devices;
  const snapCurDevice = snapshot?.config.device;
  const topbarDevices = useMemo(() => {
    if (!snapDevices) return [];
    const list = [...snapDevices];
    const cur = snapCurDevice || "";
    if (cur && !list.includes(cur)) {
      list.unshift(cur);
    }
    return list;
  }, [snapCurDevice, snapDevices]);

  const isHostedObsRoute =
    isHostedOrigin && !obsRouteDismissed && /^\/obs\/?$/i.test(window.location.pathname || "");

  return (
    <div className={isTranscriptFit && !isHostedObsRoute ? "app-shell app-shell-fit" : "app-shell"}>
      <div className="top-chrome">
        <header className="topbar">
          <div className="brand-group">
            <BrandMark />
            <p className="brand-title">Rhythm-ASR</p>
            {isHostedOrigin && connMode === "connected" ? (
              <span
                className="paired-pc-badge"
                title={`Controlling Rhythm-ASR running locally on ${bridgeUrl}`}
              >
                Paired PC
              </span>
            ) : null}
          </div>

          {connMode === "connected" && snapshot ? (
            <div className="status-inline">
              <span
                className="status-dot"
                data-state={wsReconnecting ? "loading" : snapshot.state}
                aria-hidden="true"
              />
              {wsReconnecting ? (
                <span className="status-text">Reconnecting to Rhythm-ASR...</span>
              ) : (
                <>
                  <label
                    className="status-label"
                    htmlFor="topbar-audio-device"
                    title={snapshot.status}
                  >
                    {topbarStatus.prefix}
                  </label>
                  <select
                    id="topbar-audio-device"
                    className="topbar-device-select"
                    aria-label="Active audio output loopback source"
                    title="Switch WASAPI audio output source"
                    value={snapshot.config.device}
                    onChange={(e) => void handlePatchConfig({ device: e.target.value })}
                  >
                    <option value="">
                      {topbarStatus.activeDeviceLabel && !snapshot.config.device
                        ? `Default: ${topbarStatus.activeDeviceLabel}`
                        : "Windows Default Output"}
                    </option>
                    {topbarDevices.map((d) => (
                      <option key={d} value={d}>
                        {d}
                      </option>
                    ))}
                  </select>
                  {topbarStatus.metaSuffix ? (
                    <span className="status-meta" title={topbarStatus.metaSuffix}>
                      {topbarStatus.metaSuffix}
                    </span>
                  ) : null}
                </>
              )}
            </div>
          ) : null}

          <div className="topbar-controls">
            <div className="segmented" role="group" aria-label="Color theme">
              {(["Dark", "OLED", "Light"] as UiTheme[]).map((th) => (
                <button
                  key={th}
                  type="button"
                  aria-pressed={currentTheme === th}
                  onClick={() => handleThemeSelect(th)}
                >
                  {th}
                </button>
              ))}
            </div>

            {connMode === "connected" && snapshot ? (
              <button
                className={snapshot.running ? "btn btn-primary" : "btn"}
                type="button"
                onClick={() => void handleAction("toggle_live")}
              >
                {snapshot.running ? <IconPause /> : <IconPlay />}
                {snapshot.running ? "Pause" : "Start"}
              </button>
            ) : null}
          </div>
        </header>

        {connMode === "connected" && snapshot && !isHostedObsRoute ? (
          <nav className="workspace-nav" aria-label="Workspace views">
            <div className="workspace-tabs" role="tablist">
              {(
                [
                  ["transcript", "Transcript"],
                  ["speakers", `Speakers (${snapshot.speakers.length})`],
                  ["analyzer", "Analyzer"],
                  ["settings", "Settings"],
                ] as [WorkspaceTab, string][]
              ).map(([tabId, label]) => (
                <button
                  key={tabId}
                  id={`tab-${tabId}`}
                  type="button"
                  role="tab"
                  aria-selected={activeTab === tabId}
                  aria-controls={`panel-${tabId}`}
                  onClick={() => navigateTab(tabId)}
                >
                  {label}
                </button>
              ))}
            </div>
            <div className="workspace-quick-actions">
              <button
                className="btn"
                type="button"
                disabled={!snapshot.config.replay_buffer_enabled}
                title={
                  snapshot.config.replay_buffer_enabled
                    ? `Save last ${Number(snapshot.config.replay_buffer_seconds) || 60}s audio + transcript clip (Ctrl+Alt+K)`
                    : "Enable ShadowPlay RAM replay buffer in Settings first (Ctrl+Alt+K)"
                }
                onClick={() =>
                  void handleAction("save_replay_clip", {
                    seconds: Number(snapshot.config.replay_buffer_seconds) || 60,
                  })
                }
              >
                Save {Number(snapshot.config.replay_buffer_seconds) || 60}s clip
              </button>
              <button
                className="btn"
                type="button"
                disabled={recapRunning}
                title={`3-bullet live recap of the last ${Math.max(
                  1,
                  Math.min(30, Number(snapshot.config.recap_window_min) || 5)
                )} min without pausing (Ctrl+Alt+R)`}
                onClick={() => void handleStartRecap()}
              >
                {recapRunning
                  ? "Recapping..."
                  : `Catch Me Up (${Math.max(
                      1,
                      Math.min(30, Number(snapshot.config.recap_window_min) || 5)
                    )}m)`}
              </button>
            </div>
          </nav>
        ) : null}
      </div>

      {isHostedObsRoute ? (
        <main className="landing-wrap">
          <h1 className="landing-title">OBS Browser Source runs locally</h1>
          <p className="landing-copy">
            The transparent OBS Browser Source overlay is served directly by Rhythm-ASR on your PC
            at <code>{bridgeUrl}/obs</code> (recommended size: 1200 x 240) so OBS never depends on
            the internet.
          </p>
          <div className="landing-primary-row">
            {token ? (
              <button
                className="btn btn-primary btn-lg"
                type="button"
                onClick={() => void handleCopyObsUrl()}
              >
                Copy Local OBS URL
              </button>
            ) : null}
            <button
              className="btn btn-lg"
              type="button"
              onClick={() => {
                setObsRouteDismissed(true);
                try {
                  window.history.replaceState(null, "", "/");
                } catch {
                  // Ignore
                }
              }}
            >
              Open Dashboard
            </button>
          </div>
        </main>
      ) : connMode !== "connected" || !snapshot ? (
        <LandingPairView
          mode={connMode === "connected" ? "probing" : connMode}
          isHostedOrigin={isHostedOrigin}
          bridgeUrl={bridgeUrl}
          health={health}
          errorMsg={connError}
          onRetryProbe={handleRetryProbe}
          onPairSubmit={handlePairSubmit}
        />
      ) : (
        <main className={isTranscriptFit ? "workspace-main workspace-main-fit" : "workspace-main"}>
          {activeTab === "transcript" ? (
          <div
            className="live-monitor-row live-monitor-split"
            data-recap-empty={recapMarkdown || recapRunning || recapError ? "false" : "true"}
          >
            <section className="caption-strip" aria-label="Live captions monitor">
              <div className="caption-strip-head">
                <span className="caption-strip-meta">
                  {snapshot.config.device || "Windows Default Output"} |{" "}
                  {snapshot.config.model_preset}
                </span>
                <div className="caption-actions">
                  <div className="caption-translate-group">
                    <button
                      className={snapshot.config.dual_subtitles_enabled ? "btn btn-primary" : "btn"}
                      type="button"
                      aria-pressed={Boolean(snapshot.config.dual_subtitles_enabled)}
                      title="Toggle live translation (translates all incoming languages into your chosen target language)"
                      onClick={() => {
                        const nextOn = !snapshot.config.dual_subtitles_enabled;
                        const tgtCode = (snapshot.config.target_language || "en").toUpperCase();
                        void handlePatchConfig({ dual_subtitles_enabled: nextOn });
                        if (nextOn) {
                          notify(`Live translation ON -> ${tgtCode}`);
                        }
                      }}
                    >
                      {snapshot.config.dual_subtitles_enabled ? "Translate: ON" : "Translate"}
                    </button>
                    <select
                      id="caption-target-lang"
                      name="caption-target-lang"
                      className="select caption-lang-select"
                      aria-label="Live translation target language"
                      title="Select target language for live translation"
                      value={snapshot.config.target_language || "en"}
                      onChange={(e) => {
                        const nextLang = e.target.value;
                        void handlePatchConfig({ target_language: nextLang });
                        if (snapshot.config.dual_subtitles_enabled) {
                          notify(`Live translation target -> ${nextLang.toUpperCase()}`);
                        }
                      }}
                    >
                      {SUBTITLE_LANG_OPTIONS.map(([code, name]) => (
                        <option key={code} value={code}>
                          {name} ({code.toUpperCase()})
                        </option>
                      ))}
                    </select>
                  </div>
                  <button
                    className="btn caption-desktop-btn"
                    type="button"
                    onClick={() => void handleAction("locate_box")}
                  >
                    Locate
                  </button>
                  <button
                    className="btn caption-desktop-btn"
                    type="button"
                    onClick={() => void handleAction("test_caption")}
                  >
                    Test
                  </button>
                  <button
                    className="btn caption-desktop-btn"
                    type="button"
                    onClick={() => void handleAction("toggle_lock")}
                  >
                    <IconLock locked={snapshot.config.locked} />
                    {snapshot.config.locked ? "Locked" : "Unlocked"}
                  </button>
                  <button
                    className="btn caption-desktop-btn"
                    type="button"
                    onClick={() => void handleAction("snap_bottom_center")}
                  >
                    Snap
                  </button>
                  {!snapshot.running && snapshot.has_loaded_gpu_models ? (
                    <button
                      className="btn btn-danger"
                      type="button"
                      onClick={() => void handleAction("unload_gpu")}
                    >
                      Unload GPU
                    </button>
                  ) : null}
                </div>
              </div>

              {captionView.translateOn ? (
                <div
                  className="caption-stage-stacked"
                  data-tr-view={captionView.translationView}
                  aria-live="polite"
                  style={{
                    "--caption-fs": `${captionView.fontSize}px`,
                    lineHeight: captionView.lineHeight,
                    opacity: captionView.textOpacity,
                  } as React.CSSProperties}
                >
                  {captionView.translationView === "split_docs" ? (
                    <>
                      <div className="caption-stack-section caption-stack-tr">
                        <div className="caption-stack-head">
                          <span>Translated · {captionView.targetLangLabel}</span>
                        </div>
                        <div ref={capTrBlockRef} className="caption-stack-body">
                          {captionView.stackedTranslated.length > 0 ? (
                            captionView.stackedTranslated.map((ln, idx) => {
                              const validHex = /^#[0-9a-fA-F]{6}$/.test(ln.color || "");
                              const spColor = captionView.useSpeakerColors
                                ? validHex && currentTheme !== "Light"
                                  ? ln.color
                                  : "var(--on-primary-container)"
                                : undefined;
                              return (
                                <p
                                  key={`tr-${idx}`}
                                  className={
                                    ln.is_passthrough
                                      ? "caption-stack-line"
                                      : "caption-stack-line caption-stack-line-tr"
                                  }
                                >
                                  {captionView.showSpeaker && ln.speaker_prefix ? (
                                    <span style={spColor ? { color: spColor } : undefined}>
                                      {ln.speaker_prefix}
                                    </span>
                                  ) : null}
                                  <span>{ln.text}</span>
                                </p>
                              );
                            })
                          ) : (
                            <p className="caption-stack-empty">
                              Translated lines will appear here as sentences finish...
                            </p>
                          )}
                        </div>
                      </div>

                      <div className="caption-stack-section caption-stack-native">
                        <div className="caption-stack-head">
                          <span>Original Master</span>
                        </div>
                        <div ref={capNativeBlockRef} className="caption-stack-body">
                          {captionView.stackedNative.length > 0 ? (
                            captionView.stackedNative.map((ln, idx) => {
                              const validHex = /^#[0-9a-fA-F]{6}$/.test(ln.color || "");
                              const spColor = captionView.useSpeakerColors
                                ? validHex && currentTheme !== "Light"
                                  ? ln.color
                                  : "var(--on-primary-container)"
                                : undefined;
                              return (
                                <p key={`nat-${idx}`} className="caption-stack-line">
                                  {captionView.showSpeaker && ln.speaker_prefix ? (
                                    <span style={spColor ? { color: spColor } : undefined}>
                                      {ln.speaker_prefix}
                                    </span>
                                  ) : null}
                                  <span>{ln.text}</span>
                                </p>
                              );
                            })
                          ) : (
                            <p className="caption-stack-empty">
                              Original spoken backlog appears here as sentences finish...
                            </p>
                          )}
                        </div>
                      </div>
                    </>
                  ) : captionView.translationView === "translation_only" ? (
                    <div className="caption-stack-section caption-stack-tr">
                      <div className="caption-stack-head">
                        <span>Translation Only · {captionView.targetLangLabel}</span>
                      </div>
                      <div ref={capTrBlockRef} className="caption-stack-body caption-stack-body-tall">
                        {captionView.stackedTranslated.length > 0 ? (
                          captionView.stackedTranslated.map((ln, idx) => {
                            const validHex = /^#[0-9a-fA-F]{6}$/.test(ln.color || "");
                            const spColor = captionView.useSpeakerColors
                              ? validHex && currentTheme !== "Light"
                                ? ln.color
                                : "var(--on-primary-container)"
                              : undefined;
                            return (
                              <p
                                key={`to-${idx}`}
                                className={
                                  ln.is_passthrough
                                    ? "caption-stack-line"
                                    : "caption-stack-line caption-stack-line-tr"
                                }
                              >
                                {captionView.showSpeaker && ln.speaker_prefix ? (
                                  <span style={spColor ? { color: spColor } : undefined}>
                                    {ln.speaker_prefix}
                                  </span>
                                ) : null}
                                <span>{ln.text}</span>
                              </p>
                            );
                          })
                        ) : (
                          <p className="caption-stack-empty">
                            Translated lines will appear here as sentences finish...
                          </p>
                        )}
                      </div>
                    </div>
                  ) : captionView.translationView === "original" ? (
                    <div className="caption-stack-section caption-stack-native">
                      <div className="caption-stack-head">
                        <span>Original Master</span>
                      </div>
                      <div ref={capNativeBlockRef} className="caption-stack-body caption-stack-body-tall">
                        {captionView.stackedNative.length > 0 ? (
                          captionView.stackedNative.map((ln, idx) => {
                            const validHex = /^#[0-9a-fA-F]{6}$/.test(ln.color || "");
                            const spColor = captionView.useSpeakerColors
                              ? validHex && currentTheme !== "Light"
                                ? ln.color
                                : "var(--on-primary-container)"
                              : undefined;
                            return (
                              <p key={`orig-${idx}`} className="caption-stack-line">
                                {captionView.showSpeaker && ln.speaker_prefix ? (
                                  <span style={spColor ? { color: spColor } : undefined}>
                                    {ln.speaker_prefix}
                                  </span>
                                ) : null}
                                <span>{ln.text}</span>
                              </p>
                            );
                          })
                        ) : (
                          <p className="caption-stack-empty">
                            Original spoken backlog appears here as sentences finish...
                          </p>
                        )}
                      </div>
                    </div>
                  ) : (
                    <div className="caption-stack-section caption-stack-per-turn">
                      <div className="caption-stack-head">
                        <span>Per-Turn · Original + {captionView.targetLangLabel}</span>
                      </div>
                      <div ref={capNativeBlockRef} className="caption-stack-body caption-stack-body-tall">
                        {captionView.stackedTurns.length > 0 ? (
                          captionView.stackedTurns.map((turn, idx) => {
                            const validHex = /^#[0-9a-fA-F]{6}$/.test(turn.color || "");
                            const spColor = captionView.useSpeakerColors
                              ? validHex && currentTheme !== "Light"
                                ? turn.color
                                : "var(--on-primary-container)"
                              : undefined;
                            return (
                              <div key={`pt-${idx}`} className="caption-turn-pair">
                                {turn.native ? (
                                  <p className="caption-stack-line">
                                    {captionView.showSpeaker && turn.speaker_prefix ? (
                                      <span style={spColor ? { color: spColor } : undefined}>
                                        {turn.speaker_prefix}
                                      </span>
                                    ) : null}
                                    <span>{turn.native}</span>
                                  </p>
                                ) : null}
                                {turn.translated ? (
                                  <p className="caption-stack-line caption-stack-line-tr">
                                    <span>{turn.translated}</span>
                                  </p>
                                ) : null}
                              </div>
                            );
                          })
                        ) : (
                          <p className="caption-stack-empty">
                            Original and translated turn pairs will appear here as sentences finish...
                          </p>
                        )}
                      </div>
                    </div>
                  )}

                  <div className="caption-stack-live" aria-label="Live spoken caption line">
                    <span className="caption-stack-live-text">
                      {captionView.stackedLive ? (
                        <>
                          {captionView.showSpeaker && captionView.stackedLive.speaker_prefix ? (
                            <span
                              style={
                                captionView.useSpeakerColors
                                  ? /^#[0-9a-fA-F]{6}$/.test(captionView.stackedLive.color || "") &&
                                    currentTheme !== "Light"
                                    ? { color: captionView.stackedLive.color }
                                    : { color: "var(--on-primary-container)" }
                                  : undefined
                              }
                            >
                              {captionView.stackedLive.speaker_prefix}
                            </span>
                          ) : null}
                          <span>{captionView.stackedLive.text}</span>
                        </>
                      ) : (
                        <span className="caption-stack-empty">
                          {snapshot.running
                            ? "Listening for live speech..."
                            : "Captions paused. Click Start or press Ctrl+Alt+S."}
                        </span>
                      )}
                    </span>
                    <span className="log-live-badge">LIVE</span>
                  </div>
                </div>
              ) : (
                <div
                  ref={captionStageRef}
                  className="caption-stage"
                  data-flow={captionView.flowMode}
                  style={{ "--caption-stage-h": `${captionView.reservedPx}px` } as React.CSSProperties}
                >
                  {captionView.visibleLines.length > 0 ? (
                    <div
                      className="caption-lines"
                      aria-live="polite"
                      style={{
                        maxWidth: `${captionView.boxWidth}px`,
                        margin: captionView.linesMargin,
                        textAlign: captionView.align,
                        fontFamily: "var(--font-mono)",
                        "--caption-fs": `${captionView.fontSize}px`,
                        lineHeight: captionView.lineHeight,
                        fontWeight: captionView.bold ? 600 : 400,
                        fontStyle: captionView.italic ? "italic" : "normal",
                        textTransform: captionView.uppercase ? "uppercase" : "none",
                        opacity: captionView.textOpacity,
                      } as React.CSSProperties}
                    >
                      {captionView.visibleLines.map((ln, idx) => {
                        const validHex = /^#[0-9a-fA-F]{6}$/.test(ln.color || "");
                        const spColor = captionView.useSpeakerColors
                          ? validHex && currentTheme !== "Light"
                            ? ln.color
                            : "var(--on-primary-container)"
                          : undefined;
                        return (
                          <p
                            key={idx}
                            data-translation={ln.is_translation ? "true" : "false"}
                            className={
                              captionView.animateRollup
                                ? "caption-line caption-line-rollup"
                                : "caption-line"
                            }
                          >
                            {!ln.is_translation && captionView.showSpeaker && ln.speaker_prefix ? (
                              <span style={spColor ? { color: spColor } : undefined}>
                                {ln.speaker_prefix}
                              </span>
                            ) : null}
                            <span>{ln.text}</span>
                          </p>
                        );
                      })}
                    </div>
                  ) : (
                    <p
                      className="caption-empty"
                      style={{
                        maxWidth: `${captionView.boxWidth}px`,
                        margin: captionView.marginInline,
                        textAlign: captionView.align,
                      }}
                    >
                      {snapshot.running
                        ? "Listening for speech..."
                        : "Captions paused. Click Start or press Ctrl+Alt+S."}
                    </p>
                  )}
                </div>
              )}
            </section>

            {(() => {
              const activeMin = Math.max(
                1,
                Math.min(30, Number(snapshot.config.recap_window_min) || 5)
              );
              const minOpts: number[] = [...RECAP_PRESET_MINUTES];
              if (!minOpts.includes(activeMin)) {
                minOpts.push(activeMin);
                minOpts.sort((a, b) => a - b);
              }
              return (
                <section
                  className="recap-drawer"
                  data-empty={recapMarkdown || recapRunning || recapError ? "false" : "true"}
                  aria-label="Catch Me Up live recap"
                  aria-live="polite"
                >
                  <div className="recap-drawer-head">
                    <div className="recap-drawer-title-wrap">
                      <strong className="recap-drawer-title">
                        Catch Me Up (last {activeMin} min)
                      </strong>
                      <span className="recap-drawer-meta">
                        {recapMeta.span ? `[${recapMeta.span}] | ` : ""}
                        {recapStatus || (recapRunning ? "Streaming..." : "Ready")}
                      </span>
                    </div>
                    <div className="recap-drawer-actions">
                      <select
                        id="recap-window-select"
                        className="select recap-window-select tabular"
                        aria-label="Catch Me Up recap duration"
                        disabled={recapRunning}
                        value={activeMin}
                        onChange={(e) => handleRecapWindowSelect(Number(e.target.value))}
                      >
                        {minOpts.map((m) => (
                          <option key={m} value={m}>
                            {m} min
                          </option>
                        ))}
                      </select>
                      <button
                        className="btn btn-primary"
                        type="button"
                        disabled={!recapMarkdown.trim()}
                        onClick={() => void handleCopyRecap()}
                      >
                        Copy
                      </button>
                      {recapRunning ? (
                        <button
                          className="btn"
                          type="button"
                          onClick={() => void handleCancelRecap()}
                        >
                          Cancel
                        </button>
                      ) : (
                        <button
                          className="btn"
                          type="button"
                          onClick={() => void handleStartRecap()}
                        >
                          Refresh
                        </button>
                      )}
                    </div>
                  </div>
                  {recapError ? (
                    <p className="recap-drawer-error">{recapError}</p>
                  ) : recapMarkdown ? (
                    <div className="recap-drawer-body">
                      <MarkdownView
                        markdown={recapMarkdown}
                        onJumpTimestamp={handleJumpToTimestamp}
                      />
                    </div>
                  ) : (
                    <p className="recap-drawer-meta recap-empty-hint" style={{ margin: "6px 0 0" }}>
                      {recapRunning
                        ? "Streaming 3-bullet recap without pausing live captions..."
                        : "Click Refresh or press Ctrl+Alt+R for a 3-bullet recap without pausing live captions."}
                    </p>
                  )}
                </section>
              );
            })()}
          </div>
          ) : null}

          {activeTab === "transcript" ? (
            <div
              id="panel-transcript"
              className="tabpanel-fit"
              role="tabpanel"
              aria-labelledby="tab-transcript"
            >
              <VirtualLog
                client={client}
                theme={currentTheme}
                transcriptCount={snapshot.transcript_count}
                transcriptRev={transcriptRev}
                lastDelta={transcriptDelta}
                pendingLine={pendingTranscriptLine}
                translateEnabled={Boolean(snapshot.config.dual_subtitles_enabled)}
                dualLogTranslations={Boolean(snapshot.config.dual_log_translations)}
                targetLang={snapshot.config.target_language || "en"}
                translationView={captionView.translationView}
                onTranslationViewChange={(nextView) => {
                  void handlePatchConfig({ translation_view: nextView });
                }}
                loggingEnabled={snapshot.logging_enabled}
                keywordWatchEnabled={Boolean(snapshot.config.keyword_watch_enabled)}
                keywordWatchTerms={snapshot.config.keyword_watch_terms || ""}
                boundFilename={snapshot.bound_filename}
                hasUnsaved={snapshot.has_unsaved}
                speakers={snapshot.speakers}
                query={logQuery}
                onQueryChange={setLogQuery}
                speakerFilterId={logSpeakerFilterId}
                onSpeakerFilterIdChange={setLogSpeakerFilterId}
                matchesOnly={logMatchesOnly}
                onMatchesOnlyChange={setLogMatchesOnly}
                viewCacheRef={logViewCacheRef}
                onOpenSpeakerInTab={handleOpenSpeakerInTab}
                onToggleLogging={handleToggleLogging}
                onSaveTranscript={handleSaveTranscript}
                onClearTranscript={handleClearTranscript}
                onAction={handleAction}
                onNotify={notify}
              />
            </div>
          ) : null}

          {activeTab === "speakers" ? (
            <div id="panel-speakers" role="tabpanel" aria-labelledby="tab-speakers">
              <React.Suspense
                fallback={
                  <div className="panel" style={{ color: "var(--text-muted)" }}>
                    Loading speakers...
                  </div>
                }
              >
                <LazySpeakersTab
                  speakers={snapshot.speakers}
                  savedVoiceprints={snapshot.saved_voiceprints}
                  savedVoiceprintsMeta={snapshot.saved_voiceprints_meta}
                  config={snapshot.config}
                  focusSpeakerId={speakerFocusReq.focusId}
                  openMergeSpeakerId={speakerFocusReq.mergeId}
                  onClearSpeakerFocus={handleClearSpeakerFocus}
                  onAction={handleAction}
                  onPatchConfig={handlePatchConfigVoid}
                />
              </React.Suspense>
            </div>
          ) : null}

          {activeTab === "analyzer" ? (
            <div id="panel-analyzer" role="tabpanel" aria-labelledby="tab-analyzer">
              <React.Suspense
                fallback={
                  <div className="panel" style={{ color: "var(--text-muted)" }}>
                    Loading analyzer...
                  </div>
                }
              >
                <LazyAnalyzerTab
                  client={client}
                  config={snapshot.config}
                  modulesMeta={snapshot.analysis_modules || []}
                  speakers={snapshot.speakers}
                  transcriptCount={snapshot.transcript_count}
                  running={anRunning}
                  statusText={anStatus}
                  markdown={anMarkdown}
                  errorText={anError}
                  speakerFocusId={anSpeakerFocusId}
                  onSpeakerFocusIdChange={setAnSpeakerFocusId}
                  isolateSpeaker={anIsolateSpeaker}
                  onIsolateSpeakerChange={setAnIsolateSpeaker}
                  customPrompt={anCustomPrompt}
                  onCustomPromptChange={setAnCustomPrompt}
                  onPatchConfig={handlePatchConfigVoid}
                  onStartAnalyze={handleStartAnalyze}
                  onCancelAnalyze={handleCancelAnalyze}
                  onJumpToTimestamp={handleJumpToTimestamp}
                  onNotify={notify}
                />
              </React.Suspense>
            </div>
          ) : null}

          {activeTab === "settings" ? (
            <div id="panel-settings" role="tabpanel" aria-labelledby="tab-settings">
              <React.Suspense
                fallback={
                  <div className="panel" style={{ color: "var(--text-muted)" }}>
                    Loading settings...
                  </div>
                }
              >
                <LazySettingsTab
                  config={snapshot.config}
                  lookPresets={snapshot.look_presets || []}
                  modelPresets={snapshot.model_presets || []}
                  devices={topbarDevices}
                  activeDeviceLabel={topbarStatus.activeDeviceLabel}
                  vocabPacks={snapshot.vocab_packs || []}
                  bridgeUrl={bridgeUrl}
                  onPatchConfig={handlePatchConfigVoid}
                  onAction={handleAction}
                  onCopyObsUrl={handleCopyObsUrl}
                  onOpenWizard={handleOpenWizard}
                  onDisconnect={handleDisconnect}
                />
              </React.Suspense>
            </div>
          ) : null}

          {showWizard ? (
            <React.Suspense fallback={null}>
              <LazySetupWizard
                client={client}
                config={snapshot.config}
                devices={topbarDevices}
                modelPresets={snapshot.model_presets || []}
                onPatchConfig={handlePatchConfigVoid}
                onAction={handleAction}
                onClose={handleCloseWizard}
              />
            </React.Suspense>
          ) : null}
        </main>
      )}

      {toast ? (
        <div className="toast" role="status" aria-live="polite">
          {toast}
        </div>
      ) : null}
    </div>
  );
}
