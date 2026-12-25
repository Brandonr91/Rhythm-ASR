import type {
  HealthResponse,
  OllamaModelsResponse,
  OverlayConfig,
  PairPollResponse,
  PairRequestResponse,
  StateSnapshot,
  TranscriptPage,
  WsEnvelope,
} from "../types";

const STORAGE_BRIDGE_URL = "rhythm_asr_bridge_url_v1";
const STORAGE_TOKEN_PREFIX = "rhythm_asr_token_v1::";
const STORAGE_WIZARD_DONE = "rhythm_asr_wizard_done_v1";

export function isLocalLoopbackHost(hostname: string): boolean {
  const h = hostname.toLowerCase();
  return h === "127.0.0.1" || h === "localhost" || h === "::1" || h === "[::1]";
}

export function normalizeBridgeUrl(raw: string): string {
  const trimmed = raw.trim().replace(/\/+$/, "");
  if (!trimmed) return "http://127.0.0.1:8765";
  try {
    const u = new URL(trimmed);
    if (u.protocol !== "http:" && u.protocol !== "https:") {
      return "http://127.0.0.1:8765";
    }
    return `${u.protocol}//${u.host}`;
  } catch {
    return "http://127.0.0.1:8765";
  }
}

function safeStorageGet(key: string): string | null {
  try {
    return window.localStorage.getItem(key);
  } catch {
    return null;
  }
}

function safeStorageSet(key: string, value: string): void {
  try {
    window.localStorage.setItem(key, value);
  } catch {
    // Ignore storage quota / sandboxed CEF errors
  }
}

function safeStorageRemove(key: string): void {
  try {
    window.localStorage.removeItem(key);
  } catch {
    // Ignore sandboxed CEF errors
  }
}

export function getDefaultBridgeUrl(): string {
  // When served directly by the local Python bridge (any loopback port in production build),
  // prefer the live loopback origin over any stale localStorage port.
  if (isLocalLoopbackHost(window.location.hostname) && !import.meta.env.DEV) {
    return window.location.origin;
  }
  const saved = safeStorageGet(STORAGE_BRIDGE_URL);
  if (saved) return normalizeBridgeUrl(saved);
  return "http://127.0.0.1:8765";
}

export function saveBridgeUrl(url: string): string {
  const norm = normalizeBridgeUrl(url);
  safeStorageSet(STORAGE_BRIDGE_URL, norm);
  return norm;
}

export function getStoredToken(bridgeUrl: string): string {
  const key = STORAGE_TOKEN_PREFIX + normalizeBridgeUrl(bridgeUrl);
  return (safeStorageGet(key) || "").trim();
}

export function saveStoredToken(bridgeUrl: string, token: string): void {
  const key = STORAGE_TOKEN_PREFIX + normalizeBridgeUrl(bridgeUrl);
  const clean = token.trim();
  if (clean) {
    safeStorageSet(key, clean);
  } else {
    safeStorageRemove(key);
  }
}

export function isWizardDone(): boolean {
  return safeStorageGet(STORAGE_WIZARD_DONE) === "1";
}

export function markWizardDone(): void {
  safeStorageSet(STORAGE_WIZARD_DONE, "1");
}

export function buildObsBrowserSourceUrl(bridgeUrl: string, token: string): string {
  const norm = normalizeBridgeUrl(bridgeUrl);
  const cleanTok = token.trim();
  if (!cleanTok) return `${norm}/obs`;
  return `${norm}/obs#token=${encodeURIComponent(cleanTok)}`;
}

export async function copyTextToClipboard(text: string): Promise<boolean> {
  if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      // Fall through to execCommand fallback
    }
  }
  try {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "true");
    ta.style.position = "fixed";
    ta.style.top = "-9999px";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand("copy");
    document.body.removeChild(ta);
    return ok;
  } catch {
    return false;
  }
}

let _initialPairCache: { token: string; bridgeUrl?: string; isRemoteBridge?: boolean } | null | undefined;

/**
 * Consume initial #pair=<token>&bridge=<url> hash exactly once outside React render
 * so <React.StrictMode> double-invocation never drops the pairing token.
 */
export function getInitialUrlPairHash(): { token: string; bridgeUrl?: string; isRemoteBridge?: boolean } | null {
  if (_initialPairCache === undefined) {
    _initialPairCache = consumeUrlPairHash();
  }
  return _initialPairCache;
}

/**
 * Extract 1-click pairing token from URL hash fragment (#pair=<token>&bridge=<url>).
 * Hash fragments are never transmitted over HTTP; strip immediately via replaceState.
 */
export function consumeUrlPairHash(): { token: string; bridgeUrl?: string; isRemoteBridge?: boolean } | null {
  const hash = window.location.hash || "";
  if (!hash.includes("pair=")) return null;
  const params = new URLSearchParams(hash.replace(/^#/, ""));
  const token = (params.get("pair") || "").trim();
  const bridgeRaw = (params.get("bridge") || "").trim();
  window.history.replaceState(null, "", window.location.pathname + window.location.search);
  if (!token) return null;
  if (!bridgeRaw) {
    return { token, bridgeUrl: undefined, isRemoteBridge: false };
  }
  const norm = normalizeBridgeUrl(bridgeRaw);
  let isRemote = false;
  try {
    isRemote = !isLocalLoopbackHost(new URL(norm).hostname);
  } catch {
    isRemote = true;
  }
  return {
    token,
    bridgeUrl: norm,
    isRemoteBridge: isRemote,
  };
}

export class BridgeApiError extends Error {
  readonly status: number;
  readonly details?: string[];

  constructor(status: number, message: string, details?: string[]) {
    super(message);
    this.status = status;
    this.details = details;
  }
}

interface LocalNetworkRequestInit extends RequestInit {
  targetAddressSpace?: "loopback" | "local" | "public";
}

function isCrossOriginLoopbackTarget(baseUrl: string): boolean {
  try {
    const target = new URL(baseUrl);
    if (!isLocalLoopbackHost(target.hostname)) return false;
    return target.origin !== window.location.origin;
  } catch {
    return false;
  }
}

export class BridgeClient {
  private baseUrl: string;
  private token: string;
  private inFlightTranscript = new Map<string, Promise<TranscriptPage>>();

  constructor(baseUrl: string, token: string) {
    this.baseUrl = normalizeBridgeUrl(baseUrl);
    this.token = token.trim();
  }

  get url(): string {
    return this.baseUrl;
  }

  get authToken(): string {
    return this.token;
  }

  private async request<T>(
    path: string,
    options: {
      method?: string;
      body?: unknown;
      timeoutMs?: number;
      skipAuth?: boolean;
      signal?: AbortSignal;
    } = {}
  ): Promise<T> {
    const method = options.method || "GET";
    const headers: Record<string, string> = {};
    // Attach bearer token when present (optional on /api/health to inspect paired state)
    if (this.token && !options.skipAuth) {
      headers["Authorization"] = `Bearer ${this.token}`;
    }
    let bodyStr: string | undefined;
    if (options.body !== undefined) {
      headers["Content-Type"] = "application/json";
      bodyStr = JSON.stringify(options.body);
    }

    const ctrl = new AbortController();
    const extSignal = options.signal;
    const onExtAbort = () => ctrl.abort();
    if (extSignal) {
      if (extSignal.aborted) {
        ctrl.abort();
      } else {
        extSignal.addEventListener("abort", onExtAbort, { once: true });
      }
    }
    const timer = window.setTimeout(() => ctrl.abort(), options.timeoutMs ?? 6000);
    try {
      const init: LocalNetworkRequestInit = {
        method,
        headers,
        body: bodyStr,
        signal: ctrl.signal,
        cache: "no-store",
      };
      const useLoopbackAddressSpace = isCrossOriginLoopbackTarget(this.baseUrl);
      if (useLoopbackAddressSpace) {
        init.targetAddressSpace = "loopback";
      }
      let res: Response;
      try {
        res = await fetch(`${this.baseUrl}${path}`, init);
      } catch (fetchErr) {
        if (
          useLoopbackAddressSpace &&
          fetchErr instanceof TypeError &&
          /targetAddressSpace|IPAddressSpace/i.test(fetchErr.message || "")
        ) {
          const fallbackInit: RequestInit = {
            method,
            headers,
            body: bodyStr,
            signal: ctrl.signal,
            cache: "no-store",
          };
          res = await fetch(`${this.baseUrl}${path}`, fallbackInit);
        } else {
          throw fetchErr;
        }
      }
      const text = await res.text();
      let parsed: Record<string, unknown> = {};
      if (text) {
        try {
          parsed = JSON.parse(text) as Record<string, unknown>;
        } catch {
          parsed = { error: text };
        }
      }
      if (!res.ok) {
        const msg =
          typeof parsed.error === "string" ? parsed.error : `HTTP ${res.status}`;
        const details = Array.isArray(parsed.details)
          ? parsed.details.map(String)
          : undefined;
        throw new BridgeApiError(res.status, msg, details);
      }
      return parsed as unknown as T;
    } finally {
      window.clearTimeout(timer);
      if (extSignal) {
        extSignal.removeEventListener("abort", onExtAbort);
      }
    }
  }

  fetchHealth(): Promise<HealthResponse> {
    return this.request<HealthResponse>("/api/health", { timeoutMs: 2500 });
  }

  requestPairing(): Promise<PairRequestResponse> {
    return this.request<PairRequestResponse>("/api/pair/request", {
      method: "POST",
      body: {},
      timeoutMs: 5000,
      skipAuth: true,
    });
  }

  pollPairing(requestId: string, pollSecret: string): Promise<PairPollResponse> {
    return this.request<PairPollResponse>("/api/pair/poll", {
      method: "POST",
      body: { request_id: requestId, poll_secret: pollSecret },
      timeoutMs: 5000,
      skipAuth: true,
    });
  }

  cancelPairing(
    requestId: string,
    pollSecret: string
  ): Promise<{ ok: boolean; cancelled: boolean }> {
    return this.request<{ ok: boolean; cancelled: boolean }>("/api/pair/cancel", {
      method: "POST",
      body: { request_id: requestId, poll_secret: pollSecret },
      timeoutMs: 4000,
      skipAuth: true,
    });
  }

  fetchState(): Promise<StateSnapshot> {
    return this.request<StateSnapshot>("/api/state");
  }

  fetchTranscript(params: {
    query?: string;
    speaker?: string;
    offset?: number;
    limit?: number;
    signal?: AbortSignal;
  }): Promise<TranscriptPage> {
    const extSignal = params.signal;
    if (extSignal?.aborted) {
      return Promise.reject(new DOMException("Aborted", "AbortError"));
    }
    const q = new URLSearchParams();
    if (params.query) q.set("query", params.query);
    if (params.speaker) q.set("speaker", params.speaker);
    if (params.offset !== undefined) q.set("offset", String(params.offset));
    if (params.limit !== undefined) q.set("limit", String(params.limit));
    const qs = q.toString();
    const path = `/api/transcript${qs ? `?${qs}` : ""}`;
    let shared = this.inFlightTranscript.get(path);
    if (!shared) {
      shared = this.request<TranscriptPage>(path).finally(() => {
        if (this.inFlightTranscript.get(path) === shared) {
          this.inFlightTranscript.delete(path);
        }
      });
      this.inFlightTranscript.set(path, shared);
    }
    if (!extSignal) return shared;
    return new Promise<TranscriptPage>((resolve, reject) => {
      const onAbort = () => reject(new DOMException("Aborted", "AbortError"));
      extSignal.addEventListener("abort", onAbort, { once: true });
      shared.then(
        (val) => {
          extSignal.removeEventListener("abort", onAbort);
          resolve(val);
        },
        (err) => {
          extSignal.removeEventListener("abort", onAbort);
          reject(err);
        }
      );
    });
  }

  patchConfig(
    updates: Partial<OverlayConfig>
  ): Promise<{ ok: boolean; config: OverlayConfig }> {
    return this.request<{ ok: boolean; config: OverlayConfig }>("/api/config", {
      method: "PATCH",
      body: updates,
    });
  }

  runAction(
    action: string,
    params: Record<string, unknown> = {}
  ): Promise<Record<string, unknown>> {
    return this.request<Record<string, unknown>>("/api/action", {
      method: "POST",
      body: { action, params },
      timeoutMs: 12000,
    });
  }

  fetchOllamaModels(params?: {
    provider?: string;
    base_url?: string;
    api_key_env?: string;
  }): Promise<OllamaModelsResponse> {
    const q = new URLSearchParams();
    if (params?.provider) q.set("provider", params.provider);
    if (params?.base_url) q.set("base_url", params.base_url);
    if (params?.api_key_env) q.set("api_key_env", params.api_key_env);
    const qs = q.toString();
    return this.request<OllamaModelsResponse>(
      `/api/ollama/models${qs ? `?${qs}` : ""}`,
      { timeoutMs: 6000 }
    );
  }

  buildWsUrl(): string {
    const wsOrigin = this.baseUrl.replace(/^https:/i, "wss:").replace(/^http:/i, "ws:");
    return `${wsOrigin}/ws?token=${encodeURIComponent(this.token)}`;
  }
}

export interface WsConnectionCallbacks {
  onOpen?: () => void;
  onClose?: (code: number) => void;
  onMessage: (ev: WsEnvelope) => void;
}

export function createManagedWebSocket(
  client: BridgeClient,
  cbs: WsConnectionCallbacks
): () => void {
  let disposed = false;
  let ws: WebSocket | null = null;
  let retryMs = 600;
  let retryTimer: number | null = null;
  let pingTimer: number | null = null;

  const clearTimers = () => {
    if (retryTimer !== null) {
      window.clearTimeout(retryTimer);
      retryTimer = null;
    }
    if (pingTimer !== null) {
      window.clearInterval(pingTimer);
      pingTimer = null;
    }
  };

  const connect = () => {
    if (disposed) return;
    try {
      ws = new WebSocket(client.buildWsUrl());
    } catch {
      scheduleReconnect();
      return;
    }

    ws.onopen = () => {
      retryMs = 600;
      cbs.onOpen?.();
      pingTimer = window.setInterval(() => {
        if (ws && ws.readyState === WebSocket.OPEN) {
          ws.send(JSON.stringify({ type: "ping" }));
        }
      }, 25000);
    };

    ws.onmessage = (event) => {
      try {
        const parsed = JSON.parse(String(event.data)) as WsEnvelope;
        if (parsed && typeof parsed.type === "string") {
          cbs.onMessage(parsed);
        }
      } catch {
        // Ignore malformed frames
      }
    };

    ws.onclose = (event) => {
      clearTimers();
      cbs.onClose?.(event.code);
      if (!disposed) {
        scheduleReconnect();
      }
    };

    ws.onerror = () => {
      try {
        ws?.close();
      } catch {
        // Ignore
      }
    };
  };

  const scheduleReconnect = () => {
    if (disposed) return;
    retryTimer = window.setTimeout(() => {
      retryMs = Math.min(5000, Math.round(retryMs * 1.6));
      connect();
    }, retryMs);
  };

  connect();

  return () => {
    disposed = true;
    clearTimers();
    if (ws) {
      try {
        ws.close(1000, "client_dispose");
      } catch {
        // Ignore
      }
      ws = null;
    }
  };
}
