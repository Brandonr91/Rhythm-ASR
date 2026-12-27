import {
  BridgeClient,
  createManagedWebSocket,
  getDefaultBridgeUrl,
  getStoredToken,
  normalizeBridgeUrl,
  saveStoredToken,
} from "./lib/bridge";
import type {
  CaptionLine,
  OverlayConfig,
  SpeakerInfo,
  StateSnapshot,
  WsEnvelope,
} from "./types";

interface ObsQueryOverrides {
  maxLines?: number;
  fontSize?: number;
  align?: "left" | "center" | "right";
  showSpeakers?: boolean;
  speakerColors?: boolean;
  background?: "none" | "line" | "block";
  bgOpacity?: number;
  outlineWidth?: number;
  shadowSoftness?: number;
  fadeMs?: number;
  rollup?: boolean;
  uppercase?: boolean;
  fontFamily?: string;
}

interface EffectiveStyle {
  fontFamily: string;
  fontSize: number;
  bold: boolean;
  italic: boolean;
  uppercase: boolean;
  lineHeight: number;
  textColorCss: string;
  translationColorCss: string;
  textOpacity: number;
  outlineWidthPx: number;
  outlineColorCss: string;
  shadowCss: string;
  background: "none" | "line" | "block";
  bgColorCss: string;
  paddingX: number;
  paddingY: number;
  cornerRadius: number;
  align: "left" | "center" | "right";
  maxLines: number;
  animateRollup: boolean;
  fadeMs: number;
  showSpeakers: boolean;
  speakerColors: boolean;
  highlightNouns: boolean;
  entityColorCss: string;
  keywordColorCss: string;
  dimColorCss: string;
}

const DEFAULT_FALLBACK_CONFIG: Partial<OverlayConfig> = {
  font_family: "Segoe UI",
  font_size: 36,
  bold: true,
  italic: false,
  uppercase: false,
  text_color: "#FFEAEAEA",
  text_opacity: 100,
  outline_color: "#FF000000",
  outline_width: 2.0,
  shadow_color: "#B4000000",
  shadow_offset: 1.5,
  shadow_softness: 3.0,
  background: "none",
  background_color: "#FF0E0E12",
  bg_opacity: 60,
  padding_x: 14,
  padding_y: 4,
  corner_radius: 8,
  line_spacing: 1.15,
  align: "center",
  max_lines: 3,
  flow_mode: "rollup",
  animate_rollup: true,
  fade_ms: 180,
  speaker_show_on_overlay: true,
  speaker_colors_enabled: true,
};

function parseBoolParam(raw: string | null): boolean | undefined {
  if (raw === null) return undefined;
  const v = raw.trim().toLowerCase();
  if (v === "1" || v === "true" || v === "yes" || v === "on") return true;
  if (v === "0" || v === "false" || v === "no" || v === "off") return false;
  return undefined;
}

function parseClampedInt(raw: string | null, lo: number, hi: number): number | undefined {
  if (raw === null || !raw.trim()) return undefined;
  const n = Number(raw.trim());
  if (!Number.isFinite(n)) return undefined;
  return Math.max(lo, Math.min(hi, Math.round(n)));
}

function parseClampedFloat(raw: string | null, lo: number, hi: number): number | undefined {
  if (raw === null || !raw.trim()) return undefined;
  const n = Number(raw.trim());
  if (!Number.isFinite(n)) return undefined;
  return Math.max(lo, Math.min(hi, n));
}

function sanitizeFontName(raw: string): string {
  return raw.replace(/["\\;{}\x00-\x1f\x7f]/g, "").trim();
}

function parseQueryOverrides(search: string): ObsQueryOverrides {
  const q = new URLSearchParams(search);
  const out: ObsQueryOverrides = {};

  const lines = parseClampedInt(q.get("lines") ?? q.get("max_lines"), 1, 12);
  if (lines !== undefined) out.maxLines = lines;

  const size = parseClampedInt(
    q.get("size") ?? q.get("fontsize") ?? q.get("font_size"),
    12,
    120
  );
  if (size !== undefined) out.fontSize = size;

  const alignRaw = (q.get("align") || "").trim().toLowerCase();
  if (alignRaw === "left" || alignRaw === "center" || alignRaw === "right") {
    out.align = alignRaw;
  }

  const sp = parseBoolParam(q.get("speakers"));
  if (sp !== undefined) out.showSpeakers = sp;

  const cols = parseBoolParam(q.get("colors"));
  if (cols !== undefined) out.speakerColors = cols;

  const bgRaw = (q.get("bg") ?? q.get("background") ?? "").trim().toLowerCase();
  if (bgRaw === "none" || bgRaw === "line" || bgRaw === "block") {
    out.background = bgRaw;
  }

  const bgOp = parseClampedInt(q.get("bg_opacity"), 0, 100);
  if (bgOp !== undefined) out.bgOpacity = bgOp;

  const outline = parseClampedFloat(q.get("outline"), 0, 12);
  if (outline !== undefined) out.outlineWidth = outline;

  const shadow = parseClampedFloat(q.get("shadow"), 0, 30);
  if (shadow !== undefined) out.shadowSoftness = shadow;

  const fade = parseClampedInt(q.get("fade"), 0, 2000);
  if (fade !== undefined) out.fadeMs = fade;

  const rollup = parseBoolParam(q.get("rollup"));
  if (rollup !== undefined) out.rollup = rollup;

  const upper = parseBoolParam(q.get("uppercase"));
  if (upper !== undefined) out.uppercase = upper;

  const fontRaw = q.get("font");
  if (fontRaw !== null) {
    const cleanFont = sanitizeFontName(fontRaw);
    if (cleanFont) out.fontFamily = cleanFont;
  }

  return out;
}

/**
 * Convert Qt hex (#AARRGGBB, #RRGGBB, or #RGB) into CSS rgba(r, g, b, a).
 * OverlayConfig stores 8-digit hex with alpha FIRST (#AARRGGBB), whereas CSS 8-digit hex puts alpha last.
 */
function qtColorToCssRgba(
  raw: string | undefined,
  fallbackRgb: [number, number, number],
  overrideAlpha?: number
): string {
  const s = (raw || "").trim();
  let r = fallbackRgb[0];
  let g = fallbackRgb[1];
  let b = fallbackRgb[2];
  let a = 1;

  if (/^#[0-9a-fA-F]{3}$/.test(s)) {
    r = parseInt(s[1] + s[1], 16);
    g = parseInt(s[2] + s[2], 16);
    b = parseInt(s[3] + s[3], 16);
  } else if (/^#[0-9a-fA-F]{6}$/.test(s)) {
    r = parseInt(s.slice(1, 3), 16);
    g = parseInt(s.slice(3, 5), 16);
    b = parseInt(s.slice(5, 7), 16);
  } else if (/^#[0-9a-fA-F]{8}$/.test(s)) {
    a = parseInt(s.slice(1, 3), 16) / 255;
    r = parseInt(s.slice(3, 5), 16);
    g = parseInt(s.slice(5, 7), 16);
    b = parseInt(s.slice(7, 9), 16);
  }

  const finalAlpha = Math.max(
    0,
    Math.min(1, overrideAlpha !== undefined ? overrideAlpha : a)
  );
  return `rgba(${r}, ${g}, ${b}, ${Number(finalAlpha.toFixed(3))})`;
}

function qtColorToDimmedCssRgba(
  raw: string | undefined,
  fallbackRgb: [number, number, number]
): string {
  const s = (raw || "").trim();
  let r = fallbackRgb[0];
  let g = fallbackRgb[1];
  let b = fallbackRgb[2];
  let a = 1;
  if (/^#[0-9a-fA-F]{6}$/.test(s)) {
    r = parseInt(s.slice(1, 3), 16);
    g = parseInt(s.slice(3, 5), 16);
    b = parseInt(s.slice(5, 7), 16);
  } else if (/^#[0-9a-fA-F]{8}$/.test(s)) {
    a = parseInt(s.slice(1, 3), 16) / 255;
    r = parseInt(s.slice(3, 5), 16);
    g = parseInt(s.slice(5, 7), 16);
    b = parseInt(s.slice(7, 9), 16);
  }
  const lum = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255;
  if (lum >= 0.4) {
    r = Math.max(0, Math.round(r * 0.68));
    g = Math.max(0, Math.round(g * 0.68));
    b = Math.max(0, Math.round(b * 0.68));
  } else {
    r = Math.min(255, Math.round(r + (255 - r) * 0.32));
    g = Math.min(255, Math.round(g + (255 - g) * 0.32));
    b = Math.min(255, Math.round(b + (255 - b) * 0.32));
  }
  return `rgba(${r}, ${g}, ${b}, ${Number(Math.max(0, Math.min(1, a)).toFixed(3))})`;
}

function consumeObsAuthHash(): { token: string; bridgeUrl?: string } | null {
  const rawHash = window.location.hash || "";
  if (!rawHash.includes("token=") && !rawHash.includes("pair=")) {
    return null;
  }
  const params = new URLSearchParams(rawHash.replace(/^#/, ""));
  const token = (params.get("token") || params.get("pair") || "").trim();
  const bridgeRaw = (params.get("bridge") || "").trim();
  try {
    window.history.replaceState(
      null,
      "",
      window.location.pathname + window.location.search
    );
  } catch {
    // Ignore restricted history API in embedded sandboxes
  }
  if (!token) return null;
  return {
    token,
    bridgeUrl: bridgeRaw ? normalizeBridgeUrl(bridgeRaw) : undefined,
  };
}

function resolveBridgeOrigin(hashBridge?: string): string {
  if (hashBridge) return hashBridge;
  const q = new URLSearchParams(window.location.search);
  const qBridge = (q.get("bridge") || "").trim();
  if (qBridge) return normalizeBridgeUrl(qBridge);
  const host = window.location.hostname.toLowerCase();
  if (!import.meta.env.DEV && host !== "asr.eudaemon.cloud") {
    return normalizeBridgeUrl(window.location.origin);
  }
  return getDefaultBridgeUrl();
}

function computeEffectiveStyle(
  cfg: Partial<OverlayConfig>,
  ov: ObsQueryOverrides
): EffectiveStyle {
  const rawFont = ov.fontFamily ?? sanitizeFontName(cfg.font_family || "Segoe UI");
  const fontFamily = rawFont
    ? `"${rawFont}", "Segoe UI", system-ui, -apple-system, sans-serif`
    : `"Segoe UI", system-ui, -apple-system, sans-serif`;
  const fontSize = ov.fontSize ?? Math.max(12, Math.min(120, Number(cfg.font_size) || 36));
  const lineHeight = Math.max(0.8, Math.min(3.0, Number(cfg.line_spacing) || 1.15));
  const textOpacity = Math.max(
    0.1,
    Math.min(1, (Number(cfg.text_opacity ?? 100) || 100) / 100)
  );
  const outlineW =
    ov.outlineWidth ?? Math.max(0, Math.min(12, Number(cfg.outline_width ?? 2) || 0));
  const shadowOff = Math.max(0, Math.min(20, Number(cfg.shadow_offset ?? 1.5) || 0));
  const shadowSoft =
    ov.shadowSoftness ?? Math.max(0, Math.min(30, Number(cfg.shadow_softness ?? 3) || 0));

  let shadowCss = "none";
  if ((shadowOff > 0 || shadowSoft > 0) && ov.shadowSoftness !== 0) {
    const shColor = qtColorToCssRgba(cfg.shadow_color, [0, 0, 0]);
    if (!shColor.endsWith(", 0)")) {
      shadowCss = `drop-shadow(${shadowOff.toFixed(1)}px ${shadowOff.toFixed(1)}px ${shadowSoft.toFixed(1)}px ${shColor})`;
    }
  }

  const bgMode: "none" | "line" | "block" =
    ov.background ??
    (cfg.background === "line" || cfg.background === "block" ? cfg.background : "none");
  const bgOpacityPct =
    ov.bgOpacity ?? Math.max(0, Math.min(100, Number(cfg.bg_opacity ?? 60)));
  const bgColorCss = qtColorToCssRgba(
    cfg.background_color,
    [14, 14, 18],
    bgOpacityPct / 100
  );

  const align: "left" | "center" | "right" =
    ov.align ??
    (cfg.align === "left" || cfg.align === "right" ? cfg.align : "center");
  const trView = cfg.translation_view || "per_turn";
  const minObsLines =
    cfg.dual_subtitles_enabled && trView !== "translation_only" && trView !== "original" ? 2 : 1;
  const maxLines =
    ov.maxLines ?? Math.max(minObsLines, Math.min(12, Math.round(Number(cfg.max_lines) || 3)));

  const flowMode = cfg.flow_mode === "pop" ? "pop" : "rollup";
  const animateRollup =
    ov.rollup !== undefined
      ? ov.rollup
      : flowMode === "rollup" && cfg.animate_rollup !== false;

  const fadeMs =
    ov.fadeMs ?? Math.max(0, Math.min(2000, Math.round(Number(cfg.fade_ms ?? 180))));

  const showSpeakers =
    ov.showSpeakers !== undefined
      ? ov.showSpeakers
      : cfg.speaker_id_enabled !== false && cfg.speaker_show_on_overlay !== false;
  const speakerColors =
    ov.speakerColors !== undefined
      ? ov.speakerColors
      : cfg.speaker_colors_enabled !== false;

  return {
    fontFamily,
    fontSize,
    bold: cfg.bold !== false,
    italic: Boolean(cfg.italic),
    uppercase: ov.uppercase !== undefined ? ov.uppercase : Boolean(cfg.uppercase),
    lineHeight,
    textColorCss: qtColorToCssRgba(cfg.text_color, [234, 234, 234]),
    translationColorCss: qtColorToCssRgba(cfg.translation_text_color, [255, 213, 128]),
    textOpacity,
    outlineWidthPx: Number((outlineW * 2).toFixed(2)),
    outlineColorCss: qtColorToCssRgba(cfg.outline_color, [0, 0, 0]),
    shadowCss,
    background: bgMode,
    bgColorCss,
    paddingX: Math.max(0, Math.min(120, Math.round(Number(cfg.padding_x ?? 14)))),
    paddingY: Math.max(0, Math.min(80, Math.round(Number(cfg.padding_y ?? 4)))),
    cornerRadius: Math.max(0, Math.min(48, Math.round(Number(cfg.corner_radius ?? 8)))),
    align,
    maxLines,
    animateRollup,
    fadeMs,
    showSpeakers,
    speakerColors,
    highlightNouns: Boolean(cfg.overlay_highlight_nouns),
    entityColorCss: qtColorToCssRgba(cfg.overlay_highlight_entity_color, [125, 211, 252]),
    keywordColorCss: qtColorToCssRgba(cfg.overlay_highlight_keyword_color, [255, 184, 77]),
    dimColorCss: qtColorToDimmedCssRgba(cfg.text_color, [234, 234, 234]),
  };
}

function lineSignature(ln: CaptionLine): string {
  return `${ln.is_translation ? 1 : 0}|${ln.speaker_id}|${ln.text}`;
}

function didLinesRoll(
  prev: CaptionLine[],
  next: CaptionLine[],
  maxLines: number
): boolean {
  if (prev.length === 0 || next.length === 0) return false;
  const p0 = lineSignature(prev[0]);
  const n0 = lineSignature(next[0]);
  if (p0 === n0) return false;
  if (prev.length >= 2) {
    return n0 === lineSignature(prev[1]);
  }
  if (maxLines >= 2) {
    // With 2+ max lines and only 1 previous line, line 0 updated or polished in-place rather than rolling off.
    return false;
  }
  const pText = prev[0].text.trim().toLowerCase();
  const nText = next[0].text.trim().toLowerCase();
  if (!pText || !nText) return false;
  return !nText.startsWith(pText.slice(0, Math.min(6, pText.length)));
}

function bootObsOverlay(): void {
  const stageEl = document.getElementById("rhythm-obs-stage") as HTMLDivElement | null;
  const noticeEl = document.getElementById("rhythm-obs-notice") as HTMLDivElement | null;
  if (!stageEl || !noticeEl) return;

  const overrides = parseQueryOverrides(window.location.search);
  const reducedMotionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");

  let currentConfig: Partial<OverlayConfig> = { ...DEFAULT_FALLBACK_CONFIG };
  let speakerMap = new Map<string, SpeakerInfo>();
  let activeCaptions: CaptionLine[] = [];
  let visibleRendered: CaptionLine[] = [];
  let fadeOutTimer: number | null = null;
  let staleClearTimer: number | null = null;
  let isFadingOut = false;
  let disposeWs: (() => void) | null = null;
  let sessionGen = 0;

  const showNotice = (msg: string) => {
    noticeEl.textContent = msg;
    noticeEl.hidden = false;
  };

  const hideNotice = () => {
    noticeEl.hidden = true;
    noticeEl.textContent = "";
  };

  const clearFadeTimer = () => {
    if (fadeOutTimer !== null) {
      window.clearTimeout(fadeOutTimer);
      fadeOutTimer = null;
    }
  };

  const clearStaleTimer = () => {
    if (staleClearTimer !== null) {
      window.clearTimeout(staleClearTimer);
      staleClearTimer = null;
    }
  };

  const armStaleTimer = () => {
    clearStaleTimer();
    const clearAfterS = Math.max(
      0.5,
      Math.min(120, Number(currentConfig.clear_after_s ?? 5) || 5)
    );
    const timeoutMs = Math.round(clearAfterS * 1000) + 1500;
    staleClearTimer = window.setTimeout(() => {
      staleClearTimer = null;
      if (activeCaptions.length > 0 || visibleRendered.length > 0) {
        applyCaptions([]);
      }
    }, timeoutMs);
  };

  const renderLinesToDom = (
    lines: CaptionLine[],
    style: EffectiveStyle,
    triggerRollup: boolean
  ) => {
    stageEl.replaceChildren();
    if (lines.length === 0) return;

    const box = document.createElement("div");
    box.className =
      triggerRollup && style.animateRollup && !reducedMotionQuery.matches
        ? "obs-box obs-rollup"
        : "obs-box";
    box.dataset.align = style.align;
    box.style.fontFamily = style.fontFamily;
    box.style.fontSize = `${style.fontSize}px`;
    box.style.fontWeight = style.bold ? "700" : "400";
    box.style.fontStyle = style.italic ? "italic" : "normal";
    box.style.textTransform = style.uppercase ? "uppercase" : "none";
    box.style.lineHeight = String(style.lineHeight);
    box.style.color = style.textColorCss;
    box.style.setProperty("--obs-tr-color", style.translationColorCss);
    box.style.setProperty("--obs-stroke-w", `${style.outlineWidthPx}px`);
    box.style.setProperty("--obs-stroke-color", style.outlineColorCss);

    if (style.background === "block") {
      box.style.backgroundColor = style.bgColorCss;
      box.style.padding = `${style.paddingY}px ${style.paddingX}px`;
      box.style.borderRadius = `${style.cornerRadius}px`;
    }

    lines.forEach((ln, idx) => {
      const p = document.createElement("p");
      p.className = "obs-line";

      const container: HTMLElement =
        style.background === "line" ? document.createElement("span") : p;
      if (style.background === "line") {
        container.className = "obs-line-pill";
        container.style.backgroundColor = style.bgColorCss;
        container.style.padding = `${style.paddingY}px ${style.paddingX}px`;
        container.style.borderRadius = `${style.cornerRadius}px`;
        p.appendChild(container);
      }

      const glyphs = document.createElement("span");
      glyphs.className = ln.is_translation
        ? "obs-glyphs obs-glyphs-translation"
        : "obs-glyphs";
      if (style.shadowCss !== "none") {
        glyphs.style.filter = style.shadowCss;
      }

      let prefixText = "";
      if (style.showSpeakers && !ln.is_translation) {
        if (ln.speaker_prefix) {
          prefixText = ln.speaker_prefix;
        } else if (
          ln.speaker_id &&
          (idx === 0 || lines[idx - 1].speaker_id !== ln.speaker_id)
        ) {
          const fallbackLabel =
            ln.speaker_label ||
            speakerMap.get(ln.speaker_id)?.label ||
            ln.speaker_id;
          if (fallbackLabel) {
            prefixText = `${fallbackLabel}: `;
          }
        }
      }

      if (prefixText) {
        const spSpan = document.createElement("span");
        spSpan.textContent = prefixText;
        if (style.speakerColors) {
          const candidateHex =
            ln.speaker_color ||
            ln.color ||
            (ln.speaker_id ? speakerMap.get(ln.speaker_id)?.color || "" : "");
          if (/^#[0-9a-fA-F]{6}$/.test(candidateHex)) {
            spSpan.style.color = candidateHex;
          }
        }
        glyphs.appendChild(spSpan);
      }

      const bodyText = ln.text || "";
      const spans = !ln.is_translation && Array.isArray(ln.spans) ? ln.spans : [];
      const useSpans = Boolean(bodyText && !ln.is_translation && (spans.length > 0 || style.highlightNouns));
      if (useSpans) {
        let cursor = 0;
        const nLen = bodyText.length;
        const appendRun = (txt: string, kind: "base" | "dim" | "noun" | "entity" | "keyword") => {
          if (!txt) return;
          const seg = document.createElement("span");
          seg.textContent = txt;
          if (kind === "entity") {
            seg.style.color = style.entityColorCss;
          } else if (kind === "keyword") {
            seg.style.color = style.keywordColorCss;
          } else if (kind === "dim") {
            seg.style.color = style.dimColorCss;
          }
          glyphs.appendChild(seg);
        };
        const defaultKind: "base" | "dim" = style.highlightNouns ? "dim" : "base";
        for (const sp of spans) {
          const st = Math.max(cursor, Math.min(nLen, Number(sp[0]) || 0));
          const en = Math.max(st, Math.min(nLen, Number(sp[1]) || 0));
          if (st > cursor) {
            appendRun(bodyText.slice(cursor, st), defaultKind);
          }
          if (en > st) {
            appendRun(bodyText.slice(st, en), sp[2]);
            cursor = en;
          }
        }
        if (cursor < nLen) {
          appendRun(bodyText.slice(cursor), defaultKind);
        }
      } else {
        const bodySpan = document.createElement("span");
        bodySpan.textContent = bodyText;
        glyphs.appendChild(bodySpan);
      }

      container.appendChild(glyphs);
      box.appendChild(p);
    });

    stageEl.appendChild(box);
  };

  const applyCaptions = (nextRaw: CaptionLine[], restyleOnly = false) => {
    activeCaptions = nextRaw;
    const style = computeEffectiveStyle(currentConfig, overrides);
    const nextVisible = nextRaw.slice(-style.maxLines);
    const reduced = reducedMotionQuery.matches;

    if (nextVisible.length === 0) {
      clearStaleTimer();
      if (visibleRendered.length > 0 && style.fadeMs > 0 && !reduced) {
        if (!isFadingOut) {
          isFadingOut = true;
          clearFadeTimer();
          stageEl.style.transition = `opacity ${style.fadeMs}ms cubic-bezier(0.22, 1, 0.36, 1)`;
          stageEl.style.opacity = "0";
          fadeOutTimer = window.setTimeout(() => {
            fadeOutTimer = null;
            isFadingOut = false;
            visibleRendered = [];
            stageEl.replaceChildren();
            stageEl.style.transition = "none";
            stageEl.style.opacity = String(style.textOpacity);
          }, style.fadeMs);
        }
        return;
      }
      clearFadeTimer();
      isFadingOut = false;
      visibleRendered = [];
      stageEl.replaceChildren();
      stageEl.style.transition = "none";
      stageEl.style.opacity = String(style.textOpacity);
      return;
    }

    const wasEmptyOrFading = visibleRendered.length === 0 || isFadingOut;
    const rolled =
      !restyleOnly &&
      !wasEmptyOrFading &&
      didLinesRoll(visibleRendered, nextVisible, style.maxLines);

    clearFadeTimer();
    if (!restyleOnly) {
      armStaleTimer();
    }
    isFadingOut = false;
    visibleRendered = nextVisible;
    renderLinesToDom(nextVisible, style, rolled);

    if (wasEmptyOrFading && !reduced) {
      stageEl.style.transition = "none";
      stageEl.style.opacity = "0";
      // Force synchronous opacity commit before 110ms fade-in
      void stageEl.offsetHeight;
      stageEl.style.transition = "opacity 110ms cubic-bezier(0.22, 1, 0.36, 1)";
      stageEl.style.opacity = String(style.textOpacity);
    } else {
      stageEl.style.transition = "none";
      stageEl.style.opacity = String(style.textOpacity);
    }
  };

  const updateSpeakers = (list: unknown) => {
    if (!Array.isArray(list)) return;
    const next = new Map<string, SpeakerInfo>();
    for (const item of list) {
      if (item && typeof item === "object" && typeof (item as SpeakerInfo).id === "string") {
        next.set((item as SpeakerInfo).id, item as SpeakerInfo);
      }
    }
    speakerMap = next;
  };

  const startSession = (bridgeOrigin: string, token: string) => {
    const myGen = ++sessionGen;
    if (disposeWs) {
      disposeWs();
      disposeWs = null;
    }
    if (!token) {
      if (activeCaptions.length > 0 || visibleRendered.length > 0) {
        applyCaptions([]);
      }
      showNotice(
        "OBS Browser Source not paired. Click Copy OBS URL in Rhythm-ASR Settings and paste into OBS."
      );
      return;
    }

    hideNotice();
    const client = new BridgeClient(bridgeOrigin, token);
    let consecutiveCloses = 0;

    disposeWs = createManagedWebSocket(client, {
      onOpen: () => {
        if (myGen !== sessionGen) return;
        consecutiveCloses = 0;
        hideNotice();
      },
      onClose: () => {
        if (myGen !== sessionGen) return;
        consecutiveCloses += 1;
        if (consecutiveCloses >= 2) {
          if (activeCaptions.length > 0 || visibleRendered.length > 0) {
            applyCaptions([]);
          }
          void client
            .fetchHealth()
            .then((h) => {
              if (myGen !== sessionGen) return;
              if (!h.paired) {
                if (disposeWs) {
                  disposeWs();
                  disposeWs = null;
                }
                if (activeCaptions.length > 0 || visibleRendered.length > 0) {
                  applyCaptions([]);
                }
                showNotice(
                  "OBS Browser Source pairing expired. Click Copy OBS URL in Rhythm-ASR Settings and update OBS."
                );
              }
            })
            .catch(() => {
              if (myGen !== sessionGen) return;
              // Engine is offline or restarting; stale captions were cleared above so stream stays 100% transparent.
            });
        }
      },
      onMessage: (ev: WsEnvelope) => {
        if (myGen !== sessionGen) return;
        const data = (ev.data || {}) as Record<string, unknown>;
        switch (ev.type) {
          case "hello": {
            hideNotice();
            if (data.state && typeof data.state === "object") {
              const st = data.state as StateSnapshot;
              if (st.config && typeof st.config === "object") {
                currentConfig = st.config;
              }
              updateSpeakers(st.speakers);
            }
            if (Array.isArray(data.captions)) {
              applyCaptions(data.captions as CaptionLine[]);
            } else {
              applyCaptions(activeCaptions, true);
            }
            break;
          }
          case "caption": {
            if (Array.isArray(data.lines)) {
              applyCaptions(data.lines as CaptionLine[]);
            }
            break;
          }
          case "config_updated": {
            if (data.config && typeof data.config === "object") {
              currentConfig = data.config as OverlayConfig;
              applyCaptions(activeCaptions, true);
            }
            break;
          }
          case "speaker_update": {
            updateSpeakers(data.speakers);
            if (activeCaptions.length > 0) {
              applyCaptions(activeCaptions, true);
            }
            break;
          }
          default:
            break;
        }
      },
    });
  };

  const initialHash = consumeObsAuthHash();
  let activeBridge = resolveBridgeOrigin(initialHash?.bridgeUrl);
  let activeToken = initialHash?.token || getStoredToken(activeBridge);
  if (initialHash?.token) {
    saveStoredToken(activeBridge, initialHash.token);
  }

  startSession(activeBridge, activeToken);

  window.addEventListener("hashchange", () => {
    const nextHash = consumeObsAuthHash();
    if (!nextHash) return;
    if (nextHash.bridgeUrl) {
      activeBridge = nextHash.bridgeUrl;
    }
    activeToken = nextHash.token;
    saveStoredToken(activeBridge, activeToken);
    startSession(activeBridge, activeToken);
  });
}

bootObsOverlay();
