import React, {
  useCallback,
  useEffect,
  useId,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
} from "react";
import { type BridgeClient, copyTextToClipboard } from "../lib/bridge";
import { compileKeywordWatch, matchLogLineKeywords } from "../lib/keywordWatch";
import { SUBTITLE_LANG_OPTIONS } from "../lib/languages";
import {
  formatQuoteMarkdown,
  parseTranscriptLine,
  splitTranscriptTranslation,
  TR_BADGE_RE,
} from "../lib/quoteText";
import {
  buildScrollAnchor,
  type PendingScrollAnchor,
  resolveScrollAnchor,
  type ScrollAnchor,
} from "../lib/scrollAnchor";
import type {
  SpeakerInfo,
  TranscriptDelta,
  TranscriptItem,
  TranslationView,
  UiTheme,
} from "../types";
import { IconSearch } from "./Icons";

export interface VirtualLogViewCache {
  items: TranscriptItem[];
  matchItems: TranscriptItem[];
  sessionTotal: number;
  activeMatchPos: number;
  followBottom: boolean;
  scrollTop: number;
  scrollAnchor?: ScrollAnchor | null;
  viewportWidth: number;
  rev: number;
  deltaSeq: number;
  queryKey: string;
}

export interface PendingLineStore {
  get: () => string;
  subscribe: (listener: () => void) => () => void;
}

interface VirtualLogProps {
  client: BridgeClient;
  theme: UiTheme;
  transcriptCount: number;
  transcriptRev: number;
  lastDelta?: TranscriptDelta | null;
  pendingLine?: string;
  pendingLineStore?: PendingLineStore;
  translateEnabled?: boolean;
  dualLogTranslations?: boolean;
  targetLang?: string;
  translationView?: TranslationView;
  fontSizePx?: number;
  onTranslationViewChange?: (view: TranslationView) => void;
  onWindowTailSync?: (tailItems: TranscriptItem[] | null) => void;
  loggingEnabled: boolean;
  keywordWatchEnabled: boolean;
  keywordWatchTerms: string;
  boundFilename: string;
  hasUnsaved: boolean;
  speakers: SpeakerInfo[];
  query: string;
  onQueryChange: (q: string) => void;
  speakerFilterId: string;
  onSpeakerFilterIdChange: (id: string) => void;
  matchesOnly: boolean;
  onMatchesOnlyChange: (v: boolean) => void;
  viewCacheRef: React.MutableRefObject<VirtualLogViewCache | null>;
  onOpenSpeakerInTab?: (speakerId: string, openMerge?: boolean) => void;
  onToggleLogging: () => void;
  onSaveTranscript: (filename: string) => void;
  onClearTranscript: () => void;
  onAction: (action: string, params?: Record<string, unknown>) => Promise<void>;
  onNotify: (msg: string) => void;
}

const DEFAULT_ROW_HEIGHT = 36;
const ROW_CHROME_PX = 13;
const OVERSCAN = 10;

function fnv1a32(str: string): string {
  let h = 0x811c9dc5;
  for (let i = 0; i < str.length; i += 1) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return (h >>> 0).toString(36);
}

const _itemHashCache = new WeakMap<TranscriptItem, string>();
const _itemParseCache = new WeakMap<TranscriptItem, ReturnType<typeof parseTranscriptLine>>();
const _itemSplitCache = new WeakMap<
  TranscriptItem,
  { lang: string; res: ReturnType<typeof splitTranscriptTranslation> }
>();

function getCachedItemHash(item: TranscriptItem): string {
  let cached = _itemHashCache.get(item);
  if (cached === undefined) {
    cached = fnv1a32(item.line);
    _itemHashCache.set(item, cached);
  }
  return cached;
}

function getCachedParse(item: TranscriptItem): ReturnType<typeof parseTranscriptLine> {
  let cached = _itemParseCache.get(item);
  if (cached === undefined) {
    cached = parseTranscriptLine(item.line);
    _itemParseCache.set(item, cached);
  }
  return cached;
}

function getCachedSplit(
  item: TranscriptItem,
  targetLang: string
): ReturnType<typeof splitTranscriptTranslation> {
  const langKey = (targetLang || "en").toLowerCase();
  const cached = _itemSplitCache.get(item);
  if (cached !== undefined && cached.lang === langKey) {
    return cached.res;
  }
  const res = splitTranscriptTranslation(item.line, targetLang);
  _itemSplitCache.set(item, { lang: langKey, res });
  return res;
}

function rowMeasureKey(item: TranscriptItem, kwSig: string, trModeSig: string): string {
  return `${item.line.length}:${item.spans.length}:${kwSig}:${trModeSig}:${getCachedItemHash(item)}`;
}

function estimateRowHeight(lineLen: number, viewportWidth: number, fontSizePx = 14): number {
  const usableW = Math.max(180, viewportWidth - 28);
  const charW = Math.max(8, fontSizePx * 0.61);
  const lineH = Math.round(fontSizePx * 1.5);
  const charsPerLine = Math.max(12, Math.floor(usableW / charW));
  const wrappedLines = Math.max(1, Math.ceil(Math.max(1, lineLen) / charsPerLine));
  return wrappedLines * lineH + ROW_CHROME_PX;
}

function estimateItemHeight(
  item: TranscriptItem,
  viewportWidth: number,
  fontSizePx: number,
  activeTr: boolean,
  targetLang: string,
  translationView: TranslationView
): number {
  if (!activeTr) {
    return estimateRowHeight(item.line.length, viewportWidth, fontSizePx);
  }
  const sp = getCachedSplit(item, targetLang);
  if (translationView === "per_turn" && sp.hasTranslation) {
    return (
      estimateRowHeight(sp.nativeLine.length, viewportWidth, fontSizePx) +
      estimateRowHeight(sp.translatedBody.length, viewportWidth, fontSizePx)
    );
  }
  if (translationView === "translation_only") {
    return estimateRowHeight(sp.translatedLine.length, viewportWidth, fontSizePx);
  }
  return estimateRowHeight(sp.nativeLine.length, viewportWidth, fontSizePx);
}

function findRowAtOffset(offsets: Float64Array, targetY: number, count: number): number {
  if (count <= 0) return 0;
  let lo = 0;
  let hi = count - 1;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (offsets[mid + 1] <= targetY) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo;
}

type TaggedHighlightSpan = {
  start: number;
  end: number;
  kind: "search" | "kw";
  searchIdx: number;
};

function findTranslationBadgeRanges(line: string, fromIndex: number): [number, number][] {
  if (line.indexOf("[", fromIndex) === -1) return [];
  TR_BADGE_RE.lastIndex = fromIndex;
  const out: [number, number][] = [];
  let m: RegExpExecArray | null;
  while ((m = TR_BADGE_RE.exec(line)) !== null) {
    out.push([m.index, m.index + m[0].length]);
  }
  return out;
}

function renderHighlightedSlice(
  line: string,
  sliceStart: number,
  sliceEnd: number,
  tagged: TaggedHighlightSpan[],
  isActiveRow: boolean,
  keyPrefix: string
): React.ReactNode {
  if (sliceEnd <= sliceStart) return null;
  const parts: React.ReactNode[] = [];
  let cursor = sliceStart;
  for (let idx = 0; idx < tagged.length; idx += 1) {
    const seg = tagged[idx];
    if (seg.end <= sliceStart || seg.start >= sliceEnd) continue;
    const s = Math.max(cursor, seg.start);
    const e = Math.min(sliceEnd, Math.max(s, seg.end));
    if (s > cursor) {
      parts.push(line.slice(cursor, s));
    }
    if (e > s) {
      if (seg.kind === "search") {
        parts.push(
          <mark
            key={`${keyPrefix}-m-${idx}`}
            className="log-mark"
            data-active={isActiveRow && seg.searchIdx === 0 ? "true" : "false"}
          >
            {line.slice(s, e)}
          </mark>
        );
      } else {
        parts.push(
          <mark key={`${keyPrefix}-kw-${idx}`} className="log-kw-mark">
            {line.slice(s, e)}
          </mark>
        );
      }
    }
    cursor = e;
  }
  if (cursor < sliceEnd) {
    parts.push(line.slice(cursor, sliceEnd));
  }
  return parts.length === 1 ? parts[0] : parts;
}

function renderHighlightedLine(
  line: string,
  spans: [number, number][],
  kwSpans: [number, number][],
  isActiveRow: boolean,
  speakerColors: Map<string, string>,
  isLightTheme: boolean,
  onClickSpeaker?: (spLabel: string) => void
): React.ReactNode {
  const tsMatch = /^(\[\d{2}:\d{2}:\d{2}\]\s*)([^:\[\]\r\n]{1,48}:\s*)?(.*)$/.exec(line);
  const prefixLen = tsMatch ? tsMatch[1].length + (tsMatch[2] ? tsMatch[2].length : 0) : 0;
  const badgeRanges = findTranslationBadgeRanges(line, prefixLen);

  const renderSpNode = (spRaw: string, key?: string): React.ReactNode => {
    const spName = spRaw.replace(/:\s*$/, "");
    const rawColor = spName ? speakerColors.get(spName) : undefined;
    const color = rawColor ? (isLightTheme ? "var(--on-primary-container)" : rawColor) : undefined;
    if (onClickSpeaker && spName) {
      return (
        <button
          key={key}
          type="button"
          className="log-sp log-sp-btn"
          style={color ? { color } : undefined}
          title={`Rename, save voiceprint, or filter ${spName}`}
          onClick={() => onClickSpeaker(spName)}
        >
          {spRaw}
        </button>
      );
    }
    return (
      <span key={key} className="log-sp" style={color ? { color } : undefined}>
        {spRaw}
      </span>
    );
  };

  if (!spans.length && !kwSpans.length && tsMatch) {
    const [, ts, sp, body] = tsMatch;
    let bodyNode: React.ReactNode = body;
    if (badgeRanges.length > 0) {
      const bParts: React.ReactNode[] = [];
      let cur = prefixLen;
      badgeRanges.forEach(([bs, be], bi) => {
        if (bs > cur) {
          bParts.push(line.slice(cur, bs));
        }
        bParts.push(
          <span key={`tr-${bi}`} dir="auto" className="log-tr-suffix">
            {line.slice(bs, be)}
          </span>
        );
        cur = be;
      });
      if (cur < line.length) {
        bParts.push(line.slice(cur));
      }
      bodyNode = bParts;
    }
    return (
      <>
        <span className="log-ts tabular">{ts}</span>
        {sp ? renderSpNode(sp) : null}
        <span dir="auto">{bodyNode}</span>
      </>
    );
  }

  const tagged: TaggedHighlightSpan[] = [];
  spans.forEach(([s, e], idx) => {
    tagged.push({ start: s, end: e, kind: "search", searchIdx: idx });
  });
  for (const [ks, ke] of kwSpans) {
    const overlapsSearch = spans.some(([ss, se]) => !(ke <= ss || ks >= se));
    if (!overlapsSearch) {
      tagged.push({ start: ks, end: ke, kind: "kw", searchIdx: -1 });
    }
  }
  tagged.sort((a, b) => a.start - b.start || a.end - b.end);

  const parts: React.ReactNode[] = [];
  const bodyParts: React.ReactNode[] = [];
  let cursor = 0;
  let splitPrefix = false;
  if (tsMatch) {
    const [, ts, sp] = tsMatch;
    if (tagged.length > 0 && tagged[0].start >= prefixLen) {
      parts.push(
        <span key="p-ts" className="log-ts tabular">
          {ts}
        </span>
      );
      if (sp) {
        parts.push(renderSpNode(sp, "p-sp"));
      }
      cursor = prefixLen;
      splitPrefix = true;
    }
  }
  const targetArr = splitPrefix ? bodyParts : parts;
  badgeRanges.forEach(([bs, be], bi) => {
    if (bs < cursor) return;
    if (bs > cursor) {
      targetArr.push(renderHighlightedSlice(line, cursor, bs, tagged, isActiveRow, `pre-${bi}`));
    }
    targetArr.push(
      <span key={`trh-${bi}`} dir="auto" className="log-tr-suffix">
        {renderHighlightedSlice(line, bs, be, tagged, isActiveRow, `in-${bi}`)}
      </span>
    );
    cursor = be;
  });
  if (cursor < line.length) {
    targetArr.push(renderHighlightedSlice(line, cursor, line.length, tagged, isActiveRow, "tail"));
  }
  if (splitPrefix) {
    parts.push(
      <span key="p-body" dir="auto">
        {bodyParts}
      </span>
    );
  }
  return parts;
}

const _EMPTY_PENDING_SUBSCRIBE = () => () => {};
const _EMPTY_PENDING_GET = () => "";

interface LivePendingDockProps {
  pendingLineStore?: PendingLineStore;
  pendingLine?: string;
  loggingEnabled: boolean;
  hasQuery: boolean;
  speakerFilter: string;
  fontSizePx: number;
  speakerColorMap: Map<string, string>;
  isLightTheme: boolean;
  onOpenSpeaker: (label: string) => void;
}

const LivePendingDock = React.memo(function LivePendingDock({
  pendingLineStore,
  pendingLine,
  loggingEnabled,
  hasQuery,
  speakerFilter,
  fontSizePx,
  speakerColorMap,
  isLightTheme,
  onOpenSpeaker,
}: LivePendingDockProps): React.ReactElement {
  const liveDockRef = useRef<HTMLDivElement | null>(null);
  const subscribed = useSyncExternalStore(
    pendingLineStore ? pendingLineStore.subscribe : _EMPTY_PENDING_SUBSCRIBE,
    pendingLineStore ? pendingLineStore.get : _EMPTY_PENDING_GET,
    _EMPTY_PENDING_GET
  );
  const rawPending = pendingLineStore ? subscribed : pendingLine || "";

  const visiblePendingLine = useMemo(() => {
    if (!loggingEnabled || !rawPending || hasQuery) return "";
    if (speakerFilter) {
      const parsed = parseTranscriptLine(rawPending);
      if (parsed.speaker.toLowerCase() !== speakerFilter.toLowerCase()) {
        return "";
      }
    }
    return rawPending;
  }, [hasQuery, loggingEnabled, rawPending, speakerFilter]);

  useEffect(() => {
    const el = liveDockRef.current;
    if (!el) return;
    el.scrollTop = visiblePendingLine ? el.scrollHeight : 0;
  }, [fontSizePx, visiblePendingLine]);

  return (
    <div
      ref={liveDockRef}
      className="log-live-dock"
      data-empty={visiblePendingLine ? "false" : "true"}
      aria-label="Live in-progress turn"
      aria-live="polite"
    >
      {visiblePendingLine ? (
        <>
          {renderHighlightedLine(
            visiblePendingLine,
            [],
            [],
            false,
            speakerColorMap,
            isLightTheme,
            onOpenSpeaker
          )}
          <span className="log-live-badge" title="Streaming live; polishes on sentence boundary">
            LIVE
          </span>
        </>
      ) : null}
    </div>
  );
});

interface SplitTranslatedRow {
  index: number;
  line: string;
  speaker: string;
  hasTranslation: boolean;
}

interface SplitTranslationPaneProps {
  rows: SplitTranslatedRow[];
  targetLangLabel: string;
  fontSizePx: number;
  speakerColorMap: Map<string, string>;
  isLightTheme: boolean;
  onOpenSpeaker: (label: string) => void;
  onNotify: (msg: string) => void;
}

const TR_OVERSCAN = 8;

const SplitTranslationPane = React.memo(function SplitTranslationPane({
  rows,
  targetLangLabel,
  fontSizePx,
  speakerColorMap,
  isLightTheme,
  onOpenSpeaker,
  onNotify,
}: SplitTranslationPaneProps): React.ReactElement {
  const paneRef = useRef<HTMLDivElement | null>(null);
  const [trScrollTop, setTrScrollTop] = useState(0);
  const [trHeight, setTrHeight] = useState(180);
  const [trWidth, setTrWidth] = useState(860);
  const [trFollowBottom, setTrFollowBottom] = useState(true);
  const trFollowRef = useRef(true);
  trFollowRef.current = trFollowBottom;
  const trSuppressFollowRef = useRef(false);
  const trProgrammaticTopRef = useRef<number | null>(null);
  const trSuppressRafRef = useRef<number | null>(null);

  const applyTrProgrammaticScrollTop = useCallback((el: HTMLDivElement, nextTop: number): void => {
    const safeTop = Math.max(0, nextTop);
    trSuppressFollowRef.current = true;
    el.scrollTop = safeTop;
    const appliedTop = el.scrollTop;
    trProgrammaticTopRef.current = appliedTop;
    setTrScrollTop((prev) => (Math.abs(prev - appliedTop) > 0.5 ? appliedTop : prev));
    if (trSuppressRafRef.current !== null) {
      window.cancelAnimationFrame(trSuppressRafRef.current);
    }
    trSuppressRafRef.current = window.requestAnimationFrame(() => {
      trSuppressRafRef.current = null;
      trSuppressFollowRef.current = false;
      trProgrammaticTopRef.current = null;
    });
  }, []);

  useEffect(() => {
    return () => {
      if (trSuppressRafRef.current !== null) {
        window.cancelAnimationFrame(trSuppressRafRef.current);
        trSuppressRafRef.current = null;
      }
      trSuppressFollowRef.current = false;
      trProgrammaticTopRef.current = null;
    };
  }, []);

  useEffect(() => {
    const el = paneRef.current;
    if (!el) return;
    const sync = () => {
      if (el.clientHeight > 0) setTrHeight(el.clientHeight);
      if (el.clientWidth > 0) setTrWidth(el.clientWidth);
    };
    sync();
    const ro = new ResizeObserver(sync);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const { trOffsets, trTotalHeight } = useMemo(() => {
    const n = rows.length;
    const arr = new Float64Array(n + 1);
    for (let i = 0; i < n; i += 1) {
      arr[i + 1] = arr[i] + estimateRowHeight(rows[i].line.length, trWidth, fontSizePx);
    }
    return { trOffsets: arr, trTotalHeight: arr[n] || 0 };
  }, [fontSizePx, rows, trWidth]);

  const clampedTop = Math.max(0, Math.min(trScrollTop, Math.max(0, trTotalHeight - trHeight)));
  const firstVis = findRowAtOffset(trOffsets, clampedTop, rows.length);
  const startIdx = Math.max(0, firstVis - TR_OVERSCAN);
  const bottomEdge = clampedTop + trHeight;
  let lastVis = firstVis;
  while (lastVis < rows.length && trOffsets[lastVis] < bottomEdge) {
    lastVis += 1;
  }
  const endIdx = Math.min(rows.length, lastVis + TR_OVERSCAN);
  const trSlice = useMemo(() => rows.slice(startIdx, endIdx), [endIdx, rows, startIdx]);
  const topPad = trOffsets[startIdx] || 0;
  const bottomPad = Math.max(0, trTotalHeight - (trOffsets[endIdx] || 0));

  useLayoutEffect(() => {
    const el = paneRef.current;
    if (!trFollowRef.current || !el) return;
    const targetTop = Math.max(0, el.scrollHeight - el.clientHeight);
    if (Math.abs(el.scrollTop - targetTop) > 1) {
      applyTrProgrammaticScrollTop(el, targetTop);
    }
  }, [applyTrProgrammaticScrollTop, fontSizePx, rows.length, trHeight, trSlice, trTotalHeight, trWidth]);

  return (
    <div className="log-tr-pane" aria-label={`Translation document (${targetLangLabel})`}>
      <div className="log-pane-head log-pane-head-tr">
        <span>Translation Doc · {targetLangLabel}</span>
        <span className="tabular">{rows.length} lines</span>
      </div>
      <div
        ref={paneRef}
        className="log-tr-scroll"
        onScroll={(e) => {
          const el = e.currentTarget;
          setTrScrollTop(el.scrollTop);
          const isProgrammatic =
            trSuppressFollowRef.current &&
            trProgrammaticTopRef.current !== null &&
            Math.abs(el.scrollTop - trProgrammaticTopRef.current) <= 2;
          if (!isProgrammatic) {
            if (trSuppressRafRef.current !== null) {
              window.cancelAnimationFrame(trSuppressRafRef.current);
              trSuppressRafRef.current = null;
            }
            trSuppressFollowRef.current = false;
            trProgrammaticTopRef.current = null;
            const nearBottom = el.scrollTop + el.clientHeight >= el.scrollHeight - 48;
            trFollowRef.current = nearBottom;
            setTrFollowBottom(nearBottom);
          }
        }}
      >
        {rows.length > 0 ? (
          <div style={{ minHeight: trTotalHeight, position: "relative" }}>
            {topPad > 0 ? <div style={{ height: topPad }} aria-hidden="true" /> : null}
            <div>
              {trSlice.map((trItem) => {
                const trColor = trItem.speaker ? speakerColorMap.get(trItem.speaker) : undefined;
                return (
                  <div
                    key={`tr-row-${trItem.index}`}
                    className={
                      trItem.hasTranslation
                        ? "virtual-row log-tr-row"
                        : "virtual-row log-tr-row log-tr-passthrough"
                    }
                  >
                    {renderHighlightedLine(
                      trItem.line,
                      [],
                      [],
                      false,
                      speakerColorMap,
                      isLightTheme,
                      onOpenSpeaker
                    )}
                    <div className="row-quote-actions">
                      <button
                        className="row-quote-btn"
                        type="button"
                        title="Copy translated quote snippet"
                        onClick={() => {
                          const md = formatQuoteMarkdown(trItem.line);
                          if (!md) return;
                          void copyTextToClipboard(md).then((ok) =>
                            onNotify(ok ? "Copied quote snippet." : "Could not access clipboard.")
                          );
                        }}
                      >
                        Quote
                      </button>
                      <button
                        className="row-quote-btn"
                        type="button"
                        title="Download OLED Quote Card PNG"
                        onClick={() => {
                          void import("../lib/quoteCard")
                            .then(({ downloadQuoteCardPng }) =>
                              downloadQuoteCardPng(trItem.line, trColor)
                            )
                            .then((ok) =>
                              onNotify(
                                ok ? "Saved OLED Quote Card PNG." : "Could not export Quote Card."
                              )
                            )
                            .catch(() => onNotify("Could not export Quote Card."));
                        }}
                      >
                        Card PNG
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
            {bottomPad > 0 ? <div style={{ height: bottomPad }} aria-hidden="true" /> : null}
          </div>
        ) : (
          <div className="log-tr-empty">
            Translation Doc ({targetLangLabel}) lines will appear here as utterances finish.
          </div>
        )}
      </div>
    </div>
  );
});

function defaultTranscriptFilename(): string {
  const d = new Date();
  const pad = (n: number) => String(n).padStart(2, "0");
  return `transcript-${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}-${pad(d.getHours())}${pad(d.getMinutes())}${pad(d.getSeconds())}.txt`;
}

export const VirtualLog = React.memo(function VirtualLog({
  client,
  theme,
  transcriptCount,
  transcriptRev,
  lastDelta,
  pendingLine,
  pendingLineStore,
  translateEnabled = false,
  dualLogTranslations = true,
  targetLang = "en",
  translationView = "per_turn",
  fontSizePx = 14,
  onTranslationViewChange,
  onWindowTailSync,
  loggingEnabled,
  keywordWatchEnabled,
  keywordWatchTerms,
  boundFilename,
  hasUnsaved,
  speakers,
  query,
  onQueryChange,
  speakerFilterId,
  onSpeakerFilterIdChange,
  matchesOnly,
  onMatchesOnlyChange,
  viewCacheRef,
  onOpenSpeakerInTab,
  onToggleLogging,
  onSaveTranscript,
  onClearTranscript,
  onAction,
  onNotify,
}: VirtualLogProps): React.ReactElement {
  const speakerFilter = useMemo(() => {
    if (!speakerFilterId) return "";
    const found = speakers.find((s) => s.id === speakerFilterId);
    return found ? found.label : speakerFilterId;
  }, [speakerFilterId, speakers]);

  const currentQueryKey = `${query.trim().toLowerCase()}|${speakerFilter}|${matchesOnly ? "1" : "0"}`;
  const initCache =
    viewCacheRef.current && viewCacheRef.current.queryKey === currentQueryKey
      ? viewCacheRef.current
      : null;

  const [items, setItems] = useState<TranscriptItem[]>(() => (initCache ? initCache.items : []));
  const [matchItems, setMatchItems] = useState<TranscriptItem[]>(() =>
    initCache ? initCache.matchItems : []
  );
  const [sessionTotal, setSessionTotal] = useState(() =>
    initCache ? initCache.sessionTotal : transcriptCount
  );
  const [activeMatchPos, setActiveMatchPos] = useState(() =>
    initCache ? initCache.activeMatchPos : 0
  );
  const [followBottom, setFollowBottom] = useState(() =>
    initCache ? initCache.followBottom : !query.trim()
  );
  const [saveName, setSaveName] = useState(boundFilename || "");
  const saveDialogTitleId = useId();
  const saveDialogRef = useRef<HTMLDialogElement | null>(null);
  const saveInputRef = useRef<HTMLInputElement | null>(null);
  const saveOutsidePressRef = useRef(false);
  const [scrollTop, setScrollTop] = useState(() => (initCache ? initCache.scrollTop : 0));
  const [viewportHeight, setViewportHeight] = useState(430);
  const [viewportWidth, setViewportWidth] = useState(() =>
    initCache && initCache.viewportWidth > 0 ? initCache.viewportWidth : 860
  );
  const [measureTick, setMeasureTick] = useState(0);
  const [confirmClear, setConfirmClear] = useState(false);
  const [mobileToolsOpen, setMobileToolsOpen] = useState(() => Boolean(query.trim() || speakerFilterId));
  const [inlineSpTarget, setInlineSpTarget] = useState<{ id: string; label: string; isActive: boolean } | null>(null);
  const [inlineRenameDraft, setInlineRenameDraft] = useState("");

  const confirmClearTimerRef = useRef<number | null>(null);
  const isLightTheme = theme === "Light";

  const handleOpenInlineSpeaker = useCallback(
    (spLabel: string) => {
      const found = speakers.find((s) => s.label === spLabel || s.id === spLabel);
      const id = found ? found.id : spLabel;
      const label = found ? found.label : spLabel;
      setInlineSpTarget({ id, label, isActive: Boolean(found) });
      setInlineRenameDraft("");
    },
    [speakers]
  );

  const handleClearClick = () => {
    if (!confirmClear) {
      setConfirmClear(true);
      if (confirmClearTimerRef.current !== null) {
        window.clearTimeout(confirmClearTimerRef.current);
      }
      confirmClearTimerRef.current = window.setTimeout(() => {
        confirmClearTimerRef.current = null;
        setConfirmClear(false);
      }, 4000);
      return;
    }
    if (confirmClearTimerRef.current !== null) {
      window.clearTimeout(confirmClearTimerRef.current);
      confirmClearTimerRef.current = null;
    }
    setConfirmClear(false);
    onClearTranscript();
  };

  const viewportRef = useRef<HTMLDivElement | null>(null);
  const sliceWrapRef = useRef<HTMLDivElement | null>(null);
  const searchInputRef = useRef<HTMLInputElement | null>(null);
  const preSearchFollowRef = useRef(true);
  const fetchSeqRef = useRef(0);
  const fetchAbortRef = useRef<AbortController | null>(null);
  const hasLoadedInitialRef = useRef(Boolean(initCache && initCache.items.length > 0));
  const itemsAreContiguousRef = useRef(Boolean(!query.trim() && !speakerFilter));
  const lastAppliedDeltaSeqRef = useRef(initCache ? initCache.deltaSeq : 0);
  const skipInitialFetchRef = useRef(
    Boolean(
      initCache &&
        initCache.rev === transcriptRev &&
        initCache.deltaSeq === (lastDelta?.seq ?? 0) &&
        initCache.items.length > 0
    )
  );
  const initAnchor =
    initCache &&
    !initCache.followBottom &&
    !query.trim() &&
    !speakerFilter &&
    initCache.scrollAnchor
      ? initCache.scrollAnchor
      : null;
  const pendingRestoreScrollRef = useRef<number | null>(
    initCache && !initCache.followBottom && !initAnchor ? initCache.scrollTop : null
  );
  const transcriptCountRef = useRef(transcriptCount);
  const activeMatchPosRef = useRef(initCache ? initCache.activeMatchPos : 0);
  const pendingScrollEntryRef = useRef<number | null>(null);
  const pendingAlignEntryRef = useRef<number | null>(null);
  const pendingScrollAnchorRef = useRef<PendingScrollAnchor | null>(
    (() => {
      if (!initAnchor || !initCache || initCache.items.length === 0) return null;
      const resolved = resolveScrollAnchor(initCache.items, initAnchor, targetLang);
      if (resolved.rowPos < 0) return null;
      return {
        ...initAnchor,
        intraOffset: resolved.exactRow ? initAnchor.intraOffset : 0,
        targetRowPos: resolved.rowPos,
        settlePasses: 5,
        missAttempts: 0,
      };
    })()
  );
  const lastSavedAnchorRef = useRef<ScrollAnchor | null>(initAnchor);
  const lastAutoScrollKeyRef = useRef(initCache && query.trim() ? currentQueryKey : "");
  const followBottomRef = useRef(initCache ? initCache.followBottom : !query.trim());
  const queryRef = useRef(query);
  const speakerFilterRef = useRef(speakerFilter);
  const targetLangRef = useRef(targetLang);
  const itemsRef = useRef<TranscriptItem[]>(items);
  const offsetsRef = useRef<Float64Array>(new Float64Array(1));
  const suppressFollowCheckRef = useRef(false);
  const programmaticScrollTopRef = useRef<number | null>(null);
  const suppressRafRef = useRef<number | null>(null);
  const measuredHeightsRef = useRef<Map<string, number>>(new Map());
  const lastMeasuredWidthRef = useRef(
    initCache && initCache.viewportWidth > 0 ? initCache.viewportWidth : 860
  );
  const seenHistoricalSpeakersRef = useRef<Map<string, string>>(new Map());
  const seenHistoricalItemsRef = useRef<WeakSet<TranscriptItem>>(new WeakSet());
  const visibleEndIdxRef = useRef(0);
  const syncedRevRef = useRef(
    initCache && initCache.queryKey.startsWith("||") ? initCache.rev : -1
  );
  const transcriptRevRef = useRef(transcriptRev);
  const onWindowTailSyncRef = useRef(onWindowTailSync);

  // Sync refs synchronously so pre-paint ResizeObserver callbacks never read stale state
  activeMatchPosRef.current = activeMatchPos;
  followBottomRef.current = followBottom;
  queryRef.current = query;
  speakerFilterRef.current = speakerFilter;
  targetLangRef.current = targetLang;
  itemsRef.current = items;
  transcriptCountRef.current = transcriptCount;
  transcriptRevRef.current = transcriptRev;
  onWindowTailSyncRef.current = onWindowTailSync;

  const applyProgrammaticScrollTop = useCallback((el: HTMLDivElement, nextTop: number): number => {
    const safeTop = Math.max(0, nextTop);
    suppressFollowCheckRef.current = true;
    el.scrollTop = safeTop;
    const appliedTop = el.scrollTop;
    programmaticScrollTopRef.current = appliedTop;
    setScrollTop(appliedTop);
    if (suppressRafRef.current !== null) {
      window.cancelAnimationFrame(suppressRafRef.current);
    }
    suppressRafRef.current = window.requestAnimationFrame(() => {
      suppressRafRef.current = null;
      suppressFollowCheckRef.current = false;
      programmaticScrollTopRef.current = null;
    });
    return appliedTop;
  }, []);

  const captureVisibleScrollAnchor = useCallback((): ScrollAnchor | null => {
    const vp = viewportRef.current;
    const curItems = itemsRef.current;
    if (
      !vp ||
      curItems.length === 0 ||
      !hasLoadedInitialRef.current ||
      !itemsAreContiguousRef.current ||
      followBottomRef.current ||
      queryRef.current.trim() ||
      speakerFilterRef.current ||
      pendingRestoreScrollRef.current !== null ||
      pendingScrollEntryRef.current !== null ||
      pendingAlignEntryRef.current !== null
    ) {
      return null;
    }

    let anchorPos = -1;
    let intraOffset = 0;
    const wrap = sliceWrapRef.current;
    if (wrap && wrap.children.length > 0 && vp.clientHeight > 0) {
      const vpRect = vp.getBoundingClientRect();
      const vpTop = vpRect.top + vp.clientTop;
      for (let i = 0; i < wrap.children.length; i += 1) {
        const node = wrap.children[i] as HTMLElement;
        const rect = node.getBoundingClientRect();
        if (rect.height > 0 && rect.bottom > vpTop + 1) {
          const pos = Number(node.dataset.rowPos);
          if (!Number.isNaN(pos) && pos >= 0 && pos < curItems.length) {
            anchorPos = pos;
            intraOffset = vpTop - rect.top;
            break;
          }
        }
      }
    }

    if (anchorPos < 0) {
      const curOffsets = offsetsRef.current;
      const clampedTop = Math.max(0, vp.scrollTop);
      anchorPos = findRowAtOffset(curOffsets, clampedTop, curItems.length);
      const rowTop = anchorPos < curOffsets.length ? curOffsets[anchorPos] : 0;
      intraOffset = Math.max(0, clampedTop - rowTop);
    }

    return buildScrollAnchor(curItems, anchorPos, intraOffset, targetLangRef.current);
  }, []);

  const armPendingScrollAnchor = useCallback(
    (anchor: ScrollAnchor | null, nextItems: TranscriptItem[]) => {
      if (!anchor || nextItems.length === 0) {
        pendingScrollAnchorRef.current = null;
        return;
      }
      const resolved = resolveScrollAnchor(nextItems, anchor, targetLangRef.current);
      if (resolved.rowPos < 0) {
        pendingScrollAnchorRef.current = null;
        return;
      }
      pendingScrollAnchorRef.current = {
        ...anchor,
        intraOffset: resolved.exactRow ? anchor.intraOffset : 0,
        targetRowPos: resolved.rowPos,
        settlePasses: 5,
        missAttempts: 0,
      };
    },
    []
  );

  useEffect(() => {
    // Avoid synchronous DOM getBoundingClientRect() on every render in !followBottom;
    // unmount useLayoutEffect cleanup captures the exact live DOM anchor right before tab switch.
    const savedAnchor =
      followBottom || query.trim() || speakerFilter || items.length === 0
        ? null
        : (pendingScrollAnchorRef.current ?? lastSavedAnchorRef.current);
    lastSavedAnchorRef.current = savedAnchor;
    viewCacheRef.current = {
      items,
      matchItems,
      sessionTotal,
      activeMatchPos,
      followBottom,
      scrollTop,
      scrollAnchor: savedAnchor,
      viewportWidth,
      rev: syncedRevRef.current,
      deltaSeq: lastAppliedDeltaSeqRef.current,
      queryKey: currentQueryKey,
    };
  }, [
    activeMatchPos,
    currentQueryKey,
    followBottom,
    items,
    matchItems,
    query,
    scrollTop,
    sessionTotal,
    speakerFilter,
    viewCacheRef,
    viewportWidth,
  ]);

  // Capture exact live DOM anchor right before unmount (useLayoutEffect cleanup runs before refs are cleared)
  useLayoutEffect(() => {
    return () => {
      if (
        viewCacheRef.current &&
        !followBottomRef.current &&
        !queryRef.current.trim() &&
        !speakerFilterRef.current
      ) {
        const liveAnchor =
          pendingScrollAnchorRef.current ?? captureVisibleScrollAnchor() ?? lastSavedAnchorRef.current;
        if (liveAnchor) {
          viewCacheRef.current.scrollAnchor = liveAnchor;
        }
      }
    };
  }, [captureVisibleScrollAnchor, viewCacheRef]);

  const scrollToBottomPinned = useCallback(
    (el: HTMLDivElement) => {
      pendingAlignEntryRef.current = null;
      pendingScrollAnchorRef.current = null;
      lastSavedAnchorRef.current = null;
      const maxScroll = Math.max(0, el.scrollHeight - el.clientHeight);
      applyProgrammaticScrollTop(el, maxScroll);
    },
    [applyProgrammaticScrollTop]
  );

  useEffect(() => {
    return () => {
      if (suppressRafRef.current !== null) {
        window.cancelAnimationFrame(suppressRafRef.current);
        suppressRafRef.current = null;
      }
      if (confirmClearTimerRef.current !== null) {
        window.clearTimeout(confirmClearTimerRef.current);
        confirmClearTimerRef.current = null;
      }
      if (fetchAbortRef.current !== null) {
        fetchAbortRef.current.abort();
        fetchAbortRef.current = null;
      }
      suppressFollowCheckRef.current = false;
      programmaticScrollTopRef.current = null;
    };
  }, []);

  useEffect(() => {
    if (boundFilename && !saveName) {
      setSaveName(boundFilename);
    }
  }, [boundFilename, saveName]);

  const speakerColorMap = useMemo(() => {
    const m = new Map<string, string>();
    for (const sp of speakers) {
      if (sp.color) {
        m.set(sp.label, sp.color);
        m.set(sp.id, sp.color);
      }
    }
    return m;
  }, [speakers]);

  const compiledKw = useMemo(
    () => (keywordWatchEnabled ? compileKeywordWatch(keywordWatchTerms) : null),
    [keywordWatchEnabled, keywordWatchTerms]
  );
  const isSearchingNow = Boolean(query.trim());
  const kwSig = useMemo(() => (compiledKw ? fnv1a32(compiledKw.key) : "0"), [compiledKw]);
  const trModeSig =
    translateEnabled && !isSearchingNow
      ? `1:${(targetLang || "en").toLowerCase()}:${translationView}:${fontSizePx}`
      : `0:${fontSizePx}`;
  const targetLangCode = (targetLang || "en").toUpperCase();
  const targetLangLabel = useMemo(() => {
    const code = (targetLang || "en").toLowerCase();
    const found = SUBTITLE_LANG_OPTIONS.find(([c]) => c === code);
    return found ? `${found[1]} (${code.toUpperCase()})` : code.toUpperCase();
  }, [targetLang]);

  // Complete time-tagged Translation Doc rows (with seamless same-language pass-through)
  const translatedRows = useMemo(() => {
    if (!translateEnabled || translationView !== "split_docs") return [];
    const out: SplitTranslatedRow[] = [];
    for (const it of items) {
      const split = getCachedSplit(it, targetLang);
      if (split.translatedLine) {
        out.push({
          index: it.index,
          line: split.translatedLine,
          speaker: getCachedParse(it).speaker,
          hasTranslation: split.hasTranslation,
        });
      }
    }
    return out;
  }, [items, targetLang, translateEnabled, translationView]);

  useEffect(() => {
    measuredHeightsRef.current.clear();
    setMeasureTick((t) => t + 1);
  }, [kwSig, trModeSig]);

  const fetchWindow = useCallback(
    async (focusEntryIndex?: number) => {
      const reqId = ++fetchSeqRef.current;
      if (fetchAbortRef.current !== null) {
        fetchAbortRef.current.abort();
      }
      const abortCtrl = new AbortController();
      fetchAbortRef.current = abortCtrl;
      const sig = abortCtrl.signal;
      try {
        const qTrim = query.trim();
        const hasSearch = Boolean(qTrim);
        if (hasSearch || speakerFilter) {
          pendingScrollAnchorRef.current = null;
          const res = await client.fetchTranscript({
            query: qTrim,
            speaker: speakerFilter,
            offset: 0,
            limit: 2000,
            signal: sig,
          });
          if (reqId !== fetchSeqRef.current) return;
          syncedRevRef.current = -1;
          setSessionTotal(res.session_total);
          setMatchItems(res.items);
          hasLoadedInitialRef.current = true;
          itemsAreContiguousRef.current = false;

          const anchorEntry =
            focusEntryIndex !== undefined
              ? focusEntryIndex
              : res.items.length > 0
                ? res.items[Math.min(activeMatchPosRef.current, res.items.length - 1)].index
                : -1;

          if (matchesOnly || !hasSearch) {
            setItems(res.items);
          } else {
            let contextItems: TranscriptItem[] = [];
            if (!speakerFilter) {
              const ctxOffset =
                anchorEntry >= 0
                  ? Math.max(0, anchorEntry - 1000)
                  : Math.max(0, res.session_total - 2000);
              const allRes = await client.fetchTranscript({
                offset: ctxOffset,
                limit: 2000,
                signal: sig,
              });
              if (reqId !== fetchSeqRef.current) return;
              contextItems = allRes.items;
            } else {
              let pageOffset = 0;
              let foundPage: TranscriptItem[] = [];
              for (let page = 0; page < 25; page += 1) {
                const spRes = await client.fetchTranscript({
                  speaker: speakerFilter,
                  offset: pageOffset,
                  limit: 2000,
                  signal: sig,
                });
                if (reqId !== fetchSeqRef.current) return;
                foundPage = spRes.items;
                if (
                  anchorEntry < 0 ||
                  spRes.items.some((it) => it.index === anchorEntry) ||
                  pageOffset + 2000 >= spRes.total ||
                  spRes.items.length === 0
                ) {
                  break;
                }
                pageOffset += 2000;
              }
              contextItems = foundPage;
            }
            const spanByIdx = new Map<number, [number, number][]>();
            for (const m of res.items) {
              spanByIdx.set(m.index, m.spans);
            }
            setItems(
              contextItems.map((row) => ({
                ...row,
                spans: spanByIdx.get(row.index) || [],
              }))
            );
          }

          if (hasSearch && res.items.length > 0) {
            const autoKey = `${qTrim.toLowerCase()}|${speakerFilter}|${matchesOnly ? "1" : "0"}`;
            if (focusEntryIndex !== undefined) {
              pendingScrollEntryRef.current = focusEntryIndex;
            } else if (lastAutoScrollKeyRef.current !== autoKey) {
              lastAutoScrollKeyRef.current = autoKey;
              pendingScrollEntryRef.current = res.items[0].index;
            }
          } else {
            lastAutoScrollKeyRef.current = "";
          }
        } else {
          const fetchRev = transcriptRevRef.current;
          const offset = Math.max(0, transcriptCountRef.current - 2000);
          const res = await client.fetchTranscript({ offset, limit: 2000, signal: sig });
          if (reqId !== fetchSeqRef.current) return;
          if (res.items.length === 0) {
            pendingScrollAnchorRef.current = null;
          } else {
            const anchor = pendingScrollAnchorRef.current ?? captureVisibleScrollAnchor();
            armPendingScrollAnchor(anchor, res.items);
          }
          syncedRevRef.current = fetchRev;
          setSessionTotal(res.session_total);
          setItems(res.items);
          setMatchItems([]);
          lastAutoScrollKeyRef.current = "";
          hasLoadedInitialRef.current = true;
          itemsAreContiguousRef.current = true;
          onWindowTailSyncRef.current?.(res.items.length > 30 ? res.items.slice(-30) : res.items);
        }
      } catch {
        // Ignore aborted errors; on non-aborted unfiltered fetch failures release App hydration latch
        if (reqId === fetchSeqRef.current && !sig.aborted && !query.trim() && !speakerFilter) {
          onWindowTailSyncRef.current?.(null);
        }
      } finally {
        if (fetchAbortRef.current === abortCtrl) {
          fetchAbortRef.current = null;
        }
      }
    },
    [
      armPendingScrollAnchor,
      captureVisibleScrollAnchor,
      client,
      matchesOnly,
      query,
      speakerFilter,
    ]
  );

  useEffect(() => {
    if (skipInitialFetchRef.current) {
      skipInitialFetchRef.current = false;
      return;
    }
    const timer = window.setTimeout(() => {
      void fetchWindow();
    }, query ? 90 : 20);
    return () => window.clearTimeout(timer);
  }, [fetchWindow, transcriptRev, query]);

  // Apply 0-HTTP WebSocket tail deltas directly in live unfiltered mode
  useEffect(() => {
    if (!lastDelta || lastDelta.seq === lastAppliedDeltaSeqRef.current) return;
    lastAppliedDeltaSeqRef.current = lastDelta.seq;

    if (query.trim() || speakerFilter) {
      const timer = window.setTimeout(() => {
        void fetchWindow();
      }, 40);
      return () => window.clearTimeout(timer);
    }

    if (lastDelta.action === "clear" || lastDelta.count === 0) {
      fetchSeqRef.current += 1;
      if (fetchAbortRef.current !== null) {
        fetchAbortRef.current.abort();
        fetchAbortRef.current = null;
      }
      pendingScrollAnchorRef.current = null;
      setSessionTotal(0);
      setItems([]);
      setMatchItems([]);
      hasLoadedInitialRef.current = true;
      itemsAreContiguousRef.current = true;
      return;
    }

    if (
      !hasLoadedInitialRef.current ||
      !itemsAreContiguousRef.current ||
      fetchAbortRef.current !== null
    ) {
      void fetchWindow();
      return;
    }

    const prev = itemsRef.current;
    const firstIdx = prev.length > 0 ? prev[0].index : 0;
    const nextExpectedIdx = prev.length > 0 ? prev[prev.length - 1].index + 1 : 0;
    const isContiguous =
      prev.length === 0 || nextExpectedIdx - firstIdx === prev.length;
    if (
      !isContiguous ||
      (prev.length === 0 && lastDelta.tailOffset !== 0) ||
      (prev.length > 0 &&
        (lastDelta.tailOffset < firstIdx || lastDelta.tailOffset > nextExpectedIdx))
    ) {
      setSessionTotal(lastDelta.count);
      void fetchWindow();
      return;
    }

    const keepCount = Math.max(0, lastDelta.tailOffset - firstIdx);
    const nextRows: TranscriptItem[] = prev.slice(0, keepCount);
    for (let i = 0; i < lastDelta.tailLines.length; i += 1) {
      nextRows.push({
        index: lastDelta.tailOffset + i,
        line: lastDelta.tailLines[i],
        spans: [],
      });
    }
    const trimmedHead = nextRows.length > 2000 ? nextRows.length - 2000 : 0;
    const finalRows = trimmedHead > 0 ? nextRows.slice(trimmedHead) : nextRows;

    if (!followBottomRef.current) {
      const visEndEntryIdx =
        prev.length > 0
          ? prev[Math.min(prev.length - 1, Math.max(0, visibleEndIdxRef.current))]?.index ?? Infinity
          : Infinity;
      if (trimmedHead > 0 || lastDelta.tailOffset <= visEndEntryIdx) {
        const anchor = pendingScrollAnchorRef.current ?? captureVisibleScrollAnchor();
        if (anchor !== null && (trimmedHead > 0 || lastDelta.tailOffset <= anchor.oldIndex)) {
          armPendingScrollAnchor(anchor, finalRows);
        }
      }
    }

    setSessionTotal(lastDelta.count);
    setItems(finalRows);
  }, [armPendingScrollAnchor, captureVisibleScrollAnchor, fetchWindow, lastDelta, query, speakerFilter]);

  useEffect(() => {
    const el = viewportRef.current;
    if (!el) return;
    const syncViewportSize = () => {
      const nextH = el.clientHeight;
      const nextW = el.clientWidth;
      if (nextW > 0 && Math.abs(nextW - lastMeasuredWidthRef.current) >= 4) {
        lastMeasuredWidthRef.current = nextW;
        measuredHeightsRef.current.clear();
        setViewportWidth(nextW);
      }
      if (nextH > 0) {
        setViewportHeight(nextH);
        if (followBottomRef.current && !queryRef.current.trim()) {
          scrollToBottomPinned(el);
        }
      }
    };
    syncViewportSize();
    const ro = new ResizeObserver(syncViewportSize);
    ro.observe(el);
    return () => ro.disconnect();
  }, [scrollToBottomPinned]);

  useEffect(() => {
    if (items.length === 0) {
      measuredHeightsRef.current.clear();
      pendingScrollAnchorRef.current = null;
    }
  }, [items.length]);

  const { offsets, totalHeight } = useMemo(() => {
    void measureTick;
    const n = items.length;
    const arr = new Float64Array(n + 1);
    const cache = measuredHeightsRef.current;
    const activeTr = translateEnabled && !query.trim();
    for (let i = 0; i < n; i += 1) {
      const it = items[i];
      const cachedH = cache.get(rowMeasureKey(it, kwSig, trModeSig));
      const h =
        cachedH !== undefined
          ? cachedH
          : estimateItemHeight(it, viewportWidth, fontSizePx, activeTr, targetLang, translationView);
      arr[i + 1] = arr[i] + h;
    }
    return { offsets: arr, totalHeight: arr[n] || 0 };
  }, [
    fontSizePx,
    items,
    kwSig,
    measureTick,
    query,
    targetLang,
    trModeSig,
    translateEnabled,
    translationView,
    viewportWidth,
  ]);

  offsetsRef.current = offsets;

  const scrollToEntryIndex = useCallback(
    (entryIndex: number): boolean => {
      const rowPos = items.findIndex((it) => it.index === entryIndex);
      if (rowPos < 0 || !viewportRef.current) return false;
      const el = viewportRef.current;
      const targetTop = Math.max(0, offsets[rowPos] - Math.floor(el.clientHeight / 3));
      pendingScrollAnchorRef.current = null;
      pendingAlignEntryRef.current = entryIndex;
      el.scrollTop = targetTop;
      setScrollTop(targetTop);
      return true;
    },
    [items, offsets]
  );

  useEffect(() => {
    if (pendingRestoreScrollRef.current !== null && viewportRef.current && items.length > 0) {
      const targetTop = pendingRestoreScrollRef.current;
      pendingRestoreScrollRef.current = null;
      pendingScrollAnchorRef.current = null;
      applyProgrammaticScrollTop(viewportRef.current, targetTop);
      return;
    }
    if (pendingScrollEntryRef.current !== null) {
      const target = pendingScrollEntryRef.current;
      if (scrollToEntryIndex(target)) {
        pendingScrollEntryRef.current = null;
      }
      return;
    }
    if (followBottom && !query.trim() && viewportRef.current) {
      scrollToBottomPinned(viewportRef.current);
    }
  }, [
    applyProgrammaticScrollTop,
    followBottom,
    items.length,
    query,
    scrollToBottomPinned,
    scrollToEntryIndex,
    totalHeight,
    viewportHeight,
  ]);

  const jumpMatch = useCallback(
    (delta: number) => {
      if (!matchItems.length) return;
      const next = (activeMatchPos + delta + matchItems.length) % matchItems.length;
      setActiveMatchPos(next);
      const targetIdx = matchItems[next].index;
      if (!scrollToEntryIndex(targetIdx)) {
        void fetchWindow(targetIdx);
      }
    },
    [activeMatchPos, fetchWindow, matchItems, scrollToEntryIndex]
  );

  useEffect(() => {
    if (matchItems.length > 0) {
      const clamped = Math.min(activeMatchPos, matchItems.length - 1);
      setActiveMatchPos(clamped);
    } else {
      setActiveMatchPos(0);
    }
  }, [activeMatchPos, matchItems.length]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "f") {
        e.preventDefault();
        setMobileToolsOpen(true);
        window.requestAnimationFrame(() => {
          searchInputRef.current?.focus();
          searchInputRef.current?.select();
        });
      } else if (e.key === "F3" && query.trim()) {
        e.preventDefault();
        jumpMatch(e.shiftKey ? -1 : 1);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [jumpMatch, query]);

  const handleQueryChange = (nextVal: string) => {
    const hadQuery = Boolean(query.trim());
    const hasQuery = Boolean(nextVal.trim());
    pendingScrollAnchorRef.current = null;
    if (!hadQuery && hasQuery) {
      preSearchFollowRef.current = followBottom;
      followBottomRef.current = false;
      setFollowBottom(false);
    } else if (hadQuery && !hasQuery) {
      pendingAlignEntryRef.current = null;
      followBottomRef.current = preSearchFollowRef.current;
      setFollowBottom(preSearchFollowRef.current);
    }
    queryRef.current = nextVal;
    onQueryChange(nextVal);
    setActiveMatchPos(0);
  };

  const handleScroll = (e: React.UIEvent<HTMLDivElement>) => {
    const el = e.currentTarget;
    setScrollTop(el.scrollTop);
    const isProgrammatic =
      suppressFollowCheckRef.current &&
      programmaticScrollTopRef.current !== null &&
      Math.abs(el.scrollTop - programmaticScrollTopRef.current) <= 1.5;
    if (!isProgrammatic) {
      if (suppressRafRef.current !== null) {
        window.cancelAnimationFrame(suppressRafRef.current);
        suppressRafRef.current = null;
      }
      suppressFollowCheckRef.current = false;
      programmaticScrollTopRef.current = null;
      pendingScrollAnchorRef.current = null;
      lastSavedAnchorRef.current = null;
      if (!query.trim()) {
        const nearBottom = el.scrollTop + el.clientHeight >= el.scrollHeight - DEFAULT_ROW_HEIGHT * 2;
        followBottomRef.current = nearBottom;
        setFollowBottom(nearBottom);
      }
    }
  };

  const formatActiveViewText = useCallback(
    (sourceItems: TranscriptItem[]): string => {
      if (!translateEnabled) {
        return sourceItems.map((it) => it.line).join("\n");
      }
      if (translationView === "translation_only") {
        return sourceItems
          .map((it) => splitTranscriptTranslation(it.line, targetLang).translatedLine)
          .join("\n");
      }
      if (translationView === "original") {
        return sourceItems
          .map((it) => splitTranscriptTranslation(it.line, targetLang).nativeLine)
          .join("\n");
      }
      if (translationView === "split_docs") {
        const trBlock = sourceItems
          .map((it) => splitTranscriptTranslation(it.line, targetLang).translatedLine)
          .join("\n");
        const origBlock = sourceItems
          .map((it) => splitTranscriptTranslation(it.line, targetLang).nativeLine)
          .join("\n");
        return `=== Translation (${targetLangLabel}) ===\n${trBlock}\n\n=== Original Master ===\n${origBlock}`;
      }
      return sourceItems
        .map((it) => {
          const sp = splitTranscriptTranslation(it.line, targetLang);
          return sp.hasTranslation
            ? `${sp.nativeLine}\n  [${targetLangCode}] ${sp.translatedBody}`
            : sp.nativeLine;
        })
        .join("\n");
    },
    [targetLang, targetLangCode, targetLangLabel, translateEnabled, translationView]
  );

  const openSaveDialog = useCallback(() => {
    const initial = (boundFilename || "").trim() || defaultTranscriptFilename();
    setSaveName(initial);
    const dlg = saveDialogRef.current;
    if (!dlg) {
      onSaveTranscript(initial);
      return;
    }
    if (!dlg.open) {
      dlg.showModal();
    }
    window.requestAnimationFrame(() => {
      const inp = saveInputRef.current;
      if (!inp) return;
      inp.focus();
      const dotIdx = inp.value.toLowerCase().endsWith(".txt") ? inp.value.length - 4 : inp.value.length;
      inp.setSelectionRange(0, Math.max(0, dotIdx));
    });
  }, [boundFilename, onSaveTranscript]);

  const closeSaveDialog = useCallback(() => {
    const dlg = saveDialogRef.current;
    if (dlg && dlg.open) {
      dlg.close();
    }
  }, []);

  const handleSaveSubmit = useCallback(
    (e: React.FormEvent<HTMLFormElement>) => {
      e.preventDefault();
      const chosen = saveName.trim() || boundFilename || defaultTranscriptFilename();
      onSaveTranscript(chosen);
      closeSaveDialog();
    },
    [boundFilename, closeSaveDialog, onSaveTranscript, saveName]
  );

  const downloadTranscriptCopy = useCallback(() => {
    const payload = formatActiveViewText(items);
    if (!payload) {
      onNotify("No transcript lines available to download.");
      return;
    }
    const raw = (saveName.trim() || boundFilename || defaultTranscriptFilename())
      .replace(/[\x00-\x1f\\/:*?"<>|]+/g, "-")
      .trim();
    const cleaned = raw && !/^\.+$/.test(raw) && !/^\.+\.txt$/i.test(raw) ? raw : defaultTranscriptFilename();
    const fname = cleaned.toLowerCase().endsWith(".txt") ? cleaned : `${cleaned}.txt`;
    const blob = new Blob([`${payload}\n`], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = fname;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    closeSaveDialog();
    onNotify(`Downloaded ${fname}`);
  }, [boundFilename, closeSaveDialog, formatActiveViewText, items, onNotify, saveName]);

  const isPointerOutsideDialog = (e: React.PointerEvent<HTMLDialogElement>, dlg: HTMLDialogElement): boolean => {
    const r = dlg.getBoundingClientRect();
    return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
  };

  const exportActiveView = () => {
    const payload = formatActiveViewText(items);
    if (!payload) {
      onNotify("No transcript lines available to export.");
      return;
    }
    const baseStem = (boundFilename || saveName || "transcript-session").replace(/\.txt$/i, "");
    const suffix = !translateEnabled
      ? ""
      : translationView === "translation_only"
        ? `.${(targetLang || "en").toLowerCase()}`
        : translationView === "original"
          ? ".original"
          : translationView === "split_docs"
            ? `.split-${(targetLang || "en").toLowerCase()}`
            : `.per-turn-${(targetLang || "en").toLowerCase()}`;
    const fname = `${baseStem}${suffix}.txt`;
    const blob = new Blob([`${payload}\n`], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = fname;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    onNotify(`Exported active view to ${fname}`);
  };

  const activeEntryIdx =
    query.trim() && matchItems.length > 0
      ? matchItems[Math.min(activeMatchPos, matchItems.length - 1)]?.index ?? -1
      : -1;

  const clampedScrollTop = Math.max(0, Math.min(scrollTop, Math.max(0, totalHeight - viewportHeight)));
  const firstVis = findRowAtOffset(offsets, clampedScrollTop, items.length);
  const startIdx = Math.max(0, firstVis - OVERSCAN);
  const bottomEdge = clampedScrollTop + viewportHeight;
  let lastVis = firstVis;
  while (lastVis < items.length && offsets[lastVis] < bottomEdge) {
    lastVis += 1;
  }
  const endIdx = Math.min(items.length, lastVis + OVERSCAN);
  visibleEndIdxRef.current = endIdx;
  const slice = useMemo(() => items.slice(startIdx, endIdx), [endIdx, items, startIdx]);
  const topSpacerPx = offsets[startIdx] || 0;
  const bottomSpacerPx = Math.max(0, totalHeight - (offsets[endIdx] || 0));

  useLayoutEffect(() => {
    const wrap = sliceWrapRef.current;
    const vp = viewportRef.current;
    if (!wrap || slice.length === 0) return;
    const cache = measuredHeightsRef.current;
    const activeTr = translateEnabled && !query.trim();
    let changed = false;
    let deltaAbove = 0;
    const alignTarget = pendingAlignEntryRef.current;
    const pendingAnchor = pendingScrollAnchorRef.current;
    let alignedNode: HTMLElement | null = null;
    let anchorNode: HTMLElement | null = null;

    const children = wrap.children;
    for (let i = 0; i < children.length; i += 1) {
      const node = children[i] as HTMLElement;
      const key = node.dataset.rowKey;
      const rowIdx = Number(node.dataset.rowPos);
      if (alignTarget !== null && node.dataset.entryIndex === String(alignTarget)) {
        alignedNode = node;
      }
      if (pendingAnchor !== null && rowIdx === pendingAnchor.targetRowPos) {
        anchorNode = node;
      }
      if (!key) continue;
      const prev = cache.get(key);
      // Skip forced synchronous layout on rows already measured at the current width/mode
      if (prev !== undefined) continue;
      const h = node.getBoundingClientRect().height;
      if (h > 0) {
        const item = slice[i];
        const baseline = item
          ? estimateItemHeight(
              item,
              viewportWidth,
              fontSizePx,
              activeTr,
              targetLang,
              translationView
            )
          : h;
        cache.set(key, h);
        changed = true;
        if (!Number.isNaN(rowIdx) && rowIdx < firstVis) {
          deltaAbove += h - baseline;
        }
      }
    }

    // Prune dead keys only (never evict live rows) when edits/remaps orphan stale hashes
    const maxCacheEntries = Math.max(4096, items.length * 2);
    if (cache.size > maxCacheEntries) {
      const liveKeys = new Set<string>();
      for (let i = 0; i < items.length; i += 1) {
        liveKeys.add(rowMeasureKey(items[i], kwSig, trModeSig));
      }
      for (const staleKey of cache.keys()) {
        if (!liveKeys.has(staleKey)) {
          cache.delete(staleKey);
        }
      }
    }

    if (vp && alignedNode) {
      const vpRect = vp.getBoundingClientRect();
      const nodeRect = alignedNode.getBoundingClientRect();
      const desiredTop = Math.max(
        0,
        vp.scrollTop + (nodeRect.top - vpRect.top) - Math.floor(vp.clientHeight / 3)
      );
      if (Math.abs(desiredTop - vp.scrollTop) > 2) {
        vp.scrollTop = desiredTop;
        setScrollTop(desiredTop);
      }
      pendingAlignEntryRef.current = null;
    } else if (
      vp &&
      pendingAnchor !== null &&
      !followBottomRef.current &&
      alignTarget === null &&
      pendingRestoreScrollRef.current === null
    ) {
      if (pendingAnchor.targetRowPos < 0 || pendingAnchor.targetRowPos >= items.length) {
        pendingScrollAnchorRef.current = null;
      } else if (anchorNode) {
        const vpRect = vp.getBoundingClientRect();
        const vpTop = vpRect.top + vp.clientTop;
        const nodeRect = anchorNode.getBoundingClientRect();
        const effIntra = Math.max(
          -vp.clientHeight,
          Math.min(pendingAnchor.intraOffset, Math.max(0, nodeRect.height - 4))
        );
        const desiredTop = Math.max(
          0,
          vp.scrollTop + (nodeRect.top - vpTop) + effIntra
        );
        const prevScrollTop = vp.scrollTop;
        let didScroll = false;
        if (Math.abs(desiredTop - prevScrollTop) > 0.5) {
          const appliedTop = applyProgrammaticScrollTop(vp, desiredTop);
          didScroll = Math.abs(appliedTop - prevScrollTop) > 0.5;
        }
        if ((changed || didScroll) && pendingAnchor.settlePasses > 1) {
          pendingAnchor.settlePasses -= 1;
        } else {
          pendingScrollAnchorRef.current = null;
        }
      } else if (pendingAnchor.missAttempts >= 4) {
        pendingScrollAnchorRef.current = null;
      } else {
        pendingAnchor.missAttempts += 1;
        const prevVpTop = vp.scrollTop;
        const maxEstTop = Math.max(0, Math.max(totalHeight, vp.scrollHeight) - vp.clientHeight);
        const estTop = Math.max(
          0,
          Math.min(
            offsets[pendingAnchor.targetRowPos] + pendingAnchor.intraOffset,
            maxEstTop
          )
        );
        const appliedTop = applyProgrammaticScrollTop(vp, estTop);
        if (
          Math.abs(appliedTop - prevVpTop) < 0.5 &&
          Math.abs(appliedTop - scrollTop) < 0.5 &&
          !changed
        ) {
          pendingScrollAnchorRef.current = null;
        }
      }
    } else if (
      vp &&
      !followBottomRef.current &&
      alignTarget === null &&
      pendingRestoreScrollRef.current === null &&
      Math.abs(deltaAbove) > 0.5
    ) {
      applyProgrammaticScrollTop(vp, Math.max(0, vp.scrollTop + deltaAbove));
    }

    if (changed) {
      // Bound cache size cleanly via FIFO eviction so visible rows are never wiped
      while (cache.size > 4000) {
        const oldest = cache.keys().next().value;
        if (oldest === undefined) break;
        cache.delete(oldest);
      }
      setMeasureTick((t) => t + 1);
    }
  }, [
    applyProgrammaticScrollTop,
    firstVis,
    fontSizePx,
    items.length,
    offsets,
    query,
    scrollTop,
    slice,
    targetLang,
    totalHeight,
    translateEnabled,
    translationView,
    viewportWidth,
  ]);

  const historicalSpeakers = useMemo(() => {
    const activeNames = new Set<string>();
    for (const sp of speakers) {
      activeNames.add(sp.label.trim().toLowerCase());
      activeNames.add(sp.id.trim().toLowerCase());
    }
    const seen = seenHistoricalSpeakersRef.current;
    let seenItems = seenHistoricalItemsRef.current;
    if (sessionTotal === 0) {
      seen.clear();
      seenItems = new WeakSet<TranscriptItem>();
      seenHistoricalItemsRef.current = seenItems;
    }
    for (const it of items) {
      if (seenItems.has(it)) continue;
      seenItems.add(it);
      const spName = getCachedParse(it).speaker.trim();
      if (!spName) continue;
      const low = spName.toLowerCase();
      if (!seen.has(low)) {
        seen.set(low, spName);
      }
    }
    const out: string[] = [];
    for (const [low, spName] of seen.entries()) {
      if (!activeNames.has(low)) {
        out.push(spName);
      }
    }
    out.sort((a, b) => a.localeCompare(b, undefined, { numeric: true, sensitivity: "base" }));
    return out;
  }, [items, sessionTotal, speakers]);

  return (
    <section
      className="panel panel-log"
      aria-label="Transcript and live log"
      style={{ "--transcript-fs": `${fontSizePx}px` } as React.CSSProperties}
    >
      <div className="log-mobile-head">
        <button
          className={loggingEnabled ? "btn btn-primary" : "btn"}
          type="button"
          onClick={onToggleLogging}
        >
          {loggingEnabled ? "Stop logging" : "Start logging"}
        </button>
        <button
          className="btn log-tools-toggle"
          type="button"
          aria-expanded={mobileToolsOpen}
          onClick={() => setMobileToolsOpen((v) => !v)}
        >
          {mobileToolsOpen ? "Hide tools" : "Tools & Search"}
        </button>
      </div>

      <div className={mobileToolsOpen ? "log-controls-wrap log-controls-open" : "log-controls-wrap"}>
      <div className="log-toolbar" role="toolbar" aria-label="Transcript actions and search">
        <button
          className={loggingEnabled ? "btn btn-primary log-desktop-logging-btn" : "btn log-desktop-logging-btn"}
          type="button"
          onClick={onToggleLogging}
        >
          {loggingEnabled ? "Stop logging" : "Start logging"}
        </button>

        <div className="search-input-wrap log-toolbar-search">
          <IconSearch />
          <input
            ref={searchInputRef}
            id="log-search"
            name="log-search"
            className="input"
            type="search"
            aria-label="Search full session transcript"
            value={query}
            onChange={(e) => handleQueryChange(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && query.trim()) {
                e.preventDefault();
                jumpMatch(e.shiftKey ? -1 : 1);
              } else if (e.key === "Escape") {
                e.preventDefault();
                handleQueryChange("");
              }
            }}
            placeholder="Search full session (Ctrl+F, Enter to jump, Esc to clear)"
          />
        </div>

        <select
          id="log-speaker-filter"
          name="log-speaker-filter"
          className="select log-speaker-select"
          aria-label="Filter by speaker"
          value={speakerFilterId}
          onChange={(e) => onSpeakerFilterIdChange(e.target.value)}
        >
          <option value="">All speakers</option>
          {speakerFilterId &&
          !speakers.some((sp) => sp.id === speakerFilterId) &&
          !historicalSpeakers.includes(speakerFilterId) ? (
            <option value={speakerFilterId}>{speakerFilter}</option>
          ) : null}
          {speakers.length > 0 ? (
            <optgroup label="Active session speakers">
              {speakers.map((sp) => (
                <option key={sp.id} value={sp.id}>
                  {sp.label}
                </option>
              ))}
            </optgroup>
          ) : null}
          {historicalSpeakers.length > 0 ? (
            <optgroup label="Earlier in transcript">
              {historicalSpeakers.map((spName) => (
                <option key={`hist::${spName}`} value={spName}>
                  {spName}
                </option>
              ))}
            </optgroup>
          ) : null}
        </select>

        <div className="segmented" role="group" aria-label="Search display mode">
          <button
            type="button"
            aria-pressed={!matchesOnly}
            onClick={() => onMatchesOnlyChange(false)}
          >
            Context
          </button>
          <button
            type="button"
            aria-pressed={matchesOnly}
            onClick={() => onMatchesOnlyChange(true)}
          >
            Filter
          </button>
        </div>

        <div className="log-search-nav" role="group" aria-label="Search match navigation">
          <button
            className="btn"
            type="button"
            disabled={!matchItems.length}
            onClick={() => jumpMatch(-1)}
            aria-label="Previous match"
          >
            Prev
          </button>
          <button
            className="btn"
            type="button"
            disabled={!matchItems.length}
            onClick={() => jumpMatch(1)}
            aria-label="Next match"
          >
            Next
          </button>
        </div>

        <button
          className="btn"
          type="button"
          onClick={openSaveDialog}
        >
          Save Transcript
        </button>

        {translateEnabled ? (
          <button
            className="btn"
            type="button"
            title="Download a .txt file matching the active view tab"
            onClick={exportActiveView}
          >
            Export view
          </button>
        ) : null}

        <button className="btn btn-danger" type="button" onClick={handleClearClick}>
          {confirmClear ? "Confirm clear?" : "Clear"}
        </button>
      </div>
      </div>

      {translateEnabled ? (
        <div className="log-view-bar" role="region" aria-label="Transcript translation view">
          <div className="segmented log-view-tabs" role="group" aria-label="Transcript view mode">
            {(
              [
                ["per_turn", "Per-Turn"],
                ["translation_only", "Translation Only"],
                ["split_docs", "Split Docs"],
                ["original", "Original"],
              ] as const
            ).map(([val, lbl]) => (
              <button
                key={val}
                type="button"
                aria-pressed={translationView === val}
                onClick={() => onTranslationViewChange?.(val)}
              >
                {lbl}
              </button>
            ))}
          </div>
          {dualLogTranslations ? (
            <span className="log-view-hint">
              Save Transcript writes Original Master + .{targetLangCode.toLowerCase()}.txt
            </span>
          ) : null}
        </div>
      ) : null}

      {translateEnabled && translationView === "split_docs" ? (
        <SplitTranslationPane
          rows={translatedRows}
          targetLangLabel={targetLangLabel}
          fontSizePx={fontSizePx}
          speakerColorMap={speakerColorMap}
          isLightTheme={isLightTheme}
          onOpenSpeaker={handleOpenInlineSpeaker}
          onNotify={onNotify}
        />
      ) : null}

      <div className="virtual-viewport-wrap">
      {translateEnabled && translationView === "split_docs" ? (
        <div className="log-pane-head log-pane-head-native">
          <span>Original Master</span>
        </div>
      ) : null}
      {inlineSpTarget ? (
        <div className="inline-sp-bar" role="region" aria-label="Quick speaker actions">
          <span className="inline-sp-label">
            Speaker: <strong>{inlineSpTarget.label}</strong>
          </span>
          {inlineSpTarget.isActive ? (
            <>
              <input
                id="inline-sp-rename"
                name="inline-sp-rename"
                className="input"
                type="text"
                style={{ width: 160, padding: "5px 9px", fontSize: "var(--text-sm)" }}
                aria-label={`Rename ${inlineSpTarget.label}`}
                value={inlineRenameDraft}
                onChange={(e) => setInlineRenameDraft(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && inlineRenameDraft.trim()) {
                    e.preventDefault();
                    const clean = inlineRenameDraft.trim();
                    void onAction("rename_speaker", {
                      speaker_id: inlineSpTarget.id,
                      new_name: clean,
                    }).then(() => {
                      setInlineSpTarget(null);
                      setInlineRenameDraft("");
                    });
                  } else if (e.key === "Escape") {
                    setInlineSpTarget(null);
                  }
                }}
                placeholder="New name..."
              />
              <button
                className="btn btn-primary"
                type="button"
                disabled={!inlineRenameDraft.trim()}
                onClick={() => {
                  const clean = inlineRenameDraft.trim();
                  if (!clean) return;
                  void onAction("rename_speaker", {
                    speaker_id: inlineSpTarget.id,
                    new_name: clean,
                  }).then(() => {
                    setInlineSpTarget(null);
                    setInlineRenameDraft("");
                  });
                }}
              >
                Rename
              </button>
              <button
                className="btn"
                type="button"
                onClick={() => {
                  void onAction("save_voiceprint", { speaker_id: inlineSpTarget.id });
                  setInlineSpTarget(null);
                }}
              >
                Save voiceprint
              </button>
              {onOpenSpeakerInTab ? (
                <>
                  <button
                    className="btn"
                    type="button"
                    onClick={() => {
                      onOpenSpeakerInTab(inlineSpTarget.id, true);
                      setInlineSpTarget(null);
                    }}
                  >
                    Merge...
                  </button>
                  <button
                    className="btn"
                    type="button"
                    onClick={() => {
                      onOpenSpeakerInTab(inlineSpTarget.id, false);
                      setInlineSpTarget(null);
                    }}
                  >
                    View in Speakers
                  </button>
                </>
              ) : null}
            </>
          ) : null}
          <button
            className="btn"
            type="button"
            onClick={() => {
              onSpeakerFilterIdChange(
                speakerFilterId === inlineSpTarget.id ? "" : inlineSpTarget.id
              );
              setInlineSpTarget(null);
            }}
          >
            {speakerFilterId === inlineSpTarget.id ? "Clear filter" : "Filter log"}
          </button>
          <button
            className="btn btn-ghost"
            type="button"
            aria-label="Close quick speaker bar"
            onClick={() => setInlineSpTarget(null)}
          >
            Close
          </button>
        </div>
      ) : null}
      <div
        ref={viewportRef}
        className="virtual-viewport"
        role="log"
        aria-live="off"
        tabIndex={0}
        onScroll={handleScroll}
      >
        {items.length === 0 ? (
          <div style={{ padding: 20, color: "var(--text-muted)" }}>
            {query.trim()
              ? "No transcript lines matched your search."
              : "Transcript lines will appear here as speech is captured."}
          </div>
        ) : (
          <div>
            {topSpacerPx > 0 ? <div style={{ height: topSpacerPx }} aria-hidden="true" /> : null}
            <div ref={sliceWrapRef}>
              {slice.map((item, offset) => {
                const isActive = item.index === activeEntryIdx;
                const isSearching = Boolean(query.trim());
                const split =
                  translateEnabled && !isSearching
                    ? getCachedSplit(item, targetLang)
                    : null;
                const displayLine =
                  split === null
                    ? item.line
                    : translationView === "translation_only"
                      ? split.translatedLine
                      : split.nativeLine;
                const showPerTurnTr =
                  split !== null && translationView === "per_turn" && split.hasTranslation;
                const parsedRow = getCachedParse(item);
                const rowColor = parsedRow.speaker ? speakerColorMap.get(parsedRow.speaker) : undefined;
                const kwHit = matchLogLineKeywords(displayLine, compiledKw);
                const quoteTargetLine =
                  split !== null && translationView === "translation_only"
                    ? split.translatedLine
                    : split !== null &&
                        (translationView === "original" || translationView === "split_docs")
                      ? split.nativeLine
                      : item.line;
                const rowClassName =
                  split !== null && translationView === "translation_only"
                    ? split.hasTranslation
                      ? "virtual-row log-tr-row"
                      : "virtual-row log-tr-row log-tr-passthrough"
                    : "virtual-row";
                return (
                  <div
                    key={item.index}
                    data-row-key={rowMeasureKey(item, kwSig, trModeSig)}
                    data-row-pos={startIdx + offset}
                    data-entry-index={item.index}
                    className={rowClassName}
                    data-active={isActive ? "true" : "false"}
                    data-kw-match={kwHit.terms.length > 0 ? "true" : "false"}
                  >
                    {renderHighlightedLine(
                      displayLine,
                      isSearching ? item.spans : [],
                      kwHit.spans,
                      isActive,
                      speakerColorMap,
                      isLightTheme,
                      handleOpenInlineSpeaker
                    )}
                    {showPerTurnTr && split ? (
                      <div className="log-per-turn-tr">
                        <span className="log-per-turn-badge">{targetLangCode}</span>
                        <span dir="auto">{split.translatedBody}</span>
                      </div>
                    ) : null}
                    {kwHit.terms.length > 0 ? (
                      <span
                        className="log-kw-badge"
                        title={`Matched watched keyword: ${kwHit.terms.join(", ")}`}
                      >
                        {kwHit.terms.join(", ")}
                      </span>
                    ) : null}
                    <div className="row-quote-actions">
                      <button
                        className="row-quote-btn"
                        type="button"
                        title="Copy X / Markdown quote snippet"
                        onClick={() => {
                          const md = formatQuoteMarkdown(quoteTargetLine);
                          if (!md) return;
                          void copyTextToClipboard(md).then((ok) =>
                            onNotify(ok ? "Copied quote snippet." : "Could not access clipboard.")
                          );
                        }}
                      >
                        Quote
                      </button>
                      <button
                        className="row-quote-btn"
                        type="button"
                        title="Download OLED Quote Card PNG"
                        onClick={() => {
                          void import("../lib/quoteCard")
                            .then(({ downloadQuoteCardPng }) =>
                              downloadQuoteCardPng(quoteTargetLine, rowColor)
                            )
                            .then((ok) =>
                              onNotify(
                                ok ? "Saved OLED Quote Card PNG." : "Could not export Quote Card."
                              )
                            )
                            .catch(() => onNotify("Could not export Quote Card."));
                        }}
                      >
                        Card PNG
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
            {bottomSpacerPx > 0 ? (
              <div style={{ height: bottomSpacerPx }} aria-hidden="true" />
            ) : null}
          </div>
        )}
      </div>

      {!followBottom && !query.trim() ? (
        <button
          className="btn btn-primary jump-latest-btn"
          type="button"
          onClick={() => {
            followBottomRef.current = true;
            setFollowBottom(true);
            if (viewportRef.current) {
              scrollToBottomPinned(viewportRef.current);
            }
          }}
        >
          Jump to latest
        </button>
      ) : null}
      </div>

      <LivePendingDock
        pendingLineStore={pendingLineStore}
        pendingLine={pendingLine}
        loggingEnabled={loggingEnabled}
        hasQuery={Boolean(query.trim())}
        speakerFilter={speakerFilter}
        fontSizePx={fontSizePx}
        speakerColorMap={speakerColorMap}
        isLightTheme={isLightTheme}
        onOpenSpeaker={handleOpenInlineSpeaker}
      />

      <div className="log-footer tabular">
        <span>
          {sessionTotal} total lines
          {query.trim()
            ? ` | ${matchItems.length} matches${
                matchItems.length > 0 ? ` (${activeMatchPos + 1}/${matchItems.length})` : ""
              }`
            : ""}
          {boundFilename ? ` | File: ${boundFilename}` : hasUnsaved ? " | Unsaved session" : ""}
        </span>
      </div>

      <dialog
        ref={saveDialogRef}
        className="save-transcript-dialog"
        aria-labelledby={saveDialogTitleId}
        {...({ closedby: "any" } as Record<string, string>)}
        onPointerDown={(e) => {
          if ("closedBy" in HTMLDialogElement.prototype) return;
          saveOutsidePressRef.current = isPointerOutsideDialog(e, e.currentTarget);
        }}
        onPointerUp={(e) => {
          if ("closedBy" in HTMLDialogElement.prototype) return;
          if (saveOutsidePressRef.current && isPointerOutsideDialog(e, e.currentTarget)) {
            e.currentTarget.close();
          }
          saveOutsidePressRef.current = false;
        }}
      >
        <form onSubmit={handleSaveSubmit} className="save-dialog-form">
          <div className="save-dialog-head">
            <h2 id={saveDialogTitleId} className="save-dialog-title">
              Save Transcript
            </h2>
            <button
              type="button"
              className="btn save-dialog-close"
              aria-label="Close save transcript dialog"
              onClick={closeSaveDialog}
            >
              ×
            </button>
          </div>

          <p className="save-dialog-sub">
            {sessionTotal} {sessionTotal === 1 ? "line" : "lines"} in session.{" "}
            {translateEnabled && dualLogTranslations
              ? `Saves Original Master + .${targetLangCode.toLowerCase()}.txt to your PC transcripts folder.`
              : "Saves directly to your PC transcripts folder and binds future updates."}
          </p>

          <label className="save-dialog-label" htmlFor="save-transcript-filename">
            Filename
          </label>
          <input
            ref={saveInputRef}
            id="save-transcript-filename"
            name="save-transcript-filename"
            className="input"
            type="text"
            value={saveName}
            onChange={(e) => setSaveName(e.target.value)}
            placeholder="transcript-session.txt"
            autoComplete="off"
          />

          <div className="save-dialog-footer">
            <button
              type="button"
              className="btn"
              onClick={downloadTranscriptCopy}
              disabled={items.length === 0}
              title="Download a local .txt copy in this browser"
            >
              Download .txt
            </button>
            <div className="save-dialog-actions">
              <button type="button" className="btn" onClick={closeSaveDialog}>
                Cancel
              </button>
              <button type="submit" className="btn btn-primary">
                Save to PC
              </button>
            </div>
          </div>
        </form>
      </dialog>
    </section>
  );
});
