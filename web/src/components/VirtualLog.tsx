import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { BridgeClient } from "../lib/bridge";
import type { SpeakerInfo, TranscriptItem } from "../types";
import { IconCopy, IconSearch } from "./Icons";

interface VirtualLogProps {
  client: BridgeClient;
  transcriptCount: number;
  transcriptRev: number;
  loggingEnabled: boolean;
  boundFilename: string;
  hasUnsaved: boolean;
  speakers: SpeakerInfo[];
  onToggleLogging: () => void;
  onSaveTranscript: (filename: string) => void;
  onClearTranscript: () => void;
  onNotify: (msg: string) => void;
}

const ROW_HEIGHT = 34;
const OVERSCAN = 12;

function renderHighlightedLine(
  line: string,
  spans: [number, number][],
  isActiveRow: boolean,
  speakerColors: Map<string, string>
): React.ReactNode {
  const tsMatch = /^(\[\d{2}:\d{2}:\d{2}\]\s*)([^:]{1,48}:\s*)?(.*)$/.exec(line);
  if (!spans.length && tsMatch) {
    const [, ts, sp, body] = tsMatch;
    const spName = sp ? sp.replace(/:\s*$/, "") : "";
    const color = spName ? speakerColors.get(spName) : undefined;
    return (
      <>
        <span className="log-ts tabular">{ts}</span>
        {sp ? (
          <span className="log-sp" style={color ? { color } : undefined}>
            {sp}
          </span>
        ) : null}
        <span>{body}</span>
      </>
    );
  }

  const parts: React.ReactNode[] = [];
  let cursor = 0;
  spans.forEach(([start, end], idx) => {
    const s = Math.max(cursor, Math.min(line.length, start));
    const e = Math.max(s, Math.min(line.length, end));
    if (s > cursor) {
      parts.push(line.slice(cursor, s));
    }
    if (e > s) {
      parts.push(
        <mark
          key={`m-${idx}`}
          className="log-mark"
          data-active={isActiveRow && idx === 0 ? "true" : "false"}
        >
          {line.slice(s, e)}
        </mark>
      );
    }
    cursor = e;
  });
  if (cursor < line.length) {
    parts.push(line.slice(cursor));
  }
  return parts;
}

export function VirtualLog({
  client,
  transcriptCount,
  transcriptRev,
  loggingEnabled,
  boundFilename,
  hasUnsaved,
  speakers,
  onToggleLogging,
  onSaveTranscript,
  onClearTranscript,
  onNotify,
}: VirtualLogProps): React.ReactElement {
  const [query, setQuery] = useState("");
  const [speakerFilter, setSpeakerFilter] = useState("");
  const [matchesOnly, setMatchesOnly] = useState(false);
  const [items, setItems] = useState<TranscriptItem[]>([]);
  const [matchItems, setMatchItems] = useState<TranscriptItem[]>([]);
  const [sessionTotal, setSessionTotal] = useState(transcriptCount);
  const [activeMatchPos, setActiveMatchPos] = useState(0);
  const [followBottom, setFollowBottom] = useState(true);
  const [saveName, setSaveName] = useState(boundFilename || "");
  const [scrollTop, setScrollTop] = useState(0);
  const [viewportHeight, setViewportHeight] = useState(430);

  const viewportRef = useRef<HTMLDivElement | null>(null);
  const searchInputRef = useRef<HTMLInputElement | null>(null);
  const preSearchFollowRef = useRef(true);
  const fetchSeqRef = useRef(0);
  const activeMatchPosRef = useRef(0);
  const pendingScrollEntryRef = useRef<number | null>(null);
  const lastAutoScrollKeyRef = useRef("");
  const followBottomRef = useRef(true);
  const queryRef = useRef("");
  const itemsLenRef = useRef(0);
  const suppressFollowCheckRef = useRef(false);
  const suppressRafRef = useRef<number | null>(null);

  // Sync refs synchronously so pre-paint ResizeObserver callbacks never read stale state
  activeMatchPosRef.current = activeMatchPos;
  followBottomRef.current = followBottom;
  queryRef.current = query;
  itemsLenRef.current = items.length;

  const scrollToBottomPinned = useCallback((el: HTMLDivElement, totalRows: number, viewH: number) => {
    const maxScroll = Math.max(0, totalRows * ROW_HEIGHT - viewH);
    suppressFollowCheckRef.current = true;
    el.scrollTop = maxScroll;
    setScrollTop(maxScroll);
    if (suppressRafRef.current !== null) {
      window.cancelAnimationFrame(suppressRafRef.current);
    }
    suppressRafRef.current = window.requestAnimationFrame(() => {
      suppressRafRef.current = null;
      suppressFollowCheckRef.current = false;
    });
  }, []);

  useEffect(() => {
    return () => {
      if (suppressRafRef.current !== null) {
        window.cancelAnimationFrame(suppressRafRef.current);
        suppressRafRef.current = null;
      }
      suppressFollowCheckRef.current = false;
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

  const fetchWindow = useCallback(
    async (focusEntryIndex?: number) => {
      const reqId = ++fetchSeqRef.current;
      try {
        const qTrim = query.trim();
        const hasSearch = Boolean(qTrim);
        if (hasSearch || speakerFilter) {
          const res = await client.fetchTranscript({
            query: qTrim,
            speaker: speakerFilter,
            offset: 0,
            limit: 2000,
          });
          if (reqId !== fetchSeqRef.current) return;
          setSessionTotal(res.session_total);
          setMatchItems(res.items);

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
              });
              if (reqId !== fetchSeqRef.current) return;
              contextItems = allRes.items;
            } else {
              // Step through speaker-filtered pages until anchorEntry is inside the loaded window
              let pageOffset = 0;
              let foundPage: TranscriptItem[] = [];
              for (let page = 0; page < 25; page += 1) {
                const spRes = await client.fetchTranscript({
                  speaker: speakerFilter,
                  offset: pageOffset,
                  limit: 2000,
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
          const offset = Math.max(0, transcriptCount - 2000);
          const res = await client.fetchTranscript({ offset, limit: 2000 });
          if (reqId !== fetchSeqRef.current) return;
          setSessionTotal(res.session_total);
          setItems(res.items);
          setMatchItems([]);
          lastAutoScrollKeyRef.current = "";
        }
      } catch {
        // Ignore transient network errors during reconnect
      }
    },
    [client, matchesOnly, query, speakerFilter, transcriptCount]
  );

  useEffect(() => {
    const timer = window.setTimeout(() => {
      void fetchWindow();
    }, query ? 90 : 25);
    return () => window.clearTimeout(timer);
  }, [fetchWindow, transcriptRev, query]);

  useEffect(() => {
    const el = viewportRef.current;
    if (!el) return;
    const syncViewportSize = () => {
      const nextH = el.clientHeight;
      if (nextH > 0) {
        setViewportHeight(nextH);
        if (followBottomRef.current && !queryRef.current.trim()) {
          scrollToBottomPinned(el, itemsLenRef.current, nextH);
        }
      }
    };
    syncViewportSize();
    const ro = new ResizeObserver(syncViewportSize);
    ro.observe(el);
    return () => ro.disconnect();
  }, [scrollToBottomPinned]);

  const scrollToEntryIndex = useCallback(
    (entryIndex: number): boolean => {
      const rowPos = items.findIndex((it) => it.index === entryIndex);
      if (rowPos < 0 || !viewportRef.current) return false;
      const el = viewportRef.current;
      const targetTop = Math.max(0, rowPos * ROW_HEIGHT - Math.floor(el.clientHeight / 3));
      el.scrollTop = targetTop;
      setScrollTop(targetTop);
      return true;
    },
    [items]
  );

  useEffect(() => {
    if (pendingScrollEntryRef.current !== null) {
      const target = pendingScrollEntryRef.current;
      if (scrollToEntryIndex(target)) {
        pendingScrollEntryRef.current = null;
      }
      return;
    }
    if (followBottom && !query.trim() && viewportRef.current) {
      const el = viewportRef.current;
      scrollToBottomPinned(el, items.length, el.clientHeight || viewportHeight);
    }
  }, [followBottom, items.length, query, scrollToBottomPinned, scrollToEntryIndex, viewportHeight]);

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
        searchInputRef.current?.focus();
        searchInputRef.current?.select();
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
    if (!hadQuery && hasQuery) {
      preSearchFollowRef.current = followBottom;
      followBottomRef.current = false;
      setFollowBottom(false);
    } else if (hadQuery && !hasQuery) {
      followBottomRef.current = preSearchFollowRef.current;
      setFollowBottom(preSearchFollowRef.current);
    }
    queryRef.current = nextVal;
    setQuery(nextVal);
    setActiveMatchPos(0);
  };

  const handleScroll = (e: React.UIEvent<HTMLDivElement>) => {
    const el = e.currentTarget;
    setScrollTop(el.scrollTop);
    if (!suppressFollowCheckRef.current && !query.trim()) {
      const nearBottom = el.scrollTop + el.clientHeight >= el.scrollHeight - ROW_HEIGHT * 2;
      followBottomRef.current = nearBottom;
      setFollowBottom(nearBottom);
    }
  };

  const copyRecent = async () => {
    const tail = items.slice(-20).map((it) => it.line).join("\n");
    if (!tail) {
      onNotify("No transcript lines available to copy.");
      return;
    }
    try {
      await navigator.clipboard.writeText(tail);
      onNotify(`Copied ${Math.min(20, items.length)} recent lines.`);
    } catch {
      onNotify("Clipboard permission blocked by browser.");
    }
  };

  const activeEntryIdx =
    query.trim() && matchItems.length > 0
      ? matchItems[Math.min(activeMatchPos, matchItems.length - 1)]?.index ?? -1
      : -1;

  const totalHeight = items.length * ROW_HEIGHT;
  const startIdx = Math.max(0, Math.floor(scrollTop / ROW_HEIGHT) - OVERSCAN);
  const visibleCount = Math.ceil(viewportHeight / ROW_HEIGHT) + OVERSCAN * 2;
  const endIdx = Math.min(items.length, startIdx + visibleCount);
  const slice = items.slice(startIdx, endIdx);

  return (
    <section className="panel panel-log" aria-label="Transcript and live log">
      <div className="log-toolbar">
        <button
          className={loggingEnabled ? "btn btn-primary" : "btn"}
          type="button"
          onClick={onToggleLogging}
        >
          {loggingEnabled ? "Stop logging" : "Start logging"}
        </button>

        <div style={{ display: "flex", gap: 6, flex: "1 1 220px", minWidth: 0 }}>
          <input
            className="input"
            type="text"
            aria-label="Transcript filename"
            value={saveName}
            onChange={(e) => setSaveName(e.target.value)}
            placeholder="transcript-session.txt"
          />
          <button
            className="btn"
            type="button"
            onClick={() => onSaveTranscript(saveName)}
          >
            Save .txt
          </button>
        </div>

        <button className="btn" type="button" onClick={copyRecent}>
          <IconCopy />
          Copy recent
        </button>
        <button className="btn btn-danger" type="button" onClick={onClearTranscript}>
          Clear
        </button>
      </div>

      <div className="log-search-row">
        <div className="search-input-wrap">
          <IconSearch />
          <input
            ref={searchInputRef}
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
          className="select"
          aria-label="Filter by speaker"
          value={speakerFilter}
          onChange={(e) => setSpeakerFilter(e.target.value)}
          style={{ width: "auto", minWidth: 140 }}
        >
          <option value="">All speakers</option>
          {speakers.map((sp) => (
            <option key={sp.id} value={sp.label}>
              {sp.label}
            </option>
          ))}
        </select>

        <div className="segmented" role="group" aria-label="Search display mode">
          <button
            type="button"
            aria-pressed={!matchesOnly}
            onClick={() => setMatchesOnly(false)}
          >
            Context
          </button>
          <button
            type="button"
            aria-pressed={matchesOnly}
            onClick={() => setMatchesOnly(true)}
          >
            Filter
          </button>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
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
      </div>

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
          <div style={{ position: "relative", height: totalHeight }}>
            {slice.map((item, offset) => {
              const rowIdx = startIdx + offset;
              const isActive = item.index === activeEntryIdx;
              return (
                <div
                  key={item.index}
                  className="virtual-row"
                  data-active={isActive ? "true" : "false"}
                  style={{ top: rowIdx * ROW_HEIGHT, height: ROW_HEIGHT }}
                  title={item.line}
                >
                  {renderHighlightedLine(item.line, item.spans, isActive, speakerColorMap)}
                </div>
              );
            })}
          </div>
        )}
      </div>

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
        {!followBottom && !query.trim() ? (
          <button
            className="btn"
            type="button"
            onClick={() => {
              followBottomRef.current = true;
              setFollowBottom(true);
              if (viewportRef.current) {
                scrollToBottomPinned(
                  viewportRef.current,
                  items.length,
                  viewportRef.current.clientHeight || viewportHeight
                );
              }
            }}
          >
            Jump to latest
          </button>
        ) : null}
      </div>
    </section>
  );
}
