import type { TranscriptItem } from "../types";
import { parseTranscriptLine, splitTranscriptTranslation } from "./quoteText";

export interface ScrollAnchor {
  timestamp: string;
  speaker: string;
  bodySnippet: string;
  prevTimestamp: string;
  prevSpeaker: string;
  nextTimestamp: string;
  nextSpeaker: string;
  oldRowPos: number;
  oldIndex: number;
  intraOffset: number;
}

export interface PendingScrollAnchor extends ScrollAnchor {
  targetRowPos: number;
  settlePasses: number;
  missAttempts: number;
}

export interface ResolvedScrollAnchor {
  rowPos: number;
  exactRow: boolean;
}

export function normalizeAnchorBody(body: string): string {
  return (body || "")
    .toLowerCase()
    .replace(/[^\p{L}\p{N}\s]+/gu, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function parseNativeRow(line: string, targetLang: string): {
  timestamp: string;
  speaker: string;
  body: string;
} {
  const nativeLine = splitTranscriptTranslation(line, targetLang).nativeLine;
  const parsed = parseTranscriptLine(nativeLine);
  return {
    timestamp: parsed.timestamp,
    speaker: parsed.speaker,
    body: parsed.body,
  };
}

export function buildScrollAnchor(
  items: readonly TranscriptItem[],
  rowPos: number,
  intraOffset: number,
  targetLang: string
): ScrollAnchor | null {
  if (items.length === 0 || rowPos < 0 || rowPos >= items.length) {
    return null;
  }
  const item = items[rowPos];
  const cur = parseNativeRow(item.line, targetLang);
  const prev = rowPos > 0 ? parseNativeRow(items[rowPos - 1].line, targetLang) : null;
  const next = rowPos + 1 < items.length ? parseNativeRow(items[rowPos + 1].line, targetLang) : null;
  return {
    timestamp: cur.timestamp,
    speaker: cur.speaker,
    bodySnippet: normalizeAnchorBody(cur.body).slice(0, 40),
    prevTimestamp: prev ? prev.timestamp : "",
    prevSpeaker: prev ? prev.speaker : "",
    nextTimestamp: next ? next.timestamp : "",
    nextSpeaker: next ? next.speaker : "",
    oldRowPos: rowPos,
    oldIndex: item.index,
    intraOffset: Number.isFinite(intraOffset)
      ? Math.max(-2000, Math.min(2000, intraOffset))
      : 0,
  };
}

function matchBodyScore(candNorm: string, anchorSnippet: string): number {
  if (!anchorSnippet || !candNorm) return 0;
  if (
    candNorm.startsWith(anchorSnippet) ||
    (candNorm.length >= 12 && anchorSnippet.startsWith(candNorm))
  ) {
    return 2;
  }
  const probe = anchorSnippet.slice(0, 16);
  if (probe.length >= 10 && candNorm.includes(probe)) {
    return 1;
  }
  return 0;
}

function speakerMatchTier(candSpeaker: string, anchorSpeaker: string): number {
  if (candSpeaker === anchorSpeaker) return 2;
  if (candSpeaker.toLowerCase() === anchorSpeaker.toLowerCase()) return 1;
  return 0;
}

export function resolveScrollAnchor(
  nextItems: readonly TranscriptItem[],
  anchor: ScrollAnchor,
  targetLang: string
): ResolvedScrollAnchor {
  const n = nextItems.length;
  if (n === 0) {
    return { rowPos: -1, exactRow: false };
  }

  // Tier 1 & Tier 2: Fast [HH:MM:SS] prefix scan matching timestamp + speaker (or renamed speaker with matching body)
  let tsOnlyFallbackPos = -1;
  if (anchor.timestamp) {
    const tsPrefix = `[${anchor.timestamp}]`;
    let bestPos = -1;
    let bestSpTier = -1;
    let bestBody = -1;
    let bestDistPos = Number.POSITIVE_INFINITY;
    let bestDistIdx = Number.POSITIVE_INFINITY;

    for (let pos = 0; pos < n; pos += 1) {
      const it = nextItems[pos];
      if (!it.line.trimStart().startsWith(tsPrefix)) continue;
      const parsed = parseNativeRow(it.line, targetLang);
      if (parsed.timestamp !== anchor.timestamp) continue;
      const spTier = speakerMatchTier(parsed.speaker, anchor.speaker);
      const bodyScore = matchBodyScore(normalizeAnchorBody(parsed.body), anchor.bodySnippet);
      const distPos = Math.abs(pos - anchor.oldRowPos);
      const distIdx = Math.abs(it.index - anchor.oldIndex);

      const better =
        bestPos < 0 ||
        spTier > bestSpTier ||
        (spTier === bestSpTier &&
          (bodyScore > bestBody ||
            (bodyScore === bestBody &&
              (distPos < bestDistPos || (distPos === bestDistPos && distIdx < bestDistIdx)))));

      if (better) {
        bestPos = pos;
        bestSpTier = spTier;
        bestBody = bodyScore;
        bestDistPos = distPos;
        bestDistIdx = distIdx;
      }
    }

    if (bestPos >= 0) {
      if (bestSpTier > 0 || bestBody > 0) {
        return { rowPos: bestPos, exactRow: true };
      }
      // Different speaker AND unmatched body at the same [HH:MM:SS] could be a same-second
      // collision after the anchor row merged into a predecessor; check body & neighbors first.
      tsOnlyFallbackPos = bestPos;
    }
  }

  // Tier 3: Anchor row merged into an adjacent row (or had no timestamp); scan full window for body snippet
  if (anchor.bodySnippet.length >= 10) {
    const needle = anchor.bodySnippet.slice(0, 24);
    let bestPos = -1;
    let bestSpTier = -1;
    let bestDistPos = Number.POSITIVE_INFINITY;
    let bestExactNoTs = false;

    for (let pos = 0; pos < n; pos += 1) {
      const parsed = parseNativeRow(nextItems[pos].line, targetLang);
      const candNorm = normalizeAnchorBody(parsed.body);
      if (!candNorm.includes(needle)) continue;
      const spTier = speakerMatchTier(parsed.speaker, anchor.speaker);
      const distPos = Math.abs(pos - anchor.oldRowPos);
      const better =
        bestPos < 0 ||
        spTier > bestSpTier ||
        (spTier === bestSpTier &&
          (distPos < bestDistPos || (distPos === bestDistPos && pos <= anchor.oldRowPos)));
      if (better) {
        bestPos = pos;
        bestSpTier = spTier;
        bestDistPos = distPos;
        bestExactNoTs = !anchor.timestamp && candNorm.startsWith(anchor.bodySnippet);
      }
    }

    if (bestPos >= 0) {
      return { rowPos: bestPos, exactRow: bestExactNoTs };
    }
  }

  // Tier 4a: Fallback to preceding neighbor timestamp + speaker if anchor merged or was pruned
  let weakPrevPos = -1;
  if (anchor.prevTimestamp) {
    const prevPrefix = `[${anchor.prevTimestamp}]`;
    const wantPrevPos = Math.max(0, anchor.oldRowPos - 1);
    let bestPrevPos = -1;
    let bestSpTier = -1;
    let bestDistPos = Number.POSITIVE_INFINITY;

    for (let pos = 0; pos < n; pos += 1) {
      const it = nextItems[pos];
      if (!it.line.trimStart().startsWith(prevPrefix)) continue;
      const parsed = parseNativeRow(it.line, targetLang);
      if (parsed.timestamp !== anchor.prevTimestamp) continue;
      const spTier = speakerMatchTier(parsed.speaker, anchor.prevSpeaker);
      const distPos = Math.abs(pos - wantPrevPos);
      if (
        bestPrevPos < 0 ||
        spTier > bestSpTier ||
        (spTier === bestSpTier && distPos < bestDistPos)
      ) {
        bestPrevPos = pos;
        bestSpTier = spTier;
        bestDistPos = distPos;
      }
    }

    if (bestPrevPos >= 0) {
      const sameSpeaker =
        anchor.speaker.toLowerCase() === anchor.prevSpeaker.toLowerCase();
      const targetPos = sameSpeaker ? bestPrevPos : Math.min(n - 1, bestPrevPos + 1);
      if (bestSpTier > 0) {
        return { rowPos: targetPos, exactRow: false };
      }
      weakPrevPos = targetPos;
    }
  }

  // Tier 4b: Fallback to following neighbor timestamp + speaker when both anchor and predecessor merged
  let weakNextPos = -1;
  if (anchor.nextTimestamp) {
    const nextPrefix = `[${anchor.nextTimestamp}]`;
    const wantNextPos = Math.min(n - 1, anchor.oldRowPos + 1);
    let bestNextPos = -1;
    let bestSpTier = -1;
    let bestDistPos = Number.POSITIVE_INFINITY;

    for (let pos = 0; pos < n; pos += 1) {
      const it = nextItems[pos];
      if (!it.line.trimStart().startsWith(nextPrefix)) continue;
      const parsed = parseNativeRow(it.line, targetLang);
      if (parsed.timestamp !== anchor.nextTimestamp) continue;
      const spTier = speakerMatchTier(parsed.speaker, anchor.nextSpeaker);
      const distPos = Math.abs(pos - wantNextPos);
      if (
        bestNextPos < 0 ||
        spTier > bestSpTier ||
        (spTier === bestSpTier && distPos < bestDistPos)
      ) {
        bestNextPos = pos;
        bestSpTier = spTier;
        bestDistPos = distPos;
      }
    }

    if (bestNextPos >= 0) {
      const targetPos = Math.max(0, bestNextPos - 1);
      if (bestSpTier > 0) {
        return { rowPos: targetPos, exactRow: false };
      }
      weakNextPos = targetPos;
    }
  }

  // Tier 4c: Timestamp-only fallback (e.g., speaker renamed AND body heavily rewritten)
  if (tsOnlyFallbackPos >= 0) {
    return { rowPos: tsOnlyFallbackPos, exactRow: true };
  }
  if (weakPrevPos >= 0) {
    return { rowPos: weakPrevPos, exactRow: false };
  }
  if (weakNextPos >= 0) {
    return { rowPos: weakNextPos, exactRow: false };
  }

  // Tier 5: Clamped row-position fallback
  return {
    rowPos: Math.max(0, Math.min(anchor.oldRowPos, n - 1)),
    exactRow: false,
  };
}
