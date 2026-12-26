export interface ParsedQuoteLine {
  timestamp: string;
  speaker: string;
  body: string;
}

const QUOTE_LINE_RE = /^\[(\d{2}:\d{2}:\d{2})\]\s*(?:([^:\[\]\r\n]{1,64}):\s*)?(.*)$/;

export function parseTranscriptLine(line: string): ParsedQuoteLine {
  const s = (line || "").trim();
  const m = QUOTE_LINE_RE.exec(s);
  if (!m) {
    return { timestamp: "", speaker: "", body: s };
  }
  return {
    timestamp: m[1] || "",
    speaker: (m[2] || "").trim(),
    body: (m[3] || "").trim(),
  };
}

export const TR_BADGE_RE = /\[[A-Z]{2,4}:\s+[^\]]+\]/g;
export const TR_BADGE_CAPTURE_RE = /\[([A-Z]{2,4}):\s+([^\]]+)\]/g;

export interface SplitTranscriptTranslation {
  nativeLine: string;
  translatedLine: string;
  translatedBody: string;
  hasTranslation: boolean;
}

export function splitTranscriptTranslation(
  line: string,
  targetLang: string,
  strictLang = false
): SplitTranscriptTranslation {
  const tsMatch = /^(\[\d{2}:\d{2}:\d{2}\]\s*)([^:\[\]\r\n]{1,48}:\s*)?(.*)$/.exec(line);
  const prefix = tsMatch ? `${tsMatch[1]}${tsMatch[2] || ""}` : "";
  const body = tsMatch ? tsMatch[3] : line;
  if (body.indexOf("[") === -1) {
    // Same-language pass-through: translatedLine keeps the full spoken line so zero turns drop
    return { nativeLine: line, translatedLine: line, translatedBody: "", hasTranslation: false };
  }
  const wantCode = (targetLang || "en").trim().toUpperCase();
  const preferredTr: string[] = [];
  const fallbackTr: string[] = [];
  TR_BADGE_CAPTURE_RE.lastIndex = 0;
  let m: RegExpExecArray | null;
  while ((m = TR_BADGE_CAPTURE_RE.exec(body)) !== null) {
    const code = m[1].toUpperCase();
    const txt = m[2].trim();
    if (!txt) continue;
    if (code === wantCode) {
      preferredTr.push(txt);
    } else {
      fallbackTr.push(txt);
    }
  }
  const cleanBody = body.replace(TR_BADGE_RE, " ").replace(/\s+/g, " ").trim();
  const trParts = strictLang
    ? preferredTr
    : preferredTr.length > 0
      ? preferredTr
      : fallbackTr;
  const nativeLine = cleanBody ? `${prefix}${cleanBody}` : line;
  const translatedBody = trParts.join(" ");
  const hasTranslation = trParts.length > 0;
  const translatedLine = hasTranslation ? `${prefix}${translatedBody}` : nativeLine;
  return { nativeLine, translatedLine, translatedBody, hasTranslation };
}

export function formatQuoteMarkdown(line: string): string {
  const parsed = parseTranscriptLine(line);
  const text = (parsed.body || line || "").trim();
  if (!text) return "";
  const attrParts: string[] = [];
  if (parsed.speaker) attrParts.push(parsed.speaker);
  if (parsed.timestamp) attrParts.push(`(${parsed.timestamp})`);
  if (attrParts.length > 0) {
    return `> "${text}"\n> - ${attrParts.join(" ")}`;
  }
  return `> "${text}"`;
}
