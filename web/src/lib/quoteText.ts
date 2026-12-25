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
