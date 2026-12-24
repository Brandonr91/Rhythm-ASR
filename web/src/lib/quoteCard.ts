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

function wrapCanvasText(
  ctx: CanvasRenderingContext2D,
  text: string,
  maxWidth: number,
  maxLines: number
): string[] {
  const words = text.split(/\s+/).filter(Boolean);
  if (words.length === 0) return [];
  const lines: string[] = [];
  let cur = words[0];

  for (let i = 1; i < words.length; i += 1) {
    const next = `${cur} ${words[i]}`;
    if (ctx.measureText(next).width <= maxWidth) {
      cur = next;
    } else {
      lines.push(cur);
      cur = words[i];
      if (lines.length >= maxLines - 1) {
        const rest = [cur, ...words.slice(i + 1)].join(" ");
        let trimmed = rest;
        while (trimmed.length > 4 && ctx.measureText(`${trimmed}...`).width > maxWidth) {
          trimmed = trimmed.slice(0, -1).trimEnd();
        }
        lines.push(ctx.measureText(rest).width <= maxWidth ? rest : `${trimmed}...`);
        return lines;
      }
    }
  }
  lines.push(cur);
  return lines;
}

function drawRoundedRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number
): void {
  const rr = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + rr, y);
  ctx.arcTo(x + w, y, x + w, y + h, rr);
  ctx.arcTo(x + w, y + h, x, y + h, rr);
  ctx.arcTo(x, y + h, x, y, rr);
  ctx.arcTo(x, y, x + w, y, rr);
  ctx.closePath();
}

export function renderQuoteCardCanvas(
  line: string,
  speakerColor?: string
): HTMLCanvasElement {
  const parsed = parseTranscriptLine(line);
  const quoteBody = (parsed.body || line || "").trim();
  const accent =
    speakerColor && /^#[0-9a-fA-F]{6}$/.test(speakerColor) ? speakerColor : "#3B82F6";

  const width = 1200;
  const height = 630;
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  if (!ctx) return canvas;

  // True OLED canvas background
  ctx.fillStyle = "#05070B";
  ctx.fillRect(0, 0, width, height);

  // Clean outer card frame
  drawRoundedRect(ctx, 40, 40, width - 80, height - 80, 24);
  ctx.fillStyle = "#0C1018";
  ctx.fill();
  ctx.lineWidth = 2;
  ctx.strokeStyle = "#1E2636";
  ctx.stroke();

  // Left speaker accent bar
  drawRoundedRect(ctx, 76, 86, 6, height - 172, 3);
  ctx.fillStyle = accent;
  ctx.fill();

  const textX = 114;
  const textMaxW = width - 190;

  // Speaker & timestamp header
  const speakerLabel = parsed.speaker || "Speaker";
  const maxSpeakerW = parsed.timestamp ? textMaxW - 150 : textMaxW;
  ctx.font = '700 28px "Segoe UI", system-ui, -apple-system, sans-serif';
  ctx.fillStyle = accent;
  ctx.fillText(speakerLabel, textX, 122, maxSpeakerW);

  if (parsed.timestamp) {
    const spWidth = Math.min(maxSpeakerW, ctx.measureText(speakerLabel).width);
    ctx.font = '500 22px "Segoe UI", system-ui, -apple-system, sans-serif';
    ctx.fillStyle = "#8C9AB0";
    ctx.fillText(`[${parsed.timestamp}]`, textX + spWidth + 16, 122);
  }

  // Dynamic quote typography sized for readability
  const len = quoteBody.length;
  const fontSize = len <= 120 ? 40 : len <= 220 ? 34 : 28;
  const lineHeight = Math.round(fontSize * 1.38);
  const maxLines = len <= 120 ? 6 : 7;
  ctx.font = `600 ${fontSize}px "Segoe UI", system-ui, -apple-system, sans-serif`;
  ctx.fillStyle = "#F1F5F9";

  const wrapped = wrapCanvasText(ctx, `"${quoteBody}"`, textMaxW, maxLines);
  const blockH = wrapped.length * lineHeight;
  const areaTop = 164;
  const areaBottom = height - 122;
  const startY = Math.max(
    areaTop + fontSize,
    Math.round(areaTop + (areaBottom - areaTop - blockH) / 2 + fontSize)
  );

  wrapped.forEach((ln, idx) => {
    ctx.fillText(ln, textX, startY + idx * lineHeight, textMaxW);
  });

  // Subtle footer attribution
  ctx.font = '500 18px "Segoe UI", system-ui, -apple-system, sans-serif';
  ctx.fillStyle = "#64748B";
  ctx.fillText("Rhythm-ASR · Local Transcript", textX, height - 74);

  return canvas;
}

export function downloadQuoteCardPng(line: string, speakerColor?: string): Promise<boolean> {
  return new Promise((resolve) => {
    const canvas = renderQuoteCardCanvas(line, speakerColor);
    const now = new Date();
    const pad = (n: number) => String(n).padStart(2, "0");
    const stamp = `${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}-${pad(now.getHours())}${pad(now.getMinutes())}${pad(now.getSeconds())}`;
    const filename = `quote-${stamp}.png`;

    if (typeof canvas.toBlob === "function") {
      canvas.toBlob((blob) => {
        if (!blob) {
          resolve(false);
          return;
        }
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = filename;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        window.setTimeout(() => URL.revokeObjectURL(url), 1000);
        resolve(true);
      }, "image/png");
      return;
    }

    try {
      const dataUrl = canvas.toDataURL("image/png");
      const a = document.createElement("a");
      a.href = dataUrl;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      resolve(true);
    } catch {
      resolve(false);
    }
  });
}
