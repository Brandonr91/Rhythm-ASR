export interface CompiledKeywordWatch {
  key: string;
  terms: string[];
  canonical: Map<string, string>;
  pattern: RegExp;
}

const KW_BROWSER_NOTIFY_KEY = "rhythm_asr_kw_browser_notify";
const WORD_CHAR_RE = /[\p{L}\p{N}_]/u;

function escapeRegExp(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function isWordChar(ch: string): boolean {
  return WORD_CHAR_RE.test(ch);
}

interface TrieNode {
  children: Map<string, TrieNode>;
  hasEnd: boolean;
  ewEnd: boolean;
}

function makeTrieNode(): TrieNode {
  return { children: new Map(), hasEnd: false, ewEnd: false };
}

function kwTrieToRegex(root: TrieNode): string {
  function collapse(start: TrieNode): { prefix: string; node: TrieNode } {
    const parts: string[] = [];
    let cur = start;
    while (cur.children.size === 1 && !cur.hasEnd) {
      const nextEntry = cur.children.entries().next().value as [string, TrieNode];
      parts.push(escapeRegExp(nextEntry[0]));
      cur = nextEntry[1];
    }
    return { prefix: parts.join(""), node: cur };
  }

  const init = collapse(root);
  const stack: { prefix: string; node: TrieNode; keys: string[]; branches: string[] }[] = [
    {
      prefix: init.prefix,
      node: init.node,
      keys: [...init.node.children.keys()].sort(),
      branches: [],
    },
  ];

  while (stack.length > 0) {
    const top = stack[stack.length - 1];
    if (top.branches.length < top.keys.length) {
      const ch = top.keys[top.branches.length];
      const child = top.node.children.get(ch)!;
      const col = collapse(child);
      stack.push({
        prefix: escapeRegExp(ch) + col.prefix,
        node: col.node,
        keys: [...col.node.children.keys()].sort(),
        branches: [],
      });
      continue;
    }

    const endGuard = top.node.hasEnd && top.node.ewEnd ? "(?![\\p{L}\\p{N}_])" : "";
    let frag: string;
    if (top.branches.length === 0) {
      frag = top.prefix + endGuard;
    } else {
      const childAlt =
        top.branches.length === 1 ? top.branches[0] : `(?:${top.branches.join("|")})`;
      frag = top.node.hasEnd ? `${top.prefix}(?:${childAlt}|${endGuard})` : top.prefix + childAlt;
    }

    stack.pop();
    if (stack.length === 0) {
      return frag;
    }
    stack[stack.length - 1].branches.push(frag);
  }
  return "";
}

export function parseKeywordWatchTerms(raw: string): string[] {
  if (!raw) return [];
  const out: string[] = [];
  const seen = new Set<string>();
  for (const rawLine of raw.split(/\r?\n/)) {
    const s = rawLine.trim();
    if (!s || s.startsWith("#")) continue;
    for (const part of s.split(",")) {
      const term = part.trim().replace(/\s+/g, " ");
      if (!term) continue;
      const low = term.toLowerCase();
      if (!seen.has(low)) {
        seen.add(low);
        out.push(term);
      }
    }
  }
  return out;
}

export function compileKeywordWatch(raw: string): CompiledKeywordWatch | null {
  const terms = parseKeywordWatchTerms(raw);
  if (terms.length === 0) return null;
  const canonical = new Map<string, string>();
  const swBuckets: [string[], string[]] = [[], []]; // [sw=false, sw=true]

  for (const term of terms) {
    const low = term.toLowerCase();
    canonical.set(low, term);
    const chars = Array.from(low);
    const sw = chars.length > 0 && isWordChar(chars[0]);
    swBuckets[sw ? 1 : 0].push(low);
  }

  const parts: string[] = [];
  for (const sw of [false, true]) {
    const keys = swBuckets[sw ? 1 : 0];
    if (keys.length === 0) continue;
    const root = makeTrieNode();
    for (const k of keys) {
      const codepoints = Array.from(k);
      let node = root;
      for (const ch of codepoints) {
        let nxt = node.children.get(ch);
        if (!nxt) {
          nxt = makeTrieNode();
          node.children.set(ch, nxt);
        }
        node = nxt;
      }
      node.hasEnd = true;
      node.ewEnd = codepoints.length > 0 && isWordChar(codepoints[codepoints.length - 1]);
    }
    const body = kwTrieToRegex(root);
    const pre = sw ? "(?<![\\p{L}\\p{N}_])" : "";
    parts.push(`${pre}(?:${body})`);
  }

  try {
    const pattern = new RegExp(parts.join("|"), "giu");
    return {
      key: terms.map((t) => t.toLowerCase()).join("|"),
      terms,
      canonical,
      pattern,
    };
  } catch {
    return null;
  }
}

const TR_TAG_OPENER_RE = /\[[A-Z]{2,4}:\s/g;

export function extractLogBodyOffset(line: string): number {
  if (!line) return 0;
  const spMatch = /^\[\d{2}:\d{2}:\d{2}\]\s+[^:\[\]\r\n]{1,48}:\s*/.exec(line);
  if (spMatch) return spMatch[0].length;
  const tsMatch = /^\[\d{2}:\d{2}:\d{2}\]\s*/.exec(line);
  if (tsMatch) return tsMatch[0].length;
  return 0;
}

export function matchLogLineKeywords(
  line: string,
  compiled: CompiledKeywordWatch | null
): { terms: string[]; spans: [number, number][] } {
  if (!line || !compiled) return { terms: [], spans: [] };
  const startOffset = extractLogBodyOffset(line);
  if (startOffset >= line.length) return { terms: [], spans: [] };

  const openerRanges: [number, number][] = [];
  if (line.indexOf("[", startOffset) !== -1) {
    TR_TAG_OPENER_RE.lastIndex = startOffset;
    let om: RegExpExecArray | null;
    while ((om = TR_TAG_OPENER_RE.exec(line)) !== null) {
      openerRanges.push([om.index, om.index + om[0].length]);
    }
  }

  const terms: string[] = [];
  const seen = new Set<string>();
  const spans: [number, number][] = [];
  compiled.pattern.lastIndex = startOffset;

  let m: RegExpExecArray | null;
  while ((m = compiled.pattern.exec(line)) !== null) {
    const hit = m[0];
    if (!hit) {
      compiled.pattern.lastIndex += 1;
      continue;
    }
    const s = m.index;
    const e = s + hit.length;
    if (
      openerRanges.length > 0 &&
      openerRanges.some(([os, oe]) => !(e <= os || s >= oe))
    ) {
      continue;
    }
    spans.push([s, e]);
    const low = hit.toLowerCase();
    if (!seen.has(low)) {
      seen.add(low);
      terms.push(compiled.canonical.get(low) || hit);
    }
  }
  return { terms, spans };
}

export function getBrowserKeywordNotifyPref(): boolean {
  try {
    return window.localStorage.getItem(KW_BROWSER_NOTIFY_KEY) === "1";
  } catch {
    return false;
  }
}

export function setBrowserKeywordNotifyPref(enabled: boolean): void {
  try {
    if (enabled) {
      window.localStorage.setItem(KW_BROWSER_NOTIFY_KEY, "1");
    } else {
      window.localStorage.removeItem(KW_BROWSER_NOTIFY_KEY);
    }
  } catch {
    /* ignore storage restrictions */
  }
}

export function maybeFireBrowserKeywordNotification(keywords: string[], line: string): void {
  if (!keywords.length || typeof window === "undefined" || !("Notification" in window)) {
    return;
  }
  if (!getBrowserKeywordNotifyPref() || Notification.permission !== "granted") {
    return;
  }
  try {
    new Notification(`Keyword Watch: ${keywords.join(", ")}`, {
      body: line.length > 180 ? `${line.slice(0, 177)}...` : line,
      tag: `rhythm-kw-${keywords.map((k) => k.toLowerCase()).join("-")}`,
    });
  } catch {
    /* ignore notification restrictions */
  }
}
