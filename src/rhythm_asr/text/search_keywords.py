"""Live transcript search, prefix-trie KeywordWatchMatcher, alert cooldowns, and HTML highlighters."""

from __future__ import annotations

from dataclasses import dataclass
import html
import re

from rhythm_asr.text.diff_guard import (
    _LOG_LINE_SPEAKER_RE,
    _LOG_LINE_TS_RE,
    _TR_TAG_OPENER_RE,
)


@dataclass(frozen=True)
class LogSearchMatch:
    entry_index: int
    line: str
    spans: tuple[tuple[int, int], ...]


def extract_log_speaker(line: str) -> str:
    """Extract Speaker name from '[HH:MM:SS] Speaker: text', or '' if unlabeled."""
    m = _LOG_LINE_SPEAKER_RE.match(line)
    return m.group(2).rstrip(":").strip() if m else ""


def extract_log_body_offset(line: str) -> int:
    """Return the character offset where spoken body text starts after '[HH:MM:SS] Speaker: '."""
    if not line:
        return 0
    m = _LOG_LINE_SPEAKER_RE.match(line)
    if m:
        pos = m.end(2)
        while pos < len(line) and line[pos] == " ":
            pos += 1
        return pos
    m2 = _LOG_LINE_TS_RE.match(line)
    if m2:
        pos = m2.end(1)
        while pos < len(line) and line[pos] == " ":
            pos += 1
        return pos
    return 0


def _is_word_char(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


def parse_keyword_watch_terms(raw: str) -> list[str]:
    """Parse newline- or comma-separated keyword watch terms (# comment lines ignored, case-deduped)."""
    if not raw:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for raw_line in raw.splitlines():
        s = raw_line.strip()
        if not s or s.startswith("#"):
            continue
        for part in s.split(","):
            term = " ".join(part.split())
            if not term:
                continue
            low = term.lower()
            if low not in seen:
                seen.add(low)
                out.append(term)
    return out


class KeywordWatchMatcher:
    """Single-pass O(text_len) prefix-trie keyword matcher with smart word/symbol boundaries."""

    __slots__ = ("_pattern", "_canonical", "_terms")

    def __init__(
        self,
        pattern: re.Pattern[str] | None,
        canonical: dict[str, str],
        terms: tuple[str, ...],
    ) -> None:
        self._pattern = pattern
        self._canonical = canonical
        self._terms = terms

    def __len__(self) -> int:
        return len(self._terms)

    def __bool__(self) -> bool:
        return bool(self._terms)

    @property
    def terms(self) -> tuple[str, ...]:
        return self._terms

    def find_matches(
        self,
        text: str,
        *,
        body_only: bool = True,
    ) -> tuple[list[str], list[tuple[int, int]]]:
        """Return (unique_matched_canonical_terms, [(start, end), ...]) in O(text_len)."""
        if not text or self._pattern is None:
            return [], []
        start_pos = extract_log_body_offset(text) if body_only else 0
        if start_pos >= len(text):
            return [], []
        opener_ranges: list[tuple[int, int]] = (
            [(m.start(), m.end()) for m in _TR_TAG_OPENER_RE.finditer(text, start_pos)]
            if "[" in text
            else []
        )
        matched_terms: list[str] = []
        seen: set[str] = set()
        spans: list[tuple[int, int]] = []
        canonical = self._canonical
        for m in self._pattern.finditer(text, start_pos):
            s, e = m.start(), m.end()
            if e <= s:
                continue
            if opener_ranges and any(not (e <= os_i or s >= oe_i) for os_i, oe_i in opener_ranges):
                continue
            spans.append((s, e))
            raw_hit = m.group(0)
            low = raw_hit.lower()
            if low not in seen:
                seen.add(low)
                matched_terms.append(canonical.get(low, raw_hit))
        return matched_terms, spans


_EMPTY_KEYWORD_WATCH = KeywordWatchMatcher(None, {}, ())


def compile_keyword_watch(raw: str) -> KeywordWatchMatcher:
    """Compile newline/comma-separated watch terms into a single-pass prefix-trie regex."""
    terms = parse_keyword_watch_terms(raw)
    if not terms:
        return _EMPTY_KEYWORD_WATCH
    canonical: dict[str, str] = {t.lower(): t for t in terms}

    # Partition roots ONLY by starts_with_word_char (True vs False are mutually exclusive at any index)
    # and attach per-terminal (?!\w) guards inside the trie AFTER longer child continuations so shorter
    # symbol/word prefixes (e.g. "C" vs "C++", "C++" vs "C++20") never shadow longer matches.
    sw_buckets: dict[bool, list[str]] = {}
    for low in canonical:
        sw_buckets.setdefault(_is_word_char(low[0]), []).append(low)

    def _kw_trie_to_regex(root: dict[str, object]) -> str:
        def _collapse(node: dict[str, object]) -> tuple[str, dict[str, object]]:
            parts_c: list[str] = []
            cur = node
            while len(cur) == 1 and "" not in cur:
                ch, nxt = next(iter(cur.items()))
                parts_c.append(re.escape(ch))
                cur = nxt  # type: ignore[assignment]
            return "".join(parts_c), cur

        p0, n0 = _collapse(root)
        stack: list[tuple[str, dict[str, object], list[str], list[str]]] = [
            (p0, n0, sorted(k for k in n0 if k != ""), [])
        ]
        while True:
            prefix, node, keys, branches = stack[-1]
            if len(branches) < len(keys):
                ch = keys[len(branches)]
                cp, cn = _collapse(node[ch])  # type: ignore[arg-type]
                stack.append((re.escape(ch) + cp, cn, sorted(k for k in cn if k != ""), []))
                continue
            has_end = "" in node
            ew_end = bool(node.get("")) if has_end else False
            end_guard = r"(?!\w)" if ew_end else ""
            if not branches:
                frag = prefix + end_guard
            else:
                child_alt = branches[0] if len(branches) == 1 else ("(?:" + "|".join(branches) + ")")
                frag = f"{prefix}(?:{child_alt}|{end_guard})" if has_end else (prefix + child_alt)
            stack.pop()
            if not stack:
                return frag
            stack[-1][3].append(frag)

    def _compile_trie() -> re.Pattern[str]:
        parts: list[str] = []
        for sw in (False, True):
            keys = sw_buckets.get(sw)
            if not keys:
                continue
            trie: dict[str, object] = {}
            for k in keys:
                node = trie
                for ch in k:
                    node = node.setdefault(ch, {})  # type: ignore[assignment]
                node[""] = _is_word_char(k[-1])
            body = _kw_trie_to_regex(trie)
            pre = r"(?<!\w)" if sw else ""
            parts.append(f"{pre}(?:{body})")
        return re.compile("|".join(parts), re.IGNORECASE)

    def _compile_flat() -> re.Pattern[str]:
        # Global longest-first fallback with per-term boundary guards (zero cross-bucket shadowing)
        branches: list[str] = []
        for k in sorted(canonical, key=len, reverse=True):
            pre = r"(?<!\w)" if _is_word_char(k[0]) else ""
            post = r"(?!\w)" if _is_word_char(k[-1]) else ""
            branches.append(f"{pre}{re.escape(k)}{post}")
        return re.compile("|".join(branches), re.IGNORECASE)

    try:
        pattern = _compile_trie()
    except (re.error, RecursionError):
        try:
            pattern = _compile_flat()
        except (re.error, RecursionError):
            return _EMPTY_KEYWORD_WATCH
    return KeywordWatchMatcher(pattern, canonical, tuple(terms))


class KeywordAlertTracker:
    """Zero-spam turn deduplicator (Pass 1 -> Pass 2 safe) + per-keyword monotonic cooldown."""

    MAX_FIRED_TURNS = 512

    def __init__(self) -> None:
        self._fired_turns: dict[tuple[int, str], None] = {}
        self._last_alert_t: dict[str, float] = {}

    def reset(self) -> None:
        self._fired_turns.clear()
        self._last_alert_t.clear()

    def check_turn(
        self,
        entry_idx: int,
        text: str,
        *,
        matcher: KeywordWatchMatcher,
        cooldown_s: float,
        now: float,
        body_only: bool = True,
    ) -> list[str]:
        """Return newly triggered canonical keywords for entry_idx that pass turn-dedupe and cooldown."""
        if not matcher or not text:
            return []
        hits, _spans = matcher.find_matches(text, body_only=body_only)
        if not hits:
            return []
        cd = max(0.0, float(cooldown_s))
        newly_triggered: list[str] = []
        for term in hits:
            low = term.lower()
            turn_key = (int(entry_idx), low)
            if turn_key in self._fired_turns:
                continue
            self._fired_turns[turn_key] = None
            while len(self._fired_turns) > self.MAX_FIRED_TURNS:
                oldest = next(iter(self._fired_turns))
                self._fired_turns.pop(oldest, None)
            prev_t = self._last_alert_t.get(low)
            if prev_t is not None and (now - prev_t) < cd:
                continue
            self._last_alert_t[low] = float(now)
            newly_triggered.append(term)
        return newly_triggered


def find_match_spans(text: str, query: str) -> tuple[tuple[int, int], ...]:
    """Return all non-overlapping case-insensitive (start, end) spans of query in text."""
    q = query.strip().lower()
    if not q or not text:
        return ()
    low = text.lower()
    spans: list[tuple[int, int]] = []
    qlen = len(q)
    pos = 0
    while True:
        idx = low.find(q, pos)
        if idx < 0:
            break
        spans.append((idx, idx + qlen))
        pos = idx + qlen
    return tuple(spans)


def search_transcript_entries(
    entries: list[str],
    query: str = "",
    speaker_filter: str = "",
) -> list[LogSearchMatch]:
    """Search across an entire session's transcript entries with optional speaker filter."""
    q = query.strip()
    sp_f = speaker_filter.strip().lower()
    results: list[LogSearchMatch] = []
    for idx, line in enumerate(entries):
        if sp_f:
            if extract_log_speaker(line).lower() != sp_f:
                continue
        if q:
            spans = find_match_spans(line, q)
            if not spans:
                continue
            results.append(LogSearchMatch(entry_index=idx, line=line, spans=spans))
        else:
            results.append(LogSearchMatch(entry_index=idx, line=line, spans=()))
    return results


def render_log_line_spans_html(
    line: str,
    *,
    muted_color: str = "#8E939E",
    speaker_color_hex: str = "#5AC8FA",
    text_color: str = "#EAEAEA",
) -> str:
    """Render styled inline <span> fragments for a transcript line (no outer <div>, for surgical QTextCursor edits)."""
    m = _LOG_LINE_SPEAKER_RE.match(line)
    if m:
        ts_end = m.end(1)
        sp_start, sp_end = m.start(2), m.end(2)
        return (
            f'<span style="color:{muted_color};">{html.escape(line[:ts_end])}</span>'
            f'<span style="color:{text_color};">{html.escape(line[ts_end:sp_start])}</span>'
            f'<span style="color:{speaker_color_hex};font-weight:600;">{html.escape(line[sp_start:sp_end])}</span>'
            f'<span style="color:{text_color};">{html.escape(line[sp_end:])}</span>'
        )
    m2 = _LOG_LINE_TS_RE.match(line)
    if m2:
        ts_end = m2.end(1)
        return (
            f'<span style="color:{muted_color};">{html.escape(line[:ts_end])}</span>'
            f'<span style="color:{text_color};">{html.escape(line[ts_end:])}</span>'
        )
    return f'<span style="color:{text_color};">{html.escape(line)}</span>'


def render_highlighted_log_line_html(
    line: str,
    query: str = "",
    *,
    active_local_occ: int = -1,
    muted_color: str = "#8E939E",
    speaker_color_hex: str = "#5AC8FA",
    text_color: str = "#EAEAEA",
    match_bg: str = "#5E4B18",
    match_fg: str = "#FFF3C4",
    active_bg: str = "#F5B82E",
    active_fg: str = "#111318",
) -> str:
    """Render one transcript log line as styled HTML with exact full-line query match highlights."""
    m = _LOG_LINE_SPEAKER_RE.match(line)
    if m:
        ts_end = m.end(1)
        sp_start, sp_end = m.start(2), m.end(2)
        style_segs = [
            (0, ts_end, muted_color, False),
            (ts_end, sp_start, text_color, False),
            (sp_start, sp_end, speaker_color_hex, True),
            (sp_end, len(line), text_color, False),
        ]
    else:
        m2 = _LOG_LINE_TS_RE.match(line)
        if m2:
            ts_end = m2.end(1)
            style_segs = [
                (0, ts_end, muted_color, False),
                (ts_end, len(line), text_color, False),
            ]
        else:
            style_segs = [(0, len(line), text_color, False)]

    spans = find_match_spans(line, query)
    if not spans:
        parts = []
        for s, e, col, bold in style_segs:
            if e <= s:
                continue
            w = "font-weight:600;" if bold else ""
            parts.append(f'<span style="color:{col};{w}">{html.escape(line[s:e])}</span>')
        return f'<div style="margin-bottom:6px;">{"".join(parts)}</div>'

    # Collect sorted cut boundaries across both style segments and match spans
    cuts: set[int] = {0, len(line)}
    for s, e, _, _ in style_segs:
        cuts.add(s)
        cuts.add(e)
    for s, e in spans:
        cuts.add(s)
        cuts.add(e)
    sorted_cuts = sorted(cuts)

    def _style_at(pos: int) -> tuple[str, bool]:
        for s, e, col, bold in style_segs:
            if s <= pos < e:
                return col, bold
        return text_color, False

    def _match_at(pos: int) -> int:
        for occ_i, (s, e) in enumerate(spans):
            if s <= pos < e:
                return occ_i
        return -1

    parts: list[str] = []
    for a, b in zip(sorted_cuts, sorted_cuts[1:]):
        if b <= a:
            continue
        chunk = html.escape(line[a:b])
        occ_i = _match_at(a)
        if occ_i >= 0:
            is_act = occ_i == active_local_occ
            bg = active_bg if is_act else match_bg
            fg = active_fg if is_act else match_fg
            weight = "700" if is_act else "600"
            parts.append(
                f'<span style="background-color:{bg};color:{fg};font-weight:{weight};'
                f'border-radius:3px;padding:0 1px;">{chunk}</span>'
            )
        else:
            col, bold = _style_at(a)
            w = "font-weight:600;" if bold else ""
            parts.append(f'<span style="color:{col};{w}">{chunk}</span>')
    return f'<div style="margin-bottom:6px;">{"".join(parts)}</div>'
