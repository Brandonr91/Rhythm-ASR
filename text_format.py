"""Pure-Python smart text formatting, custom vocabulary, speaker-aware captions, and transcript log."""

from __future__ import annotations

import html
import logging
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

from gui_config import OverlayConfig

logger = logging.getLogger("parakeet_text_format")

VOCAB_PACKS_DIR = Path(__file__).resolve().parent / "vocab_packs"
BANNED_VOCAB_COLLISIONS = frozenset(
    {"school", "sure", "spiel", "benching", "tish", "tisch", "barack", "gomorrah", "nissan"}
)
_LOG_LINE_SPEAKER_RE = re.compile(r"^(\[\d{2}:\d{2}:\d{2}\])\s+([^:\[\]\r\n]{1,48}:)\s+(.*)$")
_LOG_LINE_TS_RE = re.compile(r"^(\[\d{2}:\d{2}:\d{2}\])\s+(.*)$")
_TR_TAG_OPENER_RE = re.compile(r"\[[A-Z]{2,4}:\s")
_SAFE_PACK_ID_RE = re.compile(r"[^a-z0-9_-]+")

FILLERS = {"uh", "um", "uhm", "umm", "er", "erm", "ah", "hmm", "mm", "mhm"}
_ALPHA_ONLY_RE = re.compile(r"[^a-z]+")
_ALNUM_ONLY_RE = re.compile(r"[^a-z0-9]+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?])")
_CURRENCY_SPACE_RE = re.compile(r"(?<![A-Za-z0-9])([$\u20ac\u00a3\u20aa])\s+(?=\d)")
_PERCENT_SPACE_RE = re.compile(r"(?<=\d)\s+%(?!\w)")
_DOUBLE_DOT_RE = re.compile(r"(?<!\.)\.\.(?!\.)")
_MULTI_PUNCT_RE = re.compile(r"([,;:])\1+")
_SENTENCE_END = re.compile(r"[.!?]['\"\)\]]*$")
_CLAUSE_END = re.compile(r"[,;:]['\"\)\]]*$")
_STANDALONE_I = re.compile(r"^([\"'\(\[]*)(i(?:'m|'ve|'ll|'d)?)([.,!?;:\"'\]\)]*)$", re.IGNORECASE)
_CLEAN_KEY = re.compile(r"[^a-z0-9']+")
_NO_SINGLE_DEDUPE = frozenset(
    {
        "about", "after", "again", "because", "before", "being", "could", "doing",
        "every", "first", "going", "great", "never", "other", "really", "right",
        "should", "still", "thank", "thanks", "their", "there", "these", "thing",
        "think", "those", "today", "under", "until", "water", "where", "which",
        "while", "would", "youre",
    }
)
# Affirmative, interjection, and rhetorical-question words that legitimately repeat across
# a sentence boundary (e.g. "Yes. Yes, I agree.", "No. No, never.", "Why? Why did...").
_EMPHATIC_RESTART_KEEP = frozenset(
    {
        "yes", "no", "yeah", "yep", "nope", "okay", "ok", "right", "wait", "stop",
        "please", "sorry", "thanks", "thank", "well", "now", "here", "look", "listen",
        "hey", "hi", "hello", "bye", "good", "great", "fine", "sure", "true",
        "really", "actually", "why", "what", "who", "where", "when", "how",
    }
)


def is_filler(word: str) -> bool:
    return _ALPHA_ONLY_RE.sub("", word.lower()) in FILLERS


def normalize_surface_text(text: str, *, smart_formatting: bool = True) -> str:
    """Fast deterministic surface cleanup for spacing, currency/percent, and double punctuation."""
    if not text or not smart_formatting:
        return text
    out = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
    out = _CURRENCY_SPACE_RE.sub(r"\1", out)
    out = _PERCENT_SPACE_RE.sub("%", out)
    out = _DOUBLE_DOT_RE.sub(".", out)
    out = _MULTI_PUNCT_RE.sub(r"\1", out)
    return out


def _within_one_edit(a: str, b: str) -> bool:
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        diffs = 0
        for ca, cb in zip(a, b):
            if ca != cb:
                diffs += 1
                if diffs > 1:
                    return False
        return True
    short, long_s = (a, b) if la < lb else (b, a)
    for idx, (cs, cl) in enumerate(zip(short, long_s)):
        if cs != cl:
            return short[idx:] == long_s[idx + 1 :]
    return True


def _levenshtein_similarity(a: str, b: str) -> float:
    """Return normalized [0.0, 1.0] character similarity using O(min(len(a), len(b))) space."""
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    if len(a) < len(b):
        short_s, long_s = a, b
    else:
        short_s, long_s = b, a
    m = len(short_s)
    n = len(long_s)
    prev = list(range(m + 1))
    cur = [0] * (m + 1)
    for i in range(1, n + 1):
        ci = long_s[i - 1]
        cur[0] = i
        for j in range(1, m + 1):
            cost = 0 if ci == short_s[j - 1] else 1
            ins = cur[j - 1] + 1
            dele = prev[j] + 1
            sub = prev[j - 1] + cost
            cur[j] = ins if ins < dele else (dele if dele < sub else sub)
        prev, cur = cur, prev
    dist = prev[m]
    return max(0.0, 1.0 - (float(dist) / float(max(m, n))))


def compute_refiner_diff_metrics(
    pass1_text: str,
    pass2_text: str,
    rules: CustomVocabRules | None = None,
) -> tuple[float, float]:
    """Return (word_retention, char_similarity) comparing Pass 1 and Pass 2 normalized text."""
    p1 = rules.apply(pass1_text) if (rules is not None and bool(rules)) else pass1_text
    p2 = rules.apply(pass2_text) if (rules is not None and bool(rules)) else pass2_text

    p1_toks = [
        _norm_key(w).replace("'", "")
        for w in p1.split()
        if not is_filler(w)
    ]
    p1_toks = [t for t in p1_toks if len(t) >= 2]
    p2_toks = [
        _norm_key(w).replace("'", "")
        for w in p2.split()
        if not is_filler(w)
    ]
    p2_toks = [t for t in p2_toks if t]
    p2_set = set(p2_toks)
    p2_stems = {t[:4] for t in p2_toks if len(t) >= 4}

    if not p1_toks:
        word_ret = 1.0
    else:
        kept = 0
        for t1 in p1_toks:
            if t1 in p2_set or (len(t1) >= 4 and t1[:4] in p2_stems):
                kept += 1
            elif len(t1) >= 4 and any(_within_one_edit(t1, t2) for t2 in p2_set if abs(len(t2) - len(t1)) <= 1):
                kept += 1
        word_ret = float(kept) / float(len(p1_toks))

    c1 = _ALNUM_ONLY_RE.sub("", p1.lower())[:320]
    c2 = _ALNUM_ONLY_RE.sub("", p2.lower())[:320]
    char_sim = _levenshtein_similarity(c1, c2) if (c1 and c2) else 0.0
    return word_ret, char_sim


def passes_refiner_diff_guard(
    pass1_text: str,
    pass2_text: str,
    *,
    min_retention: float = 0.40,
    source_language: str = "en",
    rules: CustomVocabRules | None = None,
) -> bool:
    """Reject destructive Pass 2 paraphrasing/misalignment while allowing homophone & vocab polish."""
    if not pass1_text or not pass2_text:
        return True
    floor = float(min_retention)
    if floor <= 0.0:
        return True
    if (source_language or "en").strip().lower() != "en":
        return True
    p1_content = [w for w in pass1_text.split() if not is_filler(w)]
    if len(p1_content) < 4:
        return True
    word_ret, char_sim = compute_refiner_diff_metrics(pass1_text, pass2_text, rules=rules)
    return max(word_ret, char_sim) >= floor


def _norm_key(word: str) -> str:
    return _CLEAN_KEY.sub("", word.lower())


def _capitalize_first_alpha(word: str) -> str:
    for idx, ch in enumerate(word):
        if ch.isalpha():
            if ch.islower():
                return word[:idx] + ch.upper() + word[idx + 1 :]
            return word
    return word


def _first_alpha_case(word: str) -> str:
    """Return 'upper', 'lower', or '' for the first alphabetic character in `word`."""
    for ch in word:
        if ch.isalpha():
            if ch.isupper():
                return "upper"
            if ch.islower():
                return "lower"
            return ""
    return ""


def dedupe_boundary_overlap(
    prev_text: str,
    new_text: str,
    max_overlap_words: int = 6,
    allow_single_word: bool = True,
    allow_empty: bool = False,
) -> str:
    """Strip overlapping prefix words repeated across a Pass 2 audio pre-roll boundary.

    Handles exact multi-word repeats (e.g. '2026 US.' / '2026 U.S. Midterm...'),
    same-speaker chunk-restart single-word stutters (e.g. 'we're going to have' / 'Have to stay',
    'This bill would.' / 'Would provide', 'companies do?' / 'Do when', 'Thank you, Mr. Chairman.' / 'Chairman.'),
    and clipped-word recovery (e.g. 'It's a fleet.' / 'It's a fleeting opportunity...').
    Never returns an empty string unless `allow_empty=True` and `new_text` is an exact duplicate token.
    """
    prev_words = prev_text.strip().split()
    new_words = new_text.strip().split()
    if not prev_words or not new_words:
        return new_text.strip()

    prev_keys = [_norm_key(w) for w in prev_words]
    new_keys = [_norm_key(w) for w in new_words]

    # Single-word chunk that exactly duplicates the previous trailing word (e.g. 'Mr. Chairman.' + 'Chairman.')
    if len(new_words) == 1:
        if (
            allow_empty
            and allow_single_word
            and prev_keys[-1]
            and prev_keys[-1] == new_keys[0]
            and len(prev_keys[-1]) >= 2
            and prev_keys[-1] not in _EMPHATIC_RESTART_KEEP
        ):
            return ""
        return new_text.strip()

    max_k = min(max_overlap_words, len(prev_keys), len(new_keys) - 1)
    strip_n = 0

    # 1. Exact suffix-to-prefix normalized match (strongest match first)
    for k in range(max_k, 0, -1):
        p_slice = prev_keys[-k:]
        n_slice = new_keys[:k]
        if not all(p_slice) or p_slice != n_slice:
            continue
        if k >= 2:
            strip_n = k
            break
        # Single-word boundary overlap: same-speaker boundaries only
        if not allow_single_word:
            continue
        tok = p_slice[0]
        prev_last = prev_words[-1]
        new_first = new_words[0]
        prev_ended_sent = bool(_SENTENCE_END.search(prev_last))
        new_is_upper = _first_alpha_case(new_first) == "upper"
        prev_is_lower = _first_alpha_case(prev_last) == "lower"

        # 1a. Classic distinctive >=5-char non-stop overlap (preserving emphatic sentence restarts)
        if (
            len(tok) >= 5
            and tok not in _NO_SINGLE_DEDUPE
            and not prev_last.endswith(("?", "!"))
            and not (prev_ended_sent and tok in _EMPHATIC_RESTART_KEEP)
        ):
            strip_n = 1
            break
        # 1b. Mid-sentence chunk restart: lowercase trailing word immediately repeated capitalized
        #     (e.g. "have" + "Have to stay", "just" + "Just an economic", "also" + "Also, have", "live" + "Live in")
        #     Never touches lowercase English repeats like "that that", "had had", or "is is".
        if len(tok) >= 2 and not prev_ended_sent and prev_is_lower and new_is_upper:
            strip_n = 1
            break
        # 1c. Spurious sentence-boundary chunk restart on multi-word clause
        #     (e.g. "This bill would." + "Would provide", "wouldn't have been." + "Been a blockade",
        #     "companies do?" + "Do when..."), while preserving emphatic restarts ("Yes. Yes, ...").
        if (
            len(tok) >= 2
            and prev_ended_sent
            and len(prev_words) >= 2
            and new_is_upper
            and tok not in _EMPHATIC_RESTART_KEEP
        ):
            strip_n = 1
            break

    # 2. Clipped-word boundary recovery:
    #    - k >= 2 context words (e.g. 'It's a fleet.' / 'It's a fleeting opportunity.')
    #    - k == 1 only when prev_text ended mid-sentence without .!? (e.g. 'The poly' / 'The Polymarket app')
    if strip_n == 0 and len(prev_keys) >= 2 and len(prev_keys[-1]) >= 3:
        clipped = prev_keys[-1]
        prev_ended_sentence = bool(_SENTENCE_END.search(prev_words[-1]))
        min_ctx = 2 if (prev_ended_sentence or not allow_single_word) else 1
        max_ctx = min(max_overlap_words - 1, len(prev_keys) - 1, len(new_keys) - 1)
        for k in range(max_ctx, min_ctx - 1, -1):
            p_ctx = prev_keys[-(k + 1) : -1]
            if all(p_ctx) and p_ctx == new_keys[:k]:
                cand = new_keys[k]
                if len(cand) > len(clipped) and cand.startswith(clipped):
                    strip_n = k
                    break

    if strip_n <= 0 or strip_n >= len(new_words):
        return new_text.strip()

    trimmed = new_words[strip_n:]
    if _SENTENCE_END.search(prev_words[-1]):
        trimmed[0] = _capitalize_first_alpha(trimmed[0])
    return " ".join(trimmed)


def _trie_to_regex(root: dict[str, dict]) -> str:
    """Iteratively serialize a character prefix-trie into a greedy longest-first regex."""
    def _collapse(node: dict[str, dict]) -> tuple[str, dict[str, dict]]:
        parts: list[str] = []
        cur = node
        while len(cur) == 1 and "" not in cur:
            ch, nxt = next(iter(cur.items()))
            parts.append(re.escape(ch))
            cur = nxt
        return "".join(parts), cur

    p0, n0 = _collapse(root)
    stack: list[tuple[str, dict[str, dict], list[str], list[str]]] = [
        (p0, n0, sorted(k for k in n0 if k != ""), [])
    ]
    while True:
        prefix, node, keys, branches = stack[-1]
        if len(branches) < len(keys):
            ch = keys[len(branches)]
            cp, cn = _collapse(node[ch])
            stack.append((re.escape(ch) + cp, cn, sorted(k for k in cn if k != ""), []))
            continue
        has_end = "" in node
        if not branches:
            frag = prefix
        elif len(branches) == 1:
            tail = f"(?:{branches[0]})?" if has_end else branches[0]
            frag = prefix + tail
        else:
            alt = "(?:" + "|".join(branches) + ")"
            frag = prefix + (f"{alt}?" if has_end else alt)
        stack.pop()
        if not stack:
            return frag
        stack[-1][3].append(frag)


class CustomVocabRules:
    """Single-pass compiled custom_vocab matcher (O(text_len) via prefix-trie regex)."""

    __slots__ = ("_pattern", "_mapping", "_count", "_dst_canonical", "_dst_pattern")

    def __init__(self, pattern: re.Pattern[str] | None, mapping: dict[str, str], count: int) -> None:
        self._pattern = pattern
        self._mapping = mapping
        self._count = count
        self._dst_canonical: dict[str, str] | None = None
        self._dst_pattern: re.Pattern[str] | None = None

    def __len__(self) -> int:
        return self._count

    def __bool__(self) -> bool:
        return self._count > 0

    def apply(self, text: str) -> str:
        if not text or self._pattern is None:
            return text
        mapping = self._mapping

        def _replace(match: re.Match[str]) -> str:
            matched = match.group(0)
            dst = mapping.get(matched.lower(), matched)
            if matched and matched[0].isupper() and dst == dst.lower():
                return _capitalize_first_alpha(dst)
            return dst

        return self._pattern.sub(_replace, text)

    def extract_canonical_terms(self, text: str, max_terms: int = 8) -> tuple[str, ...]:
        """Return up to `max_terms` canonical destination vocab terms present in `text` in O(text_len)."""
        if not text or self._count <= 0 or max_terms <= 0:
            return ()
        if self._dst_canonical is None:
            canon: dict[str, str] = {}
            for dst in self._mapping.values():
                clean_d = dst.strip()
                if len(clean_d) >= 2 and any(ch.isupper() or not ch.isalpha() for ch in clean_d):
                    canon.setdefault(clean_d.lower(), clean_d)
            self._dst_canonical = canon
            if canon:
                trie: dict[str, dict] = {}
                for k in canon:
                    node = trie
                    for ch in k:
                        node = node.setdefault(ch, {})
                    node[""] = {}
                try:
                    body = _trie_to_regex(trie)
                    self._dst_pattern = re.compile(rf"(?<!\w)(?:{body})(?!\w)", re.IGNORECASE)
                except (re.error, RecursionError):
                    try:
                        flat = "|".join(re.escape(k) for k in sorted(canon, key=len, reverse=True))
                        self._dst_pattern = re.compile(rf"(?<!\w)(?:{flat})(?!\w)", re.IGNORECASE)
                    except (re.error, RecursionError):
                        self._dst_pattern = None
        pat = self._dst_pattern
        canon_map = self._dst_canonical
        if pat is None or not canon_map:
            return ()
        found: list[str] = []
        seen: set[str] = set()
        for m in pat.finditer(text):
            low = m.group(0).lower()
            if low not in seen and low in canon_map:
                seen.add(low)
                found.append(canon_map[low])
                if len(found) >= max_terms:
                    break
        return tuple(found)

    def lock_canonical_terms(self, reference_text: str, candidate_text: str) -> str:
        """Preserve canonical domain spellings matched in `reference_text` against Pass 2 spelling drift."""
        if not candidate_text or self._count <= 0:
            return candidate_text
        out = self.apply(candidate_text)
        if not reference_text:
            return out
        locked_terms = self.extract_canonical_terms(reference_text, max_terms=16)
        if not locked_terms:
            return out
        lead_chars = "\"'(["
        trail_chars = ".,!?;:\"')]"
        words = out.split()
        if not words:
            return out
        changed_any = False
        for canon in locked_terms:
            norm_c = _ALNUM_ONLY_RE.sub("", canon.lower())
            if len(norm_c) < 4:
                continue
            max_span = min(len(words), len(canon.split()) + 1)
            i = 0
            while i < len(words):
                matched_span = 0
                rep_token = ""
                hi = min(max_span, len(words) - i)
                for span_len in range(hi, 0, -1):
                    raw_join = " ".join(words[i : i + span_len])
                    l_idx = 0
                    while l_idx < len(raw_join) and raw_join[l_idx] in lead_chars:
                        l_idx += 1
                    r_idx = len(raw_join)
                    while r_idx > l_idx and raw_join[r_idx - 1] in trail_chars:
                        r_idx -= 1
                    lead_p = raw_join[:l_idx]
                    core_s = raw_join[l_idx:r_idx]
                    trail_p = raw_join[r_idx:]
                    if not core_s:
                        continue
                    if core_s == canon:
                        matched_span = span_len
                        break
                    norm_s = _ALNUM_ONLY_RE.sub("", core_s.lower())
                    if not norm_s:
                        continue
                    is_match = (norm_s == norm_c) or (
                        len(norm_c) >= 6
                        and len(norm_s) >= 5
                        and norm_s[0] == norm_c[0]
                        and _within_one_edit(norm_s, norm_c)
                    )
                    if is_match:
                        if canon.endswith(".") and trail_p.startswith("."):
                            trail_p = trail_p[1:]
                        rep_token = f"{lead_p}{canon}{trail_p}"
                        matched_span = span_len
                        break
                if rep_token:
                    words[i : i + matched_span] = [rep_token]
                    changed_any = True
                    i += 1
                elif matched_span > 0:
                    i += matched_span
                else:
                    i += 1
        return " ".join(words) if changed_any else out


_EMPTY_CUSTOM_VOCAB = CustomVocabRules(None, {}, 0)


@dataclass(frozen=True)
class VocabPackInfo:
    pack_id: str
    title: str
    description: str
    path: Path
    rule_count: int


def parse_vocab_entries(raw: str) -> list[tuple[str, str]]:
    """Extract ordered (src, dst) pairs from a custom vocab or .vocab pack string."""
    entries: list[tuple[str, str]] = []
    if not raw:
        return entries
    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        sep = "=>" if "=>" in line else ("->" if "->" in line else ("=" if "=" in line else None))
        if not sep:
            continue
        src, dst = line.split(sep, 1)
        src, dst = src.strip(), dst.strip()
        if not src or not dst:
            continue
        entries.append((src, dst))
    return entries


def validate_vocab_pack_text(raw: str) -> list[str]:
    """Return a list of hygiene/collision errors for a .vocab pack (empty list == clean)."""
    errors: list[str] = []
    if "\u2014" in raw:
        errors.append("contains em dash (U+2014)")
    seen: set[str] = set()
    for src, dst in parse_vocab_entries(raw):
        key = src.lower()
        if key in seen:
            errors.append(f"duplicate key: {src!r}")
        seen.add(key)
        if key == dst and dst == dst.lower():
            errors.append(f"pure lowercase identity rule: {src!r} => {dst!r}")
        if key in BANNED_VOCAB_COLLISIONS:
            errors.append(f"banned common-English homophone collision: {src!r}")
    return errors


def sanitize_vocab_pack_id(name: str) -> str:
    """Turn an arbitrary filename/title into a safe single-segment .vocab pack slug."""
    stem = Path(name.strip()).stem.lower()
    slug = _SAFE_PACK_ID_RE.sub("_", stem).strip("_-")
    return slug or "custom_pack"


def _is_safe_pack_id(pack_id: str) -> bool:
    pid = pack_id.strip()
    return (
        bool(pid)
        and "\x00" not in pid
        and Path(pid).name == pid
        and "/" not in pid
        and "\\" not in pid
        and ".." not in pid
    )


def list_vocab_packs(packs_dir: Path = VOCAB_PACKS_DIR) -> list[VocabPackInfo]:
    """Discover all tracked and imported vocab_packs/*.vocab files sorted by pack_id."""
    if not packs_dir.is_dir():
        return []
    packs: list[VocabPackInfo] = []
    for p in sorted(packs_dir.glob("*.vocab"), key=lambda x: x.stem.lower()):
        if not p.is_file():
            continue
        try:
            raw = p.read_text(encoding="utf-8-sig")
        except Exception:
            continue
        title = ""
        desc = ""
        for line in raw.splitlines()[:12]:
            s = line.strip()
            if not s:
                continue
            if not s.startswith("#"):
                break
            body = s.lstrip("#").strip()
            low = body.lower()
            if low.startswith("title:") and not title:
                title = body.split(":", 1)[1].strip()
            elif low.startswith("description:") and not desc:
                desc = body.split(":", 1)[1].strip()
        if not title:
            title = p.stem.replace("_", " ").replace("-", " ").title()
        packs.append(
            VocabPackInfo(
                pack_id=p.stem,
                title=title,
                description=desc,
                path=p,
                rule_count=len(parse_vocab_entries(raw)),
            )
        )
    return packs


def load_vocab_pack_text(pack_id: str, packs_dir: Path = VOCAB_PACKS_DIR) -> str:
    """Safely load raw text of a vocab_packs/<pack_id>.vocab file, or '' if missing/invalid."""
    if not _is_safe_pack_id(pack_id):
        return ""
    try:
        path = packs_dir / f"{pack_id.strip()}.vocab"
        if not path.is_file():
            return ""
        return path.read_text(encoding="utf-8-sig")
    except Exception:
        return ""


def resolve_effective_vocab_text(cfg: OverlayConfig, packs_dir: Path = VOCAB_PACKS_DIR) -> str:
    """Merge enabled community vocab packs with personal cfg.custom_vocab (personal overrides last)."""
    chunks: list[str] = []
    seen: set[str] = set()
    for pid in getattr(cfg, "enabled_vocab_packs", ()) or ():
        if not isinstance(pid, str):
            continue
        clean_id = pid.strip()
        if not clean_id or clean_id in seen:
            continue
        seen.add(clean_id)
        txt = load_vocab_pack_text(clean_id, packs_dir=packs_dir)
        if txt.strip():
            chunks.append(txt)
    if cfg.custom_vocab and cfg.custom_vocab.strip():
        chunks.append(cfg.custom_vocab)
    return "\n".join(chunks)


def parse_custom_vocab(raw: str) -> CustomVocabRules:
    """Parse newline-separated 'heard => Replacement' (or 'heard -> Replacement') rules.

    Compiles all rules into one prefix-trie alternation regex so multi-word phrases
    match longest-first in a single O(text_len) pass, and later duplicate keys override
    earlier ones cleanly.
    """
    if not raw:
        return _EMPTY_CUSTOM_VOCAB
    mapping: dict[str, str] = {}
    for src, dst in parse_vocab_entries(raw):
        mapping[src.lower()] = dst
    if not mapping:
        return _EMPTY_CUSTOM_VOCAB
    trie: dict[str, dict] = {}
    for key in mapping:
        node = trie
        for ch in key:
            node = node.setdefault(ch, {})
        node[""] = {}
    try:
        body = _trie_to_regex(trie)
        pattern = re.compile(rf"(?<!\w)(?:{body})(?!\w)", re.IGNORECASE)
    except (re.error, RecursionError):
        # Fallback to flat depth-1 longest-first alternation if deeply nested groups exceed re._parser depth
        try:
            flat = "|".join(re.escape(k) for k in sorted(mapping, key=len, reverse=True))
            pattern = re.compile(rf"(?<!\w)(?:{flat})(?!\w)", re.IGNORECASE)
        except (re.error, RecursionError):
            return _EMPTY_CUSTOM_VOCAB
    return CustomVocabRules(pattern, mapping, len(mapping))


def apply_custom_vocab(
    text: str,
    rules: CustomVocabRules | list[tuple[re.Pattern[str], str]],
) -> str:
    if not text or not rules:
        return text
    if isinstance(rules, CustomVocabRules):
        return rules.apply(text)
    out = text
    for pat, repl in rules:
        out = pat.sub(repl, out)
    return out


def format_word(
    word: str,
    prev_word: str | None,
    *,
    smart_formatting: bool = True,
    collapse_stutters: bool = True,
    hide_fillers: bool = True,
) -> str | None:
    w = word.strip()
    if not w:
        return None
    if hide_fillers and is_filler(w):
        return None

    if collapse_stutters and prev_word:
        cur_k = _norm_key(w)
        prev_k = _norm_key(prev_word)
        if cur_k and cur_k == prev_k and len(cur_k) <= 12 and not _SENTENCE_END.search(prev_word):
            return None

    if smart_formatting:
        m = _STANDALONE_I.match(w)
        if m:
            lead, core, trail = m.groups()
            w = f"{lead}I{core[1:].lower()}{trail}"

        at_start = (prev_word is None) or bool(_SENTENCE_END.search(prev_word))
        if at_start:
            for idx, ch in enumerate(w):
                if ch.isalpha():
                    if ch.islower():
                        w = w[:idx] + ch.upper() + w[idx + 1 :]
                    break

    return w


def _collapse_phrase_stutters(words: list[str]) -> list[str]:
    """Collapse immediate 2-to-3 word phrase stutters (e.g. "I don't think I don't think")."""
    if len(words) < 4:
        return words
    out: list[str] = []
    i = 0
    n = len(words)
    while i < n:
        collapsed = False
        for k in (3, 2):
            if i + 2 * k <= n:
                a = words[i : i + k]
                b = words[i + k : i + 2 * k]
                if any(_SENTENCE_END.search(w) for w in a):
                    continue
                ka = [_norm_key(w) for w in a]
                kb = [_norm_key(w) for w in b]
                if all(ka) and ka == kb:
                    # Keep the second occurrence (preserves trailing punctuation on b[-1]),
                    # restoring leading capitalization if a[0] started a sentence.
                    kept = list(b)
                    if a[0] and a[0][0].isupper():
                        kept[0] = _capitalize_first_alpha(kept[0])
                    out.extend(kept)
                    i += 2 * k
                    collapsed = True
                    break
        if not collapsed:
            out.append(words[i])
            i += 1
    return out


def format_polished_words(
    text: str,
    cfg: OverlayConfig,
    prev_word: str | None = None,
) -> list[str]:
    """Apply format_word (hide_fillers, collapse_stutters, smart_formatting) to 2nd-pass polished text."""
    cleaned_words: list[str] = []
    cur_prev = prev_word
    for raw in text.strip().split():
        cleaned = format_word(
            raw,
            cur_prev,
            smart_formatting=cfg.smart_formatting,
            collapse_stutters=cfg.collapse_stutters,
            hide_fillers=cfg.hide_fillers,
        )
        if cleaned is None:
            continue
        cleaned_words.append(cleaned)
        cur_prev = cleaned
    if cfg.collapse_stutters and len(cleaned_words) >= 4:
        cleaned_words = _collapse_phrase_stutters(cleaned_words)
    return cleaned_words


@dataclass(frozen=True)
class DisplayLine:
    text: str
    speaker_id: str = ""
    speaker_prefix: str = ""
    is_translation: bool = False

    @property
    def full_text(self) -> str:
        return f"{self.speaker_prefix}{self.text}" if self.speaker_prefix else self.text


class CaptionBuffer:
    """Speaker-aware rolling/pop-on caption buffer with smart formatting, custom vocab, and span polish."""

    def __init__(self) -> None:
        self.items: list[tuple[int, str, str]] = []  # (seq_id, speaker_id, word)
        self._item_times: list[float] = []
        self._next_seq: int = 1
        self.pending_speaker: str = ""
        self.pending: str = ""
        self.last_activity: float = 0.0
        self._vocab_key: tuple[tuple[str, ...], str, int] | None = None
        self._vocab_epoch: int = 0
        self._vocab_rules: CustomVocabRules = _EMPTY_CUSTOM_VOCAB
        self._items_ver: int = 0
        self._vocab_cache_key: tuple[int, tuple[str, ...], str, int] | None = None
        self._vocab_cached_prefix_norm: list[tuple[str, str]] = []
        self._vocab_cached_last_turn: tuple[str, list[str]] | None = None
        self._dual_cache_key: tuple[int, int, tuple[str, ...], str, int] | None = None
        self._dual_cached_prefix_segs: list[tuple[str, int | None, list[str]]] = []
        self._dual_cached_last_seg: tuple[str, int | None, list[str]] | None = None
        self._translations: dict[int, tuple[int, str, str]] = {}  # start_seq -> (end_seq, text, lang)

    def invalidate_vocab_cache(self) -> None:
        self._vocab_epoch += 1
        self._vocab_key = None
        self._vocab_cache_key = None
        self._dual_cache_key = None

    def clear(self) -> None:
        self.items.clear()
        self._item_times.clear()
        self._translations.clear()
        self.pending_speaker = ""
        self.pending = ""
        self._items_ver += 1
        self._vocab_cache_key = None
        self._vocab_cached_prefix_norm.clear()
        self._vocab_cached_last_turn = None
        self._dual_cache_key = None
        self._dual_cached_prefix_segs.clear()
        self._dual_cached_last_seg = None

    def current_seq(self) -> int:
        return self._next_seq

    def _get_vocab(self, cfg: OverlayConfig) -> CustomVocabRules:
        packs_key = tuple(getattr(cfg, "enabled_vocab_packs", ()) or ())
        vkey = (packs_key, cfg.custom_vocab, self._vocab_epoch)
        if vkey != self._vocab_key:
            self._vocab_key = vkey
            self._vocab_rules = parse_custom_vocab(resolve_effective_vocab_text(cfg))
        return self._vocab_rules

    def add(
        self,
        committed: list[str],
        pending: str,
        cfg: OverlayConfig,
        now: float,
        speaker_id: str = "",
    ) -> list[str]:
        accepted: list[str] = []
        changed = False
        sp = speaker_id if cfg.speaker_id_enabled else ""

        for raw in committed:
            prev_word = self.items[-1][2] if self.items else None
            prev_sp = self.items[-1][1] if self.items else ""
            effective_prev = None if (sp and prev_sp and sp != prev_sp) else prev_word
            cleaned = format_word(
                raw,
                effective_prev,
                smart_formatting=cfg.smart_formatting,
                collapse_stutters=cfg.collapse_stutters,
                hide_fillers=cfg.hide_fillers,
            )
            if cleaned is None:
                continue
            self.items.append((self._next_seq, sp, cleaned))
            self._item_times.append(float(now))
            self._next_seq += 1
            accepted.append(cleaned)
            changed = True

        prev_word = self.items[-1][2] if self.items else None
        prev_sp = self.items[-1][1] if self.items else ""
        effective_prev = None if (sp and prev_sp and sp != prev_sp) else prev_word
        cleaned_pending = ""
        if pending:
            cand = format_word(
                pending,
                effective_prev,
                smart_formatting=cfg.smart_formatting,
                collapse_stutters=False,
                hide_fillers=cfg.hide_fillers,
            )
            cleaned_pending = cand or ""

        if cleaned_pending != self.pending or sp != self.pending_speaker:
            self.pending = cleaned_pending
            self.pending_speaker = sp
            changed = True

        trimmed = len(self.items) > 240
        if trimmed:
            self.items = self.items[-140:]
            self._item_times = self._item_times[-140:]
            if self._translations and self.items:
                min_sid = self.items[0][0]
                self._translations = {
                    k: v for k, v in self._translations.items() if v[0] > min_sid or k >= min_sid
                }
        if accepted or trimmed:
            self._items_ver += 1
        if changed and (accepted or cleaned_pending):
            self.last_activity = now
        return accepted

    def replace_span(
        self,
        start_seq: int,
        end_seq: int,
        polished_text: str,
        speaker_id: str,
        cfg: OverlayConfig,
    ) -> bool:
        """Surgically replace words with start_seq <= seq_id < end_seq in-place with polished text."""
        if not self.items or start_seq >= end_seq:
            return False
        indices = [i for i, (sid, _, _) in enumerate(self.items) if start_seq <= sid < end_seq]
        if not indices:
            return False
        first_i, last_i = indices[0], indices[-1]
        sp = speaker_id if cfg.speaker_id_enabled else ""
        prev_word: str | None = None
        prev_tail_words: list[str] = []
        if first_i > 0:
            prev_sp, prev_w = self.items[first_i - 1][1], self.items[first_i - 1][2]
            if not (sp and prev_sp and sp != prev_sp):
                prev_word = prev_w
                for _, item_sp, item_w in reversed(self.items[:first_i]):
                    if sp and item_sp and item_sp != sp:
                        break
                    prev_tail_words.append(item_w)
                    if len(prev_tail_words) >= 6:
                        break
                prev_tail_words.reverse()
        new_words = format_polished_words(polished_text, cfg, prev_word=prev_word)
        if not new_words:
            return False
        rules = self._get_vocab(cfg)
        orig_span_raw = " ".join(self.items[i][2] for i in indices)
        orig_span_norm = apply_custom_vocab(orig_span_raw, rules)
        locked_body = normalize_surface_text(
            rules.lock_canonical_terms(orig_span_norm, " ".join(new_words)),
            smart_formatting=cfg.smart_formatting,
        )
        new_words = locked_body.split() if locked_body else new_words
        if not passes_refiner_diff_guard(
            orig_span_norm,
            " ".join(new_words),
            min_retention=float(getattr(cfg, "refiner_min_word_retention", 0.40)),
            source_language=str(getattr(cfg, "source_language", "en")),
            rules=rules,
        ):
            return False
        if prev_tail_words:
            deduped = dedupe_boundary_overlap(" ".join(prev_tail_words), " ".join(new_words))
            new_words = deduped.split() if deduped else new_words
        if not new_words:
            return False
        # Reuse monotonic sentinel seq_ids anchored at start_seq so ordering stays intact
        replacement = [(start_seq, sp, w) for w in new_words]
        span_t = self._item_times[first_i] if first_i < len(self._item_times) else self.last_activity
        if len(self._item_times) != len(self.items):
            self._item_times = [self.last_activity] * len(self.items)
        self.items = [*self.items[:first_i], *replacement, *self.items[last_i + 1 :]]
        self._item_times = [
            *self._item_times[:first_i],
            *([span_t] * len(new_words)),
            *self._item_times[last_i + 1 :],
        ]
        self._items_ver += 1
        return True

    def span_text(self, start_seq: int, end_seq: int, cfg: OverlayConfig) -> str:
        """Return custom-vocab normalized text for words in [start_seq, end_seq) without mutating logs."""
        if end_seq <= start_seq or not self.items:
            return ""
        words = [w for sid, _sp, w in self.items if start_seq <= sid < end_seq]
        if not words:
            return ""
        return apply_custom_vocab(" ".join(words), self._get_vocab(cfg))

    def clear_translations(self) -> None:
        """Clear cached per-span translations (e.g. when changing target language)."""
        if self._translations:
            self._translations.clear()
            self._items_ver += 1
            self._dual_cache_key = None

    def set_span_translation(
        self,
        start_seq: int,
        end_seq: int,
        translation: str,
        lang_code: str = "",
        *,
        replace_inner: bool = False,
    ) -> bool:
        """Attach an asynchronous translated subtitle line to words in [start_seq, end_seq)."""
        tr = " ".join((translation or "").split()).strip()
        if not tr or not self.items or end_seq <= start_seq:
            return False
        if not any(start_seq <= sid < end_seq for sid, _, _ in self.items):
            return False
        s_i = int(start_seq)
        e_i = int(end_seq)
        if replace_inner and self._translations:
            to_delete: list[int] = []
            to_clip: list[tuple[int, tuple[int, str, str]]] = []
            for k, (k_end, k_tr, k_lg) in self._translations.items():
                if k < e_i and k_end > s_i:
                    if k < s_i:
                        # Clip any earlier outer span so it never shadows [s_i, e_i)
                        to_clip.append((k, (s_i, k_tr, k_lg)))
                    else:
                        to_delete.append(k)
            for k in to_delete:
                self._translations.pop(k, None)
            for k, new_val in to_clip:
                self._translations[k] = new_val
        self._translations[s_i] = (e_i, tr, (lang_code or "").strip().upper())
        self._items_ver += 1
        return True

    def relabel_span(
        self,
        start_seq: int,
        end_seq: int,
        speaker_id: str,
        cfg: OverlayConfig,
    ) -> bool:
        """Update speaker_id for words in [start_seq, end_seq) in-place without changing text."""
        if not self.items or start_seq >= end_seq:
            return False
        sp = speaker_id if cfg.speaker_id_enabled else ""
        changed = False
        updated: list[tuple[int, str, str]] = []
        for sid, cur_sp, word in self.items:
            if start_seq <= sid < end_seq and cur_sp != sp:
                updated.append((sid, sp, word))
                changed = True
            else:
                updated.append((sid, cur_sp, word))
        if changed:
            self.items = updated
            self._items_ver += 1
        return changed

    def relabel_tail_since(
        self,
        old_speaker_id: str,
        new_speaker_id: str,
        since_t: float,
        cfg: OverlayConfig,
    ) -> bool:
        """Retroactively relabel trailing words emitted on/after `since_t` when a turn switch settles."""
        if not cfg.speaker_id_enabled or not old_speaker_id or not new_speaker_id or old_speaker_id == new_speaker_id:
            return False
        changed = False
        if self.pending_speaker == old_speaker_id:
            self.pending_speaker = new_speaker_id
            changed = True
        if self.items and len(self._item_times) == len(self.items):
            cutoff = float(since_t)
            for idx in range(len(self.items) - 1, -1, -1):
                sid, cur_sp, word = self.items[idx]
                if self._item_times[idx] < cutoff:
                    break
                if cur_sp == old_speaker_id:
                    self.items[idx] = (sid, new_speaker_id, word)
                    changed = True
                elif cur_sp != new_speaker_id:
                    break
        if changed:
            self._items_ver += 1
        return changed

    def remap_speaker(self, old_id: str, new_id: str) -> bool:
        """Remap an auto-merged duplicate speaker_id to its canonical speaker_id across buffered words."""
        if not old_id or old_id == new_id:
            return False
        changed = False
        if self.pending_speaker == old_id:
            self.pending_speaker = new_id
            changed = True
        if self.items:
            updated: list[tuple[int, str, str]] = []
            for sid, cur_sp, word in self.items:
                if cur_sp == old_id:
                    updated.append((sid, new_id, word))
                    changed = True
                else:
                    updated.append((sid, cur_sp, word))
            if changed:
                self.items = updated
                self._items_ver += 1
        return changed

    def display_lines(
        self,
        cfg: OverlayConfig,
        fits_px: Callable[[str], bool] | None = None,
        resolve_name: Callable[[str], str] | None = None,
        fits_tr_px: Callable[[str], bool] | None = None,
    ) -> list[DisplayLine]:
        if not self.items and not self.pending:
            return []

        rules = self._get_vocab(cfg)
        packs_key = tuple(getattr(cfg, "enabled_vocab_packs", ()) or ())
        show_sp = bool(cfg.speaker_id_enabled and cfg.speaker_show_on_overlay)
        max_chars = max(12, int(cfg.max_chars))
        dual_on = bool(getattr(cfg, "dual_subtitles_enabled", False))
        tr_view = str(getattr(cfg, "translation_view", "per_turn") or "per_turn").strip().lower()
        wrapped: list[DisplayLine] = []

        if dual_on and tr_view != "original" and self._translations:
            # Dual-line / translated-span path: cache custom_vocab normalization on completed prefix
            # segments so 80 ms partial-word updates stay O(tail_len) rather than re-normalizing all segments.
            dual_key = (self._items_ver, len(self._translations), packs_key, cfg.custom_vocab, self._vocab_epoch)
            if self._dual_cache_key != dual_key:
                active_spans = sorted(self._translations.items(), key=lambda kv: kv[0])

                def _span_for_sid(sid: int) -> int | None:
                    for s_seq, span_val in active_spans:
                        if s_seq <= sid < span_val[0]:
                            return s_seq
                    return None

                raw_segs: list[tuple[str, int | None, list[str]]] = []
                for sid, sp, w in self.items:
                    sk = _span_for_sid(sid)
                    if raw_segs and raw_segs[-1][0] == sp and raw_segs[-1][1] == sk:
                        raw_segs[-1][2].append(w)
                    else:
                        raw_segs.append((sp, sk, [w]))
                prefix_segs: list[tuple[str, int | None, list[str]]] = []
                if len(raw_segs) > 1:
                    for seg_sp, seg_sk, seg_ws in raw_segs[:-1]:
                        norm_s = normalize_surface_text(
                            apply_custom_vocab(" ".join(seg_ws), rules),
                            smart_formatting=cfg.smart_formatting,
                        )
                        prefix_segs.append((seg_sp, seg_sk, norm_s.split()))
                self._dual_cached_prefix_segs = prefix_segs
                self._dual_cached_last_seg = raw_segs[-1] if raw_segs else None
                self._dual_cache_key = dual_key

            norm_segments: list[tuple[str, int | None, list[str]]] = list(self._dual_cached_prefix_segs)
            tail_seg = self._dual_cached_last_seg
            if tail_seg is not None:
                t_sp, t_sk, t_ws = tail_seg
                if self.pending and t_sp == self.pending_speaker and t_sk is None:
                    t_norm = normalize_surface_text(
                        apply_custom_vocab(" ".join([*t_ws, self.pending]), rules),
                        smart_formatting=cfg.smart_formatting,
                    )
                    norm_segments.append((t_sp, t_sk, t_norm.split()))
                else:
                    t_norm = normalize_surface_text(
                        apply_custom_vocab(" ".join(t_ws), rules),
                        smart_formatting=cfg.smart_formatting,
                    )
                    norm_segments.append((t_sp, t_sk, t_norm.split()))
                    if self.pending:
                        p_norm = normalize_surface_text(
                            apply_custom_vocab(self.pending, rules),
                            smart_formatting=cfg.smart_formatting,
                        )
                        norm_segments.append((self.pending_speaker, None, p_norm.split()))
            elif self.pending:
                p_norm = normalize_surface_text(
                    apply_custom_vocab(self.pending, rules),
                    smart_formatting=cfg.smart_formatting,
                )
                norm_segments.append((self.pending_speaker, None, p_norm.split()))

            last_seen_sp = ""
            tr_max_chars = max(14, int(round(max_chars / 0.86)))
            emitted_secondary_spans: set[int] = set()
            replaced_primary_spans: set[int] = set()
            for seg_sp, seg_sk, seg_words in norm_segments:
                if not seg_words:
                    continue
                if tr_view == "translation_only" and seg_sk is not None and seg_sk in self._translations:
                    if seg_sk in replaced_primary_spans:
                        continue
                    replaced_primary_spans.add(seg_sk)
                    _end_s, tr_only_txt, _tr_lang = self._translations[seg_sk]
                    render_words = tr_only_txt.split() if tr_only_txt else seg_words
                else:
                    render_words = seg_words
                cur_words: list[str] = []
                cur_prefix = ""
                for w in render_words:
                    if not cur_words:
                        if show_sp and seg_sp and seg_sp != last_seen_sp:
                            label = resolve_name(seg_sp) if resolve_name else seg_sp
                            cur_prefix = f"{label}: " if label else ""
                        else:
                            cur_prefix = ""
                    cand_body = " ".join([*cur_words, w])
                    cand_full = f"{cur_prefix}{cand_body}"
                    too_wide = (len(cand_full) > max_chars) or (fits_px is not None and not fits_px(cand_full))
                    if cur_words and too_wide:
                        wrapped.append(
                            DisplayLine(" ".join(cur_words), speaker_id=seg_sp, speaker_prefix=cur_prefix)
                        )
                        cur_prefix = ""
                        cur_words = [w]
                    else:
                        cur_words.append(w)
                    if seg_sp:
                        last_seen_sp = seg_sp
                    if cfg.sentence_breaks and cur_words and _SENTENCE_END.search(w):
                        wrapped.append(
                            DisplayLine(" ".join(cur_words), speaker_id=seg_sp, speaker_prefix=cur_prefix)
                        )
                        cur_words = []
                        cur_prefix = ""
                if cur_words:
                    wrapped.append(
                        DisplayLine(" ".join(cur_words), speaker_id=seg_sp, speaker_prefix=cur_prefix)
                    )
                if (
                    tr_view != "translation_only"
                    and seg_sk is not None
                    and seg_sk in self._translations
                    and seg_sk not in emitted_secondary_spans
                ):
                    emitted_secondary_spans.add(seg_sk)
                    _end_s, secondary_txt, _tr_lang = self._translations[seg_sk]
                    tr_cur: list[str] = []
                    tr_fit = fits_tr_px or fits_px
                    for tw in secondary_txt.split():
                        cand_tr = " ".join([*tr_cur, tw])
                        tr_too_wide = (len(cand_tr) > tr_max_chars) or (
                            tr_fit is not None and not tr_fit(cand_tr)
                        )
                        if tr_cur and tr_too_wide:
                            wrapped.append(
                                DisplayLine(
                                    " ".join(tr_cur),
                                    speaker_id=seg_sp,
                                    speaker_prefix="",
                                    is_translation=True,
                                )
                            )
                            tr_cur = [tw]
                        else:
                            tr_cur.append(tw)
                    if tr_cur:
                        wrapped.append(
                            DisplayLine(
                                " ".join(tr_cur),
                                speaker_id=seg_sp,
                                speaker_prefix="",
                                is_translation=True,
                            )
                        )
        else:
            # Cache custom_vocab regex normalization for all completed committed turns so 80 ms
            # partial-word updates only re-run regexes on the active tail turn instead of all lines.
            cache_key = (self._items_ver, packs_key, cfg.custom_vocab, self._vocab_epoch)
            if self._vocab_cache_key != cache_key:
                turns: list[tuple[str, list[str]]] = []
                for _, sp, w in self.items:
                    if turns and turns[-1][0] == sp:
                        turns[-1][1].append(w)
                    else:
                        turns.append((sp, [w]))
                prefix_norm: list[tuple[str, str]] = []
                if len(turns) > 1:
                    for sp, ws in turns[:-1]:
                        text_turn = normalize_surface_text(
                            apply_custom_vocab(" ".join(ws), rules),
                            smart_formatting=cfg.smart_formatting,
                        )
                        for w in text_turn.split():
                            prefix_norm.append((sp, w))
                self._vocab_cached_prefix_norm = prefix_norm
                self._vocab_cached_last_turn = turns[-1] if turns else None
                self._vocab_cache_key = cache_key

            normalized_seq = list(self._vocab_cached_prefix_norm)
            last_turn = self._vocab_cached_last_turn
            if last_turn is not None:
                lt_sp, lt_words = last_turn
                if self.pending and self.pending_speaker == lt_sp:
                    tail_text = normalize_surface_text(
                        apply_custom_vocab(" ".join([*lt_words, self.pending]), rules),
                        smart_formatting=cfg.smart_formatting,
                    )
                    for w in tail_text.split():
                        normalized_seq.append((lt_sp, w))
                else:
                    tail_text = normalize_surface_text(
                        apply_custom_vocab(" ".join(lt_words), rules),
                        smart_formatting=cfg.smart_formatting,
                    )
                    for w in tail_text.split():
                        normalized_seq.append((lt_sp, w))
                    if self.pending:
                        p_text = normalize_surface_text(
                            apply_custom_vocab(self.pending, rules),
                            smart_formatting=cfg.smart_formatting,
                        )
                        for w in p_text.split():
                            normalized_seq.append((self.pending_speaker, w))
            elif self.pending:
                p_text = normalize_surface_text(
                    apply_custom_vocab(self.pending, rules),
                    smart_formatting=cfg.smart_formatting,
                )
                for w in p_text.split():
                    normalized_seq.append((self.pending_speaker, w))

            if not normalized_seq:
                return []

            cur_words = []
            cur_sp = ""
            cur_prefix = ""
            last_seen_sp = ""

            def flush_line() -> None:
                nonlocal cur_words, cur_prefix
                if cur_words:
                    wrapped.append(DisplayLine(" ".join(cur_words), speaker_id=cur_sp, speaker_prefix=cur_prefix))
                    cur_words = []
                    cur_prefix = ""

            for sp, w in normalized_seq:
                if cur_words and sp != cur_sp:
                    flush_line()

                if not cur_words:
                    cur_sp = sp
                    if show_sp and sp and sp != last_seen_sp:
                        label = resolve_name(sp) if resolve_name else sp
                        cur_prefix = f"{label}: " if label else ""
                    else:
                        cur_prefix = ""

                cand_body = " ".join([*cur_words, w])
                cand_full = f"{cur_prefix}{cand_body}"
                too_wide = (len(cand_full) > max_chars) or (fits_px is not None and not fits_px(cand_full))
                if cur_words and too_wide:
                    flush_line()
                    cur_sp = sp
                    cur_prefix = ""
                    cur_words = [w]
                else:
                    cur_words.append(w)

                if sp:
                    last_seen_sp = sp

                if cfg.sentence_breaks and cur_words and _SENTENCE_END.search(w):
                    flush_line()

            flush_line()

        min_lines = 2 if (dual_on and tr_view in ("per_turn", "split_docs")) else 1
        n = max(min_lines, int(cfg.max_lines))
        if cfg.flow_mode == "pop":
            total = len(wrapped)
            page_start = ((total - 1) // n) * n
            return wrapped[page_start : page_start + n]
        return wrapped[-n:]

    def lines(
        self,
        cfg: OverlayConfig,
        fits_px: Callable[[str], bool] | None = None,
        resolve_name: Callable[[str], str] | None = None,
    ) -> list[str]:
        return [dl.full_text for dl in self.display_lines(cfg, fits_px=fits_px, resolve_name=resolve_name)]

    def translation_blocks(
        self,
        cfg: OverlayConfig,
        resolve_name: Callable[[str], str] | None = None,
        max_turns: int = 10,
        finalized_before_seq: int | None = None,
    ) -> dict[str, Any]:
        """Build live-capture blocks for all 4 translation views: turns, translated (with pass-through), native, live."""
        if not self.items and not self.pending:
            return {"turns": [], "translated": [], "native": [], "live": None}

        rules = self._get_vocab(cfg)
        show_sp = bool(cfg.speaker_id_enabled and cfg.speaker_show_on_overlay)
        active_spans = sorted(self._translations.items(), key=lambda kv: kv[0])

        def _span_for_sid(sid: int) -> int | None:
            for s_seq, span_val in active_spans:
                if s_seq <= sid < span_val[0]:
                    return s_seq
            return None

        # Partition items into (speaker_id, span_key, is_finalized, words)
        raw_segs: list[tuple[str, int | None, bool, list[str]]] = []
        for sid, sp, w in self.items:
            sk = _span_for_sid(sid)
            is_fin = (sk is not None) or (finalized_before_seq is not None and sid < finalized_before_seq)
            if raw_segs and raw_segs[-1][0] == sp and raw_segs[-1][1] == sk and raw_segs[-1][2] == is_fin:
                raw_segs[-1][3].append(w)
            else:
                raw_segs.append((sp, sk, is_fin, [w]))

        turns_out: list[dict[str, str]] = []
        translated_out: list[dict[str, Any]] = []
        native_out: list[dict[str, str]] = []
        live_segments: list[tuple[str, str]] = []
        emitted_tr_spans: set[int] = set()

        def _sp_prefix(sp_id: str) -> str:
            if not (show_sp and sp_id):
                return ""
            lbl = resolve_name(sp_id) if resolve_name else sp_id
            return f"{lbl}: " if lbl else ""

        for seg_sp, seg_sk, is_fin, seg_ws in raw_segs:
            if is_fin:
                norm_spoken = normalize_surface_text(
                    apply_custom_vocab(" ".join(seg_ws), rules),
                    smart_formatting=cfg.smart_formatting,
                ).strip()
                pref = _sp_prefix(seg_sp)
                tr_txt = ""
                if seg_sk is not None and seg_sk in self._translations and seg_sk not in emitted_tr_spans:
                    emitted_tr_spans.add(seg_sk)
                    _end_s, tr_txt, _tr_lang = self._translations[seg_sk]
                if norm_spoken or tr_txt:
                    turns_out.append(
                        {
                            "speaker_id": seg_sp,
                            "speaker_prefix": pref,
                            "native": norm_spoken,
                            "translated": tr_txt,
                        }
                    )
                if norm_spoken:
                    native_out.append({"speaker_id": seg_sp, "speaker_prefix": pref, "text": norm_spoken})
                # Same-language pass-through: if a finalized turn has no separate translation,
                # pass through the spoken text so Translation Only / Split Docs have zero gaps.
                eff_tr = tr_txt or norm_spoken
                if eff_tr:
                    translated_out.append(
                        {
                            "speaker_id": seg_sp,
                            "speaker_prefix": pref,
                            "text": eff_tr,
                            "is_passthrough": not bool(tr_txt),
                        }
                    )
            else:
                norm_live = normalize_surface_text(
                    apply_custom_vocab(" ".join(seg_ws), rules),
                    smart_formatting=cfg.smart_formatting,
                ).strip()
                if norm_live:
                    live_segments.append((seg_sp, norm_live))

        if self.pending:
            p_norm = normalize_surface_text(
                apply_custom_vocab(self.pending, rules),
                smart_formatting=cfg.smart_formatting,
            ).strip()
            if p_norm:
                if live_segments and live_segments[-1][0] == self.pending_speaker:
                    live_segments[-1] = (self.pending_speaker, f"{live_segments[-1][1]} {p_norm}".strip())
                else:
                    live_segments.append((self.pending_speaker, p_norm))

        live_entry: dict[str, str] | None = None
        if live_segments:
            last_sp = live_segments[-1][0]
            # Collect ONLY the contiguous trailing run for the active speaker
            contig_tail: list[str] = []
            for sp_i, txt in reversed(live_segments):
                if sp_i != last_sp:
                    break
                contig_tail.append(txt)
            contig_tail.reverse()
            live_txt = " ".join(contig_tail).strip() if contig_tail else live_segments[-1][1]
            if live_txt:
                live_entry = {
                    "speaker_id": last_sp,
                    "speaker_prefix": _sp_prefix(last_sp),
                    "text": live_txt,
                }

        cap = max(1, int(max_turns))
        return {
            "turns": turns_out[-cap:],
            "translated": translated_out[-cap:],
            "native": native_out[-cap:],
            "live": live_entry,
        }


def _format_entry_body(text: str, translation: str, translation_lang: str) -> str:
    if translation:
        safe_tr = translation.replace("[", "(").replace("]", ")")
        tag = f"{translation_lang.upper()}: " if translation_lang else ""
        return f"{text} [{tag}{safe_tr}]" if text else f"[{tag}{safe_tr}]"
    return text


def _tail_context_words(prev_plain: str, next_plain: str, max_words: int = 8) -> str:
    combined = f"{prev_plain} {next_plain}".split()
    return " ".join(combined[-max_words:])


@dataclass
class TranscriptEntry:
    stamp: str
    speaker: str
    text: str
    polished: bool = False
    created_t: float = 0.0
    started_t: float = 0.0
    translation: str = ""
    translation_lang: str = ""
    group_translation: str = ""
    group_translation_lang: str = ""
    group_translation_start: int = -1

    def body_with_translation(self) -> str:
        tr = self.group_translation or self.translation
        lg = self.group_translation_lang if self.group_translation else self.translation_lang
        return _format_entry_body(self.text, tr, lg)

    def format_line(self) -> str:
        prefix = f"{self.speaker}: " if self.speaker else ""
        return f"[{self.stamp}] {prefix}{self.body_with_translation()}"


class TranscriptLogger:
    """Maintains timestamped speaker-labeled transcript lines, 2nd-pass updates, and UTF-8 .txt saving."""

    PARAGRAPH_GAP_S = 3.0
    MIN_SENTENCE_WORDS = 5
    SOFT_CLAUSE_WORDS = 26
    MAX_UTTERANCE_WORDS = 42
    DUAL_MIN_FAST_WORDS = 3
    DUAL_CLAUSE_WORDS = 14
    DUAL_MAX_UTTERANCE_WORDS = 24
    GROUP_MAX_WORDS = 65
    GROUP_HARD_MAX_WORDS = 110
    GROUP_MAX_GAP_S = 10.0
    DISK_COALESCE_S = 0.25
    _GROUP_CHECKPOINT_STRIDE = 64
    _BAD_FILENAME_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
    _RESERVED_WIN_STEMS = frozenset(
        {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
    )

    def __init__(self, default_dir: Path) -> None:
        self.default_dir = Path(default_dir)
        self._records: list[TranscriptEntry] = []
        self._cur_words: list[str] = []
        self._cur_word_times: list[float] = []
        self._last_flush_word_counts: list[int] = []
        self._cur_stamp: str = ""
        self._cur_speaker: str = ""
        self._cur_first_word_t: float = 0.0
        self._last_word_t: float = 0.0
        self.session_file: Path | None = None
        self.last_translation_file: Path | None = None
        self._bound_file: bool = False
        self._dirty: bool = False
        self._has_pending_snapshot: bool = False
        self._ephemeral_seq: int = -1
        self._vocab_key: tuple[tuple[str, ...], str, int] | None = None
        self._vocab_epoch: int = 0
        self._vocab_rules: CustomVocabRules = _EMPTY_CUSTOM_VOCAB
        # O(1) incremental + 64-record block-checkpointed grouped-paragraph cache
        self._records_lock = threading.RLock()
        self._grouped_cache: list[str] | None = None
        self._grouped_cache_len: int = -1
        self._g_tail_state: tuple[
            int,
            str,
            str,
            list[tuple[str, str, str, str, str, int]],
            int,
            float,
            str,
        ] | None = None
        self._group_checkpoints: list[
            tuple[
                int,
                int,
                tuple[int, str, str, tuple[tuple[str, str, str, str, str, int], ...], int, float, str] | None,
            ]
        ] = []
        # Coalesced non-blocking atomic disk writer (monotonic seq prevents stale overwrites)
        self._disk_lock = threading.Lock()
        self._disk_cond = threading.Condition(self._disk_lock)
        self._disk_io_lock = threading.Lock()
        self._pending_disk_write: tuple[Path, str | None, int, str] | None = None
        self._disk_write_seq: int = 0
        self._disk_written_seq: int = 0
        self._disk_stop: bool = False
        self._disk_thread: threading.Thread | None = None

    def invalidate_vocab_cache(self) -> None:
        self._vocab_epoch += 1
        self._vocab_key = None

    def _get_vocab(self, cfg: OverlayConfig) -> CustomVocabRules:
        packs_key = tuple(getattr(cfg, "enabled_vocab_packs", ()) or ())
        vkey = (packs_key, cfg.custom_vocab, self._vocab_epoch)
        if vkey != self._vocab_key:
            self._vocab_key = vkey
            self._vocab_rules = parse_custom_vocab(resolve_effective_vocab_text(cfg))
        return self._vocab_rules

    @staticmethod
    def default_filename() -> str:
        return f"transcript-{datetime.now().strftime('%Y%m%d-%H%M%S')}.txt"

    @classmethod
    def sanitize_filename(cls, name: str) -> str:
        base = Path(name.strip()).name
        cleaned = cls._BAD_FILENAME_RE.sub("_", base).strip(" .")
        if not cleaned:
            return cls.default_filename()
        if "." not in cleaned or not cleaned.lower().endswith((".txt", ".md", ".log")):
            cleaned = f"{cleaned}.txt"
        if Path(cleaned).stem.upper() in cls._RESERVED_WIN_STEMS:
            cleaned = f"_{cleaned}"
        return cleaned

    def _should_write_disk(self, cfg: OverlayConfig) -> bool:
        return bool(self._bound_file or cfg.transcript_autosave)

    @staticmethod
    def _collect_group_translations(
        g_entries: list[tuple[str, str, str, str, str, int]],
        group_start_idx: int = -1,
    ) -> list[tuple[str, str, str]]:
        """Walk grouped entries into ordered (plain_fallback, translation, lang) covering non-overlapping sub-groups."""
        out: list[tuple[str, str, str]] = []
        n = len(g_entries)
        pos = 0
        while pos < n:
            sub_start = (group_start_idx + pos) if group_start_idx >= 0 else -1
            match_j = -1
            for j in range(n - 1, pos - 1, -1):
                g_tr = g_entries[j][3]
                g_st = g_entries[j][5]
                if not g_tr:
                    continue
                if sub_start >= 0:
                    if g_st == sub_start or (pos == 0 and g_st < 0):
                        match_j = j
                        break
                elif pos == 0:
                    match_j = j
                    break
            if match_j >= 0:
                plain_span = " ".join(t for t, *_ in g_entries[pos : match_j + 1] if t)
                out.append((plain_span, g_entries[match_j][3], g_entries[match_j][4]))
                pos = match_j + 1
            else:
                t, tr, tl, _gt, _gl, _gs = g_entries[pos]
                out.append((t, tr, tl))
                pos += 1
        return out

    @classmethod
    def _format_group_entries(
        cls,
        g_entries: list[tuple[str, str, str, str, str, int]],
        group_start_idx: int = -1,
    ) -> str:
        """Format grouped segment tuples (plain, tr, tr_lang, group_tr, group_tr_lang, group_tr_start) into one line body."""
        if not g_entries:
            return ""
        has_valid_group_tr = any(
            gt and (group_start_idx < 0 or gs < 0 or group_start_idx <= gs < group_start_idx + len(g_entries))
            for _t, _tr, _tl, gt, _gl, gs in g_entries
        )
        if has_valid_group_tr:
            spans = cls._collect_group_translations(g_entries, group_start_idx)
            plain_body = " ".join(t for t, *_ in g_entries if t)
            grouped_badges: list[tuple[str, list[str]]] = []
            for _p, tr, lg in spans:
                if not tr:
                    continue
                if grouped_badges and (not lg or not grouped_badges[-1][0] or grouped_badges[-1][0] == lg):
                    if not grouped_badges[-1][0] and lg:
                        grouped_badges[-1] = (lg, [*grouped_badges[-1][1], tr])
                    else:
                        grouped_badges[-1][1].append(tr)
                else:
                    grouped_badges.append((lg, [tr]))
            out = plain_body
            for lg, tr_parts in grouped_badges:
                out = _format_entry_body(out, " ".join(tr_parts).strip(), lg)
            return out
        parts = [
            _format_entry_body(t, tr, tl)
            for t, tr, tl, _gt, _gl, _gs in g_entries
            if t or tr
        ]
        return " ".join(parts)

    @staticmethod
    def _merge_segment_into_group(
        g_entries: list[tuple[str, str, str, str, str, int]],
        g_words: int,
        g_last_plain: str,
        r: TranscriptEntry,
    ) -> tuple[int, str]:
        deduped_text = dedupe_boundary_overlap(
            g_last_plain,
            r.text,
            allow_single_word=True,
            allow_empty=True,
        )
        if deduped_text or r.translation or r.group_translation:
            g_entries.append(
                (
                    deduped_text,
                    r.translation,
                    r.translation_lang,
                    r.group_translation,
                    r.group_translation_lang,
                    r.group_translation_start,
                )
            )
        if deduped_text:
            g_words += len(deduped_text.split())
            g_last_plain = _tail_context_words(g_last_plain, deduped_text)
        return g_words, g_last_plain

    @classmethod
    def _can_merge_into_group(
        cls,
        g_speaker: str,
        g_words: int,
        g_last_t: float,
        g_last_plain: str,
        r: TranscriptEntry,
        w_cnt: int,
    ) -> bool:
        """Sentence-aware paragraph merge: soft 65-word cap at sentence ends, 110-word hard cap mid-sentence."""
        if r.speaker != g_speaker:
            return False
        r_start = r.started_t if r.started_t > 0.0 else r.created_t
        within_gap = (
            r_start <= 0.0
            or g_last_t <= 0.0
            or (r_start - g_last_t) <= cls.GROUP_MAX_GAP_S
        )
        if not within_gap:
            return False
        next_words = g_words + w_cnt
        if next_words <= cls.GROUP_MAX_WORDS:
            return True
        if next_words > cls.GROUP_HARD_MAX_WORDS:
            return False
        prev_toks = g_last_plain.strip().split()
        prev_incomplete = bool(prev_toks and not _SENTENCE_END.search(prev_toks[-1]))
        next_toks = r.text.strip().split()
        next_starts_lower = bool(next_toks and _first_alpha_case(next_toks[0]) == "lower")
        return prev_incomplete or next_starts_lower

    @classmethod
    def _group_records(cls, records: list[TranscriptEntry]) -> list[str]:
        """Group consecutive same-speaker sentences into readable paragraphs."""
        if not records:
            return []
        out: list[str] = []
        g_start_idx = 0
        g_stamp = ""
        g_speaker = ""
        g_entries: list[tuple[str, str, str, str, str, int]] = []
        g_words = 0
        g_last_t = 0.0
        g_last_plain = ""

        def emit() -> None:
            if not g_entries:
                return
            body = cls._format_group_entries(g_entries, g_start_idx)
            if not body:
                return
            prefix = f"{g_speaker}: " if g_speaker else ""
            out.append(f"[{g_stamp}] {prefix}{body}")

        for rec_idx, r in enumerate(records):
            w_cnt = len(r.text.split())
            can_merge = bool(g_entries) and cls._can_merge_into_group(
                g_speaker, g_words, g_last_t, g_last_plain, r, w_cnt
            )
            if can_merge:
                g_words, g_last_plain = cls._merge_segment_into_group(
                    g_entries, g_words, g_last_plain, r
                )
                if r.created_t > 0.0:
                    g_last_t = r.created_t
            else:
                emit()
                g_start_idx = rec_idx
                g_stamp = r.stamp
                g_speaker = r.speaker
                g_entries = [
                    (
                        r.text,
                        r.translation,
                        r.translation_lang,
                        r.group_translation,
                        r.group_translation_lang,
                        r.group_translation_start,
                    )
                ]
                g_words = w_cnt
                g_last_t = r.created_t
                g_last_plain = _tail_context_words("", r.text)
        emit()
        return out

    def _invalidate_grouped_cache(self) -> None:
        self._grouped_cache = None
        self._grouped_cache_len = -1
        self._g_tail_state = None
        self._group_checkpoints.clear()

    def _invalidate_grouped_from(self, record_index: int = 0) -> None:
        """Rewind _grouped_cache only to the latest 64-record checkpoint <= record_index (O(1) multi-hour updates)."""
        if record_index <= 0 or self._grouped_cache is None or not self._group_checkpoints:
            self._invalidate_grouped_cache()
            return
        chosen_cp: tuple[
            int,
            int,
            tuple[int, str, str, tuple[tuple[str, str, str, str, str, int], ...], int, float, str] | None,
        ] | None = None
        keep_n = 0
        for idx_cp, cp in enumerate(self._group_checkpoints):
            if cp[0] <= record_index:
                chosen_cp = cp
                keep_n = idx_cp + 1
            else:
                break
        if chosen_cp is None:
            self._invalidate_grouped_cache()
            return
        cp_rec_idx, cp_completed_len, cp_tail = chosen_cp
        del self._group_checkpoints[keep_n:]
        del self._grouped_cache[cp_completed_len:]
        if cp_tail is not None:
            g_start_idx, g_stamp, g_speaker, g_entries_tup, g_words, g_last_t, g_last_plain = cp_tail
            g_entries = list(g_entries_tup)
            prefix = f"{g_speaker}: " if g_speaker else ""
            self._grouped_cache.append(
                f"[{g_stamp}] {prefix}{self._format_group_entries(g_entries, g_start_idx)}"
            )
            self._g_tail_state = (
                g_start_idx,
                g_stamp,
                g_speaker,
                g_entries,
                g_words,
                g_last_t,
                g_last_plain,
            )
        else:
            self._g_tail_state = None
        self._grouped_cache_len = cp_rec_idx

    def _maybe_save_group_checkpoint(self, next_rec_count: int) -> None:
        if (
            self._grouped_cache is None
            or next_rec_count <= 0
            or (next_rec_count % self._GROUP_CHECKPOINT_STRIDE) != 0
        ):
            return
        if self._group_checkpoints and self._group_checkpoints[-1][0] >= next_rec_count:
            return
        if self._g_tail_state is not None:
            g_start_idx, g_stamp, g_speaker, g_entries, g_words, g_last_t, g_last_plain = self._g_tail_state
            completed_len = max(0, len(self._grouped_cache) - 1)
            snap_tail: tuple[
                int, str, str, tuple[tuple[str, str, str, str, str, int], ...], int, float, str
            ] | None = (
                g_start_idx,
                g_stamp,
                g_speaker,
                tuple(g_entries),
                g_words,
                g_last_t,
                g_last_plain,
            )
        else:
            completed_len = len(self._grouped_cache)
            snap_tail = None
        self._group_checkpoints.append((next_rec_count, completed_len, snap_tail))

    def _step_grouped_record(self, r: TranscriptEntry, rec_count_after: int) -> None:
        assert self._grouped_cache is not None
        rec_idx = rec_count_after - 1
        w_cnt = len(r.text.split())
        if self._g_tail_state is not None:
            g_start_idx, g_stamp, g_speaker, g_entries, g_words, g_last_t, g_last_plain = self._g_tail_state
            if self._can_merge_into_group(
                g_speaker, g_words, g_last_t, g_last_plain, r, w_cnt
            ):
                g_words, g_last_plain = self._merge_segment_into_group(
                    g_entries, g_words, g_last_plain, r
                )
                if r.created_t > 0.0:
                    g_last_t = r.created_t
                prefix = f"{g_speaker}: " if g_speaker else ""
                self._grouped_cache[-1] = (
                    f"[{g_stamp}] {prefix}{self._format_group_entries(g_entries, g_start_idx)}"
                )
                self._g_tail_state = (
                    g_start_idx,
                    g_stamp,
                    g_speaker,
                    g_entries,
                    g_words,
                    g_last_t,
                    g_last_plain,
                )
                self._grouped_cache_len = rec_count_after
                self._maybe_save_group_checkpoint(rec_count_after)
                return
        entry_tup = (
            r.text,
            r.translation,
            r.translation_lang,
            r.group_translation,
            r.group_translation_lang,
            r.group_translation_start,
        )
        prefix = f"{r.speaker}: " if r.speaker else ""
        self._grouped_cache.append(
            f"[{r.stamp}] {prefix}{self._format_group_entries([entry_tup], rec_idx)}"
        )
        self._g_tail_state = (
            rec_idx,
            r.stamp,
            r.speaker,
            [entry_tup],
            w_cnt,
            r.created_t,
            _tail_context_words("", r.text),
        )
        self._grouped_cache_len = rec_count_after
        self._maybe_save_group_checkpoint(rec_count_after)

    def _get_grouped(self) -> list[str]:
        n = len(self._records)
        if self._grouped_cache is not None and self._grouped_cache_len == n:
            return self._grouped_cache
        if self._grouped_cache is None or self._grouped_cache_len < 0 or self._grouped_cache_len > n:
            self._grouped_cache = []
            self._grouped_cache_len = 0
            self._g_tail_state = None
            self._group_checkpoints.clear()
        start_idx = self._grouped_cache_len
        for idx in range(start_idx, n):
            self._step_grouped_record(self._records[idx], idx + 1)
        return self._grouped_cache

    def _append_grouped_cache(self, r: TranscriptEntry) -> None:
        """Maintain _grouped_cache in O(1) when a single record is appended via _flush_current."""
        if self._grouped_cache is None and len(self._records) == 1:
            self._grouped_cache = []
            self._grouped_cache_len = 0
            self._g_tail_state = None
            self._group_checkpoints.clear()
        elif self._grouped_cache is None or self._grouped_cache_len != len(self._records) - 1:
            self._invalidate_grouped_cache()
            return
        self._step_grouped_record(r, len(self._records))

    @property
    def record_count(self) -> int:
        with self._records_lock:
            return len(self._get_grouped())

    @property
    def pending_word_count(self) -> int:
        return len(self._cur_words)

    @property
    def last_flush_word_counts(self) -> list[int]:
        return list(self._last_flush_word_counts)

    @property
    def has_unsaved(self) -> bool:
        return bool(self._dirty and (self._records or self._cur_words))

    @property
    def bound_filename(self) -> str:
        if self.session_file is not None and self._bound_file:
            return self.session_file.name
        return ""

    @property
    def entries(self) -> list[str]:
        with self._records_lock:
            return list(self._get_grouped())

    def tail_entries(self, n: int) -> list[str]:
        k = max(0, int(n))
        with self._records_lock:
            if k == 0 or not self._records:
                return []
            return list(self._get_grouped()[-k:])

    def tail_delta(self, max_tail: int = 4) -> tuple[int, int, list[str]]:
        """Return (total_grouped_count, tail_offset, tail_lines) atomically for 0-HTTP WS patching."""
        k = max(1, int(max_tail))
        with self._records_lock:
            grouped = self._get_grouped()
            total = len(grouped)
            if total == 0:
                return 0, 0, []
            off = max(0, total - k)
            return total, off, list(grouped[off:])

    def format_pending_line(self, cfg: OverlayConfig) -> str:
        """Format in-progress unfinalized words for live draft display without mutating _records."""
        if not getattr(cfg, "transcript_logging_enabled", True):
            return ""
        with self._records_lock:
            if not self._cur_words:
                return ""
            raw_words = list(self._cur_words)
            stamp = self._cur_stamp
            speaker = self._cur_speaker
            rules = self._get_vocab(cfg)
        p_words = _collapse_phrase_stutters(raw_words) if cfg.collapse_stutters else raw_words
        if not p_words:
            return ""
        body = normalize_surface_text(
            apply_custom_vocab(" ".join(p_words), rules),
            smart_formatting=cfg.smart_formatting,
        ).strip()
        if not body:
            return ""
        ts = stamp or datetime.now().strftime("%H:%M:%S")
        prefix = f"{speaker}: " if speaker else ""
        return f"[{ts}] {prefix}{body}"

    def entries_since(self, cutoff_monotonic: float, *, include_pending: bool = True) -> list[str]:
        """Return chronological '[HH:MM:SS] Speaker: text' lines created on or after cutoff_monotonic."""
        out: list[str] = []
        with self._records_lock:
            for r in self._records:
                if r.created_t >= cutoff_monotonic:
                    out.append(r.format_line())
            if include_pending and self._cur_words and (
                self._last_word_t <= 0.0 or self._last_word_t >= cutoff_monotonic
            ):
                stamp = self._cur_stamp or datetime.now().strftime("%H:%M:%S")
                prefix = f"{self._cur_speaker}: " if self._cur_speaker else ""
                out.append(f"[{stamp}] {prefix}{' '.join(self._cur_words)}")
        return out

    def target_dir(self, cfg: OverlayConfig) -> Path:
        if cfg.transcript_dir.strip():
            return Path(cfg.transcript_dir.strip())
        return self.default_dir

    def unbind_session(self) -> None:
        self.flush_disk_sync()
        self.session_file = None
        self.last_translation_file = None
        self._bound_file = False

    def clear(self) -> None:
        with self._disk_cond:
            self._disk_write_seq += 1
            seq = self._disk_write_seq
            self._pending_disk_write = None
        with self._disk_io_lock:
            if seq > self._disk_written_seq:
                self._disk_written_seq = seq
        with self._records_lock:
            self._records.clear()
            self._invalidate_grouped_cache()
            self._cur_words.clear()
            self._cur_word_times.clear()
            self._last_flush_word_counts.clear()
            self._cur_stamp = ""
            self._cur_speaker = ""
            self._cur_first_word_t = 0.0
            self.session_file = None
            self.last_translation_file = None
            self._bound_file = False
            self._dirty = False
            self._has_pending_snapshot = False

    def add_words(
        self,
        words: list[str],
        now: float,
        cfg: OverlayConfig,
        speaker_label: str = "",
        logging_enabled: bool = True,
    ) -> list[tuple[int, str]]:
        """Append committed words; returns [(entry_index, formatted_line), ...] for finalized lines.

        When `logging_enabled=False`, sentence boundaries still emit negative ephemeral turn IDs
        with empty line strings so live overlay 2nd-pass polish stays active without storing logs.
        """
        finalized: list[tuple[int, str]] = []
        self._last_flush_word_counts.clear()
        if not words:
            return finalized

        sp = speaker_label if cfg.speaker_id_enabled else ""
        dual_on = bool(getattr(cfg, "dual_subtitles_enabled", False))
        fast_gap = (
            max(0.50, min(self.PARAGRAPH_GAP_S, float(getattr(cfg, "dual_flush_gap_s", 1.15))))
            if dual_on
            else self.PARAGRAPH_GAP_S
        )
        eff_clause_words = self.DUAL_CLAUSE_WORDS if dual_on else self.SOFT_CLAUSE_WORDS
        eff_max_words = self.DUAL_MAX_UTTERANCE_WORDS if dual_on else self.MAX_UTTERANCE_WORDS
        eff_min_sent = 4 if dual_on else self.MIN_SENTENCE_WORDS

        if self._cur_words:
            dt_gap = (now - self._last_word_t) if self._last_word_t else 0.0
            gap_triggered = (dt_gap >= self.PARAGRAPH_GAP_S) or (
                dual_on and dt_gap >= fast_gap and len(self._cur_words) >= self.DUAL_MIN_FAST_WORDS
            )
            if gap_triggered or (sp and self._cur_speaker and sp != self._cur_speaker):
                item = self._flush_current(cfg, logging_enabled=logging_enabled, now=self._last_word_t or now)
                if item is not None:
                    finalized.append(item)

        for w in words:
            if not self._cur_words:
                self._cur_stamp = datetime.now().strftime("%H:%M:%S")
                self._cur_speaker = sp
                self._cur_first_word_t = float(now)
            self._cur_words.append(w)
            self._cur_word_times.append(float(now))
            self._last_word_t = now
            n_cur = len(self._cur_words)
            should_flush = (
                (_SENTENCE_END.search(w) and n_cur >= eff_min_sent)
                or (_CLAUSE_END.search(w) and n_cur >= eff_clause_words)
                or n_cur >= eff_max_words
            )
            if should_flush:
                item = self._flush_current(cfg, logging_enabled=logging_enabled, now=now)
                if item is not None:
                    finalized.append(item)
        return finalized

    def flush_if_quiet(
        self,
        now: float,
        cfg: OverlayConfig,
        logging_enabled: bool = True,
    ) -> tuple[int, str] | None:
        self._last_flush_word_counts.clear()
        if not self._cur_words or not self._last_word_t:
            return None
        dt_gap = now - self._last_word_t
        dual_on = bool(getattr(cfg, "dual_subtitles_enabled", False))
        if dual_on and len(self._cur_words) >= self.DUAL_MIN_FAST_WORDS:
            fast_gap = max(0.50, min(self.PARAGRAPH_GAP_S, float(getattr(cfg, "dual_flush_gap_s", 1.15))))
            if dt_gap >= fast_gap:
                return self._flush_current(cfg, logging_enabled=logging_enabled, now=self._last_word_t)
        if dt_gap >= self.PARAGRAPH_GAP_S:
            return self._flush_current(cfg, logging_enabled=logging_enabled, now=self._last_word_t)
        return None

    def split_pending_at_speaker_change(
        self,
        old_speaker_label: str,
        new_speaker_label: str,
        since_t: float,
        cfg: OverlayConfig,
        logging_enabled: bool = True,
    ) -> tuple[int, str] | None:
        """Split or re-attribute pending unfinalized words straddling a detected speaker switch."""
        self._last_flush_word_counts.clear()
        if not cfg.speaker_id_enabled or not self._cur_words:
            return None
        old_sp = old_speaker_label.strip()
        new_sp = new_speaker_label.strip()
        if not old_sp or not new_sp or old_sp == new_sp or self._cur_speaker != old_sp:
            return None
        if len(self._cur_word_times) != len(self._cur_words):
            return None
        cutoff = float(since_t)
        split_i = next((i for i, wt in enumerate(self._cur_word_times) if wt >= cutoff), -1)
        if split_i < 0:
            return None
        if split_i == 0:
            # Every pending word was spoken after the switch; relabel in-place without micro-splitting
            self._cur_speaker = new_sp
            return None
        tail_words = self._cur_words[split_i:]
        tail_times = self._cur_word_times[split_i:]
        prefix_end_t = self._cur_word_times[split_i - 1]
        self._cur_words = self._cur_words[:split_i]
        self._cur_word_times = self._cur_word_times[:split_i]
        flushed = self._flush_current(cfg, logging_enabled=logging_enabled, now=prefix_end_t)
        self._cur_stamp = datetime.now().strftime("%H:%M:%S")
        self._cur_speaker = new_sp
        self._cur_first_word_t = float(tail_times[0])
        self._cur_words = tail_words
        self._cur_word_times = tail_times
        self._last_word_t = tail_times[-1]
        return flushed

    def force_flush(self, cfg: OverlayConfig, logging_enabled: bool = True) -> tuple[int, str] | None:
        self._last_flush_word_counts.clear()
        if self._cur_words:
            return self._flush_current(cfg, logging_enabled=logging_enabled, now=self._last_word_t)
        return None

    @staticmethod
    def derive_translation_path(master_path: Path, lang_code: str) -> Path:
        """Map `session.txt` + `es` -> `session.es.txt` without ever aliasing master_path."""
        p = Path(master_path)
        code = re.sub(r"[^a-z0-9]+", "", (lang_code or "tr").strip().lower()) or "tr"
        suffix = p.suffix or ".txt"
        stem = p.stem
        if stem.lower().endswith(f".{code}"):
            return p.with_name(f"{stem}.translated{suffix}")
        return p.with_name(f"{stem}.{code}{suffix}")

    @staticmethod
    def _resolve_dual_save_lang(cfg: OverlayConfig) -> str:
        if bool(getattr(cfg, "dual_subtitles_enabled", False)) and bool(
            getattr(cfg, "dual_log_translations", True)
        ):
            code = re.sub(r"[^a-z0-9]+", "", str(getattr(cfg, "target_language", "en") or "en").strip().lower())
            return code or "en"
        return ""

    @classmethod
    def _group_records_dual_docs(cls, records: list[TranscriptEntry]) -> tuple[list[str], list[str]]:
        """Group consecutive same-speaker turns into (original_master_lines, translation_doc_lines).

        Original Master contains pure spoken text (zero inline [LANG:] tags).
        Translation Document contains unified group translations when present, or per-chunk
        translations with seamless same-language pass-through.
        """
        if not records:
            return [], []
        orig_out: list[str] = []
        tr_out: list[str] = []
        g_start_idx = 0
        g_stamp = ""
        g_speaker = ""
        g_entries: list[tuple[str, str, str, str, str, int]] = []
        g_words = 0
        g_last_t = 0.0
        g_last_plain = ""

        def emit() -> None:
            if not g_entries:
                return
            orig_body = " ".join(t for t, *_ in g_entries if t)
            spans = cls._collect_group_translations(g_entries, g_start_idx)
            has_any_tr = any(tr for _p, tr, _lg in spans)
            tr_parts: list[str] = []
            for plain_span, tr, _lg in spans:
                piece = (tr or "").strip() if has_any_tr else ((tr or "").strip() or plain_span)
                if piece:
                    tr_parts.append(piece)
            tr_body = " ".join(tr_parts).strip()
            if not orig_body and not tr_body:
                return
            prefix = f"{g_speaker}: " if g_speaker else ""
            orig_out.append(f"[{g_stamp}] {prefix}{orig_body}".rstrip())
            tr_out.append(f"[{g_stamp}] {prefix}{tr_body}".rstrip())

        for rec_idx, r in enumerate(records):
            w_cnt = len(r.text.split())
            can_merge = bool(g_entries) and cls._can_merge_into_group(
                g_speaker, g_words, g_last_t, g_last_plain, r, w_cnt
            )
            if can_merge:
                g_words, g_last_plain = cls._merge_segment_into_group(
                    g_entries, g_words, g_last_plain, r
                )
                if r.created_t > 0.0:
                    g_last_t = r.created_t
            else:
                emit()
                g_start_idx = rec_idx
                g_stamp = r.stamp
                g_speaker = r.speaker
                g_entries = [
                    (
                        r.text,
                        r.translation,
                        r.translation_lang,
                        r.group_translation,
                        r.group_translation_lang,
                        r.group_translation_start,
                    )
                ]
                g_words = w_cnt
                g_last_t = r.created_t
                g_last_plain = _tail_context_words("", r.text)
        emit()
        return orig_out, tr_out

    def save_to_file(
        self,
        path: Path,
        cfg: OverlayConfig,
        bind_session: bool = True,
        include_pending: bool = True,
    ) -> Path:
        """Write current session transcript atomically (UTF-8, LF) and optionally bind for live updates.

        When live translation is enabled with dual_log_translations=True, writes TWO separate
        time-tagged documents: `session.txt` (Original Master) and `session.<lang>.txt` (Translation Doc).
        """
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        dual_lang = self._resolve_dual_save_lang(cfg)

        pending_line = ""
        if include_pending and self._cur_words:
            p_words = _collapse_phrase_stutters(self._cur_words) if cfg.collapse_stutters else self._cur_words
            rules = self._get_vocab(cfg)
            body = normalize_surface_text(
                apply_custom_vocab(" ".join(p_words), rules),
                smart_formatting=cfg.smart_formatting,
            )
            prefix = f"{self._cur_speaker}: " if self._cur_speaker else ""
            stamp = self._cur_stamp or datetime.now().strftime("%H:%M:%S")
            pending_line = f"[{stamp}] {prefix}{body}"

        tr_target: Path | None = None
        tr_payload: str | None = None
        if dual_lang:
            with self._records_lock:
                orig_lines, tr_lines = self._group_records_dual_docs(self._records)
            if pending_line:
                orig_lines.append(pending_line)
                tr_lines.append(pending_line)
            payload = ("\n".join(orig_lines) + "\n") if orig_lines else ""
            tr_target = self.derive_translation_path(target, dual_lang)
            tr_payload = ("\n".join(tr_lines) + "\n") if tr_lines else ""
        else:
            lines = list(self.entries)
            if pending_line:
                lines.append(pending_line)
            payload = ("\n".join(lines) + "\n") if lines else ""

        wrote_pending = bool(pending_line)
        with self._disk_cond:
            self._disk_write_seq += 1
            seq = self._disk_write_seq
            self._pending_disk_write = None
        self._write_payload_atomic(
            target,
            payload,
            seq,
            dual_lang=dual_lang,
            tr_target=tr_target,
            tr_payload=tr_payload,
        )
        if bind_session:
            self.session_file = target
            self._bound_file = True
        else:
            self.session_file = None
            self._bound_file = False
        self._dirty = False
        self._has_pending_snapshot = wrote_pending and bool(bind_session)
        return target

    def replace_entry_text(
        self,
        entry_index: int,
        new_text: str,
        cfg: OverlayConfig,
        *,
        diff_already_checked: bool = False,
    ) -> str | None:
        with self._records_lock:
            if entry_index < 0 or entry_index >= len(self._records):
                return None
            formatted_words = format_polished_words(new_text, cfg)
            if not formatted_words:
                return None
            rec = self._records[entry_index]
            rules = self._get_vocab(cfg)
            cleaned = apply_custom_vocab(" ".join(formatted_words), rules).strip()
            cleaned = normalize_surface_text(
                rules.lock_canonical_terms(rec.text, cleaned),
                smart_formatting=cfg.smart_formatting,
            ).strip()
            if not cleaned:
                return None
            # Guard against severe Pass 2 truncation or runaway hallucination dropping/bloating Pass 1 words
            old_words = len(rec.text.split())
            new_words = len(cleaned.split())
            is_en = (getattr(cfg, "source_language", "en") or "en").strip().lower() == "en"
            if old_words >= 6 and (new_words < int(old_words * 0.35) or new_words > int(old_words * 3.5)):
                return None
            if is_en and 1 <= old_words < 6 and new_words > max(old_words * 3 + 4, 12):
                return None
            if is_en and old_words >= 4 and new_words < 2:
                return None
            if not diff_already_checked and not passes_refiner_diff_guard(
                rec.text,
                cleaned,
                min_retention=float(getattr(cfg, "refiner_min_word_retention", 0.40)),
                source_language=str(getattr(cfg, "source_language", "en")),
                rules=rules,
            ):
                return None
            orig_stamp = rec.stamp
            orig_speaker = rec.speaker
            if entry_index > 0:
                prev_rec = self._records[entry_index - 1]
                within_turn = (
                    rec.created_t <= 0.0
                    or prev_rec.created_t <= 0.0
                    or (rec.created_t - prev_rec.created_t) <= 25.0
                )
                if within_turn:
                    cleaned = dedupe_boundary_overlap(
                        prev_rec.text,
                        cleaned,
                        allow_single_word=(prev_rec.speaker == rec.speaker),
                    )
            if rec.polished and rec.text == cleaned:
                return None
            rec.stamp = orig_stamp
            rec.speaker = orig_speaker
            rec.text = cleaned
            rec.polished = True
            self._invalidate_grouped_from(entry_index)
            formatted_line = rec.format_line()
        if self._should_write_disk(cfg) and self.session_file is not None:
            self._schedule_disk_rewrite(self._resolve_dual_save_lang(cfg))
        return formatted_line

    def _find_group_span_locked(self, entry_index: int) -> tuple[int, int, str] | None:
        """Locate the grouped paragraph [g_start, g_end] containing entry_index and its deduped plain text."""
        n = len(self._records)
        if entry_index < 0 or entry_index >= n:
            return None
        g_start = 0
        g_speaker = ""
        g_plains: list[str] = []
        g_words = 0
        g_last_t = 0.0
        g_last_plain = ""
        for idx, r in enumerate(self._records):
            w_cnt = len(r.text.split())
            can_merge = (
                idx > 0
                and bool(g_plains)
                and self._can_merge_into_group(
                    g_speaker, g_words, g_last_t, g_last_plain, r, w_cnt
                )
            )
            if can_merge:
                deduped = dedupe_boundary_overlap(
                    g_last_plain,
                    r.text,
                    allow_single_word=True,
                    allow_empty=True,
                )
                if deduped:
                    g_plains.append(deduped)
                    g_words += len(deduped.split())
                    g_last_plain = _tail_context_words(g_last_plain, deduped)
                if r.created_t > 0.0:
                    g_last_t = r.created_t
            else:
                if idx > 0 and g_start <= entry_index < idx:
                    return g_start, idx - 1, " ".join(g_plains).strip()
                g_start = idx
                g_speaker = r.speaker
                g_plains = [r.text] if r.text else []
                g_words = w_cnt
                g_last_t = r.created_t
                g_last_plain = _tail_context_words("", r.text)
        if g_start <= entry_index < n:
            return g_start, n - 1, " ".join(g_plains).strip()
        return None

    def get_group_span_and_text(self, entry_index: int) -> tuple[int, int, str] | None:
        """Return (g_start, g_end, combined_deduped_plain_text) for entry_index's grouped paragraph."""
        with self._records_lock:
            return self._find_group_span_locked(entry_index)

    def set_group_translation(
        self,
        entry_index: int,
        translation: str,
        lang_code: str,
        cfg: OverlayConfig,
    ) -> tuple[str | None, int, int]:
        """Attach a unified paragraph-level translation covering entry_index's grouped turn."""
        tr = " ".join((translation or "").replace("[", "(").replace("]", ")").split()).strip()
        if not tr:
            return None, -1, -1
        lg = (lang_code or "").strip().upper()
        with self._records_lock:
            span = self._find_group_span_locked(entry_index)
            if span is None:
                return None, -1, -1
            g_start, g_end, group_plain = span
            src_low = " ".join((group_plain or "").split()).strip().lower()
            if src_low and tr.lower() == src_low:
                return None, g_start, g_end
            rec = self._records[entry_index]
            if (
                rec.group_translation == tr
                and rec.group_translation_lang == lg
                and rec.group_translation_start == g_start
            ):
                return None, g_start, g_end
            rec.group_translation = tr
            rec.group_translation_lang = lg
            rec.group_translation_start = g_start
            if g_start == g_end:
                rec.translation = tr
                rec.translation_lang = lg
            self._invalidate_grouped_from(g_start)
            formatted_line = rec.format_line()
        if self._should_write_disk(cfg) and self.session_file is not None:
            self._schedule_disk_rewrite(self._resolve_dual_save_lang(cfg))
        return formatted_line, g_start, g_end

    def clear_entry_group_translation(self, entry_index: int) -> bool:
        """Clear group_translation on a record whose group membership changed (e.g., speaker split)."""
        with self._records_lock:
            if entry_index < 0 or entry_index >= len(self._records):
                return False
            rec = self._records[entry_index]
            if not rec.group_translation and not rec.group_translation_lang and rec.group_translation_start < 0:
                return False
            rec.group_translation = ""
            rec.group_translation_lang = ""
            rec.group_translation_start = -1
            self._invalidate_grouped_from(entry_index)
            return True

    def set_entry_translation(
        self,
        entry_index: int,
        translation: str,
        lang_code: str,
        cfg: OverlayConfig,
    ) -> str | None:
        """Attach an asynchronous translated subtitle suffix `[LANG: translation]` to a logged entry."""
        tr = " ".join((translation or "").replace("[", "(").replace("]", ")").split()).strip()
        if not tr:
            return None
        lg = (lang_code or "").strip().upper()
        with self._records_lock:
            if entry_index < 0 or entry_index >= len(self._records):
                return None
            rec = self._records[entry_index]
            src_low = " ".join((rec.text or "").split()).strip().lower()
            if src_low and tr.lower() == src_low:
                return None
            if (
                rec.translation == tr
                and rec.translation_lang == lg
                and not rec.group_translation
            ):
                return None
            rec.translation = tr
            rec.translation_lang = lg
            rec.group_translation = ""
            rec.group_translation_lang = ""
            rec.group_translation_start = -1
            self._invalidate_grouped_from(entry_index)
            formatted_line = rec.format_line()
        if self._should_write_disk(cfg) and self.session_file is not None:
            self._schedule_disk_rewrite(self._resolve_dual_save_lang(cfg))
        return formatted_line

    def replace_entry_speaker(self, entry_index: int, speaker_label: str, cfg: OverlayConfig) -> str | None:
        """Update a finalized transcript entry's speaker label retroactively (Pass 2 speaker polish)."""
        sp = speaker_label if cfg.speaker_id_enabled else ""
        with self._records_lock:
            if entry_index < 0 or entry_index >= len(self._records):
                return None
            rec = self._records[entry_index]
            if rec.speaker == sp:
                return None
            old_span = self._find_group_span_locked(entry_index)
            rec.speaker = sp
            inv_from = entry_index
            if old_span is not None:
                old_s, old_e, _ = old_span
                inv_from = min(inv_from, old_s)
                for idx_k in range(entry_index, old_e + 1):
                    rk = self._records[idx_k]
                    if rk.group_translation and rk.group_translation_start <= entry_index:
                        rk.group_translation = ""
                        rk.group_translation_lang = ""
                        rk.group_translation_start = -1
            else:
                rec.group_translation = ""
                rec.group_translation_lang = ""
                rec.group_translation_start = -1
            self._invalidate_grouped_from(inv_from)
            formatted_line = rec.format_line()
        if self._should_write_disk(cfg) and self.session_file is not None:
            self._schedule_disk_rewrite(self._resolve_dual_save_lang(cfg))
        return formatted_line

    def remap_speaker(self, old_label: str, new_label: str, cfg: OverlayConfig) -> bool:
        """Relabel all entries belonging to an auto-merged duplicate speaker."""
        if not old_label or old_label == new_label:
            return False
        changed = False
        first_changed_idx: int | None = None
        with self._records_lock:
            if self._cur_speaker == old_label:
                self._cur_speaker = new_sp = new_label
                _ = new_sp
                changed = True
            for idx_r, rec in enumerate(self._records):
                if rec.speaker == old_label:
                    rec.speaker = new_label
                    if first_changed_idx is None:
                        first_changed_idx = idx_r
                    changed = True
            if changed and first_changed_idx is not None:
                self._invalidate_grouped_from(first_changed_idx)
        if changed and self._should_write_disk(cfg) and self.session_file is not None:
            self._schedule_disk_rewrite(self._resolve_dual_save_lang(cfg))
        return changed

    def recent_text(self, n_lines: int) -> str:
        k = max(1, int(n_lines))
        lines = self.tail_entries(k)
        if self._cur_words:
            prefix = f"{self._cur_speaker}: " if self._cur_speaker else ""
            lines.append(f"[{self._cur_stamp}] {prefix}{' '.join(self._cur_words)}")
        if not lines:
            return ""
        return "\n".join(lines[-k:])

    def _flush_current(
        self,
        cfg: OverlayConfig,
        logging_enabled: bool = True,
        now: float = 0.0,
    ) -> tuple[int, str] | None:
        if not self._cur_words:
            return None
        raw_word_count = len(self._cur_words)
        self._last_flush_word_counts.append(raw_word_count)
        if not logging_enabled:
            self._cur_words.clear()
            self._cur_word_times.clear()
            self._cur_stamp = ""
            self._cur_speaker = ""
            self._cur_first_word_t = 0.0
            idx = self._ephemeral_seq
            self._ephemeral_seq -= 1
            return idx, ""
        flush_words = (
            _collapse_phrase_stutters(self._cur_words)
            if cfg.collapse_stutters
            else self._cur_words
        )
        rules = self._get_vocab(cfg)
        body = normalize_surface_text(
            apply_custom_vocab(" ".join(flush_words), rules),
            smart_formatting=cfg.smart_formatting,
        )
        started = float(self._cur_first_word_t) if self._cur_first_word_t > 0.0 else float(now)
        rec = TranscriptEntry(
            stamp=self._cur_stamp,
            speaker=self._cur_speaker,
            text=body,
            created_t=float(now),
            started_t=started,
        )
        self._cur_words.clear()
        self._cur_word_times.clear()
        self._cur_stamp = ""
        self._cur_speaker = ""
        self._cur_first_word_t = 0.0
        with self._records_lock:
            idx = len(self._records)
            self._records.append(rec)
            self._append_grouped_cache(rec)
            line = rec.format_line()
        if self._should_write_disk(cfg):
            self._has_pending_snapshot = False
            if self.session_file is None or (not self._bound_file and self.session_file.parent != self.target_dir(cfg)):
                out_dir = self.target_dir(cfg)
                self.session_file = out_dir / self.default_filename()
            self._schedule_disk_rewrite(self._resolve_dual_save_lang(cfg))
        else:
            self._dirty = True
        return idx, line

    def _materialize_grouped_payload(self) -> str:
        with self._records_lock:
            if not self._records:
                return ""
            return "\n".join(self._get_grouped()) + "\n"

    def _materialize_dual_doc_payloads(self) -> tuple[str, str]:
        with self._records_lock:
            if not self._records:
                return "", ""
            orig_lines, tr_lines = self._group_records_dual_docs(self._records)
            return (
                ("\n".join(orig_lines) + "\n") if orig_lines else "",
                ("\n".join(tr_lines) + "\n") if tr_lines else "",
            )

    @staticmethod
    def _atomic_replace_text(dest: Path, text_payload: str) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        try:
            with tmp.open("w", encoding="utf-8", newline="\n") as f:
                f.write(text_payload)
            tmp.replace(dest)
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass
            raise

    def _write_payload_atomic(
        self,
        target: Path,
        payload: str | None,
        seq: int,
        *,
        dual_lang: str = "",
        tr_target: Path | None = None,
        tr_payload: str | None = None,
    ) -> None:
        with self._disk_io_lock:
            if seq > 0 and seq <= self._disk_written_seq:
                return
            if payload is None:
                if dual_lang:
                    text_payload, tr_text = self._materialize_dual_doc_payloads()
                    eff_tr_target = tr_target or self.derive_translation_path(target, dual_lang)
                else:
                    text_payload = self._materialize_grouped_payload()
                    tr_text = None
                    eff_tr_target = None
            else:
                text_payload = payload
                tr_text = tr_payload
                eff_tr_target = tr_target
            self._atomic_replace_text(target, text_payload)
            if eff_tr_target is not None and eff_tr_target != target and tr_text is not None:
                self._atomic_replace_text(eff_tr_target, tr_text)
                self.last_translation_file = eff_tr_target
            else:
                self.last_translation_file = None
            if seq > self._disk_written_seq:
                self._disk_written_seq = seq

    def _disk_writer_loop(self) -> None:
        while True:
            with self._disk_cond:
                while self._pending_disk_write is None and not self._disk_stop:
                    self._disk_cond.wait()
                if self._pending_disk_write is None and self._disk_stop:
                    return
                # Coalesce rapid Pass 1 + Pass 2 bursts into one atomic disk rewrite
                deadline = time.monotonic() + self.DISK_COALESCE_S
                while not self._disk_stop:
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        break
                    self._disk_cond.wait(timeout=rem)
                job = self._pending_disk_write
                self._pending_disk_write = None
            if job is not None:
                target, payload, seq, dual_lang = job
                try:
                    self._write_payload_atomic(target, payload, seq, dual_lang=dual_lang)
                except Exception as exc:
                    logger.warning("Background transcript write failed (%s): %s", target, exc)

    def _schedule_disk_rewrite(self, dual_lang: str = "") -> None:
        target = self.session_file
        if target is None:
            return
        with self._disk_cond:
            self._disk_write_seq += 1
            self._pending_disk_write = (target, None, self._disk_write_seq, dual_lang)
            if self._disk_thread is None or not self._disk_thread.is_alive():
                self._disk_stop = False
                self._disk_thread = threading.Thread(
                    target=self._disk_writer_loop,
                    daemon=True,
                    name="rhythm-transcript-disk",
                )
                self._disk_thread.start()
            self._disk_cond.notify()

    def flush_disk_sync(self) -> bool:
        """Synchronously flush any pending coalesced background transcript write to disk."""
        with self._disk_cond:
            job = self._pending_disk_write
            self._pending_disk_write = None
        if job is not None:
            target, payload, seq, dual_lang = job
            try:
                self._write_payload_atomic(target, payload, seq, dual_lang=dual_lang)
                return True
            except Exception as exc:
                logger.warning("Transcript disk flush failed (%s): %s", target, exc)
                return False
        # Wait for any in-flight background atomic replace to finish before returning
        with self._disk_io_lock:
            pass
        return True

    def close(self) -> None:
        """Flush pending writes synchronously and always stop the background disk writer thread."""
        try:
            self.flush_disk_sync()
        finally:
            with self._disk_cond:
                self._disk_stop = True
                self._disk_cond.notify_all()
                th = self._disk_thread
            if th is not None and th.is_alive():
                th.join(timeout=1.5)
            self._disk_thread = None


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
