"""Prefix-trie CustomVocabRules, community vocab_packs/*.vocab loader, and word/phrase formatting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

from rhythm_asr.gui_config import OverlayConfig
from rhythm_asr.paths import VOCAB_PACKS_DIR
from rhythm_asr.text.diff_guard import (
    _ALNUM_ONLY_RE,
    _SENTENCE_END,
    _STANDALONE_I,
    _capitalize_first_alpha,
    _norm_key,
    _within_one_edit,
    is_filler,
)

BANNED_VOCAB_COLLISIONS = frozenset(
    {"school", "sure", "spiel", "benching", "tish", "tisch", "barack", "gomorrah", "nissan"}
)
_SAFE_PACK_ID_RE = re.compile(r"[^a-z0-9_-]+")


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
