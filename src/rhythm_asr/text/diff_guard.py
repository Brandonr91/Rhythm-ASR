"""Surface text cleanup, Pass 2/3 fail-closed diff guards, and boundary overlap dedupe."""

from __future__ import annotations

from collections import Counter
import difflib
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rhythm_asr.text.vocab import CustomVocabRules

_LOG_LINE_SPEAKER_RE = re.compile(r"^(\[\d{2}:\d{2}:\d{2}\])\s+([^:\[\]\r\n]{1,48}:)\s+(.*)$")
_LOG_LINE_TS_RE = re.compile(r"^(\[\d{2}:\d{2}:\d{2}\])\s+(.*)$")
_TR_TAG_OPENER_RE = re.compile(r"\[[A-Z]{2,4}:\s")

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


_PASS3_UNICODE_NON_WORD_RE = re.compile(r"[^\w']+", re.UNICODE)
_PASS3_SPLIT_SEP_RE = re.compile(r"[\s\-/]+")
_PASS3_TS_PREFIX_RE = re.compile(r"^\[\d{2}:\d{2}:\d{2}\]\s+")
_PASS3_ANY_TS_RE = re.compile(r"\[\d{2}:\d{2}:\d{2}\]")
_PASS3_SPEAKER_NUM_RE = re.compile(r"(?:^|[\s.!?(\[])speaker\s+\d+:\s+", re.IGNORECASE)
_PASS3_SP_PREFIX_RE = re.compile(
    r"^([^\W\d_][\w.-]{0,30}(?:\s+[\w.-]{1,20})?):\s+",
    re.UNICODE,
)
_PASS3_INLINE_SP_RE = re.compile(
    r"(?:^|[.!?]\s+|\n\s*)([^\W\d_][\w.-]{0,24}(?:\s+[^\W\d_][\w.-]{0,18})?):\s+|"
    r"(?:\s)([^\W\d_][\w.-]{0,24}):\s+",
    re.UNICODE,
)
_PASS3_EMBEDDED_SP_RE = re.compile(
    r"(?:^|\n)\s*(?:\[\d{2}:\d{2}:\d{2}\]\s+)?(?:speaker\s+\d+|[^\W\d_][\w.-]{0,30}):\s+",
    re.IGNORECASE | re.UNICODE,
)
_PASS3_META_PREFIX_RE = re.compile(
    r"^(?:here(?:'s| is)\s+(?:the\s+)?(?:corrected|cleaned|edited|polished|revised)|"
    r"(?:corrected|cleaned|edited|polished|revised)(?:\s+(?:transcript|text|block))?:|"
    r"sure[,!:]\s+|i\s+have\s+(?:corrected|cleaned|edited|polished|revised))",
    re.IGNORECASE,
)


def _pass3_norm_tokens(text: str) -> list[str]:
    """Extract Unicode-safe normalized content tokens (splitting hyphens/slashes, skipping English fillers)."""
    toks: list[str] = []
    for raw in _PASS3_SPLIT_SEP_RE.split(text or ""):
        if not raw or is_filler(raw):
            continue
        cleaned = _PASS3_UNICODE_NON_WORD_RE.sub("", raw.casefold()).strip("'")
        if cleaned:
            toks.append(cleaned)
    return toks


def _contains_token_subseq(haystack: list[str], needle: list[str]) -> bool:
    if not needle or len(needle) > len(haystack):
        return False
    m = len(needle)
    for i in range(len(haystack) - m + 1):
        if haystack[i : i + m] == needle:
            return True
    return False


def evaluate_pass3_diff_guard(
    orig_text: str,
    candidate_text: str,
    *,
    min_retention: float = 0.78,
    rules: CustomVocabRules | None = None,
    speaker: str = "",
    max_shrink: float = 0.15,
    max_grow: float = 0.12,
) -> tuple[bool, str, str, dict[str, float]]:
    """Fail-closed Pass 3C diff guard enforcing verbatim retention, word-count delta, vocab lock, and speaker lock.

    Returns `(passed, reject_reason, locked_candidate_text, metrics)`.
    """
    raw_cand = candidate_text or ""
    orig = " ".join((orig_text or "").split()).strip()
    cand = " ".join(raw_cand.split()).strip()
    empty_metrics = {
        "token_retention": 0.0,
        "backward_retention": 0.0,
        "seq_ratio": 0.0,
        "word_delta_pct": 0.0,
    }
    if not orig or not cand:
        return False, "empty_output", "", empty_metrics
    if not any(ch.isalnum() for ch in cand):
        return False, "no_alnum", "", empty_metrics
    if "\u2014" in cand:
        return False, "em_dash_present", "", empty_metrics

    # Guard against injected timestamps, speaker labels, or assistant meta-commentary (start or mid-block)
    if _PASS3_ANY_TS_RE.search(cand) and not _PASS3_ANY_TS_RE.search(orig):
        return False, "timestamp_injected", "", empty_metrics
    if _PASS3_META_PREFIX_RE.match(cand) and not _PASS3_META_PREFIX_RE.match(orig):
        return False, "meta_commentary", "", empty_metrics
    if _PASS3_SPEAKER_NUM_RE.search(cand) and not _PASS3_SPEAKER_NUM_RE.search(orig):
        return False, "speaker_label_injected", "", empty_metrics
    sp_clean = " ".join((speaker or "").split()).strip()
    if sp_clean:
        sp_pat = re.compile(rf"(?:^|[\s.!?(\[])({re.escape(sp_clean)}):\s+", re.IGNORECASE)
        if sp_pat.search(cand) and not sp_pat.search(orig):
            return False, "speaker_label_injected", "", empty_metrics
    if "\n" in raw_cand and _PASS3_EMBEDDED_SP_RE.search(raw_cand) and not _PASS3_EMBEDDED_SP_RE.search(orig_text or ""):
        return False, "speaker_label_injected", "", empty_metrics
    orig_raw_toks = _pass3_norm_tokens(orig)
    m_sp = _PASS3_SP_PREFIX_RE.match(cand)
    if m_sp and not _PASS3_SP_PREFIX_RE.match(orig):
        pref_toks = _pass3_norm_tokens(m_sp.group(1))
        orig_lead = orig_raw_toks[: len(pref_toks)]
        if not pref_toks or pref_toks != orig_lead:
            return False, "speaker_label_injected", "", empty_metrics
    for m_in in _PASS3_INLINE_SP_RE.finditer(cand):
        if m_in.start() == 0:
            continue
        lbl_raw = m_in.group(1) or m_in.group(2) or ""
        if not lbl_raw or re.search(rf"(?<!\w){re.escape(lbl_raw)}:\s+", orig, re.IGNORECASE):
            continue
        lbl_toks = _pass3_norm_tokens(lbl_raw)
        if not lbl_toks or not _contains_token_subseq(orig_raw_toks, lbl_toks):
            return False, "speaker_label_injected", "", empty_metrics

    # Apply canonical .vocab rules + locking and verify no canonical term from orig was dropped
    if rules is not None and bool(rules):
        orig_v = rules.apply(orig)
        cand_v = rules.apply(cand)
        locked = rules.lock_canonical_terms(orig_v, cand_v).strip()
        canon_terms = rules.extract_canonical_terms(orig_v, max_terms=16)
        for ct in canon_terms:
            pre_b = r"(?<!\w)" if (ct[0].isalnum() or ct[0] == "_") else ""
            post_b = r"(?!\w)" if (ct[-1].isalnum() or ct[-1] == "_") else ""
            if not re.search(f"{pre_b}{re.escape(ct)}{post_b}", locked):
                return False, "canonical_vocab_dropped", locked, empty_metrics
    else:
        orig_v = orig
        locked = cand

    n_orig = len(orig_v.split())
    n_cand = len(locked.split())
    if n_orig <= 0 or n_cand <= 0:
        return False, "empty_words", locked, empty_metrics

    delta = (n_cand - n_orig) / float(n_orig)
    delta_pct = round(delta * 100.0, 2)
    if delta < (-float(max_shrink) - 1e-9):
        return False, "word_delta_below_floor", locked, {**empty_metrics, "word_delta_pct": delta_pct}
    if delta > (float(max_grow) + 1e-9):
        return False, "word_delta_above_ceil", locked, {**empty_metrics, "word_delta_pct": delta_pct}

    orig_toks = _pass3_norm_tokens(orig_v)
    cand_toks = _pass3_norm_tokens(locked)
    if not orig_toks or not cand_toks:
        return False, "no_content_tokens", locked, {**empty_metrics, "word_delta_pct": delta_pct}

    c_orig = Counter(orig_toks)
    c_cand = Counter(cand_toks)
    exact_overlap = c_orig & c_cand
    matched = sum(exact_overlap.values())
    rem_orig = list((c_orig - exact_overlap).elements())
    rem_cand = list((c_cand - exact_overlap).elements())
    if rem_orig and rem_cand:
        used_cand = [False] * len(rem_cand)
        for t1 in rem_orig:
            if len(t1) < 5:
                continue
            for j, t2 in enumerate(rem_cand):
                if used_cand[j] or len(t2) < 5 or abs(len(t1) - len(t2)) > 1:
                    continue
                if _within_one_edit(t1, t2):
                    used_cand[j] = True
                    matched += 1
                    break

    fwd_ret = float(matched) / float(len(orig_toks))
    bwd_ret = float(matched) / float(len(cand_toks))
    seq_ratio = difflib.SequenceMatcher(None, orig_toks, cand_toks, autojunk=False).ratio()
    metrics = {
        "token_retention": round(fwd_ret, 4),
        "backward_retention": round(bwd_ret, 4),
        "seq_ratio": round(seq_ratio, 4),
        "word_delta_pct": delta_pct,
    }

    floor = max(0.0, min(1.0, float(min_retention)))
    if fwd_ret < (floor - 1e-9):
        return False, "token_retention_below_floor", locked, metrics
    if bwd_ret < (max(0.60, floor - 0.10) - 1e-9):
        return False, "hallucinated_tokens", locked, metrics
    if seq_ratio < (max(0.55, floor - 0.16) - 1e-9):
        return False, "order_or_paraphrase_drift", locked, metrics
    return True, "", locked, metrics


def passes_pass3_diff_guard(
    orig_text: str,
    candidate_text: str,
    *,
    min_retention: float = 0.78,
    rules: CustomVocabRules | None = None,
    speaker: str = "",
    max_shrink: float = 0.15,
    max_grow: float = 0.12,
) -> bool:
    """Boolean fail-closed Pass 3C diff guard (strict content-token retention + word delta + vocab/speaker lock)."""
    ok, _reason, _locked, _metrics = evaluate_pass3_diff_guard(
        orig_text,
        candidate_text,
        min_retention=min_retention,
        rules=rules,
        speaker=speaker,
        max_shrink=max_shrink,
        max_grow=max_grow,
    )
    return ok


def _distribute_polished_block(orig_texts: list[str], polished_text: str) -> list[str]:
    """Align a combined Pass 3 polished string back across contiguous per-entry slices monotonically.

    Guarantees `' '.join(p for p in out if p) == ' '.join(polished_text.split())` with `len(out) == len(orig_texts)`.
    """
    n_entries = len(orig_texts)
    if n_entries <= 0:
        return []
    pol_words = (polished_text or "").split()
    if n_entries == 1:
        return [" ".join(pol_words)]

    orig_words: list[str] = []
    boundaries: list[int] = []
    for txt in orig_texts:
        ws = (txt or "").split()
        orig_words.extend(ws)
        boundaries.append(len(orig_words))

    n_orig = len(orig_words)
    n_pol = len(pol_words)
    if n_orig == 0:
        return [" ".join(pol_words)] + [""] * (n_entries - 1)

    orig_norm = [_PASS3_UNICODE_NON_WORD_RE.sub("", w.casefold()) or w.casefold() for w in orig_words]
    pol_norm = [_PASS3_UNICODE_NON_WORD_RE.sub("", w.casefold()) or w.casefold() for w in pol_words]
    opcodes = difflib.SequenceMatcher(None, orig_norm, pol_norm, autojunk=False).get_opcodes()

    def _map_orig_pos(pos: int) -> int:
        if pos <= 0:
            return 0
        if pos >= n_orig:
            return n_pol
        for tag, i1, i2, j1, j2 in opcodes:
            if pos < i1:
                return j1
            if i1 <= pos <= i2:
                if tag == "equal":
                    return j1 + (pos - i1)
                if tag == "delete":
                    return j1
                if tag == "insert":
                    return j2
                span_i = max(1, i2 - i1)
                return j1 + int(round((pos - i1) * (j2 - j1) / float(span_i)))
        return n_pol

    cuts: list[int] = []
    prev_c = 0
    for b_idx, b_pos in enumerate(boundaries):
        if b_idx == n_entries - 1:
            c = n_pol
        else:
            c = max(prev_c, min(n_pol, _map_orig_pos(b_pos)))
        cuts.append(c)
        prev_c = c

    out: list[str] = []
    start_c = 0
    for end_c in cuts:
        out.append(" ".join(pol_words[start_c:end_c]))
        start_c = end_c
    return out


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
