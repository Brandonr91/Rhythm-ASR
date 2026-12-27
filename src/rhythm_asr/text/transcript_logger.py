"""Timestamped speaker-labeled TranscriptLogger, retroactive Pass 2/3 updates, and dual-doc saving."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import logging
from pathlib import Path
import re
import threading
import time

from rhythm_asr.gui_config import OverlayConfig
from rhythm_asr.text.diff_guard import (
    _CLAUSE_END,
    _SENTENCE_END,
    _distribute_polished_block,
    _first_alpha_case,
    dedupe_boundary_overlap,
    evaluate_pass3_diff_guard,
    normalize_surface_text,
    passes_refiner_diff_guard,
)
from rhythm_asr.text.vocab import (
    _EMPTY_CUSTOM_VOCAB,
    _collapse_phrase_stutters,
    CustomVocabRules,
    apply_custom_vocab,
    format_polished_words,
    parse_custom_vocab,
    resolve_effective_vocab_text,
)

logger = logging.getLogger("parakeet_text_format")


def _format_entry_body(text: str, translation: str, translation_lang: str) -> str:
    if translation:
        safe_tr = translation.replace("[", "(").replace("]", ")")
        tag = f"{translation_lang.upper()}: " if translation_lang else ""
        return f"{text} [{tag}{safe_tr}]" if text else f"[{tag}{safe_tr}]"
    return text


def _tail_context_words(prev_plain: str, next_plain: str, max_words: int = 8) -> str:
    combined = f"{prev_plain} {next_plain}".split()
    return " ".join(combined[-max_words:])


@dataclass(slots=True)
class TranscriptEntry:
    stamp: str
    speaker: str
    text: str
    polished: bool = False
    pass2_settled: bool = False
    pass3a_done: bool = False
    pass3_done: bool = False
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


@dataclass(frozen=True)
class Pass3ApplyResult:
    applied: bool
    changed: bool
    rejected_reason: str = ""
    start_idx: int = -1
    end_idx: int = -1
    min_grouped_idx: int = -1
    total_grouped: int = 0
    ws_action: str = ""
    affected_group_tails: tuple[int, ...] = ()
    updated_text: str = ""
    metrics: tuple[tuple[str, float], ...] = ()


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
        self._grouped_orig_cache: list[str] | None = None
        self._grouped_tr_cache: list[str] | None = None
        self._grouped_cache_len: int = -1
        self._g_tail_state: tuple[
            int,
            str,
            str,
            list[tuple[str, str, str, str, str, int, int]],
            int,
            float,
            str,
        ] | None = None
        self._group_checkpoints: list[
            tuple[
                int,
                int,
                tuple[
                    int,
                    str,
                    str,
                    tuple[tuple[str, str, str, str, str, int, int], ...],
                    int,
                    float,
                    str,
                ] | None,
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
        g_entries: list[tuple[str, str, str, str, str, int, int]]
        | list[tuple[str, str, str, str, str, int]],
        group_start_idx: int = -1,
    ) -> list[tuple[str, str, str]]:
        """Walk grouped entries into ordered (plain_fallback, translation, lang) covering non-overlapping sub-groups."""
        out: list[tuple[str, str, str]] = []
        n = len(g_entries)

        def _entry_rec_idx(pos_i: int) -> int:
            ent = g_entries[pos_i]
            if len(ent) >= 7:
                return int(ent[6])
            return (group_start_idx + pos_i) if group_start_idx >= 0 else -1

        pos = 0
        while pos < n:
            cur_rec_idx = _entry_rec_idx(pos)
            prev_rec_idx = _entry_rec_idx(pos - 1) if pos > 0 else -1
            match_j = -1
            for j in range(n - 1, pos - 1, -1):
                g_tr = g_entries[j][3]
                g_st = g_entries[j][5]
                if not g_tr:
                    continue
                if cur_rec_idx >= 0:
                    if pos == 0:
                        if g_st < 0 or (group_start_idx <= g_st <= cur_rec_idx):
                            match_j = j
                            break
                    elif g_st == cur_rec_idx or (prev_rec_idx >= 0 and prev_rec_idx < g_st <= cur_rec_idx):
                        match_j = j
                        break
                elif pos == 0:
                    match_j = j
                    break
            if match_j >= 0:
                plain_span = " ".join(ent[0] for ent in g_entries[pos : match_j + 1] if ent[0])
                out.append((plain_span, g_entries[match_j][3], g_entries[match_j][4]))
                pos = match_j + 1
            else:
                ent = g_entries[pos]
                out.append((ent[0], ent[1], ent[2]))
                pos += 1
        return out

    @classmethod
    def _format_group_entries(
        cls,
        g_entries: list[tuple[str, str, str, str, str, int, int]]
        | list[tuple[str, str, str, str, str, int]],
        group_start_idx: int = -1,
    ) -> str:
        """Format grouped segment tuples into one line body."""
        if not g_entries:
            return ""
        last_ent = g_entries[-1]
        group_end_idx = (
            (int(last_ent[6]) if len(last_ent) >= 7 else (group_start_idx + len(g_entries) - 1))
            if group_start_idx >= 0
            else -1
        )
        has_valid_group_tr = any(
            ent[3]
            and (
                group_start_idx < 0
                or ent[5] < 0
                or group_start_idx <= ent[5] <= group_end_idx
            )
            for ent in g_entries
        )
        if has_valid_group_tr:
            spans = cls._collect_group_translations(g_entries, group_start_idx)
            plain_body = " ".join(ent[0] for ent in g_entries if ent[0])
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
            _format_entry_body(ent[0], ent[1], ent[2])
            for ent in g_entries
            if ent[0] or ent[1]
        ]
        return " ".join(parts)

    @staticmethod
    def _merge_segment_into_group(
        g_entries: list[tuple[str, str, str, str, str, int, int]],
        g_words: int,
        g_last_plain: str,
        r: TranscriptEntry,
        rec_idx: int = -1,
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
                    rec_idx,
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

    @staticmethod
    def _is_empty_record(r: TranscriptEntry) -> bool:
        return not (r.text and r.text.strip()) and not r.translation and not r.group_translation

    @classmethod
    def _group_records(cls, records: list[TranscriptEntry]) -> list[str]:
        """Group consecutive same-speaker sentences into readable paragraphs."""
        if not records:
            return []
        out: list[str] = []
        g_start_idx = 0
        g_stamp = ""
        g_speaker = ""
        g_entries: list[tuple[str, str, str, str, str, int, int]] = []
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
            if cls._is_empty_record(r):
                continue
            w_cnt = len(r.text.split())
            can_merge = bool(g_entries) and cls._can_merge_into_group(
                g_speaker, g_words, g_last_t, g_last_plain, r, w_cnt
            )
            if can_merge:
                g_words, g_last_plain = cls._merge_segment_into_group(
                    g_entries, g_words, g_last_plain, r, rec_idx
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
                        rec_idx,
                    )
                ]
                g_words = w_cnt
                g_last_t = r.created_t
                g_last_plain = _tail_context_words("", r.text)
        emit()
        return out

    @classmethod
    def _format_dual_doc_lines(
        cls,
        g_stamp: str,
        g_speaker: str,
        g_entries: list[tuple[str, str, str, str, str, int, int]],
        g_start_idx: int,
    ) -> tuple[str, str]:
        orig_body = " ".join(ent[0] for ent in g_entries if ent[0])
        spans = cls._collect_group_translations(g_entries, g_start_idx)
        has_any_tr = any(tr for _p, tr, _lg in spans)
        tr_parts: list[str] = []
        for plain_span, tr, _lg in spans:
            piece = (tr or "").strip() if has_any_tr else ((tr or "").strip() or plain_span)
            if piece:
                tr_parts.append(piece)
        tr_body = " ".join(tr_parts).strip()
        if not orig_body and not tr_body:
            return "", ""
        prefix = f"{g_speaker}: " if g_speaker else ""
        return (
            f"[{g_stamp}] {prefix}{orig_body}".rstrip(),
            f"[{g_stamp}] {prefix}{tr_body}".rstrip(),
        )

    def _invalidate_grouped_cache(self) -> None:
        self._grouped_cache = None
        self._grouped_orig_cache = None
        self._grouped_tr_cache = None
        self._grouped_cache_len = -1
        self._g_tail_state = None
        self._group_checkpoints.clear()

    def _invalidate_grouped_from(self, record_index: int = 0) -> None:
        """Rewind _grouped_cache only to the latest 64-record checkpoint <= record_index (O(1) multi-hour updates)."""
        if (
            record_index <= 0
            or self._grouped_cache is None
            or self._grouped_orig_cache is None
            or self._grouped_tr_cache is None
            or not self._group_checkpoints
        ):
            self._invalidate_grouped_cache()
            return
        cps = self._group_checkpoints
        lo = 0
        hi = len(cps)
        while lo < hi:
            mid = (lo + hi) // 2
            if cps[mid][0] <= record_index:
                lo = mid + 1
            else:
                hi = mid
        if lo == 0:
            self._invalidate_grouped_cache()
            return
        keep_n = lo
        chosen_cp = cps[keep_n - 1]
        cp_rec_idx, cp_completed_len, cp_tail = chosen_cp
        del cps[keep_n:]
        del self._grouped_cache[cp_completed_len:]
        del self._grouped_orig_cache[cp_completed_len:]
        del self._grouped_tr_cache[cp_completed_len:]
        if cp_tail is not None:
            g_start_idx, g_stamp, g_speaker, g_entries_tup, g_words, g_last_t, g_last_plain = cp_tail
            g_entries = list(g_entries_tup)
            prefix = f"{g_speaker}: " if g_speaker else ""
            self._grouped_cache.append(
                f"[{g_stamp}] {prefix}{self._format_group_entries(g_entries, g_start_idx)}"
            )
            orig_ln, tr_ln = self._format_dual_doc_lines(g_stamp, g_speaker, g_entries, g_start_idx)
            self._grouped_orig_cache.append(orig_ln)
            self._grouped_tr_cache.append(tr_ln)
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

    def _resume_group_state_from_checkpoint_locked(
        self,
        target_idx: int,
        *,
        ensure_cache: bool = True,
        require_nonempty_plains: bool = False,
    ) -> tuple[int, int, bool, int, int, str, list[str], int, float, str]:
        """Binary-search 64-record checkpoints <= target_idx to resume grouping in O(1) amortized."""
        if ensure_cache:
            self._get_grouped()
        cps = self._group_checkpoints
        if cps and target_idx > 0:
            lo = 0
            hi = len(cps)
            while lo < hi:
                mid = (lo + hi) // 2
                if cps[mid][0] <= target_idx:
                    lo = mid + 1
                else:
                    hi = mid
            cp_idx = lo - 1
            while cp_idx >= 0:
                cp_rec_idx, cp_completed_len, cp_tail = cps[cp_idx]
                if cp_tail is None:
                    return cp_rec_idx, cp_completed_len, False, -1, -1, "", [], 0, 0.0, ""
                g_start_idx, _g_stamp, g_speaker, g_entries_tup, g_words, g_last_t, g_last_plain = cp_tail
                g_plains = [ent[0] for ent in g_entries_tup if ent[0]]
                if require_nonempty_plains and not g_plains:
                    cp_idx -= 1
                    continue
                g_last_idx = g_entries_tup[-1][6] if g_entries_tup else (cp_rec_idx - 1)
                return (
                    cp_rec_idx,
                    cp_completed_len,
                    True,
                    g_start_idx,
                    g_last_idx,
                    g_speaker,
                    g_plains,
                    g_words,
                    g_last_t,
                    g_last_plain,
                )
        return 0, 0, False, -1, -1, "", [], 0, 0.0, ""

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
                int,
                str,
                str,
                tuple[tuple[str, str, str, str, str, int, int], ...],
                int,
                float,
                str,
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
        assert self._grouped_orig_cache is not None
        assert self._grouped_tr_cache is not None
        if self._is_empty_record(r):
            self._grouped_cache_len = rec_count_after
            self._maybe_save_group_checkpoint(rec_count_after)
            return
        rec_idx = rec_count_after - 1
        w_cnt = len(r.text.split())
        if self._g_tail_state is not None:
            g_start_idx, g_stamp, g_speaker, g_entries, g_words, g_last_t, g_last_plain = self._g_tail_state
            if self._can_merge_into_group(
                g_speaker, g_words, g_last_t, g_last_plain, r, w_cnt
            ):
                g_words, g_last_plain = self._merge_segment_into_group(
                    g_entries, g_words, g_last_plain, r, rec_idx
                )
                if r.created_t > 0.0:
                    g_last_t = r.created_t
                prefix = f"{g_speaker}: " if g_speaker else ""
                self._grouped_cache[-1] = (
                    f"[{g_stamp}] {prefix}{self._format_group_entries(g_entries, g_start_idx)}"
                )
                orig_ln, tr_ln = self._format_dual_doc_lines(g_stamp, g_speaker, g_entries, g_start_idx)
                self._grouped_orig_cache[-1] = orig_ln
                self._grouped_tr_cache[-1] = tr_ln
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
            rec_idx,
        )
        prefix = f"{r.speaker}: " if r.speaker else ""
        self._grouped_cache.append(
            f"[{r.stamp}] {prefix}{self._format_group_entries([entry_tup], rec_idx)}"
        )
        orig_ln, tr_ln = self._format_dual_doc_lines(r.stamp, r.speaker, [entry_tup], rec_idx)
        self._grouped_orig_cache.append(orig_ln)
        self._grouped_tr_cache.append(tr_ln)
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
        if (
            self._grouped_cache is not None
            and self._grouped_orig_cache is not None
            and self._grouped_tr_cache is not None
            and self._grouped_cache_len == n
        ):
            return self._grouped_cache
        if (
            self._grouped_cache is None
            or self._grouped_orig_cache is None
            or self._grouped_tr_cache is None
            or self._grouped_cache_len < 0
            or self._grouped_cache_len > n
        ):
            self._grouped_cache = []
            self._grouped_orig_cache = []
            self._grouped_tr_cache = []
            self._grouped_cache_len = 0
            self._g_tail_state = None
            self._group_checkpoints.clear()
        start_idx = self._grouped_cache_len
        for idx in range(start_idx, n):
            self._step_grouped_record(self._records[idx], idx + 1)
        return self._grouped_cache

    def _get_grouped_dual_docs(self) -> tuple[list[str], list[str]]:
        self._get_grouped()
        assert self._grouped_orig_cache is not None
        assert self._grouped_tr_cache is not None
        return self._grouped_orig_cache, self._grouped_tr_cache

    def _append_grouped_cache(self, r: TranscriptEntry) -> None:
        """Maintain _grouped_cache in O(1) when a single record is appended via _flush_current."""
        if self._grouped_cache is None and len(self._records) == 1:
            self._grouped_cache = []
            self._grouped_orig_cache = []
            self._grouped_tr_cache = []
            self._grouped_cache_len = 0
            self._g_tail_state = None
            self._group_checkpoints.clear()
        elif (
            self._grouped_cache is None
            or self._grouped_orig_cache is None
            or self._grouped_tr_cache is None
            or self._grouped_cache_len != len(self._records) - 1
        ):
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

    def get_entries_slice(self, offset: int, limit: int) -> tuple[list[str], int]:
        """Return (grouped[offset:offset+limit], total_grouped_count) under _records_lock without copying full session."""
        off = max(0, int(offset))
        lim = max(1, int(limit))
        with self._records_lock:
            grouped = self._get_grouped()
            total = len(grouped)
            if off >= total:
                return [], total
            return list(grouped[off : off + lim]), total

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
        g_entries: list[tuple[str, str, str, str, str, int, int]] = []
        g_words = 0
        g_last_t = 0.0
        g_last_plain = ""

        def emit() -> None:
            if not g_entries:
                return
            orig_body = " ".join(ent[0] for ent in g_entries if ent[0])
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
            if cls._is_empty_record(r):
                continue
            w_cnt = len(r.text.split())
            can_merge = bool(g_entries) and cls._can_merge_into_group(
                g_speaker, g_words, g_last_t, g_last_plain, r, w_cnt
            )
            if can_merge:
                g_words, g_last_plain = cls._merge_segment_into_group(
                    g_entries, g_words, g_last_plain, r, rec_idx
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
                        rec_idx,
                    )
                ]
                g_words = w_cnt
                g_last_t = r.created_t
                g_last_plain = _tail_context_words("", r.text)
        emit()
        return orig_out, tr_out

    def _snapshot_records_for_grouping_locked(self) -> list[TranscriptEntry]:
        """Return a shallow immutable copy of _records so dual-doc grouping runs lock-free."""
        _entry = TranscriptEntry
        return [
            _entry(
                r.stamp,
                r.speaker,
                r.text,
                r.polished,
                r.pass2_settled,
                r.pass3_done,
                r.created_t,
                r.started_t,
                r.translation,
                r.translation_lang,
                r.group_translation,
                r.group_translation_lang,
                r.group_translation_start,
            )
            for r in self._records
        ]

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
                orig_cached, tr_cached = self._get_grouped_dual_docs()
                orig_copy = list(orig_cached)
                tr_copy = list(tr_cached)
            orig_lines = [ln for ln in orig_copy if ln]
            tr_lines = [ln for ln in tr_copy if ln]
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
                rec.pass2_settled = True
                return None
            rec.stamp = orig_stamp
            rec.speaker = orig_speaker
            rec.text = cleaned
            rec.polished = True
            rec.pass2_settled = True
            self._invalidate_grouped_from(entry_index)
            formatted_line = rec.format_line()
        if self._should_write_disk(cfg) and self.session_file is not None:
            self._schedule_disk_rewrite(self._resolve_dual_save_lang(cfg))
        return formatted_line

    def mark_pass2_settled(self, entry_index: int) -> bool:
        """Mark entry_index as settled by Pass 2 (skipped < 1.0 s, rejected, or timed out) for Pass 3C."""
        with self._records_lock:
            if entry_index < 0 or entry_index >= len(self._records):
                return False
            rec = self._records[entry_index]
            if rec.pass2_settled:
                return False
            rec.pass2_settled = True
            return True

    def snapshot_pass3_records(
        self,
        *,
        min_created_t: float = 0.0,
    ) -> list[tuple[int, str, str, str, bool, bool, float, float]]:
        """Return immutable snapshots `(idx, stamp, speaker, text, pass2_settled, pass3_done, started_t, created_t)`.

        When `min_created_t > 0`, walks backward from the tail and stops once records fall strictly
        older than `min_created_t` (preserving chronological order and original record indices).
        """
        cutoff = float(min_created_t) if min_created_t else 0.0
        with self._records_lock:
            recs = self._records
            n = len(recs)
            if n == 0:
                return []
            if cutoff <= 0.0:
                return [
                    (
                        idx,
                        r.stamp,
                        r.speaker,
                        r.text,
                        bool(r.polished or r.pass2_settled),
                        bool(r.pass3_done),
                        float(r.started_t),
                        float(r.created_t),
                    )
                    for idx, r in enumerate(recs)
                ]
            start_i = n
            for idx in range(n - 1, -1, -1):
                ct = float(recs[idx].created_t)
                if ct > 0.0 and ct < cutoff:
                    break
                start_i = idx
            return [
                (
                    idx,
                    r.stamp,
                    r.speaker,
                    r.text,
                    bool(r.polished or r.pass2_settled),
                    bool(r.pass3_done),
                    float(r.started_t),
                    float(r.created_t),
                )
                for idx in range(start_i, n)
                for r in (recs[idx],)
            ]

    def snapshot_pass3a_records(
        self,
        *,
        min_created_t: float = 0.0,
    ) -> list[tuple[int, str, str, str, bool, bool, bool, float, float]]:
        """Return immutable 9-tuple snapshots for Pass 3A acoustic re-decode & Pass 3A->3C ordering."""
        cutoff = float(min_created_t) if min_created_t else 0.0
        with self._records_lock:
            recs = self._records
            n = len(recs)
            if n == 0:
                return []
            if cutoff <= 0.0:
                start_i = 0
            else:
                start_i = n
                for idx in range(n - 1, -1, -1):
                    ct = float(recs[idx].created_t)
                    if ct > 0.0 and ct < cutoff:
                        break
                    start_i = idx
            return [
                (
                    idx,
                    r.stamp,
                    r.speaker,
                    r.text,
                    bool(r.polished or r.pass2_settled),
                    bool(r.pass3a_done),
                    bool(r.pass3_done),
                    float(r.started_t),
                    float(r.created_t),
                )
                for idx in range(start_i, n)
                for r in (recs[idx],)
            ]

    def mark_pass3a_done(
        self,
        start_idx: int,
        end_idx: int,
        *,
        expected_speaker: str | None = None,
        expected_texts: tuple[str, ...] | list[str] | None = None,
    ) -> int:
        """Mark records in [start_idx..end_idx] as Pass 3A evaluated (leaving pass3_done for Pass 3C)."""
        marked = 0
        with self._records_lock:
            n = len(self._records)
            if start_idx < 0 or end_idx < start_idx or end_idx >= n:
                return 0
            span_recs = self._records[start_idx : end_idx + 1]
            if expected_speaker is not None and any(r.speaker != expected_speaker for r in span_recs):
                return 0
            if expected_texts is not None and (
                len(expected_texts) != len(span_recs)
                or any(r.text != exp for r, exp in zip(span_recs, expected_texts))
            ):
                return 0
            for r in span_recs:
                if not r.pass3a_done:
                    r.pass3a_done = True
                    marked += 1
        return marked

    def mark_pass3_done(
        self,
        start_idx: int,
        end_idx: int,
        *,
        expected_speaker: str | None = None,
        expected_texts: tuple[str, ...] | list[str] | None = None,
    ) -> int:
        """Mark records in [start_idx..end_idx] as Pass 3 evaluated so they are never re-queued."""
        marked = 0
        with self._records_lock:
            n = len(self._records)
            if start_idx < 0 or end_idx < start_idx or end_idx >= n:
                return 0
            span_recs = self._records[start_idx : end_idx + 1]
            if expected_speaker is not None and any(r.speaker != expected_speaker for r in span_recs):
                return 0
            if expected_texts is not None and (
                len(expected_texts) != len(span_recs)
                or any(r.text != exp for r, exp in zip(span_recs, expected_texts))
            ):
                return 0
            for r in span_recs:
                if not r.pass3_done:
                    r.pass3_done = True
                    marked += 1
        return marked

    def _group_overlap_info_locked(
        self,
        start_idx: int,
        end_idx: int,
        *,
        group_map_out: dict[int, int] | None = None,
        ensure_cache: bool = True,
    ) -> tuple[int, tuple[int, ...], int, int]:
        """Return `(min_grouped_idx, affected_group_tails, min_rec_idx, max_rec_idx)` for [start_idx..end_idx]."""
        n = len(self._records)
        if n <= 0 or start_idx < 0 or end_idx < start_idx or end_idx >= n:
            return -1, (), start_idx, end_idx

        min_g_idx = -1
        tails: list[int] = []
        min_rec = start_idx
        max_rec = end_idx

        (
            scan_start,
            g_idx,
            has_group,
            g_start,
            g_last_idx,
            g_speaker,
            _g_plains,
            g_words,
            g_last_t,
            g_last_plain,
        ) = self._resume_group_state_from_checkpoint_locked(
            start_idx, ensure_cache=ensure_cache
        )

        def _close(g_end: int) -> None:
            nonlocal min_g_idx, min_rec, max_rec
            if g_end >= start_idx and g_start <= end_idx:
                if min_g_idx < 0:
                    min_g_idx = g_idx
                tails.append(g_end)
                if g_start < min_rec:
                    min_rec = g_start
                if g_end > max_rec:
                    max_rec = g_end
                if group_map_out is not None:
                    lo_k = max(g_start, start_idx)
                    hi_k = min(g_end, end_idx)
                    for k_idx in range(lo_k, hi_k + 1):
                        group_map_out[k_idx] = g_idx

        recs = self._records
        for idx in range(scan_start, n):
            r = recs[idx]
            if self._is_empty_record(r):
                continue
            w_cnt = len(r.text.split())
            can_merge = has_group and self._can_merge_into_group(
                g_speaker, g_words, g_last_t, g_last_plain, r, w_cnt
            )
            if can_merge:
                deduped = dedupe_boundary_overlap(
                    g_last_plain,
                    r.text,
                    allow_single_word=True,
                    allow_empty=True,
                )
                if deduped:
                    g_words += len(deduped.split())
                    g_last_plain = _tail_context_words(g_last_plain, deduped)
                if r.created_t > 0.0:
                    g_last_t = r.created_t
                g_last_idx = idx
            else:
                if has_group:
                    _close(g_last_idx)
                    g_idx += 1
                if idx > end_idx:
                    has_group = False
                    break
                g_start = idx
                g_last_idx = idx
                g_speaker = r.speaker
                g_words = w_cnt
                g_last_t = r.created_t
                g_last_plain = _tail_context_words("", r.text)
                has_group = True
        if has_group:
            _close(g_last_idx)
        return min_g_idx, tuple(tails), min_rec, max_rec

    def ws_action_for_entry(self, entry_index: int, tail_size: int = 8) -> str:
        """Return 'update' if entry_index maps within the trailing `tail_size` grouped rows, else 'remap'."""
        with self._records_lock:
            n = len(self._records)
            if entry_index < 0 or entry_index >= n:
                return "update"
            total_grouped = len(self._get_grouped())
            min_g_idx, _tails, _mn, _mx = self._group_overlap_info_locked(entry_index, entry_index)
            if min_g_idx < 0:
                return "remap"
            return "update" if min_g_idx >= max(0, total_grouped - max(1, int(tail_size))) else "remap"

    def apply_pass3_block(
        self,
        start_idx: int,
        end_idx: int,
        new_text: str,
        cfg: OverlayConfig,
        *,
        expected_speaker: str | None = None,
        expected_texts: tuple[str, ...] | list[str] | None = None,
        mark_done_on_reject: bool = True,
        clear_translations: bool = True,
        stage: str = "pass3c",
        min_retention_override: float | None = None,
    ) -> Pass3ApplyResult:
        """Atomically validate and apply a Pass 3A or Pass 3C block across contiguous same-speaker records."""
        is_pass3a = (stage or "pass3c").strip().lower() == "pass3a"
        schedule_disk = False
        dual_lang = ""
        with self._records_lock:
            n = len(self._records)
            if start_idx < 0 or end_idx < start_idx or end_idx >= n:
                return Pass3ApplyResult(
                    applied=False,
                    changed=False,
                    rejected_reason="out_of_range",
                    start_idx=start_idx,
                    end_idx=end_idx,
                )
            span_recs = self._records[start_idx : end_idx + 1]
            block_speaker = span_recs[0].speaker
            if any(r.speaker != block_speaker for r in span_recs):
                return Pass3ApplyResult(
                    applied=False,
                    changed=False,
                    rejected_reason="cross_speaker_boundary",
                    start_idx=start_idx,
                    end_idx=end_idx,
                )
            if expected_speaker is not None and block_speaker != expected_speaker:
                return Pass3ApplyResult(
                    applied=False,
                    changed=False,
                    rejected_reason="speaker_changed_concurrently",
                    start_idx=start_idx,
                    end_idx=end_idx,
                )
            if expected_texts is not None:
                if len(expected_texts) != len(span_recs) or any(
                    r.text != exp for r, exp in zip(span_recs, expected_texts)
                ):
                    return Pass3ApplyResult(
                        applied=False,
                        changed=False,
                        rejected_reason="text_changed_concurrently",
                        start_idx=start_idx,
                        end_idx=end_idx,
                    )

            deduped_orig_slices: list[str] = []
            running_tail = ""
            for k, r in enumerate(span_recs):
                if k == 0:
                    piece = r.text.strip()
                else:
                    piece = dedupe_boundary_overlap(
                        running_tail,
                        r.text,
                        allow_single_word=True,
                        allow_empty=True,
                    )
                deduped_orig_slices.append(piece)
                if piece:
                    running_tail = _tail_context_words(running_tail, piece)
            combined_orig = " ".join(p for p in deduped_orig_slices if p).strip()

            rules = self._get_vocab(cfg)
            min_ret = (
                float(min_retention_override)
                if min_retention_override is not None
                else float(getattr(cfg, "pass3_min_token_retention", 0.78))
            )
            ok, reason, locked_cand, metrics = evaluate_pass3_diff_guard(
                combined_orig,
                new_text,
                min_retention=min_ret,
                rules=rules,
                speaker=block_speaker,
            )
            metrics_tup = tuple(sorted(metrics.items()))
            if not ok:
                if mark_done_on_reject:
                    for r in span_recs:
                        if is_pass3a:
                            r.pass3a_done = True
                        else:
                            r.pass3_done = True
                return Pass3ApplyResult(
                    applied=False,
                    changed=False,
                    rejected_reason=reason,
                    start_idx=start_idx,
                    end_idx=end_idx,
                    metrics=metrics_tup,
                )

            cleaned = normalize_surface_text(
                locked_cand.replace("\u2014", " - "),
                smart_formatting=cfg.smart_formatting,
            ).strip()
            if not cleaned:
                if mark_done_on_reject:
                    for r in span_recs:
                        if is_pass3a:
                            r.pass3a_done = True
                        else:
                            r.pass3_done = True
                return Pass3ApplyResult(
                    applied=False,
                    changed=False,
                    rejected_reason="empty_after_normalize",
                    start_idx=start_idx,
                    end_idx=end_idx,
                    metrics=metrics_tup,
                )

            if cleaned == combined_orig:
                for r in span_recs:
                    if is_pass3a:
                        r.pass3a_done = True
                    else:
                        r.pass3_done = True
                return Pass3ApplyResult(
                    applied=True,
                    changed=False,
                    rejected_reason="unchanged",
                    start_idx=start_idx,
                    end_idx=end_idx,
                    updated_text=combined_orig,
                    metrics=metrics_tup,
                )

            prev_total_grouped = len(self._get_grouped())
            pre_group_map: dict[int, int] = {}
            pre_min_g, _pre_tails, pre_min_rec, pre_max_rec = self._group_overlap_info_locked(
                start_idx, end_idx, group_map_out=pre_group_map
            )
            distributed = _distribute_polished_block(deduped_orig_slices, cleaned)
            empty_indices: set[int] = set()
            last_nonempty_idx = -1
            folded_prefix_tr: dict[int, list[tuple[str, str]]] = {}
            folded_suffix_tr: dict[int, list[tuple[str, str]]] = {}
            for offset_k, (rec, seg_text) in enumerate(zip(span_recs, distributed)):
                cur_idx = start_idx + offset_k
                # Preserve rec.stamp and rec.speaker strictly (zero speaker-label changes)
                rec.text = seg_text
                if is_pass3a:
                    rec.pass3a_done = True
                else:
                    rec.pass3_done = True
                if clear_translations:
                    rec.translation = ""
                    rec.translation_lang = ""
                    rec.group_translation = ""
                    rec.group_translation_lang = ""
                    rec.group_translation_start = -1
                elif seg_text:
                    last_nonempty_idx = cur_idx
                else:
                    empty_indices.add(cur_idx)
                    # Fold preserved translations from an emptied segment onto a surviving
                    # non-empty record in the same pre-edit group (or covered by its
                    # group_translation_start) in strict chronological order, without ever
                    # clobbering a fuller group_translation or leaking across unrelated groups.
                    cur_gid = pre_group_map.get(cur_idx, -1)
                    target_idx = -1
                    same_group_target = False
                    if last_nonempty_idx >= 0:
                        if cur_gid >= 0 and pre_group_map.get(last_nonempty_idx, -2) == cur_gid:
                            target_idx = last_nonempty_idx
                            same_group_target = True
                        elif (
                            rec.group_translation
                            and 0 <= rec.group_translation_start <= last_nonempty_idx
                        ):
                            target_idx = last_nonempty_idx
                    if target_idx < 0:
                        for nxt_off in range(offset_k + 1, len(span_recs)):
                            if not distributed[nxt_off]:
                                continue
                            cand_idx = start_idx + nxt_off
                            if cur_gid >= 0 and pre_group_map.get(cand_idx, -2) == cur_gid:
                                target_idx = cand_idx
                                same_group_target = True
                                break
                    if target_idx >= 0 and target_idx != cur_idx:
                        target_rec = self._records[target_idx]
                        if rec.group_translation:
                            if target_idx < cur_idx:
                                covers_target = (
                                    (rec.group_translation_start < 0 and same_group_target)
                                    or (0 <= rec.group_translation_start <= target_idx)
                                )
                                if covers_target and (
                                    not target_rec.group_translation
                                    or target_rec.group_translation_start < 0
                                    or rec.group_translation_start <= target_rec.group_translation_start
                                ):
                                    target_rec.group_translation = rec.group_translation
                                    target_rec.group_translation_lang = rec.group_translation_lang
                                    target_rec.group_translation_start = rec.group_translation_start
                            elif same_group_target and not target_rec.group_translation:
                                if not target_rec.translation:
                                    target_rec.group_translation = rec.group_translation
                                    target_rec.group_translation_lang = rec.group_translation_lang
                                    target_rec.group_translation_start = rec.group_translation_start
                                else:
                                    folded_prefix_tr.setdefault(target_idx, []).append(
                                        (rec.group_translation, rec.group_translation_lang)
                                    )
                        if rec.translation and same_group_target:
                            bucket = folded_suffix_tr if target_idx < cur_idx else folded_prefix_tr
                            bucket.setdefault(target_idx, []).append(
                                (rec.translation, rec.translation_lang)
                            )
                    rec.translation = ""
                    rec.translation_lang = ""
                    rec.group_translation = ""
                    rec.group_translation_lang = ""
                    rec.group_translation_start = -1

            if not clear_translations and (folded_prefix_tr or folded_suffix_tr):
                for tgt_idx in sorted(set(folded_prefix_tr) | set(folded_suffix_tr)):
                    target_rec = self._records[tgt_idx]
                    base_lang = target_rec.translation_lang
                    ordered_pieces: list[str] = []

                    def _append_tr_piece(txt_p: str, lang_p: str) -> None:
                        nonlocal base_lang
                        if not txt_p:
                            return
                        if base_lang and lang_p and lang_p != base_lang:
                            return
                        if not base_lang and lang_p:
                            base_lang = lang_p
                        if not any(txt_p in existing for existing in ordered_pieces):
                            ordered_pieces.append(txt_p)

                    for p_txt, p_lang in folded_prefix_tr.get(tgt_idx, ()):
                        _append_tr_piece(p_txt, p_lang)
                    _append_tr_piece(target_rec.translation, target_rec.translation_lang)
                    for s_txt, s_lang in folded_suffix_tr.get(tgt_idx, ()):
                        _append_tr_piece(s_txt, s_lang)
                    if ordered_pieces:
                        target_rec.translation = " ".join(ordered_pieces).strip()
                        if base_lang and not target_rec.translation_lang:
                            target_rec.translation_lang = base_lang

            # Inspect post-edit group boundaries first so splits and merges are both captured
            # (ensure_cache=False reuses pre-mutation checkpoints <= start_idx safely before invalidation)
            post_g_raw, post_tails_raw, post_min_rec, post_max_rec = self._group_overlap_info_locked(
                start_idx, end_idx, ensure_cache=False
            )
            union_min = max(0, min(start_idx, pre_min_rec, post_min_rec))
            union_max = min(n - 1, max(end_idx, pre_max_rec, post_max_rec))

            if clear_translations:
                # Clear any stale group_translation across the entire union pre/post group span
                # (handles both group splits where trailing sibling lost its group_start and merges
                # where an adjacent sibling's partial group_translation would otherwise survive).
                for idx_k in range(union_min, union_max + 1):
                    rk = self._records[idx_k]
                    if rk.group_translation:
                        rk.group_translation = ""
                        rk.group_translation_lang = ""
                        rk.group_translation_start = -1
            elif empty_indices:
                # Keep preserved group_translation_start anchored to the first non-empty record
                # when a leading segment in the edited span became empty.
                for idx_k in range(union_min, union_max + 1):
                    rk = self._records[idx_k]
                    if rk.group_translation and rk.group_translation_start in empty_indices:
                        for j_ne in range(rk.group_translation_start, idx_k + 1):
                            if not self._is_empty_record(self._records[j_ne]):
                                rk.group_translation_start = j_ne
                                break

            self._invalidate_grouped_from(union_min)
            grouped_now = self._get_grouped()
            total_grouped = len(grouped_now)
            if union_min == start_idx and union_max == end_idx:
                min_g_idx, post_tails = post_g_raw, post_tails_raw
            else:
                min_g_idx, post_tails, _final_min, _final_max = self._group_overlap_info_locked(
                    union_min, union_max
                )
            eff_min_g = (
                min(pre_min_g, min_g_idx)
                if (pre_min_g >= 0 and min_g_idx >= 0)
                else max(pre_min_g, min_g_idx)
            )
            tail_start_now = max(0, total_grouped - 8)
            tail_start_prev = max(0, prev_total_grouped - 8)
            ws_action = (
                "update"
                if (eff_min_g >= 0 and eff_min_g >= tail_start_now and eff_min_g >= tail_start_prev)
                else "remap"
            )
            if self._should_write_disk(cfg) and self.session_file is not None:
                schedule_disk = True
                dual_lang = self._resolve_dual_save_lang(cfg)
            result = Pass3ApplyResult(
                applied=True,
                changed=True,
                rejected_reason="",
                start_idx=start_idx,
                end_idx=end_idx,
                min_grouped_idx=min_g_idx,
                total_grouped=total_grouped,
                ws_action=ws_action,
                affected_group_tails=post_tails,
                updated_text=cleaned,
                metrics=metrics_tup,
            )
        if schedule_disk:
            self._schedule_disk_rewrite(dual_lang)
        return result

    def _find_group_span_locked(self, entry_index: int) -> tuple[int, int, str] | None:
        """Locate the grouped paragraph [g_start, g_end] containing entry_index and its deduped plain text."""
        n = len(self._records)
        if entry_index < 0 or entry_index >= n:
            return None
        (
            scan_start,
            _g_idx,
            _has_group,
            g_start,
            g_last_idx,
            g_speaker,
            g_plains,
            g_words,
            g_last_t,
            g_last_plain,
        ) = self._resume_group_state_from_checkpoint_locked(
            entry_index, ensure_cache=True, require_nonempty_plains=True
        )
        recs = self._records
        for idx in range(scan_start, n):
            r = recs[idx]
            if self._is_empty_record(r):
                continue
            w_cnt = len(r.text.split())
            can_merge = (
                g_start >= 0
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
                g_last_idx = idx
            else:
                if g_start >= 0 and g_start <= entry_index <= g_last_idx:
                    return g_start, g_last_idx, " ".join(g_plains).strip()
                if idx > entry_index:
                    return None
                g_start = idx
                g_last_idx = idx
                g_speaker = r.speaker
                g_plains = [r.text] if r.text else []
                g_words = w_cnt
                g_last_t = r.created_t
                g_last_plain = _tail_context_words("", r.text)
        if g_start >= 0 and g_start <= entry_index <= g_last_idx:
            return g_start, g_last_idx, " ".join(g_plains).strip()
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

    def replace_entry_speaker(
        self,
        entry_index: int,
        speaker_label: str,
        cfg: OverlayConfig,
        *,
        expected_speaker: str | None = None,
    ) -> str | None:
        """Update a finalized transcript entry's speaker label retroactively (Pass 2 / Pass 3B)."""
        sp = speaker_label if cfg.speaker_id_enabled else ""
        with self._records_lock:
            if entry_index < 0 or entry_index >= len(self._records):
                return None
            rec = self._records[entry_index]
            if expected_speaker is not None and rec.speaker != expected_speaker:
                return None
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
            # Clear stale sibling group translation if entry_index stitched into a new neighbor group
            new_span = self._find_group_span_locked(entry_index)
            if new_span is not None:
                new_s, new_e, _ = new_span
                cleared_new = False
                for idx_k in range(new_s, new_e + 1):
                    rk = self._records[idx_k]
                    if rk.group_translation:
                        rk.group_translation = ""
                        rk.group_translation_lang = ""
                        rk.group_translation_start = -1
                        cleared_new = True
                if cleared_new:
                    self._invalidate_grouped_from(min(inv_from, new_s))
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
            orig_cached, tr_cached = self._get_grouped_dual_docs()
            orig_copy = list(orig_cached)
            tr_copy = list(tr_cached)
        orig_lines = [ln for ln in orig_copy if ln]
        tr_lines = [ln for ln in tr_copy if ln]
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
