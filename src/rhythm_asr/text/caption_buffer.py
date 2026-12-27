"""Speaker-aware rolling/pop-on CaptionBuffer with custom vocab caching and span polish."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from rhythm_asr.gui_config import OverlayConfig
from rhythm_asr.text.diff_guard import (
    _SENTENCE_END,
    dedupe_boundary_overlap,
    normalize_surface_text,
    passes_refiner_diff_guard,
)
from rhythm_asr.text.vocab import (
    _EMPTY_CUSTOM_VOCAB,
    CustomVocabRules,
    apply_custom_vocab,
    format_polished_words,
    format_word,
    parse_custom_vocab,
    resolve_effective_vocab_text,
)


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
