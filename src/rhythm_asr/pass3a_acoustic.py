"""Pass 3A: Unbroken 30-Second Acoustic Beam Re-Decode over RollingAudioSlotRing (#28 Phase 3).

Consumes the bounded 5 x 60 s RAM audio slot ring (`RollingAudioSlotRing.extract_range`) to
re-decode contiguous 8..34.5 s settled same-speaker spans in a single unbroken acoustic pass
with beam search (`beam_size=2..4` on Cohere Transcribe 2, single-pass on non-Cohere refiners):
  - Eliminates chunk-seam clips, truncated boundary words, and proper-noun mishearings
    before Pass 3C LLM copy-editing runs on top.
  - Yields cooperatively to live Pass 2 utterances (`<= 15 ms` preemption) so Pass 2
    `dropped == 0` and real-time latency stay untouched.
  - Allocates 0 bytes and spawns 0 threads when `pass3_acoustic_redecode_enabled=False`.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

from rhythm_asr.gui_config import OverlayConfig
from rhythm_asr.replay_clip import RollingAudioSlotRing
from rhythm_asr.text_format import (
    CustomVocabRules,
    TranscriptLogger,
    _tail_context_words,
    dedupe_boundary_overlap,
    evaluate_pass3_diff_guard,
    format_polished_words,
)

logger = logging.getLogger("parakeet_pass3a")

DEFAULT_PASS3_BEAM_SIZE = 3
MIN_PASS3_BEAM_SIZE = 2
MAX_PASS3_BEAM_SIZE = 4

PASS3A_SETTLE_DELAY_S = 15.0
PASS3A_MAX_AUDIO_AGE_S = 110.0
PASS3A_MIN_MULTI_SPAN_S = 3.0
PASS3A_MIN_SINGLE_SPAN_S = 10.0
PASS3A_MAX_SPAN_S = 34.5
PASS3A_TARGET_READY_S = 20.0
PASS3A_BLOCK_GAP_S = 8.0
PASS3A_PRE_PAD_S = 0.65
PASS3A_POST_PAD_S = 0.25
PASS3A_AUDIO_PAD_S = PASS3A_PRE_PAD_S
PASS3A_MAX_EXTRACT_S = 34.8
PASS3A_MIN_EXTRACT_SAMPLES = 16000
PASS3A_MIN_AUDIO_COVERAGE = 0.72
PASS3A_MIN_WORDS = 4
PASS3A_MAX_WORDS = 200
PASS3A_MIN_RETENTION_CAP = 0.72
PASS3A_TIMEOUT_S = 10.0
PASS3A_BUSY_BACKOFF_S = 1.0
PASS3A_UNLOADED_BACKOFF_S = 5.0
PASS3A_ERROR_BACKOFF_S = 10.0

__all__ = [
    "DEFAULT_PASS3_BEAM_SIZE",
    "MIN_PASS3_BEAM_SIZE",
    "MAX_PASS3_BEAM_SIZE",
    "PASS3A_SETTLE_DELAY_S",
    "PASS3A_MAX_AUDIO_AGE_S",
    "PASS3A_MAX_SPAN_S",
    "PASS3A_MIN_RETENTION_CAP",
    "Pass3ACandidateSpan",
    "Pass3AJobResult",
    "Pass3AAcousticRedecoder",
    "clamp_pass3_beam_size",
    "effective_pass3a_min_retention",
    "select_pass3a_candidate_span",
]


def clamp_pass3_beam_size(val: int | float) -> int:
    if isinstance(val, bool):
        return DEFAULT_PASS3_BEAM_SIZE
    try:
        iv = int(round(float(val)))
    except (TypeError, ValueError):
        return DEFAULT_PASS3_BEAM_SIZE
    return max(MIN_PASS3_BEAM_SIZE, min(MAX_PASS3_BEAM_SIZE, iv))


def effective_pass3a_min_retention(cfg_min_retention: float) -> float:
    """Allow acoustic re-decode to recover clipped words while rejecting hallucinations."""
    try:
        fv = float(cfg_min_retention)
    except (TypeError, ValueError):
        fv = 0.78
    return max(0.60, min(PASS3A_MIN_RETENTION_CAP, fv))


@dataclass(frozen=True)
class Pass3ACandidateSpan:
    start_idx: int
    end_idx: int
    speaker: str
    orig_texts: tuple[str, ...]
    combined_text: str
    span_start_t: float
    span_end_t: float
    audio_dur_s: float
    epoch: int


@dataclass(frozen=True)
class Pass3AJobResult:
    start_idx: int
    end_idx: int
    speaker: str
    orig_texts: tuple[str, ...]
    combined_orig: str
    candidate_text: str
    epoch: int
    status: str  # "ready" | "unchanged" | "rejected" | "busy" | "yielded" | "error" | "stale"
    reason: str = ""
    infer_ms: float = 0.0
    audio_dur_s: float = 0.0
    beam_size: int = DEFAULT_PASS3_BEAM_SIZE
    model: str = ""
    metrics: dict[str, float] | None = None


def _combine_deduped_span(texts: Sequence[str]) -> str:
    slices: list[str] = []
    running_tail = ""
    for k, raw in enumerate(texts):
        if k == 0:
            piece = (raw or "").strip()
        else:
            piece = dedupe_boundary_overlap(
                running_tail,
                raw or "",
                allow_single_word=True,
                allow_empty=True,
            )
        if piece:
            slices.append(piece)
            running_tail = _tail_context_words(running_tail, piece)
    return " ".join(slices).strip()


def select_pass3a_candidate_span(
    rows: Sequence[tuple[int, str, str, str, bool, bool, bool, float, float]],
    *,
    now: float,
    settle_delay_s: float = PASS3A_SETTLE_DELAY_S,
    max_audio_age_s: float = PASS3A_MAX_AUDIO_AGE_S,
    max_span_s: float = PASS3A_MAX_SPAN_S,
    epoch: int = 0,
    skip_indices: set[int] | frozenset[int] = frozenset(),
) -> tuple[Pass3ACandidateSpan | None, list[tuple[int, int]]]:
    """Select the oldest ready contiguous same-speaker span for unbroken 30 s beam re-decode.

    Input rows are 9-tuples from `TranscriptLogger.snapshot_pass3a_records()`:
      `(idx, stamp, speaker, text, pass2_settled, pass3a_done, pass3_done, started_t, created_t)`.

    Returns `(candidate_or_none, skip_ranges)` where `skip_ranges` are isolated short single turns
    or tiny fragments that need no multi-chunk acoustic re-decode and can be marked `pass3a_done`.
    """
    n = len(rows)
    if n == 0:
        return None, []

    settle_s = max(0.0, float(settle_delay_s))
    max_age_s = max(settle_s + 10.0, float(max_audio_age_s))
    cap_span_s = max(12.0, min(34.8, float(max_span_s)))
    skip_ranges: list[tuple[int, int]] = []

    def _is_eligible(row: tuple[int, str, str, str, bool, bool, bool, float, float]) -> bool:
        idx, _stmp, _sp, text, p2_settled, p3a_done, p3c_done, started_t, created_t = row
        if p3a_done or p3c_done or idx in skip_indices:
            return False
        if not p2_settled:
            return False
        if not (text or "").strip():
            return False
        if started_t <= 0.0 or created_t <= started_t:
            return False
        age = now - created_t
        if age < settle_s or age > max_age_s:
            return False
        return True

    i = 0
    while i < n:
        row_i = rows[i]
        if not _is_eligible(row_i):
            i += 1
            continue

        start_idx = row_i[0]
        speaker = row_i[2]
        span_start_t = row_i[7]
        span_end_t = row_i[8]
        span_words = len(row_i[3].split())
        end_pos = i

        j = i + 1
        while j < n:
            row_j = rows[j]
            if row_j[2] != speaker:
                break
            if not _is_eligible(row_j):
                break
            r_j_start = row_j[7]
            r_j_end = row_j[8]
            if (r_j_start - span_end_t) > PASS3A_BLOCK_GAP_S:
                break
            w_j = len(row_j[3].split())
            if (r_j_end - span_start_t) > cap_span_s or (span_words + w_j) > PASS3A_MAX_WORDS:
                break
            span_end_t = r_j_end
            span_words += w_j
            end_pos = j
            j += 1

        span_s = max(0.0, span_end_t - span_start_t)
        entry_count = end_pos - i + 1

        # Determine if this contiguous span is ready to decode now or still accumulating
        is_ready = False
        if end_pos == n - 1:
            is_ready = True
        else:
            nxt = rows[end_pos + 1]
            if nxt[2] != speaker:
                is_ready = True
            elif nxt[5] or nxt[6]:
                is_ready = True
            elif nxt[7] > 0.0 and (nxt[7] - span_end_t) > PASS3A_BLOCK_GAP_S:
                is_ready = True
            elif span_s >= PASS3A_TARGET_READY_S:
                is_ready = True
            elif (now - span_start_t) >= (cap_span_s + settle_s):
                is_ready = True
            elif nxt[8] > 0.0 and (nxt[8] - span_start_t) > cap_span_s:
                is_ready = True
            elif (span_words + len(nxt[3].split())) > PASS3A_MAX_WORDS:
                is_ready = True

        if not is_ready:
            i = end_pos + 1
            continue

        span_rows = rows[i : end_pos + 1]
        end_idx = span_rows[-1][0]
        orig_texts = tuple(r[3] for r in span_rows)
        combined = _combine_deduped_span(orig_texts)
        word_count = len(combined.split())

        # Skip isolated short single-entry turns (already decoded cleanly in one Pass 2 pass)
        too_short_single = entry_count == 1 and span_s < PASS3A_MIN_SINGLE_SPAN_S
        too_short_multi = entry_count >= 2 and span_s < PASS3A_MIN_MULTI_SPAN_S
        if word_count < PASS3A_MIN_WORDS or too_short_single or too_short_multi:
            skip_ranges.append((start_idx, end_idx))
            i = end_pos + 1
            continue

        return (
            Pass3ACandidateSpan(
                start_idx=start_idx,
                end_idx=end_idx,
                speaker=speaker,
                orig_texts=orig_texts,
                combined_text=combined,
                span_start_t=span_start_t,
                span_end_t=span_end_t,
                audio_dur_s=span_s,
                epoch=int(epoch),
            ),
            skip_ranges,
        )

    return None, skip_ranges


class Pass3AAcousticRedecoder:
    """Dedicated low-priority Pass 3A daemon (`rhythm-pass3a-acoustic`) with Pass 2 preemption."""

    def __init__(
        self,
        *,
        transcript: TranscriptLogger,
        audio_ring: RollingAudioSlotRing,
        refiner: Any,
        get_config: Callable[[], OverlayConfig],
        get_vocab_rules: Callable[[OverlayConfig], CustomVocabRules | None] | None = None,
        on_job_ready: Callable[[Pass3AJobResult], None] | None = None,
        on_telemetry: Callable[[str, dict[str, Any]], None] | None = None,
        redecode_fn: Callable[..., tuple[str | None, str]] | None = None,
        enabled: bool = False,
        beam_size: int = DEFAULT_PASS3_BEAM_SIZE,
        settle_delay_s: float = PASS3A_SETTLE_DELAY_S,
        poll_interval_s: float = 4.0,
    ) -> None:
        self.transcript = transcript
        self.audio_ring = audio_ring
        self.refiner = refiner
        self._get_config = get_config
        self._get_vocab_rules = get_vocab_rules
        self.on_job_ready = on_job_ready
        self.on_telemetry = on_telemetry
        self.redecode_fn = redecode_fn
        self._enabled = bool(enabled)
        self._beam_size = clamp_pass3_beam_size(beam_size)
        self._settle_delay_s = max(0.0, float(settle_delay_s))
        self._poll_interval_s = max(0.25, float(poll_interval_s))
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._wake_evt = threading.Event()
        self._cancel_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._turn_epoch: int = 0
        self._dispatched_epoch: int = 0
        self._dispatched_indices: set[int] = set()
        self._backoff_until: float = 0.0

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def beam_size(self) -> int:
        return self._beam_size

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    def current_epoch(self) -> int:
        with self._lock:
            return self._turn_epoch

    def bump_epoch(self) -> int:
        with self._lock:
            self._turn_epoch += 1
            self._cancel_evt.set()
            self._cancel_evt = threading.Event()
            self._dispatched_epoch = self._turn_epoch
            self._dispatched_indices.clear()
            self._backoff_until = 0.0
            return self._turn_epoch

    def configure(
        self,
        *,
        enabled: bool | None = None,
        beam_size: int | None = None,
    ) -> None:
        stop_needed = False
        wake_needed = False
        with self._lock:
            if beam_size is not None:
                self._beam_size = clamp_pass3_beam_size(beam_size)
                wake_needed = True
            if enabled is not None:
                want = bool(enabled)
                if self._enabled and not want:
                    self._enabled = False
                    stop_needed = True
                elif not self._enabled and want:
                    self._enabled = True
                    self._backoff_until = 0.0
                    wake_needed = True
        if stop_needed:
            self.stop()
        elif wake_needed and self._enabled:
            self.notify()

    def start(self) -> bool:
        with self._lock:
            if not self._enabled:
                return False
            if self._thread is not None and self._thread.is_alive():
                return True
            stop_evt = threading.Event()
            wake_evt = threading.Event()
            self._stop_evt = stop_evt
            self._wake_evt = wake_evt
            th = threading.Thread(
                target=self._worker_loop,
                args=(stop_evt, wake_evt),
                daemon=True,
                name="rhythm-pass3a-acoustic",
            )
            self._thread = th
            th.start()
            return True

    def stop(self, timeout: float = 1.5) -> None:
        with self._lock:
            stop_evt = self._stop_evt
            wake_evt = self._wake_evt
            cancel_evt = self._cancel_evt
            self._turn_epoch += 1
            self._cancel_evt = threading.Event()
            self._dispatched_epoch = self._turn_epoch
            self._dispatched_indices.clear()
            th = self._thread
            self._thread = None
        cancel_evt.set()
        stop_evt.set()
        wake_evt.set()
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=max(0.05, float(timeout)))

    def notify(self) -> None:
        if not self._enabled:
            return
        with self._lock:
            wake = self._wake_evt
        wake.set()

    def release_dispatched(self, start_idx: int, end_idx: int, epoch: int) -> None:
        with self._lock:
            if self._dispatched_epoch != int(epoch):
                return
            for idx_k in range(int(start_idx), int(end_idx) + 1):
                self._dispatched_indices.discard(idx_k)

    def _emit_telemetry(self, fields: dict[str, Any]) -> None:
        cb = self.on_telemetry
        if cb is not None:
            try:
                cb("pass3a_job", fields)
            except Exception:
                pass

    def process_once(self, now: float | None = None) -> Pass3AJobResult | None:
        """Evaluate at most one ready unbroken 25-35 s acoustic span synchronously."""
        t_now = time.monotonic() if now is None else float(now)
        with self._lock:
            if not self._enabled:
                return None
            if t_now < self._backoff_until:
                return None
            epoch = self._turn_epoch
            cancel_evt = self._cancel_evt
            beam_sz = self._beam_size
            if self._dispatched_epoch != epoch:
                self._dispatched_epoch = epoch
                self._dispatched_indices.clear()
            skip_set = frozenset(self._dispatched_indices)

        if cancel_evt.is_set():
            return None

        cfg = self._get_config()
        if not bool(getattr(cfg, "pass3_acoustic_redecode_enabled", self._enabled)):
            return None
        if not bool(getattr(cfg, "refiner_enabled", True)):
            return None
        if hasattr(cfg, "pass3_beam_size"):
            beam_sz = clamp_pass3_beam_size(getattr(cfg, "pass3_beam_size", beam_sz))

        min_created_t = max(0.0, t_now - (PASS3A_MAX_AUDIO_AGE_S + 20.0)) if t_now > 130.0 else 0.0
        rows = self.transcript.snapshot_pass3a_records(min_created_t=min_created_t)
        cand, skip_ranges = select_pass3a_candidate_span(
            rows,
            now=t_now,
            settle_delay_s=self._settle_delay_s,
            epoch=epoch,
            skip_indices=skip_set,
        )
        for s_i, e_i in skip_ranges:
            self.transcript.mark_pass3a_done(s_i, e_i)
        if cand is None:
            return None

        ext_start = max(0.0, cand.span_start_t - PASS3A_PRE_PAD_S)
        ext_end = cand.span_end_t + PASS3A_POST_PAD_S
        # Trim excess padding before ever cutting into [cand.span_start_t, cand.span_end_t]
        excess = (ext_end - ext_start) - PASS3A_MAX_EXTRACT_S
        if excess > 0.0:
            trim_post = min(excess, max(0.0, ext_end - cand.span_end_t))
            ext_end -= trim_post
            excess -= trim_post
        if excess > 0.0:
            trim_pre = min(excess, max(0.0, cand.span_start_t - ext_start))
            ext_start += trim_pre
            excess -= trim_pre
        if (ext_end - ext_start) > PASS3A_MAX_EXTRACT_S:
            ext_end = ext_start + PASS3A_MAX_EXTRACT_S
        pcm = self.audio_ring.extract_range(ext_start, ext_end)
        extracted_s = float(pcm.size) / 16000.0
        min_required_s = max(
            float(PASS3A_MIN_EXTRACT_SAMPLES) / 16000.0,
            min(float(cand.audio_dur_s), PASS3A_MAX_EXTRACT_S) * PASS3A_MIN_AUDIO_COVERAGE,
        )
        if pcm.size < PASS3A_MIN_EXTRACT_SAMPLES or extracted_s < min_required_s:
            # Audio is incomplete or rolled out of the ring; skip GPU beam decode and mark pass3a_done
            self.transcript.mark_pass3a_done(
                cand.start_idx,
                cand.end_idx,
                expected_speaker=cand.speaker,
                expected_texts=cand.orig_texts,
            )
            return None

        audio_dur_s = round(float(pcm.size) / 16000.0, 2)
        src_lang = str(getattr(cfg, "source_language", "en") or "en").strip().lower()
        model_label = str(getattr(self.refiner, "active_model", "") or getattr(cfg, "refiner_model", ""))

        t0 = time.perf_counter()
        if self.redecode_fn is not None:
            cand_text, r_status = self.redecode_fn(
                pcm,
                language=src_lang,
                beam_size=beam_sz,
                timeout_s=PASS3A_TIMEOUT_S,
                cancel_evt=cancel_evt,
            )
        else:
            cand_text, r_status = self.refiner.redecode_audio_for_pass3a(
                pcm,
                language=src_lang,
                beam_size=beam_sz,
                timeout_s=PASS3A_TIMEOUT_S,
                cancel_evt=cancel_evt,
            )
        infer_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        if cancel_evt.is_set() or epoch != self.current_epoch():
            return Pass3AJobResult(
                start_idx=cand.start_idx,
                end_idx=cand.end_idx,
                speaker=cand.speaker,
                orig_texts=cand.orig_texts,
                combined_orig=cand.combined_text,
                candidate_text="",
                epoch=epoch,
                status="stale",
                reason="epoch_changed",
                infer_ms=infer_ms,
                audio_dur_s=audio_dur_s,
                beam_size=beam_sz,
                model=model_label,
            )

        if r_status in ("busy", "yielded"):
            bo_base = time.monotonic() if now is None else (t_now + max(0.0, time.perf_counter() - t0))
            with self._lock:
                self._backoff_until = bo_base + PASS3A_BUSY_BACKOFF_S
            self._emit_telemetry(
                {
                    "start_idx": int(cand.start_idx),
                    "end_idx": int(cand.end_idx),
                    "entry_count": int(cand.end_idx - cand.start_idx + 1),
                    "epoch": int(epoch),
                    "status": r_status,
                    "reason": "yielded_to_pass2",
                    "changed": False,
                    "infer_ms": infer_ms,
                    "audio_dur_s": audio_dur_s,
                    "beam_size": int(beam_sz),
                    "model": model_label,
                }
            )
            return Pass3AJobResult(
                start_idx=cand.start_idx,
                end_idx=cand.end_idx,
                speaker=cand.speaker,
                orig_texts=cand.orig_texts,
                combined_orig=cand.combined_text,
                candidate_text="",
                epoch=epoch,
                status=r_status,
                reason="yielded_to_pass2",
                infer_ms=infer_ms,
                audio_dur_s=audio_dur_s,
                beam_size=beam_sz,
                model=model_label,
            )

        if r_status == "unloaded":
            bo_base = time.monotonic() if now is None else (t_now + max(0.0, time.perf_counter() - t0))
            with self._lock:
                self._backoff_until = bo_base + PASS3A_UNLOADED_BACKOFF_S
            return None

        if r_status != "ok" or not (cand_text or "").strip():
            bo_base = time.monotonic() if now is None else (t_now + max(0.0, time.perf_counter() - t0))
            with self._lock:
                self._backoff_until = bo_base + PASS3A_ERROR_BACKOFF_S
            # Mark pass3a_done on timeout/empty so a single hard span does not spin forever
            if r_status in ("timeout", "ok"):
                self.transcript.mark_pass3a_done(
                    cand.start_idx,
                    cand.end_idx,
                    expected_speaker=cand.speaker,
                    expected_texts=cand.orig_texts,
                )
            self._emit_telemetry(
                {
                    "start_idx": int(cand.start_idx),
                    "end_idx": int(cand.end_idx),
                    "entry_count": int(cand.end_idx - cand.start_idx + 1),
                    "epoch": int(epoch),
                    "status": "error" if r_status != "ok" else "rejected",
                    "reason": r_status if r_status != "ok" else "empty_candidate",
                    "changed": False,
                    "infer_ms": infer_ms,
                    "audio_dur_s": audio_dur_s,
                    "beam_size": int(beam_sz),
                    "model": model_label,
                }
            )
            return Pass3AJobResult(
                start_idx=cand.start_idx,
                end_idx=cand.end_idx,
                speaker=cand.speaker,
                orig_texts=cand.orig_texts,
                combined_orig=cand.combined_text,
                candidate_text="",
                epoch=epoch,
                status="error" if r_status != "ok" else "rejected",
                reason=r_status if r_status != "ok" else "empty_candidate",
                infer_ms=infer_ms,
                audio_dur_s=audio_dur_s,
                beam_size=beam_sz,
                model=model_label,
            )

        rules: CustomVocabRules | None = None
        if self._get_vocab_rules is not None:
            try:
                rules = self._get_vocab_rules(cfg)
            except Exception:
                rules = None

        sanitized_cand = (cand_text or "").replace("\u2014", " - ").replace("\u2013", " - ").strip()
        if sanitized_cand and (
            bool(getattr(cfg, "hide_fillers", False))
            or bool(getattr(cfg, "collapse_stutters", False))
        ):
            sanitized_cand = " ".join(format_polished_words(sanitized_cand, cfg)).strip() or sanitized_cand

        min_ret = effective_pass3a_min_retention(float(getattr(cfg, "pass3_min_token_retention", 0.78)))
        ok, reason, locked_cand, metrics = evaluate_pass3_diff_guard(
            cand.combined_text,
            sanitized_cand,
            min_retention=min_ret,
            rules=rules,
            speaker=cand.speaker,
        )
        if not ok:
            res = Pass3AJobResult(
                start_idx=cand.start_idx,
                end_idx=cand.end_idx,
                speaker=cand.speaker,
                orig_texts=cand.orig_texts,
                combined_orig=cand.combined_text,
                candidate_text=(cand_text or "").strip(),
                epoch=epoch,
                status="rejected",
                reason=reason,
                infer_ms=infer_ms,
                audio_dur_s=audio_dur_s,
                beam_size=beam_sz,
                model=model_label,
                metrics=metrics,
            )
        else:
            changed = locked_cand.strip() != cand.combined_text.strip()
            res = Pass3AJobResult(
                start_idx=cand.start_idx,
                end_idx=cand.end_idx,
                speaker=cand.speaker,
                orig_texts=cand.orig_texts,
                combined_orig=cand.combined_text,
                candidate_text=locked_cand.strip(),
                epoch=epoch,
                status="ready" if changed else "unchanged",
                reason="ok" if changed else "unchanged",
                infer_ms=infer_ms,
                audio_dur_s=audio_dur_s,
                beam_size=beam_sz,
                model=model_label,
                metrics=metrics,
            )

        if self.on_job_ready is not None:
            with self._lock:
                if epoch != self._turn_epoch or not self._enabled:
                    return None
                self._dispatched_epoch = epoch
                for idx_k in range(cand.start_idx, cand.end_idx + 1):
                    self._dispatched_indices.add(idx_k)
            try:
                self.on_job_ready(res)
            except Exception:
                self.release_dispatched(cand.start_idx, cand.end_idx, epoch)
        return res

    def _worker_loop(self, stop_evt: threading.Event, wake_evt: threading.Event) -> None:
        while not stop_evt.is_set():
            wake_evt.wait(timeout=self._poll_interval_s)
            wake_evt.clear()
            if stop_evt.is_set():
                break
            while not stop_evt.is_set() and self._enabled:
                try:
                    res = self.process_once()
                except Exception as exc:
                    logger.warning("Pass 3A worker error: %s", exc)
                    with self._lock:
                        self._backoff_until = time.monotonic() + PASS3A_ERROR_BACKOFF_S
                    break
                if res is None or res.status in ("busy", "yielded", "error", "stale"):
                    break
