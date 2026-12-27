"""Phase 1 Pass 3C: 5-Minute Context Local LLM Verbatim Copy-Editor & 5 x 60 s Audio Ring (#28).

Architecture:
  - Re-exports `RollingAudioSlotRing` (bounded 5 x 60 s, ~9.16 MiB RAM, 0 MB VRAM, 0 bytes when OFF)
    ready for Phase 2 (Pass 3B 5-min Speaker Re-Clustering) and Phase 3 (Pass 3A 30 s Beam Re-Decode).
  - Dedicated low-priority daemon thread (`rhythm-pass3-refiner`) with isolated `_pass3_cancel_evt`
    and `turn_epoch` so Pass 3 never contends with Pass 1 streaming ASR or Pass 2 ONNX queues.
  - Evaluates contiguous settled same-speaker `TranscriptEntry` blocks trailing `now` by >= 20 s
    across a configurable 30..60 s window (default 45 s), feeding up to 5 minutes of read-only prior
    transcript context and canonical `.vocab` spellings at `temperature = 0.0`.
  - Enforces fail-closed diff guard (`passes_pass3_diff_guard`) before any transcript mutation.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from rhythm_asr.gui_config import OverlayConfig
from rhythm_asr.replay_clip import PASS3_SLOT_COUNT, PASS3_SLOT_SECONDS, RollingAudioSlotRing
from rhythm_asr.text_format import (
    CustomVocabRules,
    Pass3ApplyResult,
    TranscriptEntry,
    TranscriptLogger,
    _tail_context_words,
    dedupe_boundary_overlap,
    evaluate_pass3_diff_guard,
    passes_pass3_diff_guard,
)
from rhythm_asr.transcript_analyzer import _stream_chat_request, clean_llm_output

logger = logging.getLogger("parakeet_pass3")

DEFAULT_PASS3_WINDOW_S = 45
MIN_PASS3_WINDOW_S = 30
MAX_PASS3_WINDOW_S = 60

DEFAULT_PASS3_MIN_RETENTION = 0.78
MIN_PASS3_MIN_RETENTION = 0.60
MAX_PASS3_MIN_RETENTION = 0.95

PASS3_SETTLE_DELAY_S = 20.0
PASS3_CONTEXT_HORIZON_S = 300.0
PASS3_MAX_EDIT_AGE_S = 300.0
PASS3_BLOCK_GAP_S = 15.0
PASS3_MAX_BLOCK_WORDS = 220
PASS3_MIN_BLOCK_WORDS = 3
PASS3_READY_WORDS = 75
PASS3_CONTEXT_MAX_CHARS = 6000
PASS3_LLM_TIMEOUT_S = 35.0
PASS3_ERROR_BACKOFF_S = 15.0

_PASS3_CTX_TAG_RE = re.compile(r"<context>.*?</context>", re.DOTALL | re.IGNORECASE)
_PASS3_BLK_WRAP_RE = re.compile(r"^\s*<block>\s*(.*?)\s*</block>\s*$", re.DOTALL | re.IGNORECASE)
_PASS3_XML_TAG_RE = re.compile(r"</?(?:block|context)>", re.IGNORECASE)

__all__ = [
    "PASS3_SLOT_COUNT",
    "PASS3_SLOT_SECONDS",
    "RollingAudioSlotRing",
    "Pass3ApplyResult",
    "Pass3CandidateBlock",
    "Pass3JobResult",
    "Pass3Refiner",
    "DEFAULT_PASS3_WINDOW_S",
    "MIN_PASS3_WINDOW_S",
    "MAX_PASS3_WINDOW_S",
    "DEFAULT_PASS3_MIN_RETENTION",
    "MIN_PASS3_MIN_RETENTION",
    "MAX_PASS3_MIN_RETENTION",
    "PASS3_SETTLE_DELAY_S",
    "PASS3_CONTEXT_HORIZON_S",
    "clamp_pass3_window_s",
    "clamp_pass3_min_retention",
    "select_pass3_candidate_block",
    "build_pass3_prompts",
    "sanitize_pass3_output",
    "copyedit_pass3_block_llm",
    "evaluate_pass3_diff_guard",
    "passes_pass3_diff_guard",
]


def clamp_pass3_window_s(val: int | float) -> int:
    if isinstance(val, bool):
        return DEFAULT_PASS3_WINDOW_S
    try:
        iv = int(round(float(val)))
    except (TypeError, ValueError):
        return DEFAULT_PASS3_WINDOW_S
    return max(MIN_PASS3_WINDOW_S, min(MAX_PASS3_WINDOW_S, iv))


def clamp_pass3_min_retention(val: int | float) -> float:
    if isinstance(val, bool):
        return DEFAULT_PASS3_MIN_RETENTION
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return DEFAULT_PASS3_MIN_RETENTION
    if fv != fv or abs(fv) == float("inf"):
        return DEFAULT_PASS3_MIN_RETENTION
    return max(MIN_PASS3_MIN_RETENTION, min(MAX_PASS3_MIN_RETENTION, fv))


@dataclass(frozen=True)
class Pass3CandidateBlock:
    start_idx: int
    end_idx: int
    speaker: str
    orig_texts: tuple[str, ...]
    combined_text: str
    context_lines: tuple[str, ...]
    epoch: int
    block_start_t: float
    block_end_t: float


@dataclass(frozen=True)
class Pass3JobResult:
    start_idx: int
    end_idx: int
    speaker: str
    orig_texts: tuple[str, ...]
    combined_orig: str
    candidate_text: str
    epoch: int
    status: str  # "ready" | "unchanged" | "rejected" | "error" | "stale"
    reason: str = ""
    infer_ms: float = 0.0
    context_line_count: int = 0
    metrics: dict[str, float] | None = None
    model: str = ""


def _normalize_record_tuples(
    records: Sequence[TranscriptEntry | tuple[int, str, str, str, bool, bool, float, float]],
) -> list[tuple[int, str, str, str, bool, bool, float, float]]:
    if not records:
        return []
    # Fast-path when snapshot_pass3_records() already produced normalized 8-tuples
    if isinstance(records, list) and not isinstance(records[0], TranscriptEntry):
        return records  # type: ignore[return-value]
    out: list[tuple[int, str, str, str, bool, bool, float, float]] = []
    for pos, item in enumerate(records):
        if isinstance(item, TranscriptEntry):
            out.append(
                (
                    pos,
                    item.stamp,
                    item.speaker,
                    item.text,
                    bool(item.polished or item.pass2_settled),
                    bool(item.pass3_done),
                    float(item.started_t),
                    float(item.created_t),
                )
            )
        else:
            out.append(item)
    return out


def _combine_deduped_texts(texts: Sequence[str]) -> str:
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


def _build_prior_context_lines(
    rows: list[tuple[int, str, str, str, bool, bool, float, float]],
    start_idx: int,
    block_start_t: float,
    *,
    context_horizon_s: float = PASS3_CONTEXT_HORIZON_S,
    max_chars: int = PASS3_CONTEXT_MAX_CHARS,
) -> tuple[str, ...]:
    """Collect up to 5 minutes of read-only finalized transcript lines strictly before start_idx."""
    if start_idx <= 0:
        return ()
    horizon = max(0.0, float(context_horizon_s))
    min_t = (block_start_t - horizon) if (block_start_t > 0.0 and horizon > 0.0) else 0.0
    collected_rev: list[str] = []
    used_chars = 0
    for j in range(start_idx - 1, -1, -1):
        _idx, stamp, speaker, text, _pol, _p3, _st, created_t = rows[j]
        body = (text or "").strip()
        if not body:
            continue
        if min_t > 0.0 and created_t > 0.0 and created_t < min_t:
            break
        ts_part = f"[{stamp}] " if stamp else ""
        sp_part = f"{speaker}: " if speaker else ""
        line = f"{ts_part}{sp_part}{body}"
        if collected_rev and (used_chars + len(line) + 1) > max_chars:
            break
        collected_rev.append(line)
        used_chars += len(line) + 1
    collected_rev.reverse()
    return tuple(collected_rev)


def select_pass3_candidate_block(
    records: Sequence[TranscriptEntry | tuple[int, str, str, str, bool, bool, float, float]],
    *,
    now: float,
    window_s: int = DEFAULT_PASS3_WINDOW_S,
    settle_delay_s: float = PASS3_SETTLE_DELAY_S,
    refiner_enabled: bool = True,
    context_horizon_s: float = PASS3_CONTEXT_HORIZON_S,
    max_edit_age_s: float = PASS3_MAX_EDIT_AGE_S,
    epoch: int = 0,
    skip_indices: set[int] | frozenset[int] = frozenset(),
) -> tuple[Pass3CandidateBlock | None, list[tuple[int, int]]]:
    """Select the oldest ready contiguous settled same-speaker block for Pass 3C copy-editing.

    Returns `(candidate_block_or_none, tiny_skip_ranges)` where `tiny_skip_ranges` are isolated
    settled `< 3`-word fragments that can be marked `pass3_done = True` with zero LLM tokens.
    """
    rows = _normalize_record_tuples(records)
    n = len(rows)
    if n == 0:
        return None, []

    win_s = float(clamp_pass3_window_s(window_s))
    settle_s = max(0.0, float(settle_delay_s))
    max_age_s = max(win_s + settle_s, float(max_edit_age_s))
    tiny_skips: list[tuple[int, int]] = []

    def _is_settled_eligible(row: tuple[int, str, str, str, bool, bool, float, float]) -> bool:
        idx, _stmp, _sp, text, polished, pass3_done, _st, created_t = row
        if pass3_done or idx in skip_indices:
            return False
        if not (text or "").strip():
            return False
        if refiner_enabled and not polished:
            return False
        if created_t <= 0.0:
            return False
        age = now - created_t
        if age < settle_s or age > max_age_s:
            return False
        return True

    i = 0
    while i < n:
        row_i = rows[i]
        if not _is_settled_eligible(row_i):
            i += 1
            continue

        start_idx = row_i[0]
        speaker = row_i[2]
        block_start_t = row_i[6] if row_i[6] > 0.0 else row_i[7]
        block_end_t = row_i[7]
        block_words = len(row_i[3].split())
        end_pos = i

        j = i + 1
        while j < n:
            row_j = rows[j]
            if row_j[2] != speaker:
                break
            if not _is_settled_eligible(row_j):
                break
            r_j_start = row_j[6] if row_j[6] > 0.0 else row_j[7]
            if block_end_t > 0.0 and r_j_start > 0.0 and (r_j_start - block_end_t) > PASS3_BLOCK_GAP_S:
                break
            w_j = len(row_j[3].split())
            if (row_j[7] - block_start_t) > win_s or (block_words + w_j) > PASS3_MAX_BLOCK_WORDS:
                break
            block_end_t = row_j[7]
            block_words += w_j
            end_pos = j
            j += 1

        span_s = max(0.0, block_end_t - block_start_t)
        is_ready = False
        if end_pos == n - 1:
            # Latest entry in transcript is already >= settle_delay_s old (speaker paused / finished)
            is_ready = True
        else:
            nxt = rows[end_pos + 1]
            nxt_start = nxt[6] if nxt[6] > 0.0 else nxt[7]
            if nxt[2] != speaker:
                # Speaker changed immediately after this block
                is_ready = True
            elif nxt[5]:
                # Next entry already pass3_done
                is_ready = True
            elif block_end_t > 0.0 and nxt_start > 0.0 and (nxt_start - block_end_t) > PASS3_BLOCK_GAP_S:
                # Long pause gap after this block
                is_ready = True
            elif span_s >= (win_s * 0.70) or block_words >= PASS3_READY_WORDS:
                # Reached target 30..60 s accumulation window
                is_ready = True
            elif (now - block_start_t) >= (win_s + settle_s):
                # Oldest entry in block waited full window + settle delay
                is_ready = True
            elif (nxt[7] - block_start_t) > win_s or (block_words + len(nxt[3].split())) > PASS3_MAX_BLOCK_WORDS:
                # Next same-speaker entry would exceed block window/word cap
                is_ready = True

        if not is_ready:
            # Wait for the trailing same-speaker entries to settle into this block
            i = end_pos + 1
            continue

        span_rows = rows[i : end_pos + 1]
        end_idx = span_rows[-1][0]
        orig_texts = tuple(r[3] for r in span_rows)
        combined_text = _combine_deduped_texts(orig_texts)
        if len(combined_text.split()) < PASS3_MIN_BLOCK_WORDS:
            tiny_skips.append((start_idx, end_idx))
            i = end_pos + 1
            continue

        ctx_lines = _build_prior_context_lines(
            rows,
            i,
            block_start_t,
            context_horizon_s=context_horizon_s,
        )
        return (
            Pass3CandidateBlock(
                start_idx=start_idx,
                end_idx=end_idx,
                speaker=speaker,
                orig_texts=orig_texts,
                combined_text=combined_text,
                context_lines=ctx_lines,
                epoch=int(epoch),
                block_start_t=block_start_t,
                block_end_t=block_end_t,
            ),
            tiny_skips,
        )

    return None, tiny_skips


def _strip_outer_quotes_if_added(cand: str, orig: str) -> str:
    out = cand.strip()
    orig_s = (orig or "").strip()
    for q_open, q_close in (('"', '"'), ("'", "'"), ("\u201c", "\u201d"), ("\u2018", "\u2019")):
        if (
            len(out) >= 2
            and out.startswith(q_open)
            and out.endswith(q_close)
            and not (orig_s.startswith(q_open) and orig_s.endswith(q_close))
        ):
            inner = out[len(q_open) : -len(q_close)].strip()
            if q_open != q_close or q_open not in inner:
                out = inner
    return out


def sanitize_pass3_output(raw_out: str, *, orig_text: str = "", speaker: str = "") -> str:
    """Clean raw LLM copy-editor output while preserving verbatim wording and zero em dashes."""
    _ = speaker
    if not raw_out:
        return ""
    stripped = clean_llm_output(raw_out, strip_think=True)
    stripped = _PASS3_CTX_TAG_RE.sub(" ", stripped)
    m_wrap = _PASS3_BLK_WRAP_RE.match(stripped)
    unwrapped = m_wrap.group(1) if m_wrap else stripped
    unwrapped = _PASS3_XML_TAG_RE.sub(" ", unwrapped)
    unwrapped = unwrapped.replace("\u2014", " - ").replace("\u2013", " - ")
    cleaned = " ".join(unwrapped.split()).strip()
    cleaned = _strip_outer_quotes_if_added(cleaned, orig_text)
    return cleaned


def build_pass3_prompts(
    block_text: str,
    *,
    speaker: str = "",
    context_lines: Sequence[str] = (),
    vocab_terms: Sequence[str] = (),
) -> tuple[str, str]:
    """Build strict temperature=0.0 verbatim copy-editor prompts for Pass 3C."""
    safe_block = _PASS3_XML_TAG_RE.sub("", " ".join((block_text or "").split())).strip()
    safe_ctx: list[str] = []
    for cl in context_lines or ():
        s = _PASS3_XML_TAG_RE.sub(" ", " ".join(str(cl or "").split())).strip()
        if s:
            safe_ctx.append(s)

    clean_vocab: list[str] = []
    for vt in vocab_terms or ():
        sv = _PASS3_XML_TAG_RE.sub("", " ".join(str(vt or "").split())).strip()
        if sv and len(sv) <= 48 and sv not in clean_vocab:
            clean_vocab.append(sv)
            if len(clean_vocab) >= 16:
                break

    vocab_rule = (
        f" Canonical vocabulary spellings to preserve verbatim when present: {', '.join(clean_vocab)}."
        if clean_vocab
        else ""
    )
    sp_note = f" (spoken by {speaker})" if speaker else ""

    sys_prompt = (
        "You are a strict verbatim ASR transcript copy-editor, never a summarizer or conversational assistant. "
        "You receive up to 5 minutes of read-only prior transcript in <context>...</context> and one contiguous "
        f"same-speaker target block{sp_note} in <block>...</block>. "
        "Allowed edits ONLY: "
        "(1) fix mid-sentence punctuation breaks and false sentence capitalization across ASR chunk seams; "
        "(2) remove obvious chunk-seam word or phrase stutters; "
        "(3) fix clearly misheard proper nouns, names, acronyms, or domain terms established by <context> or "
        "the canonical vocabulary list. "
        "Hard rules: preserve EVERY spoken fact, clause, and word order verbatim; NEVER summarize, omit clauses, "
        "paraphrase, answer questions, or add new content. Keep word count nearly identical to <block>. "
        "Never output speaker labels, timestamps, XML tags, commentary, surrounding quotes, or em dashes "
        "(use commas, colons, parentheses, or spaced hyphens instead)."
        f"{vocab_rule} "
        "If <block> is already clean, return it unchanged. Output ONLY the cleaned text of <block>."
    )

    if safe_ctx:
        ctx_body = "\n".join(safe_ctx)
        user_prompt = f"<context>\n{ctx_body}\n</context>\n<block>\n{safe_block}\n</block>"
    else:
        user_prompt = f"<block>\n{safe_block}\n</block>"
    return sys_prompt, user_prompt


def copyedit_pass3_block_llm(
    block_text: str,
    *,
    speaker: str = "",
    context_lines: Sequence[str] = (),
    vocab_terms: Sequence[str] = (),
    provider: str = "ollama",
    model: str = "qwen3.5:9b",
    base_url: str = "",
    api_key_env: str = "",
    keep_alive: int | str = "120s",
    timeout: float = PASS3_LLM_TIMEOUT_S,
    num_ctx: int = 8192,
    cancel_evt: threading.Event | None = None,
) -> str:
    """Polish a settled 30..60 s block with 5-minute read-only context via local/configured LLM at temperature=0.0."""
    if cancel_evt is not None and cancel_evt.is_set():
        return ""
    clean_block = " ".join((block_text or "").split()).strip()
    if not clean_block or not (model or "").strip():
        return ""
    sys_prompt, user_prompt = build_pass3_prompts(
        clean_block,
        speaker=speaker,
        context_lines=context_lines,
        vocab_terms=vocab_terms,
    )
    word_n = len(clean_block.split())
    char_est = int(len(clean_block) * 0.75) + 64
    max_pred = max(256, min(1024, max(int(word_n * 2.2) + 64, char_est)))
    raw_out = _stream_chat_request(
        provider=provider,
        model=model,
        base_url=base_url,
        api_key_env=api_key_env,
        system_prompt=sys_prompt,
        user_prompt=user_prompt,
        fast_no_think=True,
        temperature=0.0,
        num_ctx=max(2048, int(num_ctx)),
        num_predict=max_pred,
        keep_alive=keep_alive,
        timeout=timeout,
        cancel_evt=cancel_evt,
        on_token=None,
    )
    return sanitize_pass3_output(raw_out, orig_text=clean_block, speaker=speaker)


class Pass3Refiner:
    """Dedicated low-priority background daemon thread (`rhythm-pass3-refiner`) for Pass 3C (#28)."""

    def __init__(
        self,
        *,
        transcript: TranscriptLogger,
        get_config: Callable[[], OverlayConfig],
        get_vocab_rules: Callable[[OverlayConfig], CustomVocabRules] | None = None,
        is_refiner_active: Callable[[], bool] | None = None,
        is_live_llm_busy: Callable[[], bool] | None = None,
        llm_edit_fn: Callable[..., str] | None = None,
        on_block_ready: Callable[[Pass3JobResult], None] | None = None,
        on_telemetry: Callable[[str, dict[str, Any]], None] | None = None,
        enabled: bool = False,
        window_s: int = DEFAULT_PASS3_WINDOW_S,
        min_token_retention: float = DEFAULT_PASS3_MIN_RETENTION,
        settle_delay_s: float = PASS3_SETTLE_DELAY_S,
        context_horizon_s: float = PASS3_CONTEXT_HORIZON_S,
        poll_interval_s: float = 2.5,
    ) -> None:
        self.transcript = transcript
        self._get_config = get_config
        self._get_vocab_rules = get_vocab_rules
        self._is_refiner_active = is_refiner_active
        self._is_live_llm_busy = is_live_llm_busy
        self.llm_edit_fn = llm_edit_fn
        self.on_block_ready = on_block_ready
        self.on_telemetry = on_telemetry

        self._lock = threading.Lock()
        self._enabled: bool = bool(enabled)
        self._window_s: int = clamp_pass3_window_s(window_s)
        self._min_token_retention: float = clamp_pass3_min_retention(min_token_retention)
        self._settle_delay_s: float = max(0.0, float(settle_delay_s))
        self._context_horizon_s: float = max(0.0, float(context_horizon_s))
        self._poll_interval_s: float = max(0.1, float(poll_interval_s))

        self._turn_epoch: int = 0
        self._pass3_cancel_evt = threading.Event()
        self._stop_evt = threading.Event()
        self._wake_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._dispatched_epoch: int = 0
        self._dispatched_indices: set[int] = set()
        self._error_backoff_until: float = 0.0
        self._deferred_live_llm: bool = False

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def window_s(self) -> int:
        return self._window_s

    @property
    def min_token_retention(self) -> float:
        return self._min_token_retention

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    def current_epoch(self) -> int:
        with self._lock:
            return self._turn_epoch

    def bump_epoch(self) -> int:
        """Invalidate any in-flight Pass 3C evaluation immediately (isolated from Pass 1/Pass 2)."""
        with self._lock:
            self._turn_epoch += 1
            self._pass3_cancel_evt.set()
            self._pass3_cancel_evt = threading.Event()
            self._dispatched_epoch = self._turn_epoch
            self._dispatched_indices.clear()
            self._error_backoff_until = 0.0
            new_ep = self._turn_epoch
        return new_ep

    def configure(
        self,
        *,
        enabled: bool | None = None,
        window_s: int | None = None,
        min_token_retention: float | None = None,
    ) -> None:
        stop_needed = False
        wake_needed = False
        with self._lock:
            if window_s is not None:
                self._window_s = clamp_pass3_window_s(window_s)
                wake_needed = True
            if min_token_retention is not None:
                self._min_token_retention = clamp_pass3_min_retention(min_token_retention)
            if enabled is not None:
                want = bool(enabled)
                if self._enabled and not want:
                    self._enabled = False
                    stop_needed = True
                elif not self._enabled and want:
                    self._enabled = True
                    self._error_backoff_until = 0.0
                    wake_needed = True
        if stop_needed:
            self.stop()
        elif wake_needed and self._enabled:
            self.notify()

    def start(self) -> bool:
        """Start the dedicated `rhythm-pass3-refiner` daemon thread if enabled (spawns 0 threads when OFF)."""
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
                name="rhythm-pass3-refiner",
            )
            self._thread = th
            th.start()
            return True

    def stop(self, timeout: float = 1.5) -> None:
        """Stop `rhythm-pass3-refiner` cleanly, detaching if an HTTP call unwinds slowly."""
        with self._lock:
            stop_evt = self._stop_evt
            wake_evt = self._wake_evt
            cancel_evt = self._pass3_cancel_evt
            self._turn_epoch += 1
            self._pass3_cancel_evt = threading.Event()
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
        """Wake the Pass 3C worker when a turn finishes settling (O(1) no-op when OFF)."""
        if not self._enabled:
            return
        with self._lock:
            wake = self._wake_evt
        wake.set()

    def release_dispatched(self, start_idx: int, end_idx: int, epoch: int) -> None:
        """Release in-flight dispatch markers once Qt main thread finishes applying or rejecting a block."""
        with self._lock:
            if self._dispatched_epoch != int(epoch):
                return
            for idx_k in range(int(start_idx), int(end_idx) + 1):
                self._dispatched_indices.discard(idx_k)

    def _emit_telemetry(self, fields: dict[str, Any]) -> None:
        cb = self.on_telemetry
        if cb is not None:
            try:
                cb("pass3_job", fields)
            except Exception:
                pass

    def process_once(self, now: float | None = None) -> Pass3JobResult | None:
        """Evaluate at most one ready Pass 3C block synchronously (used by worker loop and unit tests)."""
        t_now = time.monotonic() if now is None else float(now)
        with self._lock:
            if not self._enabled:
                return None
            if t_now < self._error_backoff_until:
                return None
            epoch = self._turn_epoch
            cancel_evt = self._pass3_cancel_evt
            win_s = self._window_s
            min_ret = self._min_token_retention
            if self._dispatched_epoch != epoch:
                self._dispatched_epoch = epoch
                self._dispatched_indices.clear()
            skip_set = frozenset(self._dispatched_indices)

        if cancel_evt.is_set():
            return None

        cfg = self._get_config()
        if not bool(getattr(cfg, "pass3_refiner_enabled", self._enabled)):
            return None
        if hasattr(cfg, "pass3_window_s"):
            win_s = clamp_pass3_window_s(getattr(cfg, "pass3_window_s", win_s))
        if hasattr(cfg, "pass3_min_token_retention"):
            min_ret = clamp_pass3_min_retention(getattr(cfg, "pass3_min_token_retention", min_ret))
        if self._is_refiner_active is not None:
            try:
                pass2_active = bool(self._is_refiner_active())
            except Exception:
                pass2_active = bool(getattr(cfg, "refiner_enabled", True))
        else:
            pass2_active = bool(getattr(cfg, "refiner_enabled", True))

        lookback_s = max(float(PASS3_MAX_EDIT_AGE_S), float(win_s) + float(self._settle_delay_s)) + float(
            self._context_horizon_s
        ) + 20.0
        min_created_t = max(0.0, t_now - lookback_s) if t_now > lookback_s else 0.0
        eff_skip_set = skip_set
        if bool(getattr(cfg, "pass3_acoustic_redecode_enabled", False)) and pass2_active and hasattr(
            self.transcript, "snapshot_pass3a_records"
        ):
            # Give Pass 3A acoustic re-decode a bounded 45 s head start on each pending (<= 35 s)
            # same-speaker run without ever deferring entries that already finished Pass 3A.
            p3a_rows = self.transcript.snapshot_pass3a_records(min_created_t=min_created_t)
            defer_idxs: set[int] = set()
            n_p3a = len(p3a_rows)
            run_i = 0
            while run_i < n_p3a:
                r_i = p3a_rows[run_i]
                if r_i[5] or r_i[6]:
                    run_i += 1
                    continue
                sp_run = r_i[2]
                run_start_t = r_i[7] if r_i[7] > 0.0 else r_i[8]
                run_end_t = r_i[8]
                run_j = run_i + 1
                while run_j < n_p3a:
                    nxt_r = p3a_rows[run_j]
                    if nxt_r[2] != sp_run or nxt_r[5] or nxt_r[6]:
                        break
                    nxt_st = nxt_r[7] if nxt_r[7] > 0.0 else nxt_r[8]
                    if run_end_t > 0.0 and nxt_st > 0.0 and (nxt_st - run_end_t) > PASS3_BLOCK_GAP_S:
                        break
                    if run_start_t > 0.0 and nxt_r[8] > 0.0 and (nxt_r[8] - run_start_t) > 35.0:
                        break
                    run_end_t = nxt_r[8] if nxt_r[8] > 0.0 else run_end_t
                    run_j += 1
                run_slice = p3a_rows[run_i:run_j]
                if any(r[8] > 0.0 and (t_now - r[8]) < 45.0 for r in run_slice):
                    for r in run_slice:
                        defer_idxs.add(r[0])
                run_i = run_j
            if defer_idxs:
                eff_skip_set = skip_set | defer_idxs
            rows = [(r[0], r[1], r[2], r[3], r[4], r[6], r[7], r[8]) for r in p3a_rows]
        else:
            rows = self.transcript.snapshot_pass3_records(min_created_t=min_created_t)
        cand_block, tiny_skips = select_pass3_candidate_block(
            rows,
            now=t_now,
            window_s=win_s,
            settle_delay_s=self._settle_delay_s,
            refiner_enabled=pass2_active,
            context_horizon_s=self._context_horizon_s,
            epoch=epoch,
            skip_indices=eff_skip_set,
        )
        for t_s, t_e in tiny_skips:
            self.transcript.mark_pass3_done(t_s, t_e)
        if cand_block is None:
            return None

        rules: CustomVocabRules | None = None
        if self._get_vocab_rules is not None:
            try:
                rules = self._get_vocab_rules(cfg)
            except Exception:
                rules = None
        vocab_terms: tuple[str, ...] = ()
        if rules is not None and bool(rules):
            search_corpus = " ".join((*cand_block.context_lines[-12:], cand_block.combined_text))
            vocab_terms = rules.extract_canonical_terms(search_corpus, max_terms=16)

        model_name = str(getattr(cfg, "summary_model", "qwen3.5:9b") or "qwen3.5:9b")
        provider_name = str(getattr(cfg, "summary_provider", "ollama") or "ollama").strip().lower()
        # Cooperatively yield local Ollama/LM Studio queue to latency-sensitive Live Translation
        if (
            self._is_live_llm_busy is not None
            and provider_name in ("ollama", "lmstudio")
        ):
            try:
                if bool(self._is_live_llm_busy()):
                    self._deferred_live_llm = True
                    return None
            except Exception:
                pass
        self._deferred_live_llm = False
        edit_fn = self.llm_edit_fn
        t0 = time.perf_counter()
        try:
            if edit_fn is not None:
                raw_cand = edit_fn(
                    cand_block.combined_text,
                    speaker=cand_block.speaker,
                    context_lines=cand_block.context_lines,
                    vocab_terms=vocab_terms,
                    cancel_evt=cancel_evt,
                )
            else:
                raw_cand = copyedit_pass3_block_llm(
                    cand_block.combined_text,
                    speaker=cand_block.speaker,
                    context_lines=cand_block.context_lines,
                    vocab_terms=vocab_terms,
                    provider=str(getattr(cfg, "summary_provider", "ollama") or "ollama"),
                    model=model_name,
                    base_url=str(getattr(cfg, "summary_base_url", "") or ""),
                    api_key_env=str(getattr(cfg, "summary_api_key_env", "") or ""),
                    keep_alive=f"{max(120, int(win_s) * 2 + 30)}s",
                    num_ctx=8192,
                    timeout=PASS3_LLM_TIMEOUT_S,
                    cancel_evt=cancel_evt,
                )
        except InterruptedError:
            infer_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            return Pass3JobResult(
                start_idx=cand_block.start_idx,
                end_idx=cand_block.end_idx,
                speaker=cand_block.speaker,
                orig_texts=cand_block.orig_texts,
                combined_orig=cand_block.combined_text,
                candidate_text="",
                epoch=epoch,
                status="stale",
                reason="cancelled",
                infer_ms=infer_ms,
                context_line_count=len(cand_block.context_lines),
                model=model_name,
            )
        except Exception as exc:
            infer_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            logger.debug(
                "Pass 3C copy-edit failed for [%d..%d]: %s",
                cand_block.start_idx,
                cand_block.end_idx,
                exc,
            )
            backoff_base = time.monotonic() if now is None else (t_now + max(0.0, time.perf_counter() - t0))
            with self._lock:
                self._error_backoff_until = backoff_base + PASS3_ERROR_BACKOFF_S
            err_res = Pass3JobResult(
                start_idx=cand_block.start_idx,
                end_idx=cand_block.end_idx,
                speaker=cand_block.speaker,
                orig_texts=cand_block.orig_texts,
                combined_orig=cand_block.combined_text,
                candidate_text="",
                epoch=epoch,
                status="error",
                reason=str(exc)[:180],
                infer_ms=infer_ms,
                context_line_count=len(cand_block.context_lines),
                model=model_name,
            )
            self._emit_telemetry(
                {
                    "start_idx": err_res.start_idx,
                    "end_idx": err_res.end_idx,
                    "entry_count": (err_res.end_idx - err_res.start_idx + 1),
                    "epoch": epoch,
                    "status": "error",
                    "reason": err_res.reason,
                    "changed": False,
                    "infer_ms": infer_ms,
                    "orig_words": len(cand_block.combined_text.split()),
                    "cand_words": 0,
                    "context_lines": err_res.context_line_count,
                    "ws_action": "",
                    "model": model_name,
                }
            )
            return err_res

        infer_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if cancel_evt.is_set() or epoch != self.current_epoch():
            return Pass3JobResult(
                start_idx=cand_block.start_idx,
                end_idx=cand_block.end_idx,
                speaker=cand_block.speaker,
                orig_texts=cand_block.orig_texts,
                combined_orig=cand_block.combined_text,
                candidate_text="",
                epoch=epoch,
                status="stale",
                reason="epoch_changed",
                infer_ms=infer_ms,
                context_line_count=len(cand_block.context_lines),
                model=model_name,
            )

        cleaned_cand = sanitize_pass3_output(
            raw_cand or "",
            orig_text=cand_block.combined_text,
            speaker=cand_block.speaker,
        )
        ok, reason, locked_cand, metrics = evaluate_pass3_diff_guard(
            cand_block.combined_text,
            cleaned_cand,
            min_retention=min_ret,
            rules=rules,
            speaker=cand_block.speaker,
        )
        if not ok:
            job_status = "rejected"
            final_cand = cleaned_cand
        elif locked_cand == cand_block.combined_text:
            job_status = "unchanged"
            final_cand = locked_cand
        else:
            job_status = "ready"
            final_cand = locked_cand

        job_res = Pass3JobResult(
            start_idx=cand_block.start_idx,
            end_idx=cand_block.end_idx,
            speaker=cand_block.speaker,
            orig_texts=cand_block.orig_texts,
            combined_orig=cand_block.combined_text,
            candidate_text=final_cand,
            epoch=epoch,
            status=job_status,
            reason=reason,
            infer_ms=infer_ms,
            context_line_count=len(cand_block.context_lines),
            metrics=metrics,
            model=model_name,
        )

        cb = self.on_block_ready
        if cb is not None:
            with self._lock:
                if self._dispatched_epoch == epoch:
                    for idx_k in range(cand_block.start_idx, cand_block.end_idx + 1):
                        self._dispatched_indices.add(idx_k)
                    if len(self._dispatched_indices) > 2048:
                        self._dispatched_indices = set(sorted(self._dispatched_indices)[-1024:])
            cb(job_res)
        else:
            # Direct/headless mode without Qt callback: apply atomically right here
            if job_res.status == "rejected":
                self.transcript.mark_pass3_done(
                    job_res.start_idx,
                    job_res.end_idx,
                    expected_speaker=job_res.speaker,
                    expected_texts=job_res.orig_texts,
                )
                apply_res = Pass3ApplyResult(
                    applied=False,
                    changed=False,
                    rejected_reason=job_res.reason,
                    start_idx=job_res.start_idx,
                    end_idx=job_res.end_idx,
                )
            else:
                tr_mode = str(getattr(cfg, "dual_translator", "auto") or "auto").strip().lower()
                can_retranslate = (
                    bool(getattr(cfg, "dual_subtitles_enabled", False))
                    and bool(getattr(cfg, "dual_log_translations", True))
                    and tr_mode in ("auto", "local_llm")
                )
                apply_res = self.transcript.apply_pass3_block(
                    job_res.start_idx,
                    job_res.end_idx,
                    job_res.candidate_text,
                    cfg,
                    expected_speaker=job_res.speaker,
                    expected_texts=job_res.orig_texts,
                    clear_translations=can_retranslate,
                )
            final_status = (
                "applied"
                if apply_res.changed
                else ("unchanged" if apply_res.applied else "rejected")
            )
            self._emit_telemetry(
                {
                    "start_idx": job_res.start_idx,
                    "end_idx": job_res.end_idx,
                    "entry_count": (job_res.end_idx - job_res.start_idx + 1),
                    "epoch": epoch,
                    "status": final_status,
                    "reason": apply_res.rejected_reason or job_res.reason,
                    "changed": bool(apply_res.changed),
                    "infer_ms": infer_ms,
                    "orig_words": len(cand_block.combined_text.split()),
                    "cand_words": len(final_cand.split()),
                    "token_retention": float((metrics or {}).get("token_retention", 0.0)),
                    "word_delta_pct": float((metrics or {}).get("word_delta_pct", 0.0)),
                    "context_lines": job_res.context_line_count,
                    "ws_action": apply_res.ws_action,
                    "model": model_name,
                }
            )
        return job_res

    def _worker_loop(
        self,
        stop_evt: threading.Event,
        wake_evt: threading.Event,
    ) -> None:
        while not stop_evt.is_set():
            try:
                res = self.process_once()
                if res is not None and res.status in ("ready", "unchanged", "rejected"):
                    # Brief yield before checking if another settled block is queued
                    if stop_evt.wait(timeout=0.05):
                        break
                    continue
            except Exception as exc:
                logger.warning("Pass 3C worker iteration failed: %s", exc)
            wait_s = 0.5 if self._deferred_live_llm else self._poll_interval_s
            self._deferred_live_llm = False
            wake_evt.wait(timeout=wait_s)
            wake_evt.clear()
