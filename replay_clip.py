"""Zero-VRAM rolling RAM audio replay ring buffer, atomic WAV+TXT saver, and quote formatter (Issue #4).

Design contracts:
  - Opt-in (`enabled=False` allocates 0 bytes).
  - Pre-allocated circular int16 PCM buffer at 16 kHz mono (~1.83 MB for 60 s, 0 MB VRAM).
  - Steady-state push() for a 10 ms capture block (160 samples) runs in < 0.05 ms with zero heap growth.
  - Cleared cleanly on capture stop and application exit.
  - Pure stdlib + optional numpy (falls back to stdlib array('h') on bare-stdlib CI runners).
"""

from __future__ import annotations

from array import array
from collections import deque
from datetime import datetime
import math
from pathlib import Path
import re
import threading
import time
import wave

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

REPLAY_SAMPLE_RATE = 16_000
MIN_REPLAY_SECONDS = 15
MAX_REPLAY_SECONDS = 120
DEFAULT_REPLAY_SECONDS = 60

PASS3_SLOT_COUNT = 5
PASS3_SLOT_SECONDS = 60
PASS3_MAX_GAP_S = 10.0
PASS3_PAD_GAP_MIN_S = 0.20

_LINE_RE = re.compile(r"^\[(\d{2}:\d{2}:\d{2})\]\s*(?:([^:\n]{1,64}):\s*)?(.*)$")


def clamp_replay_seconds(seconds: int | float) -> int:
    try:
        val = int(round(float(seconds)))
    except (TypeError, ValueError):
        val = DEFAULT_REPLAY_SECONDS
    return max(MIN_REPLAY_SECONDS, min(MAX_REPLAY_SECONDS, val))


class AudioRingBuffer:
    """Thread-safe bounded 16 kHz mono int16 circular audio buffer in RAM."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        seconds: int = DEFAULT_REPLAY_SECONDS,
        sample_rate: int = REPLAY_SAMPLE_RATE,
    ) -> None:
        self._lock = threading.Lock()
        self.sample_rate = max(8000, int(sample_rate))
        self._enabled = False
        self._seconds = clamp_replay_seconds(seconds)
        self._capacity = self._seconds * self.sample_rate
        self._buf = None
        self._write_pos = 0
        self._filled = 0
        self.configure(enabled=enabled, seconds=self._seconds)

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def seconds(self) -> int:
        return self._seconds

    @property
    def capacity_samples(self) -> int:
        return self._capacity

    @property
    def buffered_samples(self) -> int:
        with self._lock:
            return self._filled

    @property
    def buffered_seconds(self) -> float:
        with self._lock:
            return self._filled / float(self.sample_rate)

    @property
    def allocated_bytes(self) -> int:
        with self._lock:
            if self._buf is None:
                return 0
            if np is not None and isinstance(self._buf, np.ndarray):
                return int(self._buf.nbytes)
            return len(self._buf) * 2

    def _alloc_zero_buf(self, capacity: int):
        if np is not None:
            return np.zeros(capacity, dtype=np.int16)
        return array("h", [0]) * capacity

    def _snapshot_ordered_locked(self, max_samples: int | None = None) -> tuple[bytes, int]:
        if self._buf is None or self._filled <= 0:
            return b"", 0
        cap = self._capacity
        take = self._filled if max_samples is None else min(self._filled, max(0, int(max_samples)))
        if take <= 0:
            return b"", 0
        start = (self._write_pos - take) % cap
        if np is not None and isinstance(self._buf, np.ndarray):
            if start + take <= cap:
                chunk = self._buf[start : start + take]
                return chunk.tobytes(), take
            first = self._buf[start:]
            second = self._buf[: take - first.size]
            return first.tobytes() + second.tobytes(), take
        if start + take <= cap:
            return self._buf[start : start + take].tobytes(), take
        first_len = cap - start
        return self._buf[start:].tobytes() + self._buf[: take - first_len].tobytes(), take

    def configure(self, enabled: bool, seconds: int | None = None) -> None:
        want_en = bool(enabled)
        want_s = self._seconds if seconds is None else clamp_replay_seconds(seconds)
        with self._lock:
            if not want_en:
                self._enabled = False
                self._seconds = want_s
                self._capacity = want_s * self.sample_rate
                self._buf = None
                self._write_pos = 0
                self._filled = 0
                return

            new_cap = want_s * self.sample_rate
            if self._buf is not None and new_cap == self._capacity:
                self._enabled = True
                self._seconds = want_s
                return

            # Preserve existing tail audio cleanly when resizing while enabled
            tail_bytes, tail_n = self._snapshot_ordered_locked(max_samples=new_cap)
            new_buf = self._alloc_zero_buf(new_cap)
            if tail_n > 0:
                if np is not None and isinstance(new_buf, np.ndarray):
                    arr = np.frombuffer(tail_bytes, dtype=np.int16)
                    new_buf[:tail_n] = arr
                else:
                    arr_h = array("h")
                    arr_h.frombytes(tail_bytes)
                    new_buf[:tail_n] = arr_h
            self._buf = new_buf
            self._capacity = new_cap
            self._seconds = want_s
            self._write_pos = tail_n % new_cap
            self._filled = tail_n
            self._enabled = True

    def clear(self) -> None:
        with self._lock:
            if self._buf is not None:
                if np is not None and isinstance(self._buf, np.ndarray):
                    self._buf.fill(0)
                else:
                    self._buf = array("h", [0]) * self._capacity
            self._write_pos = 0
            self._filled = 0

    def push(self, pcm_float32) -> None:
        """Append 16 kHz mono float32 [-1.0, 1.0] samples into the circular int16 buffer."""
        if not self._enabled:
            return
        if np is not None and isinstance(pcm_float32, np.ndarray):
            n_in = int(pcm_float32.size)
            if n_in <= 0:
                return
            flat = pcm_float32.reshape(-1)
            with self._lock:
                if not self._enabled or self._buf is None:
                    return
                cap = self._capacity
                if n_in >= cap:
                    flat = flat[-cap:]
                    n_in = cap
                pcm_i16 = np.rint(np.clip(flat, -1.0, 1.0) * 32767.0).astype(np.int16)
                wp = self._write_pos
                first = min(n_in, cap - wp)
                self._buf[wp : wp + first] = pcm_i16[:first]
                rem = n_in - first
                if rem > 0:
                    self._buf[:rem] = pcm_i16[first:]
                self._write_pos = (wp + n_in) % cap
                self._filled = min(cap, self._filled + n_in)
            return

        # Bare-stdlib fallback for CI environments without numpy
        vals = list(pcm_float32)
        n_in = len(vals)
        if n_in <= 0:
            return
        with self._lock:
            if not self._enabled or self._buf is None:
                return
            cap = self._capacity
            if n_in >= cap:
                vals = vals[-cap:]
                n_in = cap
            conv = array(
                "h",
                (int(round(max(-1.0, min(1.0, float(v))) * 32767.0)) for v in vals),
            )
            wp = self._write_pos
            first = min(n_in, cap - wp)
            self._buf[wp : wp + first] = conv[:first]
            rem = n_in - first
            if rem > 0:
                self._buf[:rem] = conv[first:]
            self._write_pos = (wp + n_in) % cap
            self._filled = min(cap, self._filled + n_in)

    def snapshot_pcm16(self, seconds: int | float | None = None) -> tuple[bytes, float]:
        """Return (little_endian_int16_pcm_bytes, actual_duration_seconds) in chronological order."""
        with self._lock:
            if not self._enabled or self._buf is None or self._filled <= 0:
                return b"", 0.0
            max_n = None
            if seconds is not None:
                req_s = max(1.0, min(float(self._seconds), float(seconds)))
                max_n = int(round(req_s * self.sample_rate))
            pcm_bytes, count = self._snapshot_ordered_locked(max_samples=max_n)
            return pcm_bytes, count / float(self.sample_rate)


class _AudioSlot:
    """Single fixed-capacity 60 s int16 mono PCM slot with monotonic time bounds."""

    __slots__ = ("pcm", "filled", "start_mono_t", "end_mono_t")

    def __init__(self, pcm) -> None:
        self.pcm = pcm
        self.filled: int = 0
        self.start_mono_t: float = 0.0
        self.end_mono_t: float = 0.0


class RollingAudioSlotRing:
    """Bounded 5 x 60 s (300 s, ~9.16 MiB RAM, 0 MB VRAM) int16 rolling audio slot ring (#28).

    Contracts:
      - Opt-in (`enabled=False` allocates 0 bytes and push() is an O(1) no-op).
      - Pre-allocates `max_slots` (default 5) x `slot_seconds` (default 60 s) int16 buffers when
        enabled so steady-state push() and slot #6 rollover perform O(1) buffer reuse with zero
        heap allocation jitter on the 10 ms capture loop.
      - Exposes `extract_range(start_t, end_t)` returning float32 [-1.0, 1.0] (or int16) mono 16 kHz
        audio seamlessly stitched across 60 s slot boundaries for Pass 3B and Pass 3A.
    """

    def __init__(
        self,
        *,
        enabled: bool = False,
        max_slots: int = PASS3_SLOT_COUNT,
        slot_seconds: int = PASS3_SLOT_SECONDS,
        sample_rate: int = REPLAY_SAMPLE_RATE,
    ) -> None:
        self._lock = threading.Lock()
        self.sample_rate = max(8000, int(sample_rate))
        self._max_slots = max(1, int(max_slots))
        self._slot_seconds = max(1, int(slot_seconds))
        self._slot_samples = self._slot_seconds * self.sample_rate
        self._slots: deque[_AudioSlot] = deque()
        self._pool: list[_AudioSlot] = []
        self._evicted_slots: int = 0
        self._enabled: bool = False
        self.configure(enabled=enabled)

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def max_slots(self) -> int:
        return self._max_slots

    @property
    def slot_seconds(self) -> int:
        return self._slot_seconds

    @property
    def total_capacity_seconds(self) -> int:
        return self._max_slots * self._slot_seconds

    @property
    def slot_count(self) -> int:
        with self._lock:
            return len(self._slots)

    @property
    def evicted_slots(self) -> int:
        with self._lock:
            return self._evicted_slots

    @property
    def buffered_samples(self) -> int:
        with self._lock:
            return sum(s.filled for s in self._slots)

    @property
    def buffered_seconds(self) -> float:
        with self._lock:
            return sum(s.filled for s in self._slots) / float(self.sample_rate)

    @property
    def allocated_bytes(self) -> int:
        with self._lock:
            total = 0
            for slot in self._slots:
                total += int(slot.pcm.nbytes) if (np is not None and isinstance(slot.pcm, np.ndarray)) else (len(slot.pcm) * 2)
            for slot in self._pool:
                total += int(slot.pcm.nbytes) if (np is not None and isinstance(slot.pcm, np.ndarray)) else (len(slot.pcm) * 2)
            return total

    def _alloc_slot_buf(self):
        if np is not None:
            return np.zeros(self._slot_samples, dtype=np.int16)
        return array("h", [0]) * self._slot_samples

    def configure(self, enabled: bool) -> None:
        want = bool(enabled)
        with self._lock:
            if not want:
                self._enabled = False
                self._slots.clear()
                self._pool.clear()
                self._evicted_slots = 0
                return
            have = len(self._slots) + len(self._pool)
            for _ in range(max(0, self._max_slots - have)):
                self._pool.append(_AudioSlot(self._alloc_slot_buf()))
            self._enabled = True

    def clear(self) -> None:
        with self._lock:
            while self._slots:
                slot = self._slots.popleft()
                slot.filled = 0
                slot.start_mono_t = 0.0
                slot.end_mono_t = 0.0
                self._pool.append(slot)
            self._evicted_slots = 0

    def time_bounds(self) -> tuple[float, float]:
        """Return (earliest_mono_t, latest_mono_t) across buffered slots, or (0.0, 0.0) if empty."""
        with self._lock:
            if not self._slots:
                return 0.0, 0.0
            return float(self._slots[0].start_mono_t), float(self._slots[-1].end_mono_t)

    def slot_summaries(self) -> list[tuple[float, float, int]]:
        """Return [(start_mono_t, end_mono_t, filled_samples), ...] in chronological order."""
        with self._lock:
            return [(s.start_mono_t, s.end_mono_t, s.filled) for s in self._slots]

    def _acquire_slot_locked(self, start_mono_t: float) -> _AudioSlot:
        if self._pool:
            slot = self._pool.pop()
        else:
            slot = self._slots.popleft()
            self._evicted_slots += 1
        slot.filled = 0
        slot.start_mono_t = float(start_mono_t)
        slot.end_mono_t = float(start_mono_t)
        self._slots.append(slot)
        return slot

    def push(self, pcm_float32, mono_t: float | None = None) -> None:
        """Append 16 kHz mono float32 [-1.0, 1.0] samples stamped by end monotonic time `mono_t`."""
        if not self._enabled:
            return
        if np is not None and isinstance(pcm_float32, np.ndarray):
            n_in = int(pcm_float32.size)
            if n_in <= 0:
                return
            flat = pcm_float32.reshape(-1)
            t_end = time.monotonic() if mono_t is None else float(mono_t)
            if not math.isfinite(t_end):
                t_end = time.monotonic()
            max_loop = self._max_slots * self._slot_samples * 4
            if n_in > max_loop:
                flat = flat[-max_loop:]
                n_in = max_loop
            if not np.isfinite(flat).all():
                flat = np.nan_to_num(flat, nan=0.0, posinf=1.0, neginf=-1.0)
            pcm_i16 = np.rint(np.clip(flat, -1.0, 1.0) * 32767.0).astype(np.int16)
        else:
            vals = list(pcm_float32)
            n_in = len(vals)
            if n_in <= 0:
                return
            t_end = time.monotonic() if mono_t is None else float(mono_t)
            if not math.isfinite(t_end):
                t_end = time.monotonic()
            max_loop = self._max_slots * self._slot_samples * 4
            if n_in > max_loop:
                vals = vals[-max_loop:]
                n_in = max_loop
            conv_vals: list[int] = []
            for v in vals:
                fv = float(v)
                if math.isnan(fv):
                    fv = 0.0
                elif fv > 1.0:
                    fv = 1.0
                elif fv < -1.0:
                    fv = -1.0
                conv_vals.append(int(round(fv * 32767.0)))
            pcm_i16 = array("h", conv_vals)

        sr_f = float(self.sample_rate)
        cur_start = t_end - (n_in / sr_f)
        slot_cap = self._slot_samples
        pos = 0
        with self._lock:
            if not self._enabled:
                return
            active = self._slots[-1] if self._slots else None
            if (
                active is not None
                and active.filled > 0
                and cur_start < (active.start_mono_t - 1.5)
                and cur_start < (self._slots[0].start_mono_t - 1.0)
            ):
                # True non-monotonic backwards clock reset: recycle out-of-order slots to preserve sorted bounds
                while self._slots:
                    old_s = self._slots.popleft()
                    old_s.filled = 0
                    old_s.start_mono_t = 0.0
                    old_s.end_mono_t = 0.0
                    self._pool.append(old_s)
                active = None

            if active is not None and active.filled > 0:
                delta = cur_start - active.end_mono_t
                if delta > PASS3_MAX_GAP_S:
                    # True long silence/pause discontinuity (> 10 s): open a fresh slot at cur_start
                    active = self._acquire_slot_locked(cur_start)
                elif delta > PASS3_PAD_GAP_MIN_S:
                    # Brief pause or minor WASAPI drop (<= 10 s): silence-pad in-place inside active 60 s
                    # slots instead of abandoning partially-filled slots, preserving full 5-min retention
                    # and wall-clock timestamp alignment.
                    pad_rem = int(round(delta * sr_f))
                    while pad_rem > 0:
                        if active.filled >= slot_cap:
                            active = self._acquire_slot_locked(active.end_mono_t)
                        pad_take = min(pad_rem, slot_cap - active.filled)
                        if np is not None and isinstance(active.pcm, np.ndarray):
                            active.pcm[active.filled : active.filled + pad_take] = 0
                        else:
                            active.pcm[active.filled : active.filled + pad_take] = array("h", [0]) * pad_take
                        active.filled += pad_take
                        active.end_mono_t = active.start_mono_t + (active.filled / sr_f)
                        pad_rem -= pad_take

            while pos < n_in:
                active = self._slots[-1] if self._slots else None
                if active is None:
                    active = self._acquire_slot_locked(cur_start)
                elif active.filled >= slot_cap:
                    active = self._acquire_slot_locked(active.end_mono_t)
                take = min(n_in - pos, slot_cap - active.filled)
                active.pcm[active.filled : active.filled + take] = pcm_i16[pos : pos + take]
                active.filled += take
                active.end_mono_t = active.start_mono_t + (active.filled / sr_f)
                pos += take
                cur_start = active.end_mono_t

    def extract_range(
        self,
        start_t: float,
        end_t: float,
        *,
        as_float32: bool = True,
    ):
        """Extract contiguous 16 kHz mono audio over [start_t, end_t] across rolling 60 s slots."""
        if np is not None:
            empty = np.zeros(0, dtype=np.float32 if as_float32 else np.int16)
        else:
            empty = array("f" if as_float32 else "h")
        if not self._enabled:
            return empty
        try:
            t0 = float(start_t)
            t1 = float(end_t)
        except (TypeError, ValueError):
            return empty
        if not (math.isfinite(t0) and math.isfinite(t1)) or t1 <= t0:
            return empty

        sr_f = float(self.sample_rate)
        pieces = []
        cursor_t = t0
        # Copy in bounded chunks (~10 s = 320 KB) releasing _lock between chunks so the
        # 10 ms WASAPI writer thread never stalls across a full 5-slot (9.44 MB) copy.
        max_chunk_samples = max(16_000, min(160_000, self._slot_samples))
        max_iters = max(16, self._max_slots * ((self._slot_samples // max_chunk_samples) + 3))
        iters = 0
        while cursor_t < t1 and iters < max_iters:
            iters += 1
            copied = False
            with self._lock:
                if not self._enabled or not self._slots:
                    break
                target_slot = None
                for slot in self._slots:
                    if slot.filled <= 0 or slot.end_mono_t <= cursor_t or slot.start_mono_t >= t1:
                        continue
                    target_slot = slot
                    break
                if target_slot is None:
                    break
                ov0 = cursor_t if cursor_t > target_slot.start_mono_t else target_slot.start_mono_t
                ov1 = t1 if t1 < target_slot.end_mono_t else target_slot.end_mono_t
                if ov1 <= ov0:
                    break
                i0 = max(0, min(target_slot.filled, int(round((ov0 - target_slot.start_mono_t) * sr_f))))
                i1_full = max(i0, min(target_slot.filled, int(round((ov1 - target_slot.start_mono_t) * sr_f))))
                i1 = min(i1_full, i0 + max_chunk_samples)
                if i1 > i0:
                    if np is not None and isinstance(target_slot.pcm, np.ndarray):
                        pieces.append(target_slot.pcm[i0:i1].copy())
                    else:
                        pieces.append(target_slot.pcm[i0:i1])
                    cursor_t = target_slot.start_mono_t + (i1 / sr_f)
                    copied = True
                else:
                    # Sub-sample remainder at slot boundary; ov1 > cursor_t is guaranteed above
                    cursor_t = ov1
            if copied and cursor_t < t1:
                time.sleep(0)

        if not pieces:
            return empty
        if np is not None:
            joined = pieces[0] if len(pieces) == 1 else np.concatenate(pieces)
            if as_float32:
                return joined.astype(np.float32) / 32767.0
            return joined
        joined_h = array("h")
        for p in pieces:
            joined_h.extend(p)
        if as_float32:
            return array("f", (v / 32767.0 for v in joined_h))
        return joined_h


def _pick_unique_clip_stem(clips_dir: Path, now_dt: datetime) -> str:
    base = now_dt.strftime("clip-%Y%m%d-%H%M%S")
    if not (clips_dir / f"{base}.wav").exists() and not (clips_dir / f"{base}.txt").exists():
        return base
    for i in range(1, 100):
        cand = f"{base}-{i}"
        if not (clips_dir / f"{cand}.wav").exists() and not (clips_dir / f"{cand}.txt").exists():
            return cand
    return f"{base}-{int(now_dt.microsecond)}"


def save_replay_clip_files(
    clips_dir: Path,
    pcm_int16_bytes: bytes,
    transcript_lines: list[str],
    *,
    sample_rate: int = REPLAY_SAMPLE_RATE,
    now_dt: datetime | None = None,
) -> dict[str, object]:
    """Atomically save clip-YYYYMMDD-HHMMSS.wav paired with clip-YYYYMMDD-HHMMSS.txt."""
    if not pcm_int16_bytes:
        raise ValueError("No audio samples available to save.")
    clips_dir = Path(clips_dir)
    clips_dir.mkdir(parents=True, exist_ok=True)
    dt = now_dt or datetime.now()
    stem = _pick_unique_clip_stem(clips_dir, dt)

    wav_path = clips_dir / f"{stem}.wav"
    wav_tmp = clips_dir / f"{stem}.wav.tmp"
    try:
        with wave.open(str(wav_tmp), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(sample_rate))
            wf.writeframes(pcm_int16_bytes)
        wav_tmp.replace(wav_path)
    except Exception:
        wav_tmp.unlink(missing_ok=True)
        raise

    clean_lines = [ln.strip() for ln in transcript_lines if ln and ln.strip()]
    txt_path = clips_dir / f"{stem}.txt"
    txt_tmp = clips_dir / f"{stem}.txt.tmp"
    txt_payload = ("\n".join(clean_lines) + "\n") if clean_lines else ""
    try:
        txt_tmp.write_text(txt_payload, encoding="utf-8", newline="\n")
        txt_tmp.replace(txt_path)
    except Exception:
        txt_tmp.unlink(missing_ok=True)
        raise

    duration_s = (len(pcm_int16_bytes) / 2.0) / float(sample_rate)
    return {
        "ok": True,
        "wav_path": str(wav_path),
        "txt_path": str(txt_path),
        "wav_file": f"clips/{wav_path.name}",
        "txt_file": f"clips/{txt_path.name}",
        "duration_s": round(duration_s, 2),
        "transcript_lines": len(clean_lines),
    }


def parse_transcript_line(line: str) -> tuple[str, str, str]:
    """Parse '[HH:MM:SS] Speaker: text' into (timestamp, speaker, body)."""
    s = (line or "").strip()
    m = _LINE_RE.match(s)
    if not m:
        return "", "", s
    return m.group(1) or "", (m.group(2) or "").strip(), (m.group(3) or "").strip()


def format_quote_markdown(line: str) -> str:
    """Format a transcript line into a clean X / Markdown quote snippet (zero em dashes)."""
    ts, speaker, body = parse_transcript_line(line)
    quote_text = (body or line or "").strip()
    if not quote_text:
        return ""
    attribution_parts: list[str] = []
    if speaker:
        attribution_parts.append(speaker)
    if ts:
        attribution_parts.append(f"({ts})")
    if attribution_parts:
        return f'> "{quote_text}"\n> - {" ".join(attribution_parts)}'
    return f'> "{quote_text}"'
