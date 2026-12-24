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
from datetime import datetime
from pathlib import Path
import re
import threading
import wave

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

REPLAY_SAMPLE_RATE = 16_000
MIN_REPLAY_SECONDS = 15
MAX_REPLAY_SECONDS = 120
DEFAULT_REPLAY_SECONDS = 60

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
