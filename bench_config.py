"""Standalone zero-install A/B performance benchmark harness for Parakeet ASR.

Benchmarks config.json, built-in MODEL_PRESETS, and ad-hoc beta config overrides
in strictly isolated sequential subprocesses (one per config variant) so ONNX
Runtime CUDA memory arenas never leak across trials.

Zero edits to existing app files and zero extra packages required:
  - Uses Python stdlib + numpy + soundfile + soxr + onnxruntime-gpu (already in .venv)
  - Polls RTX GPU telemetry via nvidia-smi
  - Computes pure-Python Levenshtein WER/CER and silence hallucination gates
  - Optionally enables ONNX Runtime's built-in Chrome/Perfetto profiler (--profile-ort)
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import datetime as dt
import io
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import soxr

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = ROOT_DIR / "config.json"
DEFAULT_MODEL_DIR = ROOT_DIR / "models" / "parakeet-unified-en-0.6b-streaming-240ms"
DEFAULT_TEST_WAV = DEFAULT_MODEL_DIR / "test_wavs" / "0.wav"
DEFAULT_OUT_DIR = ROOT_DIR / "bench_results"

SAMPLE_RATE = 16000
SIM_LOOPBACK_SR = 48000


# ---------------------------------------------------------------------------
# Pure-Python text normalization & WER / CER (zero external dependencies)
# ---------------------------------------------------------------------------

_PUNCT_RE = re.compile(r"[^\w\s']", re.UNICODE)
_SPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    cleaned = _PUNCT_RE.sub(" ", text.lower())
    return _SPACE_RE.sub(" ", cleaned).strip()


def _levenshtein(seq_a: list[str], seq_b: list[str]) -> int:
    if seq_a == seq_b:
        return 0
    if not seq_a:
        return len(seq_b)
    if not seq_b:
        return len(seq_a)
    if len(seq_a) < len(seq_b):
        seq_a, seq_b = seq_b, seq_a
    prev = list(range(len(seq_b) + 1))
    for i, item_a in enumerate(seq_a, start=1):
        curr = [i]
        for j, item_b in enumerate(seq_b, start=1):
            cost = 0 if item_a == item_b else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_wer_cer(reference: str, hypothesis: str) -> dict[str, float | int]:
    ref_norm = normalize_text(reference)
    hyp_norm = normalize_text(hypothesis)
    ref_words = ref_norm.split() if ref_norm else []
    hyp_words = hyp_norm.split() if hyp_norm else []
    word_dist = _levenshtein(ref_words, hyp_words)
    if not ref_words:
        wer = 0.0 if not hyp_words else float(len(hyp_words))
    else:
        wer = word_dist / float(len(ref_words))

    ref_chars = list(ref_norm)
    hyp_chars = list(hyp_norm)
    char_dist = _levenshtein(ref_chars, hyp_chars)
    if not ref_chars:
        cer = 0.0 if not hyp_chars else float(len(hyp_chars))
    else:
        cer = char_dist / float(len(ref_chars))

    return {
        "wer": round(wer, 4),
        "cer": round(cer, 4),
        "word_edits": word_dist,
        "ref_words": len(ref_words),
        "hyp_words": len(hyp_words),
    }


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    k = (len(ordered) - 1) * (pct / 100.0)
    lo = int(k)
    hi = min(lo + 1, len(ordered) - 1)
    frac = k - lo
    return ordered[lo] + (ordered[hi] - ordered[lo]) * frac


def summarize_ms(values: list[float]) -> dict[str, float | int]:
    if not values:
        return {"count": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    return {
        "count": len(values),
        "mean": round(statistics.fmean(values), 3),
        "p50": round(percentile(values, 50.0), 3),
        "p95": round(percentile(values, 95.0), 3),
        "p99": round(percentile(values, 99.0), 3),
        "max": round(max(values), 3),
    }


# ---------------------------------------------------------------------------
# Pre-flight live process detection & nvidia-smi telemetry sampler
# ---------------------------------------------------------------------------

def detect_live_overlay_processes() -> tuple[list[dict[str, Any]], str]:
    """Detect active parakeet-asr GPU processes on Windows. Returns (procs, warning)."""
    if os.name != "nt":
        return [], ""
    ps_cmd = (
        "Get-CimInstance Win32_Process -Filter \"Name LIKE 'python%.exe'\" | "
        "Where-Object { $_.CommandLine -match 'overlay_app\\.py|transcribe_stream\\.py|bench_config\\.py' } | "
        "Select-Object ProcessId, Name, CommandLine | ConvertTo-Json -Compress"
    )
    try:
        proc = subprocess.run(
            ["powershell.exe", "-NoProfile", "-Command", ps_cmd],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
        if proc.returncode != 0:
            err = (proc.stderr or "").strip()[:200]
            return [], f"Pre-flight CIM query exited {proc.returncode}: {err}"
        raw = proc.stdout.strip()
        if not raw:
            return [], ""
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            parsed = [parsed]
        ignore_pids = {os.getpid(), os.getppid()}
        procs = [
            {
                "pid": int(p.get("ProcessId", 0)),
                "name": str(p.get("Name", "")),
                "cmdline": str(p.get("CommandLine", "")),
            }
            for p in parsed
            if int(p.get("ProcessId", 0)) not in ignore_pids
        ]
        return procs, ""
    except Exception as exc:
        return [], f"Pre-flight process check failed ({type(exc).__name__}: {exc})"


def query_gpu_snapshot() -> dict[str, Any]:
    """Take one instant GPU reading via nvidia-smi."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in next(csv.reader(io.StringIO(line)))]
        return {
            "gpu_name": parts[0],
            "vram_used_mib": float(parts[1]),
            "vram_total_mib": float(parts[2]),
            "gpu_util_pct": float(parts[3]),
            "power_w": float(parts[4]) if parts[4] not in ("N/A", "[N/A]", "") else 0.0,
        }
    except Exception as exc:
        return {"error": str(exc)}


class NvidiaSmiSampler:
    """Background nvidia-smi poller (100 ms cadence) with clean teardown."""

    def __init__(self, interval_ms: int = 100) -> None:
        self.interval_ms = max(50, int(interval_ms))
        self._proc: subprocess.Popen[str] | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.vram_samples: list[float] = []
        self.util_samples: list[float] = []
        self.power_samples: list[float] = []

    def start(self) -> None:
        cmd = [
            "nvidia-smi",
            "-i",
            "0",
            "--query-gpu=memory.used,utilization.gpu,power.draw",
            "--format=csv,noheader,nounits",
            "-lms",
            str(self.interval_ms),
        ]
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
            )
        except Exception:
            self._proc = None
            return
        self._thread = threading.Thread(target=self._read_loop, daemon=True, name="gpu-sampler")
        self._thread.start()

    def _read_loop(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for line in self._proc.stdout:
            if self._stop.is_set():
                break
            stripped = line.strip()
            if not stripped:
                continue
            try:
                parts = [p.strip() for p in stripped.split(",")]
                if len(parts) >= 3:
                    self.vram_samples.append(float(parts[0]))
                    self.util_samples.append(float(parts[1]))
                    if parts[2] not in ("N/A", "[N/A]", ""):
                        self.power_samples.append(float(parts[2]))
            except ValueError:
                continue

    def stop(self) -> dict[str, float | int]:
        self._stop.set()
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=3.0)
            except Exception:
                try:
                    self._proc.kill()
                    self._proc.wait(timeout=2.0)
                except Exception:
                    pass
            self._proc = None
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        return {
            "samples": len(self.vram_samples),
            "peak_vram_mib": round(max(self.vram_samples), 1) if self.vram_samples else 0.0,
            "avg_vram_mib": round(statistics.fmean(self.vram_samples), 1) if self.vram_samples else 0.0,
            "peak_gpu_util_pct": round(max(self.util_samples), 1) if self.util_samples else 0.0,
            "avg_gpu_util_pct": round(statistics.fmean(self.util_samples), 1) if self.util_samples else 0.0,
            "peak_power_w": round(max(self.power_samples), 1) if self.power_samples else 0.0,
            "avg_power_w": round(statistics.fmean(self.power_samples), 1) if self.power_samples else 0.0,
        }


# ---------------------------------------------------------------------------
# Audio helpers (48 kHz loopback simulation + multi-utterance builder)
# ---------------------------------------------------------------------------

def load_mono_audio(wav_path: Path) -> tuple[np.ndarray, int]:
    samples, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    mono = samples.mean(axis=1).astype(np.float32, copy=False)
    return mono, int(sr)


def prepare_playback_audio(mono: np.ndarray, sr: int, simulate_48k: bool) -> tuple[np.ndarray, int]:
    if simulate_48k:
        if sr != SIM_LOOPBACK_SR:
            audio = soxr.resample(mono, sr, SIM_LOOPBACK_SR).astype(np.float32, copy=False)
        else:
            audio = mono
        return audio, SIM_LOOPBACK_SR
    if sr != SAMPLE_RATE:
        audio = soxr.resample(mono, sr, SAMPLE_RATE).astype(np.float32, copy=False)
    else:
        audio = mono
    return audio, SAMPLE_RATE


def build_multi_utterance_audio(mono: np.ndarray, sr: int, repeats: int, pause_s: float = 1.2) -> np.ndarray:
    repeats = max(1, int(repeats))
    if repeats == 1:
        return mono
    gap = np.zeros(int(sr * pause_s), dtype=np.float32)
    parts: list[np.ndarray] = []
    for i in range(repeats):
        parts.append(mono)
        if i + 1 < repeats:
            parts.append(gap)
    return np.concatenate(parts)


# ---------------------------------------------------------------------------
# Worker: executes ONE isolated config variant inside its own subprocess
# ---------------------------------------------------------------------------

def _enable_ort_profiling_patch(profile_dir: Path) -> list[Any]:
    """Monkey-patch ort.InferenceSession inside the worker process to collect ORT traces."""
    import onnxruntime as ort

    profile_dir.mkdir(parents=True, exist_ok=True)
    created_sessions: list[Any] = []
    orig_session_cls = ort.InferenceSession

    class ProfilingInferenceSession(orig_session_cls):  # type: ignore[misc, valid-type]
        def __init__(self, path_or_bytes: Any, sess_options: Any = None, *args: Any, **kwargs: Any) -> None:
            opts = sess_options if sess_options is not None else ort.SessionOptions()
            opts.enable_profiling = True
            stem = Path(str(path_or_bytes)).stem if isinstance(path_or_bytes, (str, Path)) else "session"
            opts.profile_file_prefix = str(profile_dir / f"ort_{stem}")
            super().__init__(path_or_bytes, sess_options=opts, *args, **kwargs)
            created_sessions.append(self)

    ort.InferenceSession = ProfilingInferenceSession  # type: ignore[misc]
    return created_sessions


def _run_worker(spec_path: Path) -> int:
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    variant_name: str = spec["variant_name"]
    cfg_dict: dict[str, Any] = spec["config"]
    audio_items: list[dict[str, Any]] = spec["audio_items"]
    modes: str = spec["modes"]
    trials: int = int(spec["trials"])
    simulate_48k: bool = bool(spec["simulate_48k"])
    multi_repeats: int = int(spec["multi_utterance_repeats"])
    profile_ort: bool = bool(spec["profile_ort"])
    profile_dir = Path(spec["profile_dir"]) if spec.get("profile_dir") else None
    result_path = Path(spec["result_path"])

    from engine import ParakeetUnifiedEngine
    from gui_config import OverlayConfig
    from refiner import DEFAULT_REFINER_DIR, TranscriptRefiner
    from speaker_id import SpeakerDiarizer

    valid_fields = {f.name for f in dataclasses.fields(OverlayConfig)}
    cfg = OverlayConfig(**{k: v for k, v in cfg_dict.items() if k in valid_fields})

    baseline_gpu = query_gpu_snapshot()
    sampler = NvidiaSmiSampler(interval_ms=100)
    sampler.start()

    profiled_sessions: list[Any] = []
    if profile_ort and profile_dir is not None:
        profiled_sessions = _enable_ort_profiling_patch(profile_dir)

    engine = ParakeetUnifiedEngine(
        DEFAULT_MODEL_DIR,
        provider=cfg.provider,
        right_frames=cfg.right_frames,
        min_chunks=cfg.step_chunks,
        use_agc=cfg.use_agc,
    )
    diarizer = SpeakerDiarizer(
        threshold=cfg.speaker_threshold,
        max_speakers=cfg.speaker_max_count,
        model_choice=cfg.speaker_model,
        provider=cfg.provider,
        use_vad=cfg.speaker_use_vad,
    )

    refined_events: list[tuple[int, str, float]] = []
    refined_lock = threading.Lock()
    refiner_latencies_ms: list[float] = []
    refiner_finished = 0
    refiner_errors = 0
    refiner_drops = 0

    def on_refined(entry_idx: int, text: str) -> None:
        with refined_lock:
            refined_events.append((entry_idx, text, time.perf_counter()))

    refiner = TranscriptRefiner(
        DEFAULT_REFINER_DIR,
        provider=cfg.provider,
        model_kind=cfg.refiner_model,
        precision=cfg.refiner_precision,
        on_refined=on_refined,
    )
    refiner_active = bool(cfg.refiner_enabled and refiner.is_available())

    try:
        # 1) Cold-start load breakdown
        enc_load_s = engine.load()
        sp_load_s = diarizer.load() if cfg.speaker_id_enabled else 0.0
        ref_load_s = refiner.load() if refiner_active else 0.0
        total_load_s = enc_load_s + sp_load_s + ref_load_s

        # Wrap engine._run_step and engine.enc.run for exact per-step timing
        step_total_ms: list[float] = []
        step_encoder_ms: list[float] = []
        step_decode_ms: list[float] = []
        recording_steps = False

        orig_enc_run = engine.enc.run
        orig_run_step = engine._run_step
        last_enc_ms = 0.0

        def timed_enc_run(*args: Any, **kwargs: Any) -> Any:
            nonlocal last_enc_ms
            t_e0 = time.perf_counter()
            out = orig_enc_run(*args, **kwargs)
            last_enc_ms = (time.perf_counter() - t_e0) * 1000.0
            return out

        def timed_run_step(*args: Any, **kwargs: Any) -> Any:
            nonlocal last_enc_ms
            last_enc_ms = 0.0
            t_s0 = time.perf_counter()
            out = orig_run_step(*args, **kwargs)
            tot_ms = (time.perf_counter() - t_s0) * 1000.0
            if recording_steps:
                step_total_ms.append(tot_ms)
                step_encoder_ms.append(last_enc_ms)
                step_decode_ms.append(max(0.0, tot_ms - last_enc_ms))
            return out

        engine.enc.run = timed_enc_run  # type: ignore[method-assign]
        engine._run_step = timed_run_step  # type: ignore[method-assign]

        # Wrap refiner.refine_audio to capture async refiner execution latencies & completions
        orig_refine_audio = refiner.refine_audio

        def timed_refine_audio(pcm_16k: np.ndarray) -> str:
            nonlocal refiner_finished, refiner_errors
            t_r0 = time.perf_counter()
            try:
                out = orig_refine_audio(pcm_16k)
                dt_ms = (time.perf_counter() - t_r0) * 1000.0
                with refined_lock:
                    refiner_latencies_ms.append(dt_ms)
                return out
            except Exception:
                with refined_lock:
                    refiner_errors += 1
                raise
            finally:
                with refined_lock:
                    refiner_finished += 1

        refiner.refine_audio = timed_refine_audio  # type: ignore[method-assign]

        # Extra 1-pass warmup on 1s silence to stabilize allocators
        engine.reset()
        engine.feed(np.zeros(SAMPLE_RATE, dtype=np.float32), sample_rate=SAMPLE_RATE)
        engine.flush()
        engine.reset()

        # Helper to run one stream pass (burst or realtime)
        def run_stream_pass(
            raw_audio: np.ndarray,
            sr: int,
            realtime_paced: bool,
            trigger_refiner: bool,
        ) -> dict[str, Any]:
            nonlocal recording_steps, refiner_drops, refiner_finished, refiner_errors
            engine.reset()
            if cfg.speaker_id_enabled:
                diarizer.reset(keep_saved=False)
            with refined_lock:
                refined_events.clear()
                refiner_latencies_ms.clear()
                refiner_finished = 0
                refiner_errors = 0
            refiner_drops = 0

            step_total_ms.clear()
            step_encoder_ms.clear()
            step_decode_ms.clear()
            block_feed_ms: list[float] = []

            block_ms = max(5, int(cfg.capture_block_ms))
            block_samples = max(1, int(round(sr * (block_ms / 1000.0))))
            resampler = soxr.ResampleStream(sr, SAMPLE_RATE, 1, dtype="float32") if sr != SAMPLE_RATE else None

            utterance_chunks: list[np.ndarray] = []
            utterance_samples = 0
            has_speech_in_utt = False
            quiet_run_s = 0.0
            utterance_idx = 0
            pass1_words: list[str] = []
            submitted_refs = 0
            speakers_seen: set[str] = set()
            use_async_refiner = refiner_active and trigger_refiner

            recording_steps = True
            t_wall0 = time.perf_counter()
            t_sim = 0.0
            stream_start = time.perf_counter()

            for pos in range(0, raw_audio.size, block_samples):
                chunk = raw_audio[pos : pos + block_samples]
                t_b0 = time.perf_counter()

                if resampler is not None:
                    pcm_16k = resampler.resample_chunk(chunk).astype(np.float32, copy=False)
                else:
                    pcm_16k = chunk.astype(np.float32, copy=False)

                if pcm_16k.size > 0:
                    if use_async_refiner:
                        rms = float(np.sqrt(np.mean(pcm_16k * pcm_16k)))
                        if rms >= 0.005:
                            has_speech_in_utt = True
                            quiet_run_s = 0.0
                            utterance_chunks.append(pcm_16k)
                            utterance_samples += pcm_16k.size
                        else:
                            if has_speech_in_utt:
                                quiet_run_s += pcm_16k.size / float(SAMPLE_RATE)
                                utterance_chunks.append(pcm_16k)
                                utterance_samples += pcm_16k.size
                                # Submit cleanly on a >= 0.7s pause without slicing the next phrase
                                if quiet_run_s >= 0.7 and utterance_samples >= SAMPLE_RATE:
                                    utt_audio = np.concatenate(utterance_chunks)
                                    utterance_chunks.clear()
                                    utterance_samples = 0
                                    has_speech_in_utt = False
                                    quiet_run_s = 0.0
                                    ok = refiner.submit(utterance_idx, utt_audio)
                                    utterance_idx += 1
                                    if ok:
                                        submitted_refs += 1
                                    else:
                                        refiner_drops += 1
                    if cfg.speaker_id_enabled:
                        now_ts = time.monotonic() if realtime_paced else t_sim
                        sp = diarizer.feed_audio(pcm_16k, now_ts)
                        if sp:
                            speakers_seen.add(sp)
                    res = engine.feed(pcm_16k, sample_rate=SAMPLE_RATE)
                    if res.committed:
                        pass1_words.extend(res.committed)

                block_feed_ms.append((time.perf_counter() - t_b0) * 1000.0)
                t_sim += chunk.size / float(sr)

                if realtime_paced:
                    target_wall = stream_start + t_sim
                    sleep_s = target_wall - time.perf_counter()
                    if sleep_s > 0.0005:
                        time.sleep(sleep_s)

            flushed = engine.flush()
            if flushed.committed:
                pass1_words.extend(flushed.committed)
            recording_steps = False

            decode_wall_s = time.perf_counter() - t_wall0

            # Submit final utterance to refiner & wait for all submitted jobs to finish
            if use_async_refiner and has_speech_in_utt and utterance_samples >= SAMPLE_RATE:
                utt_audio = np.concatenate(utterance_chunks)
                utterance_chunks.clear()
                utterance_samples = 0
                ok = refiner.submit(utterance_idx, utt_audio)
                utterance_idx += 1
                if ok:
                    submitted_refs += 1
                else:
                    refiner_drops += 1

            refiner_drain_timed_out = False
            if use_async_refiner and submitted_refs > 0:
                deadline = time.perf_counter() + 30.0
                while time.perf_counter() < deadline:
                    with refined_lock:
                        finished_count = refiner_finished
                    if finished_count >= submitted_refs:
                        break
                    time.sleep(0.01)
                else:
                    refiner_drain_timed_out = True

            with refined_lock:
                sorted_refs = sorted(refined_events, key=lambda x: x[0])
                pass2_text = " ".join(txt for _, txt, _ in sorted_refs).strip()
                ref_lats = list(refiner_latencies_ms)
                finished_count = refiner_finished
                err_count = refiner_errors

            audio_dur_s = raw_audio.size / float(sr)
            pass1_text = " ".join(pass1_words).strip()
            budget_ms = float(cfg.step_chunks * 80.0)
            overruns = sum(1 for ms in step_total_ms if ms > budget_ms)

            return {
                "audio_duration_s": round(audio_dur_s, 3),
                "wall_time_s": round(decode_wall_s, 4),
                "rtf": round(decode_wall_s / audio_dur_s, 4) if audio_dur_s > 0 else 0.0,
                "rtfx": round(audio_dur_s / decode_wall_s, 2) if decode_wall_s > 0 else 0.0,
                "step_budget_ms": budget_ms,
                "step_overruns": overruns,
                "step_overrun_pct": round((100.0 * overruns / len(step_total_ms)), 2) if step_total_ms else 0.0,
                "step_total_ms": summarize_ms(step_total_ms),
                "step_encoder_ms": summarize_ms(step_encoder_ms),
                "step_decode_ms": summarize_ms(step_decode_ms),
                "block_feed_ms": summarize_ms(block_feed_ms),
                "refiner_submitted": submitted_refs,
                "refiner_completed": finished_count,
                "refiner_nonempty": len(sorted_refs),
                "refiner_errors": err_count,
                "refiner_drops": refiner_drops,
                "refiner_drain_timed_out": refiner_drain_timed_out,
                "refiner_ms": summarize_ms(ref_lats),
                "speakers_detected": sorted(speakers_seen),
                "pass1_text": pass1_text,
                "pass2_text": pass2_text,
            }

        # 2) Silence hallucination gate (5s pure zeros)
        silence_pcm = np.zeros(SAMPLE_RATE * 5, dtype=np.float32)
        silence_res = run_stream_pass(silence_pcm, SAMPLE_RATE, realtime_paced=False, trigger_refiner=False)
        silence_words = len(normalize_text(silence_res["pass1_text"]).split()) if silence_res["pass1_text"] else 0

        # 3) Burst mode across all provided audio items (N trials, take median RTFx + last transcript)
        burst_results: list[dict[str, Any]] = []
        if modes in ("both", "burst"):
            for item in audio_items:
                mono, orig_sr = load_mono_audio(Path(item["wav"]))
                pb_audio, pb_sr = prepare_playback_audio(mono, orig_sr, simulate_48k)
                trial_runs = [
                    run_stream_pass(pb_audio, pb_sr, realtime_paced=False, trigger_refiner=False)
                    for _ in range(max(1, trials))
                ]
                # Also run synchronous Pass 2 refiner once on the clean 16 kHz clip for exact Pass 1 vs Pass 2 diff
                pass2_sync_text = ""
                pass2_sync_ms = 0.0
                if refiner_active:
                    mono_16k = (
                        soxr.resample(mono, orig_sr, SAMPLE_RATE).astype(np.float32, copy=False)
                        if orig_sr != SAMPLE_RATE
                        else mono
                    )
                    t_r0 = time.perf_counter()
                    pass2_sync_text = orig_refine_audio(mono_16k)
                    pass2_sync_ms = round((time.perf_counter() - t_r0) * 1000.0, 2)

                rtfx_vals = [r["rtfx"] for r in trial_runs]
                med_val = statistics.median(rtfx_vals)
                med_idx = min(range(len(rtfx_vals)), key=lambda i: abs(rtfx_vals[i] - med_val))
                chosen = dict(trial_runs[med_idx])
                chosen["name"] = item["name"]
                chosen["trials"] = len(trial_runs)
                chosen["trial_rtfx_values"] = rtfx_vals
                chosen["median_rtfx"] = round(med_val, 2)
                chosen["pass2_sync_ms"] = pass2_sync_ms
                chosen["pass2_text"] = pass2_sync_text

                ref_text = item.get("reference", "")
                if ref_text:
                    chosen["pass1_vs_ref"] = compute_wer_cer(ref_text, chosen["pass1_text"])
                    if pass2_sync_text:
                        chosen["pass2_vs_ref"] = compute_wer_cer(ref_text, pass2_sync_text)
                if pass2_sync_text:
                    chosen["pass1_vs_pass2"] = compute_wer_cer(pass2_sync_text, chosen["pass1_text"])
                burst_results.append(chosen)

        # 4) Real-time 3-stage contention mode on primary clip (repeated with pauses so refiner fires mid-stream)
        realtime_result: dict[str, Any] | None = None
        if modes in ("both", "realtime") and audio_items:
            primary_mono, primary_sr = load_mono_audio(Path(audio_items[0]["wav"]))
            multi_mono = build_multi_utterance_audio(primary_mono, primary_sr, repeats=multi_repeats, pause_s=1.2)
            rt_audio, rt_sr = prepare_playback_audio(multi_mono, primary_sr, simulate_48k)
            realtime_result = run_stream_pass(rt_audio, rt_sr, realtime_paced=True, trigger_refiner=True)
            realtime_result["repeats"] = multi_repeats

        ort_profile_files: list[str] = []
        for sess in profiled_sessions:
            try:
                pfile = sess.end_profiling()
                if pfile:
                    ort_profile_files.append(str(pfile))
            except Exception:
                pass

        gpu_stats = sampler.stop()
        base_vram = float(baseline_gpu.get("vram_used_mib", 0.0)) if isinstance(baseline_gpu, dict) else 0.0
        peak_vram = float(gpu_stats.get("peak_vram_mib", 0.0))

        payload = {
            "variant_name": variant_name,
            "status": "ok",
            "config_summary": {
                "model_preset": cfg.model_preset,
                "provider": cfg.provider,
                "step_chunks": cfg.step_chunks,
                "right_frames": cfg.right_frames,
                "capture_block_ms": cfg.capture_block_ms,
                "use_agc": cfg.use_agc,
                "speaker_id_enabled": cfg.speaker_id_enabled,
                "speaker_model": cfg.speaker_model,
                "speaker_use_vad": cfg.speaker_use_vad,
                "speaker_threshold": cfg.speaker_threshold,
                "refiner_enabled": cfg.refiner_enabled,
                "refiner_model": cfg.refiner_model,
                "refiner_precision": cfg.refiner_precision,
                "overlay_polish_enabled": cfg.overlay_polish_enabled,
            },
            "active_runtime": {
                "encoder_ep": engine.active_provider,
                "speaker_ep": diarizer.active_provider if cfg.speaker_id_enabled else "disabled",
                "speaker_model": diarizer.active_model_name if cfg.speaker_id_enabled else "disabled",
                "refiner_ep": refiner.active_provider if refiner_active else ("unavailable" if cfg.refiner_enabled else "disabled"),
                "refiner_model": refiner.active_model if refiner_active else ("unavailable" if cfg.refiner_enabled else "disabled"),
                "refiner_precision": refiner.active_precision if refiner_active else ("unavailable" if cfg.refiner_enabled else "disabled"),
            },
            "load_times_s": {
                "encoder": round(enc_load_s, 3),
                "speaker": round(sp_load_s, 3),
                "refiner": round(ref_load_s, 3),
                "total": round(total_load_s, 3),
            },
            "gpu_telemetry": {
                "gpu_name": baseline_gpu.get("gpu_name", "unknown"),
                "baseline_vram_mib": round(base_vram, 1),
                "peak_vram_mib": round(peak_vram, 1),
                "vram_delta_mib": round(max(0.0, peak_vram - base_vram), 1),
                "vram_total_mib": baseline_gpu.get("vram_total_mib", 0.0),
                **gpu_stats,
            },
            "silence_gate": {
                "duration_s": 5.0,
                "words_emitted": silence_words,
                "text": silence_res["pass1_text"],
                "passed": silence_words == 0,
            },
            "burst_results": burst_results,
            "realtime_contention": realtime_result,
            "ort_profile_files": ort_profile_files,
        }
        result_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return 0
    except Exception as exc:
        gpu_stats = sampler.stop()
        err_payload = {
            "variant_name": variant_name,
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "gpu_telemetry": gpu_stats,
        }
        result_path.write_text(json.dumps(err_payload, indent=2) + "\n", encoding="utf-8")
        return 1
    finally:
        try:
            refiner.unload()
        except Exception:
            pass
        try:
            diarizer.unload()
        except Exception:
            pass
        try:
            engine.unload()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Orchestrator: builds variant matrix, spawns isolated workers, writes report
# ---------------------------------------------------------------------------

def parse_override_value(raw_val: str, current_val: Any) -> Any:
    if isinstance(current_val, bool):
        low = raw_val.strip().lower()
        if low in ("1", "true", "yes", "on"):
            return True
        if low in ("0", "false", "no", "off"):
            return False
        raise ValueError(f"Expected boolean for value '{raw_val}'")
    if isinstance(current_val, int):
        return int(raw_val)
    if isinstance(current_val, float):
        return float(raw_val)
    return raw_val


def render_markdown_report(summary: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append(f"# Parakeet ASR Config Benchmark Report ({summary['run_id']})")
    lines.append("")
    lines.append(f"- **Timestamp**: {summary['timestamp']}")
    lines.append(f"- **Modes**: `{summary['modes']}` | **Trials (burst)**: `{summary['trials']}` | **48 kHz loopback sim**: `{summary['simulate_48k']}`")
    lines.append(f"- **Live tray app detected**: `{summary['live_app_detected']}`" + (
        " *(WARNING: live CUDA sessions active; VRAM/p99 include shared GPU load)*"
        if summary["live_app_detected"]
        else " (clean isolated GPU)"
    ))
    lines.append("")
    lines.append("## Variant Comparison")
    lines.append("")
    lines.append(
        "| Variant | Load (s) | Burst RTFx | RT Step p50 / p95 / p99 / max (ms) | Overruns | Enc / Dec p95 (ms) | Refiner p95 (ms) | VRAM Peak (+Delta MiB) | Peak GPU % | Silence Gate |"
    )
    lines.append(
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |"
    )

    for res in summary["variants"]:
        name = res["variant_name"]
        if res.get("status") != "ok":
            lines.append(f"| {name} | ERR | - | {res.get('error', 'failed')} | - | - | - | - | - | FAIL |")
            continue

        load_s = res["load_times_s"]["total"]
        burst_rtfx = (
            statistics.fmean(b["median_rtfx"] for b in res["burst_results"])
            if res["burst_results"]
            else 0.0
        )
        rt = res.get("realtime_contention")
        if rt:
            st = rt["step_total_ms"]
            enc = rt["step_encoder_ms"]
            dec = rt["step_decode_ms"]
            step_str = f"{st['p50']:.1f} / {st['p95']:.1f} / {st['p99']:.1f} / {st['max']:.1f} (<= {rt['step_budget_ms']:.0f})"
            overrun_str = f"{rt['step_overruns']} ({rt['step_overrun_pct']:.1f}%)"
            enc_dec_str = f"{enc['p95']:.1f} / {dec['p95']:.1f}"
            if rt["refiner_submitted"]:
                ref_str = f"{rt['refiner_ms']['p95']:.1f} ({rt['refiner_completed']}/{rt['refiner_submitted']}, non-empty {rt['refiner_nonempty']})"
            else:
                ref_str = "off"
        else:
            step_str = "-"
            overrun_str = "-"
            enc_dec_str = "-"
            ref_str = f"{res['burst_results'][0]['pass2_sync_ms']:.1f} (sync)" if (res["burst_results"] and res["burst_results"][0]["pass2_sync_ms"]) else "off"

        gpu = res["gpu_telemetry"]
        vram_str = f"{gpu['peak_vram_mib']:.0f} (+{gpu['vram_delta_mib']:.0f})"
        gpu_pct = f"{gpu['peak_gpu_util_pct']:.0f}%"
        sil = "PASS (0)" if res["silence_gate"]["passed"] else f"FAIL ({res['silence_gate']['words_emitted']})"

        lines.append(
            f"| {name} | {load_s:.2f} | {burst_rtfx:.1f}x | {step_str} | {overrun_str} | {enc_dec_str} | {ref_str} | {vram_str} | {gpu_pct} | {sil} |"
        )

    lines.append("")
    lines.append("## Transcripts & Pass 1 vs. Pass 2 Deltas")
    lines.append("")
    for res in summary["variants"]:
        if res.get("status") != "ok":
            continue
        lines.append(f"### {res['variant_name']}")
        rt_info = res["active_runtime"]
        lines.append(
            f"- **Runtime**: Encoder=`{rt_info['encoder_ep']}`, Speaker=`{rt_info['speaker_model']}` (`{rt_info['speaker_ep']}`), "
            f"Refiner=`{rt_info['refiner_model']}/{rt_info['refiner_precision']}` (`{rt_info['refiner_ep']}`)"
        )
        for item in res["burst_results"]:
            lines.append(f"- **Clip `{item['name']}` ({item['audio_duration_s']}s)**:")
            lines.append(f"  - Pass 1: `{item['pass1_text']}`")
            if item.get("pass2_text"):
                lines.append(f"  - Pass 2 ({item['pass2_sync_ms']} ms): `{item['pass2_text']}`")
            if item.get("pass1_vs_pass2"):
                d = item["pass1_vs_pass2"]
                lines.append(f"  - Pass 1 vs. Pass 2 edit delta: WER={d['wer']:.4f}, CER={d['cer']:.4f} ({d['word_edits']} word edits)")
            if item.get("pass1_vs_ref"):
                d1 = item["pass1_vs_ref"]
                lines.append(f"  - Pass 1 vs. Reference: WER={d1['wer']:.4f}, CER={d1['cer']:.4f}")
            if item.get("pass2_vs_ref"):
                d2 = item["pass2_vs_ref"]
                lines.append(f"  - Pass 2 vs. Reference: WER={d2['wer']:.4f}, CER={d2['cer']:.4f}")
        if res.get("ort_profile_files"):
            lines.append(f"- **ONNX Runtime profiles**: {', '.join(res['ort_profile_files'])}")
        lines.append("")

    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Standalone A/B performance benchmark for Parakeet ASR config.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Base config.json path")
    parser.add_argument("--presets", type=str, default="", help="'all' or comma-separated MODEL_PRESETS names")
    parser.add_argument("--override", action="append", default=[], help="Beta config override key=value (repeatable)")
    parser.add_argument("--only-override", action="store_true", help="Run only the overridden beta config (skip baseline)")
    parser.add_argument("--skip-active", action="store_true", help="Skip the active config.json row (useful with --presets all)")
    parser.add_argument("--wav", action="append", default=[], help="Custom WAV path to benchmark (repeatable)")
    parser.add_argument("--manifest", type=Path, default=None, help="JSON list of {name, wav, reference}")
    parser.add_argument("--modes", choices=("both", "burst", "realtime"), default="both")
    parser.add_argument("--trials", type=int, default=3, help="Number of burst trials per clip (default: 3)")
    parser.add_argument("--no-48k-sim", action="store_true", help="Feed 16 kHz directly without 48 kHz soxr loopback sim")
    parser.add_argument("--multi-utterance-repeats", type=int, default=3, help="Repeats with 1.2s pause in realtime mode")
    parser.add_argument("--profile-ort", action="store_true", help="Enable ONNX Runtime Chrome/Perfetto profiler")
    parser.add_argument("--allow-live-app", action="store_true", help="Proceed even if live overlay_app.py is running")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--worker-spec", type=Path, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker_spec is not None:
        return _run_worker(args.worker_spec)

    from gui_config import MODEL_PRESETS, apply_model_preset, load_config

    live_procs, preflight_warning = detect_live_overlay_processes()
    if preflight_warning:
        print(f"WARNING: {preflight_warning}", file=sys.stderr)
    if live_procs and not args.allow_live_app:
        pids = ", ".join(str(p["pid"]) for p in live_procs)
        print(
            f"ERROR: Live parakeet-asr overlay process detected (PID: {pids}).\n"
            "Pause or close the system-tray app first for clean isolated GPU benchmarks,\n"
            "or re-run with --allow-live-app to benchmark on the shared GPU anyway.",
            file=sys.stderr,
        )
        return 2

    # Build audio items
    audio_items: list[dict[str, Any]] = []
    if args.manifest is not None:
        raw_manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        for idx, entry in enumerate(raw_manifest):
            wav_p = Path(entry["wav"])
            if not wav_p.is_file():
                raise FileNotFoundError(f"Manifest WAV not found: {wav_p}")
            audio_items.append({
                "name": entry.get("name", wav_p.stem),
                "wav": str(wav_p.resolve()),
                "reference": entry.get("reference", ""),
            })
    elif args.wav:
        for w in args.wav:
            wav_p = Path(w)
            if not wav_p.is_file():
                raise FileNotFoundError(f"WAV file not found: {wav_p}")
            audio_items.append({"name": wav_p.stem, "wav": str(wav_p.resolve()), "reference": ""})
    else:
        if not DEFAULT_TEST_WAV.is_file():
            raise FileNotFoundError(f"Default test WAV missing: {DEFAULT_TEST_WAV}")
        audio_items.append({"name": DEFAULT_TEST_WAV.name, "wav": str(DEFAULT_TEST_WAV.resolve()), "reference": ""})

    # Build ordered list of (variant_name, config_dict)
    base_cfg = load_config(args.config)
    variants: list[tuple[str, dict[str, Any]]] = []

    if not args.only_override and not args.skip_active:
        variants.append((f"active ({base_cfg.model_preset})", dataclasses.asdict(base_cfg)))

    if args.override:
        beta_cfg = dataclasses.replace(base_cfg)
        label_parts: list[str] = []
        for ov in args.override:
            if "=" not in ov:
                raise ValueError(f"Invalid --override '{ov}': expected key=value")
            k, v_str = ov.split("=", 1)
            k = k.strip()
            if not hasattr(beta_cfg, k):
                raise ValueError(f"Unknown OverlayConfig key '{k}'")
            parsed_val = parse_override_value(v_str, getattr(beta_cfg, k))
            setattr(beta_cfg, k, parsed_val)
            label_parts.append(f"{k}={parsed_val}")
        variants.append((f"beta ({', '.join(label_parts)})", dataclasses.asdict(beta_cfg)))

    if args.presets:
        if args.presets.strip().lower() == "all":
            preset_names = list(MODEL_PRESETS.keys())
        else:
            preset_names = [p.strip() for p in args.presets.split(",") if p.strip()]
        for pname in preset_names:
            if pname not in MODEL_PRESETS:
                raise ValueError(f"Unknown preset '{pname}'. Valid: {', '.join(MODEL_PRESETS.keys())}")
            p_cfg = dataclasses.replace(base_cfg)
            apply_model_preset(p_cfg, pname)
            variants.append((f"preset: {pname}", dataclasses.asdict(p_cfg)))

    run_id = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    print(f"Starting Parakeet ASR benchmark run {run_id} ({len(variants)} variant(s), sequential GPU isolation)...")
    if live_procs:
        print(f"WARNING: {len(live_procs)} live overlay_app.py process(es) active (--allow-live-app set).")

    with tempfile.TemporaryDirectory(prefix="parakeet_bench_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        for idx, (vname, cfg_dict) in enumerate(variants, start=1):
            print(f"[{idx}/{len(variants)}] Running isolated worker for: {vname} ...", flush=True)
            spec_file = tmp_dir / f"spec_{idx}.json"
            res_file = tmp_dir / f"res_{idx}.json"
            prof_dir = (args.out_dir / f"ort_profiles_{run_id}" / f"v{idx}") if args.profile_ort else None
            spec_payload = {
                "variant_name": vname,
                "config": cfg_dict,
                "audio_items": audio_items,
                "modes": args.modes,
                "trials": args.trials,
                "simulate_48k": not args.no_48k_sim,
                "multi_utterance_repeats": args.multi_utterance_repeats,
                "profile_ort": args.profile_ort,
                "profile_dir": str(prof_dir) if prof_dir is not None else "",
                "result_path": str(res_file),
            }
            spec_file.write_text(json.dumps(spec_payload, indent=2), encoding="utf-8")

            proc = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--worker-spec", str(spec_file)],
                cwd=str(ROOT_DIR),
                capture_output=True,
                text=True,
                check=False,
            )
            if res_file.is_file():
                res_data = json.loads(res_file.read_text(encoding="utf-8"))
            else:
                res_data = {
                    "variant_name": vname,
                    "status": "error",
                    "error": f"Worker exited {proc.returncode} without result file: {(proc.stderr or proc.stdout).strip()[:400]}",
                }
            results.append(res_data)
            # Small cooldown between GPU subprocesses so WDDM/CUDA memory releases cleanly
            if idx < len(variants):
                time.sleep(1.0)

    summary = {
        "run_id": run_id,
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "modes": args.modes,
        "trials": args.trials,
        "simulate_48k": not args.no_48k_sim,
        "multi_utterance_repeats": args.multi_utterance_repeats,
        "live_app_detected": bool(live_procs),
        "live_app_pids": [p["pid"] for p in live_procs],
        "preflight_warning": preflight_warning,
        "variants": results,
    }

    json_out = args.out_dir / f"bench_{run_id}.json"
    md_out = args.out_dir / f"bench_{run_id}.md"
    md_text = render_markdown_report(summary)

    json_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    md_out.write_text(md_text + "\n", encoding="utf-8")

    print("")
    print(md_text)
    print(f"Saved JSON report : {json_out}")
    print(f"Saved MD report   : {md_out}")

    return 0 if all(r.get("status") == "ok" for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
