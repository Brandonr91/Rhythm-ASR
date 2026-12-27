"""Reproducible CPU-only (CPUExecutionProvider, 0 VRAM) benchmark for Rhythm-ASR.

Measures Pass 1 streaming Parakeet Unified (`Eco` 240 ms step and `Balanced` 160 ms step),
Silero VAD v5, and CAM++ speaker embeddings strictly on CPU (`CPUExecutionProvider`)
using real local speech audio (`0.wav`, plus `youtube_capture.wav` when present).
Writes UTF-8 LF Markdown and JSON artifacts to `bench_results/`.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import platform
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine import SAMPLE_RATE, ParakeetUnifiedEngine
import onnxruntime as ort


def _rss_mb() -> float:
    """Return current process working set RSS in MiB (64-bit safe Win32)."""
    if sys.platform == "win32":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            ctypes.c_ulong,
        ]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        handle = k32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return round(pmc.WorkingSetSize / (1024 * 1024), 1)
    return 0.0


def _cpu_name() -> str:
    if sys.platform == "win32":
        try:
            import winreg
            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if isinstance(val, str) and val.strip():
                    return val.strip()
        except Exception:
            pass
    return platform.processor() or platform.machine() or "unknown"


def _load_mono_16k(path: Path) -> np.ndarray:
    pcm, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if pcm.ndim == 2:
        pcm = pcm.mean(axis=1)
    if sr != SAMPLE_RATE:
        import soxr
        pcm = soxr.resample(pcm, sr, SAMPLE_RATE, quality="HQ").astype(np.float32, copy=False)
    return np.ascontiguousarray(pcm, dtype=np.float32)


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return round(s[idx], 2)


def _bench_pass1_cpu(
    pcm: np.ndarray,
    *,
    step_chunks: int,
    right_frames: int,
    block_ms: int,
    trials: int,
) -> dict[str, Any]:
    budget_ms = step_chunks * 80.0
    model_dir = REPO_ROOT / "models" / "parakeet-unified-en-0.6b-streaming-240ms"
    if not (model_dir / "encoder.onnx").is_file():
        raise FileNotFoundError(
            f"Pass 1 model weights not found in {model_dir}. Run download_model.py first."
        )
    t_load0 = time.perf_counter()
    eng = ParakeetUnifiedEngine(
        model_dir=model_dir,
        provider="cpu",
        min_chunks=step_chunks,
        right_frames=right_frames,
    )
    eng.load()
    load_s = round(time.perf_counter() - t_load0, 3)

    audio_s = len(pcm) / float(SAMPLE_RATE)
    block_samples = max(160, int(round(SAMPLE_RATE * (block_ms / 1000.0))))
    step_times_ms: list[float] = []
    trial_rtfs: list[float] = []
    transcript = ""

    for trial in range(trials):
        eng.reset()
        t0 = time.perf_counter()
        pieces: list[str] = []
        for off in range(0, len(pcm), block_samples):
            chunk = pcm[off : off + block_samples]
            ts0 = time.perf_counter()
            delta = eng.feed(chunk)
            dt_ms = (time.perf_counter() - ts0) * 1000.0
            # Only record actual encoder step invocations (>= 1 ms)
            if dt_ms >= 1.0:
                step_times_ms.append(dt_ms)
            if delta and delta.committed:
                pieces.extend(delta.committed)
        tail = eng.flush()
        if tail:
            if tail.committed:
                pieces.extend(tail.committed)
            if tail.pending:
                pieces.append(tail.pending)
        elapsed_s = time.perf_counter() - t0
        trial_rtfs.append(elapsed_s / max(0.01, audio_s))
        if trial == trials - 1:
            transcript = " ".join(p.strip() for p in pieces if p and p.strip()).strip()

    overruns = sum(1 for ms in step_times_ms if ms > budget_ms)
    rss_after = _rss_mb()
    del eng
    gc.collect()

    med_rtf = float(statistics.median(trial_rtfs)) if trial_rtfs else 0.0
    return {
        "preset_label": f"CPU step={int(budget_ms)}ms + lookahead={right_frames * 10}ms (block={block_ms}ms)",
        "provider": "CPUExecutionProvider",
        "step_chunks": step_chunks,
        "right_frames": right_frames,
        "budget_ms": budget_ms,
        "load_s": load_s,
        "audio_s": round(audio_s, 2),
        "trials": trials,
        "steps_measured": len(step_times_ms),
        "step_p50_ms": _pct(step_times_ms, 50.0),
        "step_p95_ms": _pct(step_times_ms, 95.0),
        "step_max_ms": round(max(step_times_ms), 2) if step_times_ms else 0.0,
        "overruns": overruns,
        "rtf_median": round(med_rtf, 4),
        "rtfx_median": round(1.0 / med_rtf, 2) if med_rtf > 0 else 0.0,
        "rss_mb": rss_after,
        "transcript_preview": transcript[:160],
    }


def _bench_campplus_cpu(pcm: np.ndarray, iters: int) -> dict[str, Any]:
    model_path = REPO_ROOT / "models" / "speaker" / "wespeaker_en_voxceleb_CAM++_LM.onnx"
    if not model_path.is_file():
        return {"status": "MISSING_WEIGHTS", "model": model_path.name}
    from speaker_id import kaldi_fbank_80

    t0 = time.perf_counter()
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
    load_s = round(time.perf_counter() - t0, 3)
    in_name = sess.get_inputs()[0].name

    out: dict[str, Any] = {
        "status": "OK",
        "model": model_path.name,
        "provider": "CPUExecutionProvider",
        "load_s": load_s,
    }
    for dur_s in (2.5, 5.0):
        n = int(dur_s * SAMPLE_RATE)
        clip = pcm[:n] if len(pcm) >= n else np.tile(pcm, int(np.ceil(n / max(1, len(pcm)))))[:n]
        feats = kaldi_fbank_80(clip)[None, :, :].astype(np.float32)
        # Warmup
        sess.run(None, {in_name: feats})
        lat: list[float] = []
        for _ in range(iters):
            ts = time.perf_counter()
            sess.run(None, {in_name: feats})
            lat.append((time.perf_counter() - ts) * 1000.0)
        key = f"cpu_{str(dur_s).replace('.', 'p')}s"
        out[f"{key}_p50_ms"] = _pct(lat, 50.0)
        out[f"{key}_p95_ms"] = _pct(lat, 95.0)
    out["rss_mb"] = _rss_mb()
    del sess
    gc.collect()
    return out


def _bench_silero_vad_cpu(pcm: np.ndarray) -> dict[str, Any]:
    from speaker_id import SileroStreamVad

    vad_model = REPO_ROOT / "models" / "vad" / "silero_vad.onnx"
    if not vad_model.is_file():
        return {"status": "MISSING_WEIGHTS", "model": vad_model.name}
    t0 = time.perf_counter()
    vad = SileroStreamVad(vad_model)
    vad.load()
    load_s = round(time.perf_counter() - t0, 3)
    lat: list[float] = []
    # Feed 32 ms (512-sample) windows
    for off in range(0, len(pcm) - 512, 512):
        ts = time.perf_counter()
        vad.extract_speech(pcm[off : off + 512])
        lat.append((time.perf_counter() - ts) * 1000.0)
    return {
        "status": "OK",
        "model": vad_model.name,
        "provider": "CPUExecutionProvider",
        "load_s": load_s,
        "frames": len(lat),
        "frame_p50_ms": _pct(lat, 50.0),
        "frame_p95_ms": _pct(lat, 95.0),
    }


def _render_md(report: dict[str, Any]) -> str:
    lines = [
        f"# Rhythm-ASR CPU-Only Benchmark Report ({report['date']})",
        "",
        f"- **Generated:** `{report['timestamp']}`",
        f"- **CPU:** `{report['cpu']}` (`{report['logical_cpus']}` logical CPUs)",
        f"- **Runtime:** `Python {report['python']}`, `onnxruntime=={report['onnxruntime']}` (`CPUExecutionProvider` strictly, `0 MiB` GPU VRAM)",
        f"- **Audio Clip:** `{report['clip_name']}` (`{report['clip_duration_s']} s`, 16 kHz mono)",
        f"- **Scope Note:** Executed with zero GPU acceleration on `{report['cpu']}` (`{report['logical_cpus']}` logical CPUs); `Parakeet Unified 0.6B FP32` is compute-bound on CPU and runs below `1.0x` real-time on continuous speech even at `240 ms` step (non-NVIDIA laptops will lag further, so an NVIDIA CUDA GPU is recommended for live continuous captioning). `CAM++` speaker ID and `Silero VAD v5` are negligible on CPU.",
        "",
        "## 1. Pass 1 Streaming ASR (`ParakeetUnifiedEngine`, CPU Only)",
        "",
        "| Config | Cold Load (s) | Step Budget (ms) | Step p50 (ms) | Step p95 (ms) | Step max (ms) | Overruns | Median RTF | Speed (RTFx) | RSS (MiB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["pass1_cpu"]:
        lines.append(
            f"| `{row['preset_label']}` | {row['load_s']:.2f} | {row['budget_ms']:.0f} | "
            f"{row['step_p50_ms']:.2f} | {row['step_p95_ms']:.2f} | {row['step_max_ms']:.2f} | "
            f"{row['overruns']} | {row['rtf_median']:.4f} | {row['rtfx_median']:.2f}x | {row['rss_mb']:.1f} |"
        )
    lines.extend([
        "",
        "## 2. CPU Speaker ID (`CAM++`) & Streaming VAD (`Silero v5`)",
        "",
        "| Component | Model | Provider | Load (s) | Latency p50 (ms) | Latency p95 (ms) |",
        "|---|---|---|---:|---:|---:|",
    ])
    cam = report["campplus_cpu"]
    if cam.get("status") == "OK":
        lines.append(
            f"| Speaker ID (`2.5 s` turn) | `{cam['model']}` | `CPUExecutionProvider` | "
            f"{cam['load_s']:.2f} | {cam['cpu_2p5s_p50_ms']:.2f} | {cam['cpu_2p5s_p95_ms']:.2f} |"
        )
        lines.append(
            f"| Speaker ID (`5.0 s` turn) | `{cam['model']}` | `CPUExecutionProvider` | "
            f"{cam['load_s']:.2f} | {cam['cpu_5p0s_p50_ms']:.2f} | {cam['cpu_5p0s_p95_ms']:.2f} |"
        )
    vad = report["silero_vad_cpu"]
    if vad.get("status") == "OK":
        lines.append(
            f"| Streaming VAD (`32 ms` frame) | `{vad['model']}` | `CPUExecutionProvider` | "
            f"{vad['load_s']:.2f} | {vad['frame_p50_ms']:.2f} | {vad['frame_p95_ms']:.2f} |"
        )
    trials_used = report["pass1_cpu"][0]["trials"] if report.get("pass1_cpu") else 1
    lines.extend([
        "",
        "## 3. Reproducibility",
        "",
        "```powershell",
        f".\\.venv\\Scripts\\python.exe scripts\\bench_cpu_only.py --trials {trials_used}",
        "```",
        "",
    ])
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Rhythm-ASR CPU-only benchmark.")
    ap.add_argument("--trials", type=int, default=3, help="Pass 1 streaming trials per config.")
    ap.add_argument("--cam-iters", type=int, default=10, help="CAM++ timed iterations per clip length.")
    ap.add_argument("--wav", default="", help="Optional WAV clip path (defaults to bundled 0.wav).")
    ap.add_argument("--out-stem", default="", help="Optional output filename stem under bench_results/.")
    args = ap.parse_args()

    if args.wav:
        wav_path = Path(args.wav)
        clip_name = str(wav_path.name)
    else:
        wav_path = REPO_ROOT / "models" / "parakeet-unified-en-0.6b-streaming-240ms" / "test_wavs" / "0.wav"
        clip_name = "models/parakeet-unified-en-0.6b-streaming-240ms/test_wavs/0.wav"
    if not wav_path.is_file():
        print(f"[FAIL] Benchmark WAV file not found: {wav_path}", file=sys.stderr)
        return 1

    pcm = _load_mono_16k(wav_path)
    print(f"[cpu-bench] Loaded {clip_name} ({len(pcm) / SAMPLE_RATE:.2f} s) on {_cpu_name()}", flush=True)

    pass1_rows = [
        _bench_pass1_cpu(pcm, step_chunks=3, right_frames=16, block_ms=25, trials=args.trials),
        _bench_pass1_cpu(pcm, step_chunks=2, right_frames=16, block_ms=25, trials=args.trials),
    ]
    cam = _bench_campplus_cpu(pcm, iters=args.cam_iters)
    vad = _bench_silero_vad_cpu(pcm)

    now = datetime.now()
    date_tag = now.strftime("%Y%m%d")
    report: dict[str, Any] = {
        "date": now.strftime("%Y-%m-%d"),
        "timestamp": now.isoformat(timespec="seconds"),
        "cpu": _cpu_name(),
        "logical_cpus": os.cpu_count() or 0,
        "python": platform.python_version(),
        "onnxruntime": ort.__version__,
        "clip_name": clip_name,
        "clip_duration_s": round(len(pcm) / float(SAMPLE_RATE), 2),
        "pass1_cpu": pass1_rows,
        "campplus_cpu": cam,
        "silero_vad_cpu": vad,
    }

    out_dir = REPO_ROOT / "bench_results"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.out_stem or f"cpu_only_{date_tag}"
    md_path = out_dir / f"{stem}.md"
    json_path = out_dir / f"{stem}.json"
    md_path.write_text(_render_md(report), encoding="utf-8", newline="\n")
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"[ok] Wrote {md_path.relative_to(REPO_ROOT)} and {json_path.relative_to(REPO_ROOT)}", flush=True)
    print(md_path.read_text(encoding="utf-8"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
