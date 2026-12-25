"""Local RTX GPU A/B micro-benchmark and fixture evaluation harness for Rhythm-ASR.

Measures live CUDA latency, VRAM delta, channel-mismatch cosine stability, Pass 1 text
cleanup throughput, and Cohere Q4F16 IOBinding RTF on `test_wavs/0.wav` (or a custom
`--fixtures-dir` of X Spaces / multi-speaker `.wav` fixtures).
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TEST_WAV = (
    REPO_ROOT / "models" / "parakeet-unified-en-0.6b-streaming-240ms" / "test_wavs" / "0.wav"
)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cohere_refiner as cr
import gui_config
import speaker_id as sp
import text_format as tf


def _query_gpu_mem_mib() -> tuple[str, int, int]:
    """Return (gpu_name, used_mib, total_mib) via nvidia-smi, or ('CPU', 0, 0)."""
    try:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            timeout=2.0,
            creationflags=flags,
            text=True,
        )
        first = out.strip().splitlines()[0]
        parts = [p.strip() for p in first.split(",")]
        return parts[0], int(float(parts[1])), int(float(parts[2]))
    except Exception:
        return "CPU", 0, 0


def _load_wav_16k_mono(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        pcm = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width {sw} in {path}")
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1)
    if sr != 16000:
        n_out = max(1, int(round(pcm.size * 16000.0 / float(sr))))
        xp = np.linspace(0.0, 1.0, pcm.size, endpoint=False)
        xq = np.linspace(0.0, 1.0, n_out, endpoint=False)
        pcm = np.interp(xq, xp, pcm).astype(np.float32)
    return np.ascontiguousarray(pcm, dtype=np.float32)


def _pct(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    arr = np.sort(np.asarray(vals, dtype=np.float64))
    return float(np.percentile(arr, q))


def _word_error_rate(ref: str, hyp: str) -> float:
    r = [w.lower() for w in ref.strip().split() if w.strip()]
    h = [w.lower() for w in hyp.strip().split() if w.strip()]
    if not r:
        return 0.0 if not h else 1.0
    dp = list(range(len(h) + 1))
    for i, rw in enumerate(r, start=1):
        prev = dp[0]
        dp[0] = i
        for j, hw in enumerate(h, start=1):
            cur = dp[j]
            cost = 0 if rw == hw else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return float(dp[len(h)]) / float(len(r))


def _bench_speaker_model(model_choice: str, pcm_16k: np.ndarray, iters: int) -> dict[str, Any]:
    gc.collect()
    _, vram_before, _ = _query_gpu_mem_mib()
    d = sp.SpeakerDiarizer(
        threshold=0.52,
        max_speakers=8,
        model_choice=model_choice,
        provider="cuda",
        use_vad=False,
        strict_cuda=True,
    )
    t_load0 = time.perf_counter()
    d.load()
    load_s = time.perf_counter() - t_load0
    _, vram_loaded, _ = _query_gpu_mem_mib()

    # Warmup
    d.extract_embedding_with_quality(pcm_16k)
    _, vram_after_warm, _ = _query_gpu_mem_mib()

    single_ms: list[float] = []
    emb_clean = None
    qual_clean = 0.0
    for _ in range(iters):
        t0 = time.perf_counter()
        emb_clean, qual_clean = d.extract_embedding_with_quality(pcm_16k)
        single_ms.append((time.perf_counter() - t0) * 1000.0)

    batch_inputs = [pcm_16k, pcm_16k * 0.85, pcm_16k * 1.10]
    d.extract_embeddings_batch(batch_inputs)
    batch3_ms: list[float] = []
    for _ in range(max(3, iters // 2)):
        t0 = time.perf_counter()
        d.extract_embeddings_batch(batch_inputs)
        batch3_ms.append((time.perf_counter() - t0) * 1000.0)

    # Simulate X Spaces quiet mic (-18 dB) + 60 Hz hum + DC offset channel mismatch
    t_vec = np.arange(pcm_16k.size, dtype=np.float32) / 16000.0
    degraded = (0.12 + 0.045 * np.sin(2.0 * np.pi * 60.0 * t_vec) + (pcm_16k * 0.125)).astype(np.float32)
    emb_deg, qual_deg = d.extract_embedding_with_quality(degraded)
    cos_preprocessed = (
        float(np.dot(emb_clean, emb_deg))
        if (emb_clean is not None and emb_deg is not None)
        else 0.0
    )

    res = {
        "model_choice": model_choice,
        "active_model_name": d.active_model_name,
        "active_model_version": d.active_model_version,
        "active_provider": d.active_provider,
        "supports_dynamic_batch": bool(d._supports_batch),
        "load_s": round(load_s, 3),
        "vram_delta_mib": max(0, max(vram_loaded, vram_after_warm) - vram_before),
        "single_p50_ms": round(_pct(single_ms, 50), 2),
        "single_p95_ms": round(_pct(single_ms, 95), 2),
        "batch3_total_p50_ms": round(_pct(batch3_ms, 50), 2),
        "batch3_per_clip_ms": round(_pct(batch3_ms, 50) / 3.0, 2),
        "clean_quality": round(float(qual_clean), 3),
        "degraded_quality": round(float(qual_deg), 3),
        "clean_vs_boom_quiet_cosine": round(cos_preprocessed, 5),
    }
    d.unload()
    gc.collect()
    return res


def _bench_diarization_and_pass1(pcm_16k: np.ndarray, iters: int) -> dict[str, Any]:
    seg = sp.PyannoteSegmenter(collar_ms=120, min_turn_s=0.45)
    loaded = seg.load()
    seg_ms: list[float] = []
    if loaded:
        seg.analyze_tail_with_boundary(pcm_16k, tail_s=2.6)
        for _ in range(iters):
            t0 = time.perf_counter()
            seg.analyze_tail_with_boundary(pcm_16k, tail_s=2.6)
            seg_ms.append((time.perf_counter() - t0) * 1000.0)
    seg_prov = "CPUExecutionProvider" if loaded else "UNAVAILABLE"
    seg.unload()

    packs = tf.list_vocab_packs()
    cfg = gui_config.OverlayConfig(
        enabled_vocab_packs=[p.pack_id for p in packs],
        custom_vocab="poly market => Polymarket\nredimnet 2 => ReDimNet2",
    )
    rules = tf.parse_custom_vocab(tf.resolve_effective_vocab_text(cfg))
    p1_sample = "We raised $ 100 at 50 % margin on Polymarket using ReDimNet2 in the U.S.."
    p2_sample = "We raised $100 at 50% margin on Polimarket using Redimnet-2 in the U.S."
    n_runs = 500
    t0 = time.perf_counter()
    for _ in range(n_runs):
        s1 = tf.normalize_surface_text(rules.apply(p1_sample))
        s2 = tf.normalize_surface_text(rules.lock_canonical_terms(s1, p2_sample))
        _ = tf.passes_refiner_diff_guard(s1, s2, min_retention=0.40, source_language="en", rules=rules)
    pass1_pipeline_us = ((time.perf_counter() - t0) * 1e6) / float(n_runs)
    return {
        "pyannote_provider": seg_prov,
        "pyannote_tail_p50_ms": round(_pct(seg_ms, 50), 2),
        "pyannote_tail_p95_ms": round(_pct(seg_ms, 95), 2),
        "vocab_pack_count": len(packs),
        "vocab_rule_count": len(rules),
        "pass1_lock_diff_pipeline_us": round(pass1_pipeline_us, 2),
    }


def _bench_cohere_pass2(pcm_16k: np.ndarray, iters: int) -> dict[str, Any]:
    cohere_dir = REPO_ROOT / "models" / "refiner" / "cohere-transcribe-2.0"
    if cr.CohereTranscribeOnnx.resolve_onnx_paths(cohere_dir, "q4f16") is None:
        return {"status": "SKIPPED_MODEL_NOT_PRESENT"}
    gc.collect()
    _, vram_before, free_check_total = _query_gpu_mem_mib()
    if free_check_total > 0 and (free_check_total - vram_before) < 2600:
        return {"status": "SKIPPED_LOW_FREE_VRAM", "free_mib": free_check_total - vram_before}

    runner = cr.CohereTranscribeOnnx(
        model_dir=cohere_dir,
        precision="q4f16",
        provider="cuda",
        language="en",
        transcript_mode="clean",
    )
    t_l0 = time.perf_counter()
    runner.load()
    load_s = time.perf_counter() - t_l0
    runner.recognize(np.zeros(16000, dtype=np.float32), sample_rate=16000)
    _, vram_after_warm, _ = _query_gpu_mem_mib()

    runs_ms: list[float] = []
    text_out = ""
    n_it = max(3, min(iters, 5))
    for _ in range(n_it):
        t0 = time.perf_counter()
        text_out = runner.recognize(pcm_16k, sample_rate=16000, language="en")
        runs_ms.append((time.perf_counter() - t0) * 1000.0)
    dur_s = float(pcm_16k.size) / 16000.0
    p50_ms = _pct(runs_ms, 50)
    empty_kv_cached = len(runner._empty_kv_ovs)
    prov = runner.active_provider
    runner.unload()
    gc.collect()
    return {
        "status": "OK",
        "model": "cohere-2b/q4f16",
        "active_provider": prov,
        "preallocated_empty_kv_tensors": empty_kv_cached,
        "load_s": round(load_s, 3),
        "vram_delta_mib": max(0, vram_after_warm - vram_before),
        "audio_s": round(dur_s, 2),
        "infer_p50_ms": round(p50_ms, 2),
        "infer_p95_ms": round(_pct(runs_ms, 95), 2),
        "rtf_p50": round((p50_ms / 1000.0) / max(0.01, dur_s), 4),
        "transcript": text_out,
    }


def _eval_optional_fixtures(fixtures_dir: Path | None) -> dict[str, Any]:
    if fixtures_dir is None or not fixtures_dir.is_dir():
        return {
            "corpus_wer": "NEEDS_FIXTURE (supply --fixtures-dir with <stem>.wav + <stem>.ref.txt)",
            "corpus_der": "NEEDS_FIXTURE (supply --fixtures-dir with <stem>.wav + <stem>.rttm)",
            "corpus_ast_chrf": "NEEDS_FIXTURE (supply --fixtures-dir with <stem>.wav + <stem>.tr.txt)",
        }
    wavs = sorted(fixtures_dir.glob("*.wav"))
    if not wavs:
        return {"status": "EMPTY_FIXTURES_DIR", "path": str(fixtures_dir)}
    cohere_dir = REPO_ROOT / "models" / "refiner" / "cohere-transcribe-2.0"
    runner = None
    if cr.CohereTranscribeOnnx.resolve_onnx_paths(cohere_dir, "q4f16") is not None:
        runner = cr.CohereTranscribeOnnx(cohere_dir, precision="q4f16", provider="cuda")
        runner.load()
    wers: list[float] = []
    try:
        for wp in wavs:
            ref_p = wp.with_suffix(".ref.txt")
            if runner is not None and ref_p.is_file():
                hyp = runner.recognize(_load_wav_16k_mono(wp), sample_rate=16000)
                wers.append(_word_error_rate(ref_p.read_text(encoding="utf-8"), hyp))
    finally:
        if runner is not None:
            runner.unload()
    return {
        "wav_count": len(wavs),
        "corpus_wer": round(float(np.mean(wers)), 4) if wers else "NEEDS_REF_TXT",
        "corpus_der": "NEEDS_RTTM_LABELS",
        "corpus_ast_chrf": "NEEDS_TRANSLATION_REFS",
    }


def _default_speech_pcm_16k() -> tuple[np.ndarray, str]:
    if DEFAULT_TEST_WAV.is_file():
        return (
            _load_wav_16k_mono(DEFAULT_TEST_WAV),
            "models/parakeet-unified-en-0.6b-streaming-240ms/test_wavs/0.wav",
        )
    t = np.arange(4 * 16000, dtype=np.float32) / 16000.0
    env = 0.55 + 0.45 * np.sin(2.0 * np.pi * 3.2 * t)
    sig = 0.08 * env * (
        np.sin(2.0 * np.pi * 185.0 * t)
        + 0.6 * np.sin(2.0 * np.pi * 370.0 * t)
        + 0.35 * np.sin(2.0 * np.pi * 740.0 * t)
    )
    return sig.astype(np.float32), "synthetic_speech_4s"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Rhythm-ASR local ML pipeline A/B benchmark harness.")
    ap.add_argument("--wav", type=Path, default=None)
    ap.add_argument("--fixtures-dir", type=Path, default=None)
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.wav is not None:
        pcm = _load_wav_16k_mono(args.wav)
        wav_label = str(args.wav.relative_to(REPO_ROOT)) if args.wav.is_relative_to(REPO_ROOT) else args.wav.name
    else:
        pcm, wav_label = _default_speech_pcm_16k()
    gpu_name, vram_used, vram_total = _query_gpu_mem_mib()

    report: dict[str, Any] = {
        "gpu": gpu_name,
        "baseline_vram_used_mib": vram_used,
        "total_vram_mib": vram_total,
        "sample_wav": wav_label,
        "sample_duration_s": round(float(pcm.size) / 16000.0, 2),
        "speaker_ab": {},
    }
    for choice, fname in (
        ("redimnet2_b6", "ReDimNet2B6.onnx"),
        ("redimnet2_plus", "redimnet2_plus_fp32.onnx"),
    ):
        if (REPO_ROOT / "models" / "speaker" / fname).is_file():
            report["speaker_ab"][choice] = _bench_speaker_model(choice, pcm, args.iters)
        else:
            report["speaker_ab"][choice] = {"status": "MISSING_WEIGHTS"}

    report["diarization_and_pass1"] = _bench_diarization_and_pass1(pcm, args.iters)
    report["cohere_pass2"] = _bench_cohere_pass2(pcm, args.iters)
    report["fixture_metrics"] = _eval_optional_fixtures(args.fixtures_dir)

    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        with args.json_out.open("w", encoding="utf-8", newline="\n") as f:
            f.write(rendered + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
