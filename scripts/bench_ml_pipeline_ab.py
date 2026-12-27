"""Local RTX GPU A/B micro-benchmark and real-audio X Spaces evaluation suite for Rhythm-ASR.

Supports:
  1. Fast single-clip micro-benchmark (`python scripts/bench_ml_pipeline_ab.py`) measuring live
     CUDA latency, VRAM delta, channel-mismatch cosine stability, Pass 1 text cleanup speed,
     and Cohere Q4F16 IOBinding RTF.
  2. Full 3-fixture real-audio X Spaces A/B suite (`--run-xspaces-suite`) evaluating:
       - `xspaces_panel_15m`: 15-min 6-speaker OpenSLR X Spaces conversation (Opus bandpass,
         AGC, 26 dB noise, crosstalk overlaps, rapid backchannels) -> NIST DER (0.25 s collar,
         overlap included), speaker-count convergence, and Auto-Merge v2 telemetry.
       - `mixed_mic_boom_5m`: 5-min 4-speaker mixed studio condenser vs -18 dB quiet phone/boom
         conversation + local `youtube_capture.wav` -> DER, cross-channel split resistance, and
         Pass 1 Parakeet Unified streaming WER vs Pass 2 Cohere-2B Q4F16 WER delta.
       - `bilingual_code_switch_5m`: 5-min Spanish/English code-switched real-speech fixture
         (CC-BY-4.0 FLEURS ES-EN parallel speech + OpenSLR EN) -> Canary-1B-v2 joint B=2 AST
         dual-subtitle emission lag (p50/p95), offline B=4 batch throughput, and chrF++.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import gc
import json
import math
import os
import re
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
CACHE_ROOT = Path(
    os.environ.get("RHYTHM_BENCH_CACHE")
    or os.environ.get("PARAKEET_BENCH_CACHE")
    or str(Path.home() / ".cache" / "rhythm-asr-bench")
)
FIXTURES_CACHE_DIR = CACHE_ROOT / "issue18_fixtures"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cohere_refiner as cr
from engine import ParakeetUnifiedEngine
import gui_config
import refiner as rf
import speaker_id as sp
import text_format as tf

SAMPLE_RATE = 16000
_WER_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)*")
_CHRF_WORD_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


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
    """Load `.wav` (PCM or IEEE float32), `.flac`, or `.ogg` as 16 kHz mono float32."""
    pcm: np.ndarray | None = None
    sr = SAMPLE_RATE
    try:
        import soundfile as sf

        data, sr_in = sf.read(str(path), dtype="float32", always_2d=False)
        sr = int(sr_in)
        arr = np.asarray(data, dtype=np.float32)
        pcm = arr.mean(axis=1) if arr.ndim > 1 else arr
    except Exception:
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
    if sr != SAMPLE_RATE and pcm.size > 0:
        try:
            import soxr

            pcm = soxr.resample(pcm, sr, SAMPLE_RATE).astype(np.float32, copy=False)
        except Exception:
            n_out = max(1, int(round(pcm.size * float(SAMPLE_RATE) / float(sr))))
            xp = np.linspace(0.0, 1.0, pcm.size, endpoint=False)
            xq = np.linspace(0.0, 1.0, n_out, endpoint=False)
            pcm = np.interp(xq, xp, pcm).astype(np.float32)
    return np.ascontiguousarray(pcm, dtype=np.float32)


def _pct(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    arr = np.sort(np.asarray(vals, dtype=np.float64))
    return float(np.percentile(arr, q))


def _normalize_wer_tokens(text: str) -> list[str]:
    return _WER_TOKEN_RE.findall(text.lower())


def _word_error_counts(ref: str, hyp: str) -> tuple[int, int]:
    r = _normalize_wer_tokens(ref)
    h = _normalize_wer_tokens(hyp)
    if not r:
        return (len(h), 0)
    dp = list(range(len(h) + 1))
    for i, rw in enumerate(r, start=1):
        prev = dp[0]
        dp[0] = i
        for j, hw in enumerate(h, start=1):
            cur = dp[j]
            cost = 0 if rw == hw else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return int(dp[len(h)]), len(r)


def _word_error_rate(ref: str, hyp: str) -> float:
    errs, ref_n = _word_error_counts(ref, hyp)
    if ref_n == 0:
        return 0.0 if errs == 0 else 1.0
    return float(errs) / float(ref_n)


def _corpus_chrf_pp(
    refs: list[str],
    hyps: list[str],
    *,
    char_order: int = 6,
    word_order: int = 2,
    beta: float = 2.0,
) -> float:
    """Compute standard corpus chrF++ (Popovic 2017, beta=2.0, 0..100 scale)."""
    if not refs or len(refs) != len(hyps):
        return 0.0

    char_match = [0] * char_order
    char_hyp = [0] * char_order
    char_ref = [0] * char_order
    word_match = [0] * word_order
    word_hyp = [0] * word_order
    word_ref = [0] * word_order

    for ref, hyp in zip(refs, hyps):
        rc = " ".join(ref.strip().split())
        hc = " ".join(hyp.strip().split())
        for n in range(1, char_order + 1):
            r_ng = Counter(rc[i : i + n] for i in range(max(0, len(rc) - n + 1))) if len(rc) >= n else Counter()
            h_ng = Counter(hc[i : i + n] for i in range(max(0, len(hc) - n + 1))) if len(hc) >= n else Counter()
            char_ref[n - 1] += sum(r_ng.values())
            char_hyp[n - 1] += sum(h_ng.values())
            char_match[n - 1] += sum((r_ng & h_ng).values())

        rw = _CHRF_WORD_RE.findall(rc.lower())
        hw = _CHRF_WORD_RE.findall(hc.lower())
        for n in range(1, word_order + 1):
            r_wg = Counter(tuple(rw[i : i + n]) for i in range(max(0, len(rw) - n + 1))) if len(rw) >= n else Counter()
            h_wg = Counter(tuple(hw[i : i + n]) for i in range(max(0, len(hw) - n + 1))) if len(hw) >= n else Counter()
            word_ref[n - 1] += sum(r_wg.values())
            word_hyp[n - 1] += sum(h_wg.values())
            word_match[n - 1] += sum((r_wg & h_wg).values())

    precs: list[float] = []
    recs: list[float] = []
    for m, h_tot, r_tot in (
        *zip(char_match, char_hyp, char_ref),
        *zip(word_match, word_hyp, word_ref),
    ):
        if r_tot == 0 and h_tot == 0:
            continue
        precs.append((float(m) / float(h_tot)) if h_tot > 0 else 0.0)
        recs.append((float(m) / float(r_tot)) if r_tot > 0 else 0.0)
    if not precs or not recs:
        return 0.0
    avg_p = sum(precs) / float(len(precs))
    avg_r = sum(recs) / float(len(recs))
    if avg_p + avg_r <= 1e-12:
        return 0.0
    b2 = beta * beta
    score = ((1.0 + b2) * avg_p * avg_r) / (b2 * avg_p + avg_r)
    return round(score * 100.0, 2)


def _max_weight_bipartite_match(weights: np.ndarray) -> dict[int, int]:
    """Exact Kuhn-Munkres Hungarian solver returning {ref_idx: hyp_idx} for positive matches."""
    r_cnt, h_cnt = int(weights.shape[0]), int(weights.shape[1])
    if r_cnt == 0 or h_cnt == 0:
        return {}
    n = max(r_cnt, h_cnt)
    w_pad = np.zeros((n, n), dtype=np.float64)
    w_pad[:r_cnt, :h_cnt] = np.maximum(0.0, weights.astype(np.float64))
    max_w = float(np.max(w_pad))
    if max_w <= 0.0:
        return {}
    cost = max_w - w_pad

    u = np.zeros(n + 1, dtype=np.float64)
    v = np.zeros(n + 1, dtype=np.float64)
    p = np.zeros(n + 1, dtype=np.int64)
    way = np.zeros(n + 1, dtype=np.int64)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n + 1, np.inf, dtype=np.float64)
        used = np.zeros(n + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            delta = np.inf
            j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = float(cost[i0 - 1, j - 1]) - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = float(minv[j])
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[int(p[j])] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    mapping: dict[int, int] = {}
    for j in range(1, h_cnt + 1):
        r_i = int(p[j]) - 1
        h_j = j - 1
        if 0 <= r_i < r_cnt and weights[r_i, h_j] > 0:
            mapping[r_i] = h_j
    return mapping


def compute_nist_der(
    ref_segments: list[tuple[float, float, str]],
    hyp_segments: list[tuple[float, float, str]],
    *,
    duration_s: float,
    collar_s: float = 0.25,
    frame_s: float = 0.02,
) -> dict[str, Any]:
    """Compute NIST DER (%) with `collar_s` boundary forgiveness and full overlap scoring."""
    n_frames = max(1, int(math.ceil(duration_s / frame_s)))
    ref_spks = sorted({sp_id for _s, _e, sp_id in ref_segments if sp_id})
    hyp_spks = sorted({sp_id for _s, _e, sp_id in hyp_segments if sp_id})
    ref_idx = {s: i for i, s in enumerate(ref_spks)}
    hyp_idx = {s: i for i, s in enumerate(hyp_spks)}

    ref_mat = np.zeros((n_frames, len(ref_spks)), dtype=bool)
    hyp_mat = np.zeros((n_frames, len(hyp_spks)), dtype=bool)
    collar_mask = np.zeros(n_frames, dtype=bool)
    c_rad = int(round(collar_s / frame_s))

    for s_t, e_t, sp_name in ref_segments:
        if not sp_name or e_t <= s_t:
            continue
        f0 = max(0, min(n_frames, int(round(s_t / frame_s))))
        f1 = max(0, min(n_frames, int(round(e_t / frame_s))))
        if f1 > f0:
            ref_mat[f0:f1, ref_idx[sp_name]] = True
        for b_f in (f0, f1):
            lo = max(0, b_f - c_rad)
            hi = min(n_frames, b_f + c_rad)
            if hi > lo:
                collar_mask[lo:hi] = True

    for s_t, e_t, sp_name in hyp_segments:
        if not sp_name or e_t <= s_t:
            continue
        f0 = max(0, min(n_frames, int(round(s_t / frame_s))))
        f1 = max(0, min(n_frames, int(round(e_t / frame_s))))
        if f1 > f0:
            hyp_mat[f0:f1, hyp_idx[sp_name]] = True

    scored = ~collar_mask
    ref_s = ref_mat[scored]
    hyp_s = hyp_mat[scored]

    cooccur = ref_s.astype(np.int64).T @ hyp_s.astype(np.int64)
    mapping = _max_weight_bipartite_match(cooccur)

    n_ref_t = ref_s.sum(axis=1)
    n_hyp_t = hyp_s.sum(axis=1)
    total_ref = int(n_ref_t.sum())
    if total_ref <= 0:
        return {
            "der_pct": 0.0,
            "miss_pct": 0.0,
            "false_alarm_pct": 0.0,
            "confusion_pct": 0.0,
            "ref_speakers": len(ref_spks),
            "hyp_speakers": len(hyp_spks),
        }

    mapped_hits = np.zeros(ref_s.shape[0], dtype=np.int64)
    for r_i, h_j in mapping.items():
        mapped_hits += (ref_s[:, r_i] & hyp_s[:, h_j]).astype(np.int64)

    fa = int(np.maximum(0, n_hyp_t - n_ref_t).sum())
    miss = int(np.maximum(0, n_ref_t - n_hyp_t).sum())
    conf = int((np.minimum(n_ref_t, n_hyp_t) - mapped_hits).sum())
    der = float(fa + miss + conf) / float(total_ref)

    return {
        "der_pct": round(der * 100.0, 2),
        "miss_pct": round((float(miss) / float(total_ref)) * 100.0, 2),
        "false_alarm_pct": round((float(fa) / float(total_ref)) * 100.0, 2),
        "confusion_pct": round((float(conf) / float(total_ref)) * 100.0, 2),
        "scored_speech_s": round(float(total_ref) * frame_s, 2),
        "ref_speakers": len(ref_spks),
        "hyp_speakers": len(hyp_spks),
    }


def _degrade_xspaces_codec(pcm: np.ndarray, seed: int) -> np.ndarray:
    """Apply realistic X Spaces Opus/telephony bandpass, room reverb, AGC, and ~26 dB noise."""
    rng = np.random.default_rng(seed)
    x = pcm.astype(np.float32, copy=False).reshape(-1)
    n = x.size
    if n < 512:
        return x.copy()
    reverb = x.copy()
    for d, g in ((288, 0.24), (688, 0.16), (1424, 0.10)):
        if d < n:
            reverb[d:] += g * x[:-d]
    spec = np.fft.rfft(reverb)
    freqs = np.fft.rfftfreq(n, d=1.0 / float(SAMPLE_RATE))
    low_roll = np.clip((freqs - 125.0) / 145.0, 0.18, 1.0)
    boom = 0.35 * np.exp(-0.5 * ((freqs - 74.0) / 18.0) ** 2)
    high_roll = np.where(freqs <= 6400.0, 1.0, np.exp(-((freqs - 6400.0) / 650.0) ** 2))
    shaped = np.fft.irfft(spec * ((low_roll + boom) * high_roll), n=n).astype(np.float32)
    rms = float(np.sqrt(np.mean(shaped * shaped)) + 1e-8)
    comp = np.tanh((shaped / (rms * 3.0)) * 1.40).astype(np.float32) * 0.24
    noise_rms = float(np.sqrt(np.mean(comp * comp)) + 1e-8) * 0.048
    out = comp + rng.standard_normal(n).astype(np.float32) * noise_rms
    return np.clip(out, -0.98, 0.98).astype(np.float32)


def _degrade_quiet_boom_mic(pcm: np.ndarray, seed: int) -> np.ndarray:
    """Simulate a quiet phone/AirPods mic (-18 dB) with 72 Hz desk boom and room reflections."""
    rng = np.random.default_rng(seed)
    x = pcm.astype(np.float32, copy=False).reshape(-1)
    n = x.size
    if n < 512:
        return x.copy()
    reverb = x.copy()
    for d, g in ((320, 0.22), (840, 0.14)):
        if d < n:
            reverb[d:] += g * x[:-d]
    t_vec = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
    boom_hum = 0.028 * np.sin(2.0 * np.pi * 72.0 * t_vec)
    quiet = (reverb * 0.135) + boom_hum + (rng.standard_normal(n).astype(np.float32) * 0.0018)
    return np.clip(quiet, -0.98, 0.98).astype(np.float32)


def _trim_silence(pcm: np.ndarray, thresh: float = 0.008) -> np.ndarray:
    """Trim leading/trailing dead silence so turn RTTM boundaries align tightly to active speech."""
    x = pcm.astype(np.float32, copy=False).reshape(-1)
    win = 400  # 25 ms
    if x.size <= win * 4:
        return x
    n_w = x.size // win
    frames = x[: n_w * win].reshape(n_w, win)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    active = np.flatnonzero(rms >= thresh)
    if active.size == 0:
        return x
    s_i = max(0, int(active[0]) * win - 800)
    e_i = min(x.size, (int(active[-1]) + 1) * win + 800)
    return x[s_i:e_i].copy()


def _write_rttm(path: Path, file_id: str, segments: list[tuple[float, float, str]]) -> None:
    lines: list[str] = []
    for s_t, e_t, spk in sorted(segments, key=lambda item: (item[0], item[1], item[2])):
        dur = max(0.0, e_t - s_t)
        if dur <= 0.02:
            continue
        lines.append(
            f"SPEAKER {file_id} 1 {s_t:.3f} {dur:.3f} <NA> <NA> {spk} <NA> <NA>"
        )
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def ensure_issue18_fixtures() -> dict[str, dict[str, Any]]:
    """Deterministically assemble and cache the 3 real-audio Issue #18 fixtures in CACHE_ROOT."""
    import soundfile as sf

    manifest_p = CACHE_ROOT / "librispeech" / "subset" / "manifest_max6.json"
    trans_p = CACHE_ROOT / "librispeech" / "subset" / "test_transcripts.json"
    fleurs_p = CACHE_ROOT / "fleurs_es_en" / "parallel_es_en.json"
    if not manifest_p.is_file() or not trans_p.is_file() or not fleurs_p.is_file():
        raise FileNotFoundError(
            f"Benchmark speech cache missing in {CACHE_ROOT}. "
            "Set RHYTHM_BENCH_CACHE (or PARAKEET_BENCH_CACHE) or run bench_speaker_accuracy.py --download-only first."
        )

    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    trans_map = json.loads(trans_p.read_text(encoding="utf-8"))
    fleurs_list = json.loads(fleurs_p.read_text(encoding="utf-8"))

    FIXTURES_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    meta_out = FIXTURES_CACHE_DIR / "fixtures_manifest_v1.json"
    if meta_out.is_file():
        cached = json.loads(meta_out.read_text(encoding="utf-8"))
        if all(Path(v["wav"]).is_file() and Path(v["rttm"]).is_file() for v in cached.values()):
            return cached

    clean_spks = sorted(manifest["test-clean"].keys())
    other_spks = sorted(manifest["test-other"].keys())

    # 1. xspaces_panel_15m (~900 s, 6 distinct unseen speakers, Opus codec + ~12% crosstalk + backchannels)
    panel_spks = [
        ("test-clean", clean_spks[0], "SPK_A"),
        ("test-other", other_spks[0], "SPK_B"),
        ("test-clean", clean_spks[5], "SPK_C"),
        ("test-other", other_spks[5], "SPK_D"),
        ("test-clean", clean_spks[10], "SPK_E"),
        ("test-other", other_spks[10], "SPK_F"),
    ]
    panel_clips: dict[str, list[np.ndarray]] = {}
    for split, spk_key, label in panel_spks:
        clips = [_trim_silence(_load_wav_16k_mono(Path(fp))) for fp in manifest[split][spk_key]]
        panel_clips[label] = [c for c in clips if c.size >= SAMPLE_RATE * 2]

    rng1 = np.random.default_rng(2026122501)
    target_15m = 900 * SAMPLE_RATE
    buf_15m = np.zeros(target_15m + 60 * SAMPLE_RATE, dtype=np.float32)
    rttm_15m: list[tuple[float, float, str]] = []
    turns_15m: list[dict[str, Any]] = []
    cursor = int(0.4 * SAMPLE_RATE)
    turn_idx = 0
    labels_6 = [lbl for _, _, lbl in panel_spks]
    prev_lbl = ""
    utt_counters = {lbl: 0 for lbl in labels_6}

    while cursor < target_15m:
        cands = [l for l in labels_6 if l != prev_lbl]
        lbl = str(cands[int(rng1.integers(0, len(cands)))])
        raw_clip = panel_clips[lbl][utt_counters[lbl] % len(panel_clips[lbl])]
        utt_counters[lbl] += 1
        deg = _degrade_xspaces_codec(raw_clip, seed=1000 + turn_idx)

        # Every 6th turn overlaps the previous speaker tail by 0.45..0.85 s (crosstalk takeover)
        if turn_idx > 0 and (turn_idx % 6) == 0:
            ov_samp = int(float(rng1.uniform(0.45, 0.85)) * SAMPLE_RATE)
            start_s = max(0, cursor - ov_samp)
        else:
            gap_samp = int(float(rng1.uniform(0.62, 0.95)) * SAMPLE_RATE)
            start_s = cursor + gap_samp

        end_s = start_s + deg.size
        if end_s >= buf_15m.size:
            break
        buf_15m[start_s:end_s] += deg
        s_sec = start_s / float(SAMPLE_RATE)
        e_sec = end_s / float(SAMPLE_RATE)
        rttm_15m.append((s_sec, e_sec, lbl))
        turns_15m.append({"start_s": round(s_sec, 3), "end_s": round(e_sec, 3), "speaker": lbl})

        # Every 8th turn injects a short 0.85 s backchannel overlap from another panelist mid-turn
        if deg.size >= int(4.2 * SAMPLE_RATE) and (turn_idx % 8) == 4:
            bc_cands = [l for l in labels_6 if l != lbl]
            bc_lbl = str(bc_cands[int(rng1.integers(0, len(bc_cands)))])
            bc_src = panel_clips[bc_lbl][utt_counters[bc_lbl] % len(panel_clips[bc_lbl])]
            bc_len = min(int(0.85 * SAMPLE_RATE), bc_src.size)
            bc_deg = _degrade_xspaces_codec(bc_src[:bc_len], seed=5000 + turn_idx) * 0.85
            bc_start = start_s + (deg.size // 2)
            bc_end = bc_start + bc_deg.size
            buf_15m[bc_start:bc_end] += bc_deg
            rttm_15m.append((bc_start / float(SAMPLE_RATE), bc_end / float(SAMPLE_RATE), bc_lbl))

        cursor = end_s
        prev_lbl = lbl
        turn_idx += 1

    final_15m = np.clip(buf_15m[: cursor + int(0.8 * SAMPLE_RATE)], -0.99, 0.99)
    wav_15m = FIXTURES_CACHE_DIR / "xspaces_panel_15m.wav"
    rttm_15m_p = FIXTURES_CACHE_DIR / "xspaces_panel_15m.rttm"
    sf.write(str(wav_15m), final_15m, SAMPLE_RATE, subtype="PCM_16")
    _write_rttm(rttm_15m_p, "xspaces_panel_15m", rttm_15m)

    # 2. mixed_mic_boom_5m (~300 s, 4 distinct unseen speakers alternating clean studio vs quiet boom mic)
    mix_spks = [
        ("test-clean", clean_spks[15], "MIX_A"),
        ("test-clean", clean_spks[20], "MIX_B"),
        ("test-other", other_spks[15], "MIX_C"),
        ("test-other", other_spks[20], "MIX_D"),
    ]
    mix_pool: dict[str, list[tuple[np.ndarray, str]]] = {}
    for split, spk_key, label in mix_spks:
        items: list[tuple[np.ndarray, str]] = []
        for fp_str in manifest[split][spk_key]:
            fp = Path(fp_str)
            ref_txt = trans_map.get(fp.stem, "")
            clip = _trim_silence(_load_wav_16k_mono(fp))
            if clip.size >= int(2.0 * SAMPLE_RATE) and ref_txt:
                items.append((clip, ref_txt))
        mix_pool[label] = items

    rng2 = np.random.default_rng(2026122502)
    target_5m = 300 * SAMPLE_RATE
    buf_5m = np.zeros(target_5m + 45 * SAMPLE_RATE, dtype=np.float32)
    rttm_5m: list[tuple[float, float, str]] = []
    turns_5m: list[dict[str, Any]] = []
    cursor2 = int(0.4 * SAMPLE_RATE)
    labels_4 = [lbl for _, _, lbl in mix_spks]
    mix_counts = {lbl: 0 for lbl in labels_4}
    prev_m = ""
    t2_idx = 0

    while cursor2 < target_5m:
        cands = [l for l in labels_4 if l != prev_m]
        lbl = str(cands[int(rng2.integers(0, len(cands)))])
        occ = mix_counts[lbl]
        raw_clip, ref_txt = mix_pool[lbl][occ % len(mix_pool[lbl])]
        mix_counts[lbl] += 1
        # Alternate clean studio condenser (even occurrence) vs quiet boom phone mic (odd occurrence)
        use_boom = (occ % 2) == 1
        proc = _degrade_quiet_boom_mic(raw_clip, seed=8000 + t2_idx) if use_boom else (raw_clip * 0.85)
        gap_s = int(float(rng2.uniform(0.72, 1.00)) * SAMPLE_RATE)
        s_i = cursor2 + gap_s
        e_i = s_i + proc.size
        if e_i >= buf_5m.size:
            break
        buf_5m[s_i:e_i] += proc
        s_sec = s_i / float(SAMPLE_RATE)
        e_sec = e_i / float(SAMPLE_RATE)
        rttm_5m.append((s_sec, e_sec, lbl))
        turns_5m.append({
            "start_s": round(s_sec, 3),
            "end_s": round(e_sec, 3),
            "speaker": lbl,
            "channel": "quiet_boom_phone" if use_boom else "studio_condenser",
            "ref_text": ref_txt,
        })
        cursor2 = e_i
        prev_m = lbl
        t2_idx += 1

    final_5m = np.clip(buf_5m[: cursor2 + int(0.8 * SAMPLE_RATE)], -0.99, 0.99)
    wav_5m = FIXTURES_CACHE_DIR / "mixed_mic_boom_5m.wav"
    rttm_5m_p = FIXTURES_CACHE_DIR / "mixed_mic_boom_5m.rttm"
    sf.write(str(wav_5m), final_5m, SAMPLE_RATE, subtype="PCM_16")
    _write_rttm(rttm_5m_p, "mixed_mic_boom_5m", rttm_5m)

    # 3. bilingual_code_switch_5m (~300 s, alternating FLEURS Spanish -> English parallel & OpenSLR English)
    en_biling_pool: list[tuple[np.ndarray, str]] = []
    for spk_key in clean_spks[25:31]:
        for fp_str in manifest["test-clean"][spk_key][:3]:
            fp = Path(fp_str)
            ref_txt = trans_map.get(fp.stem, "")
            clip = _trim_silence(_load_wav_16k_mono(fp))
            if clip.size >= int(2.2 * SAMPLE_RATE) and ref_txt:
                en_biling_pool.append((clip, ref_txt))

    es_biling_pool: list[tuple[np.ndarray, str, str]] = []
    for item in fleurs_list:
        wp = Path(item["wav"])
        if wp.is_file():
            clip = _trim_silence(_load_wav_16k_mono(wp))
            if clip.size >= int(2.2 * SAMPLE_RATE):
                es_biling_pool.append((clip, str(item["es_text"]), str(item["en_ref"])))

    buf_bi = np.zeros(target_5m + 45 * SAMPLE_RATE, dtype=np.float32)
    rttm_bi: list[tuple[float, float, str]] = []
    turns_bi: list[dict[str, Any]] = []
    cursor3 = int(0.4 * SAMPLE_RATE)
    es_i = 0
    en_i = 0
    bi_idx = 0

    while cursor3 < target_5m and es_biling_pool and en_biling_pool:
        # 2 Spanish turns followed by 1 English turn to stress rapid ES<->EN code-switching
        is_spanish = (bi_idx % 3) != 2
        if is_spanish:
            clip, src_txt, en_ref = es_biling_pool[es_i % len(es_biling_pool)]
            es_i += 1
            lang = "es"
            spk_lbl = "ES_HOST"
        else:
            clip, en_txt = en_biling_pool[en_i % len(en_biling_pool)]
            en_i += 1
            src_txt = en_txt
            en_ref = en_txt
            lang = "en"
            spk_lbl = "EN_GUEST"

        gap_s = int(1.18 * SAMPLE_RATE)  # aligns with dual_flush_gap_s = 1.15 s pause boundary
        s_i = cursor3 + gap_s
        e_i = s_i + clip.size
        if e_i >= buf_bi.size:
            break
        buf_bi[s_i:e_i] += clip * 0.85
        s_sec = s_i / float(SAMPLE_RATE)
        e_sec = e_i / float(SAMPLE_RATE)
        rttm_bi.append((s_sec, e_sec, spk_lbl))
        turns_bi.append({
            "start_s": round(s_sec, 3),
            "end_s": round(e_sec, 3),
            "lang": lang,
            "speaker": spk_lbl,
            "source_ref": src_txt,
            "en_ref": en_ref,
        })
        cursor3 = e_i
        bi_idx += 1

    final_bi = np.clip(buf_bi[: cursor3 + int(0.8 * SAMPLE_RATE)], -0.99, 0.99)
    wav_bi = FIXTURES_CACHE_DIR / "bilingual_code_switch_5m.wav"
    rttm_bi_p = FIXTURES_CACHE_DIR / "bilingual_code_switch_5m.rttm"
    sf.write(str(wav_bi), final_bi, SAMPLE_RATE, subtype="PCM_16")
    _write_rttm(rttm_bi_p, "bilingual_code_switch_5m", rttm_bi)

    built = {
        "xspaces_panel_15m": {
            "wav": str(wav_15m),
            "rttm": str(rttm_15m_p),
            "duration_s": round(final_15m.size / float(SAMPLE_RATE), 2),
            "true_speakers": 6,
            "turns": turns_15m,
        },
        "mixed_mic_boom_5m": {
            "wav": str(wav_5m),
            "rttm": str(rttm_5m_p),
            "duration_s": round(final_5m.size / float(SAMPLE_RATE), 2),
            "true_speakers": 4,
            "turns": turns_5m,
        },
        "bilingual_code_switch_5m": {
            "wav": str(wav_bi),
            "rttm": str(rttm_bi_p),
            "duration_s": round(final_bi.size / float(SAMPLE_RATE), 2),
            "true_speakers": 2,
            "turns": turns_bi,
        },
    }
    with meta_out.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(built, indent=2, ensure_ascii=False) + "\n")
    return built


def _parse_rttm(path: Path) -> list[tuple[float, float, str]]:
    segs: list[tuple[float, float, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) >= 8 and parts[0] == "SPEAKER":
            s_t = float(parts[3])
            dur = float(parts[4])
            segs.append((s_t, s_t + dur, parts[7]))
    return segs


def _run_production_diarization_on_fixture(
    pcm_16k: np.ndarray,
    ref_rttm: list[tuple[float, float, str]],
    *,
    model_choice: str,
    asnorm_enabled: bool,
) -> dict[str, Any]:
    """Run full streaming + Pass 2 utterance verification + retroactive Auto-Merge v2 on a fixture."""
    gc.collect()
    merges_log: list[tuple[str, str]] = []
    hyp_turns: list[list[Any]] = []  # [start_s, end_s, speaker_id]
    cur_frame_sp = ""

    def _on_merged(old_id: str, keep_id: str) -> None:
        nonlocal cur_frame_sp
        merges_log.append((old_id, keep_id))
        if cur_frame_sp == old_id:
            cur_frame_sp = keep_id
        for item in hyp_turns:
            if item[2] == old_id:
                item[2] = keep_id

    diar = sp.SpeakerDiarizer(
        threshold=0.52,
        max_speakers=12,
        model_choice=model_choice,
        provider="cuda",
        use_vad=True,
        use_segmentation=True,
        collar_ms=120,
        min_turn_s=0.45,
        ambiguity_margin=0.035,
        enroll_min_quality=0.52,
        asnorm_enabled=asnorm_enabled,
        asnorm_top_k=30,
        strict_cuda=True,
        voiceprints_path=FIXTURES_CACHE_DIR / "_empty_bench_voiceprints.json",
        on_speaker_merged=_on_merged,
    )
    diar.load()
    cohort_loaded = diar._cohort_mat is not None
    t0_wall = time.perf_counter()

    try:
        step = 1600  # 100 ms live audio chunks
        in_utt = False
        utt_start_i = 0
        last_voice_i = 0
        cur_frame_sp = ""
        frame_span_start = 0

        for pos in range(0, pcm_16k.size, step):
            chunk = pcm_16k[pos : pos + step]
            now_s = float(pos + chunk.size) / float(SAMPLE_RATE)
            rms = float(np.sqrt(np.mean(chunk * chunk))) if chunk.size else 0.0
            has_voice = rms >= 0.0085
            sp_now = diar.feed_audio(chunk, now=now_s, sync=True)

            if has_voice:
                if not in_utt:
                    in_utt = True
                    utt_start_i = pos
                    frame_span_start = pos
                    cur_frame_sp = sp_now
                elif sp_now and sp_now != cur_frame_sp:
                    if cur_frame_sp and pos > frame_span_start:
                        hyp_turns.append([
                            frame_span_start / float(SAMPLE_RATE),
                            pos / float(SAMPLE_RATE),
                            cur_frame_sp,
                        ])
                    frame_span_start = pos
                    cur_frame_sp = sp_now
                last_voice_i = pos + chunk.size
            elif in_utt and ((pos + chunk.size - last_voice_i) >= int(0.62 * SAMPLE_RATE)):
                # Utterance boundary reached: close span and trigger Pass 2 full-utterance polish
                eff_sp = cur_frame_sp or sp_now or diar.current_speaker_id
                if eff_sp and last_voice_i > frame_span_start:
                    hyp_turns.append([
                        frame_span_start / float(SAMPLE_RATE),
                        last_voice_i / float(SAMPLE_RATE),
                        eff_sp,
                    ])
                utt_pcm = pcm_16k[utt_start_i:last_voice_i]
                if utt_pcm.size >= SAMPLE_RATE:
                    p2_sp = diar.identify_utterance(utt_pcm)
                    if p2_sp:
                        utt_s_sec = utt_start_i / float(SAMPLE_RATE)
                        # Relabel single-speaker utterance turns (mirroring Pass 2 dominant share guard)
                        overlapping_idxs = [
                            idx for idx, ht in enumerate(hyp_turns)
                            if ht[0] >= utt_s_sec - 1e-3
                        ]
                        distinct_in_utt = {hyp_turns[idx][2] for idx in overlapping_idxs}
                        if len(distinct_in_utt) <= 1:
                            for idx in overlapping_idxs:
                                hyp_turns[idx][2] = p2_sp
                in_utt = False
                cur_frame_sp = ""

        if in_utt and last_voice_i > frame_span_start:
            eff_sp = cur_frame_sp or diar.current_speaker_id
            if eff_sp:
                hyp_turns.append([
                    frame_span_start / float(SAMPLE_RATE),
                    last_voice_i / float(SAMPLE_RATE),
                    eff_sp,
                ])

        active_speakers = len(diar.list_speakers(include_unseen_saved=False))
        cooccur_veto_pairs = sum(
            1 for v in diar._cooccur_veto.values() if int(v) >= diar.COOCCUR_VETO_STRIKES
        )
    finally:
        diar.unload()
        gc.collect()

    wall_s = time.perf_counter() - t0_wall
    dur_s = float(pcm_16k.size) / float(SAMPLE_RATE)
    clean_hyp = [(float(s), float(e), str(lbl)) for s, e, lbl in hyp_turns if lbl and e > s]
    der_stats = compute_nist_der(ref_rttm, clean_hyp, duration_s=dur_s, collar_s=0.25)
    der_stats.update({
        "model_choice": model_choice,
        "asnorm_enabled": bool(asnorm_enabled),
        "cohort_loaded": bool(cohort_loaded),
        "session_speakers_final": active_speakers,
        "auto_merges_fired": len(merges_log),
        "cooccur_veto_pairs": cooccur_veto_pairs,
        "wall_time_s": round(wall_s, 2),
        "diarization_rtf": round(wall_s / max(0.1, dur_s), 4),
    })
    return der_stats


def _eval_mixed_mic_wer_ab(pcm_16k: np.ndarray, turns: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare Pass 1 streaming Parakeet-Unified WER vs Pass 2 Cohere-2B Q4F16 WER on mixed-mic turns."""
    p1_dir = REPO_ROOT / "models" / "parakeet-unified-en-0.6b-streaming-240ms"
    cohere_dir = REPO_ROOT / "models" / "refiner" / "cohere-transcribe-2.0"

    packs = tf.list_vocab_packs()
    cfg = gui_config.OverlayConfig(enabled_vocab_packs=[p.pack_id for p in packs])
    rules = tf.parse_custom_vocab(tf.resolve_effective_vocab_text(cfg))

    # Evaluate on the first 24 turns (~2.5 min across all 4 speakers & both studio/quiet-boom channels)
    eval_turns = turns[:24]
    p1_hyps: list[str] = []
    p1_step_ms: list[float] = []

    eng = ParakeetUnifiedEngine(p1_dir, provider="cuda", right_frames=16, min_chunks=1, use_agc=True)
    eng.load()
    try:
        for t_meta in eval_turns:
            s_i = max(0, int(round(float(t_meta["start_s"]) * SAMPLE_RATE)))
            e_i = min(pcm_16k.size, int(round(float(t_meta["end_s"]) * SAMPLE_RATE)))
            clip = pcm_16k[s_i:e_i]
            eng.reset()
            words: list[str] = []
            for pos in range(0, clip.size, 1600):
                t_s0 = time.perf_counter()
                res = eng.feed(clip[pos : pos + 1600], sample_rate=SAMPLE_RATE)
                p1_step_ms.append((time.perf_counter() - t_s0) * 1000.0)
                if res.committed:
                    words.extend(res.committed)
            fl = eng.flush()
            if fl.committed:
                words.extend(fl.committed)
            raw_p1 = " ".join(w for w in words if not tf.is_filler(w))
            p1_hyps.append(tf.normalize_surface_text(rules.apply(raw_p1)))
    finally:
        eng.unload()
    del eng
    gc.collect()

    p2_hyps: list[str] = []
    p2_ms: list[float] = []
    diff_guard_rollbacks = 0
    if cr.CohereTranscribeOnnx.resolve_onnx_paths(cohere_dir, "q4f16") is not None:
        runner = cr.CohereTranscribeOnnx(
            model_dir=cohere_dir,
            precision="q4f16",
            provider="cuda",
            language="en",
            transcript_mode="clean",
        )
        runner.load()
        try:
            runner.recognize(np.zeros(SAMPLE_RATE, dtype=np.float32), sample_rate=SAMPLE_RATE)
            for idx, t_meta in enumerate(eval_turns):
                s_i = max(0, int(round(float(t_meta["start_s"]) * SAMPLE_RATE)))
                e_i = min(pcm_16k.size, int(round(float(t_meta["end_s"]) * SAMPLE_RATE)))
                clip = pcm_16k[s_i:e_i]
                t0 = time.perf_counter()
                raw_p2 = runner.recognize(clip, sample_rate=SAMPLE_RATE, language="en")
                p2_ms.append((time.perf_counter() - t0) * 1000.0)
                cand_p2 = tf.normalize_surface_text(rules.lock_canonical_terms(p1_hyps[idx], raw_p2))
                if tf.passes_refiner_diff_guard(
                    p1_hyps[idx], cand_p2, min_retention=0.40, source_language="en", rules=rules
                ):
                    p2_hyps.append(cand_p2)
                else:
                    diff_guard_rollbacks += 1
                    p2_hyps.append(p1_hyps[idx])
        finally:
            runner.unload()
            gc.collect()
    else:
        p2_hyps = list(p1_hyps)

    p1_err = p1_tot = 0
    p2_err = p2_tot = 0
    boom_p1_err = boom_p2_err = boom_tot = 0
    for idx, t_meta in enumerate(eval_turns):
        ref_t = str(t_meta["ref_text"])
        e1, n1 = _word_error_counts(ref_t, p1_hyps[idx])
        e2, n2 = _word_error_counts(ref_t, p2_hyps[idx])
        p1_err += e1
        p1_tot += n1
        p2_err += e2
        p2_tot += n2
        if t_meta.get("channel") == "quiet_boom_phone":
            boom_p1_err += e1
            boom_p2_err += e2
            boom_tot += n1

    p1_wer = (float(p1_err) / float(max(1, p1_tot))) * 100.0
    p2_wer = (float(p2_err) / float(max(1, p2_tot))) * 100.0
    boom_p1_wer = (float(boom_p1_err) / float(max(1, boom_tot))) * 100.0
    boom_p2_wer = (float(boom_p2_err) / float(max(1, boom_tot))) * 100.0
    return {
        "evaluated_turns": len(eval_turns),
        "reference_words": p1_tot,
        "pass1_streaming_wer_pct": round(p1_wer, 2),
        "pass2_cohere_2b_wer_pct": round(p2_wer, 2),
        "wer_delta_pct_pts": round(p2_wer - p1_wer, 2),
        "quiet_boom_pass1_wer_pct": round(boom_p1_wer, 2),
        "quiet_boom_pass2_wer_pct": round(boom_p2_wer, 2),
        "pass1_step_100ms_p50_ms": round(_pct(p1_step_ms, 50), 2),
        "pass1_step_100ms_p95_ms": round(_pct(p1_step_ms, 95), 2),
        "pass2_turn_p50_ms": round(_pct(p2_ms, 50), 2),
        "pass2_turn_p95_ms": round(_pct(p2_ms, 95), 2),
        "diff_guard_rollbacks": diff_guard_rollbacks,
    }


def _eval_bilingual_canary_ast(pcm_16k: np.ndarray, turns: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate Canary-1B-v2 joint B=2 ASR+AST lag, B=4 offline batching, and chrF++ on ES/EN turns."""
    canary_dir = REPO_ROOT / "models" / "refiner" / "nemo-canary-1b-v2"
    if not (canary_dir / "encoder-model.onnx").is_file():
        return {"status": "SKIPPED_CANARY_NOT_INSTALLED"}

    gc.collect()
    tr = rf.TranscriptRefiner(
        provider="cuda",
        model_kind="canary-1b",
        precision="fp32",
        source_language="auto",
        dual_subtitles_enabled=True,
        target_language="en",
        dual_translator="canary_ast",
        refine_timeout_s=10.0,
    )
    tr.load()
    try:
        # Warmup joint B=2 path
        tr._refine_and_optional_canary_ast(np.zeros(SAMPLE_RATE * 2, dtype=np.float32), want_ast=True)

        joint_ms: list[float] = []
        es_refs: list[str] = []
        es_hyps: list[str] = []
        all_refs: list[str] = []
        all_hyps: list[str] = []
        es_clips: list[np.ndarray] = []

        for t_meta in turns:
            s_i = max(0, int(round(float(t_meta["start_s"]) * SAMPLE_RATE)))
            e_i = min(pcm_16k.size, int(round(float(t_meta["end_s"]) * SAMPLE_RATE)))
            clip = pcm_16k[s_i:e_i]
            t0 = time.perf_counter()
            asr_txt, ast_txt, _tgt = tr._refine_and_optional_canary_ast(clip, want_ast=True)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            joint_ms.append(dt_ms)

            hyp_en = ast_txt if ast_txt else asr_txt
            ref_en = str(t_meta["en_ref"])
            # OpenSLR English references are uppercase unpunctuated; compare EN code-switch turns case-insensitively
            if t_meta.get("lang") == "en" and ref_en.isupper():
                all_refs.append(ref_en.lower())
                all_hyps.append(hyp_en.lower())
            else:
                all_refs.append(ref_en)
                all_hyps.append(hyp_en)
            if t_meta.get("lang") == "es":
                es_refs.append(ref_en)
                es_hyps.append(hyp_en)
                es_clips.append(clip)

        # Measure duration-sorted dynamic offline batching (B=4) on the Spanish utterances
        t_b0 = time.perf_counter()
        batch_outs = tr.translate_audio_batch_offline(es_clips, max_batch_size=4)
        batch_total_ms = (time.perf_counter() - t_b0) * 1000.0
        batch_hyps = [o[0] if o[0] else "" for o in batch_outs]
    finally:
        tr.unload()
        gc.collect()

    flush_gap_ms = 1150.0  # dual_flush_gap_s = 1.15 s
    p50_infer = _pct(joint_ms, 50)
    p95_infer = _pct(joint_ms, 95)
    return {
        "status": "OK",
        "total_turns": len(turns),
        "spanish_turns": len(es_refs),
        "english_turns": len(turns) - len(es_refs),
        "joint_b2_infer_p50_ms": round(p50_infer, 2),
        "joint_b2_infer_p95_ms": round(p95_infer, 2),
        "end_to_end_subtitle_lag_p50_ms": round(flush_gap_ms + p50_infer, 2),
        "end_to_end_subtitle_lag_p95_ms": round(flush_gap_ms + p95_infer, 2),
        "offline_batch4_ms_per_turn": round(batch_total_ms / float(max(1, len(es_clips))), 2),
        "es_to_en_joint_chrf_pp": _corpus_chrf_pp(es_refs, es_hyps),
        "es_to_en_batch4_chrf_pp": _corpus_chrf_pp(es_refs, batch_hyps),
        "all_code_switched_turns_chrf_pp": _corpus_chrf_pp(all_refs, all_hyps),
    }


def _eval_local_real_captures() -> list[dict[str, Any]]:
    """Profile real local workspace captures (including IEEE float32 youtube_capture.wav)."""
    captures = [
        REPO_ROOT / "bench_results" / "youtube_capture.wav",
        REPO_ROOT / "transcripts" / "clips" / "clip-20261224-150546.wav",
    ]
    found = [p for p in captures if p.is_file()]
    if not found:
        return []

    out: list[dict[str, Any]] = []
    for choice in ("redimnet2_b6", "redimnet2_plus"):
        diar = sp.SpeakerDiarizer(
            threshold=0.52,
            max_speakers=8,
            model_choice=choice,
            provider="cuda",
            use_vad=True,
            asnorm_enabled=True,
            strict_cuda=True,
            voiceprints_path=FIXTURES_CACHE_DIR / "_empty_bench_voiceprints.json",
        )
        diar.load()
        try:
            for cap_p in found:
                diar.reset(keep_saved=False)
                pcm = _load_wav_16k_mono(cap_p)
                t0 = time.perf_counter()
                for pos in range(0, pcm.size, 1600):
                    diar.feed_audio(
                        pcm[pos : pos + 1600],
                        now=float(pos + 1600) / float(SAMPLE_RATE),
                        sync=True,
                    )
                emb, q = diar.extract_embedding_with_quality(pcm)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                out.append({
                    "clip": cap_p.name,
                    "duration_s": round(pcm.size / float(SAMPLE_RATE), 2),
                    "model": choice,
                    "cohort_loaded": diar._cohort_mat is not None,
                    "detected_speakers": len(diar.list_speakers(include_unseen_saved=False)),
                    "snr_quality": round(float(q), 3),
                    "embedding_valid": emb is not None,
                    "process_ms": round(dt_ms, 2),
                })
        finally:
            diar.unload()
            gc.collect()
    return out


def _bench_speaker_model(model_choice: str, pcm_16k: np.ndarray, iters: int) -> dict[str, Any]:
    gc.collect()
    _, vram_before, _ = _query_gpu_mem_mib()
    d = sp.SpeakerDiarizer(
        threshold=0.52,
        max_speakers=8,
        model_choice=model_choice,
        provider="cuda",
        use_vad=False,
        asnorm_enabled=True,
        strict_cuda=True,
    )
    t_load0 = time.perf_counter()
    d.load()
    load_s = time.perf_counter() - t_load0
    _, vram_loaded, _ = _query_gpu_mem_mib()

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

    t_vec = np.arange(pcm_16k.size, dtype=np.float32) / float(SAMPLE_RATE)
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
        "asnorm_cohort_speakers": int(d._cohort_mat.shape[0]) if d._cohort_mat is not None else 0,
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
    runner.recognize(np.zeros(SAMPLE_RATE, dtype=np.float32), sample_rate=SAMPLE_RATE)
    _, vram_after_warm, _ = _query_gpu_mem_mib()

    runs_ms: list[float] = []
    text_out = ""
    n_it = max(3, min(iters, 5))
    for _ in range(n_it):
        t0 = time.perf_counter()
        text_out = runner.recognize(pcm_16k, sample_rate=SAMPLE_RATE, language="en")
        runs_ms.append((time.perf_counter() - t0) * 1000.0)
    dur_s = float(pcm_16k.size) / float(SAMPLE_RATE)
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
            "corpus_wer": "NEEDS_FIXTURE (supply --fixtures-dir or --run-xspaces-suite)",
            "corpus_der": "NEEDS_FIXTURE (supply --fixtures-dir or --run-xspaces-suite)",
            "corpus_ast_chrf": "NEEDS_FIXTURE (supply --fixtures-dir or --run-xspaces-suite)",
        }
    wavs = sorted([
        p for p in fixtures_dir.iterdir()
        if p.is_file() and p.suffix.lower() in (".wav", ".flac", ".ogg")
    ])
    if not wavs:
        return {"status": "EMPTY_FIXTURES_DIR", "path": str(fixtures_dir)}
    cohere_dir = REPO_ROOT / "models" / "refiner" / "cohere-transcribe-2.0"
    runner = None
    if cr.CohereTranscribeOnnx.resolve_onnx_paths(cohere_dir, "q4f16") is not None:
        runner = cr.CohereTranscribeOnnx(cohere_dir, precision="q4f16", provider="cuda")
        runner.load()
    wers: list[float] = []
    ders: list[float] = []
    chrfs: list[float] = []
    try:
        for wp in wavs:
            pcm = _load_wav_16k_mono(wp)
            ref_p = wp.with_suffix(".ref.txt")
            rttm_p = wp.with_suffix(".rttm")
            tr_p = wp.with_suffix(".tr.txt")
            if runner is not None and ref_p.is_file():
                hyp = runner.recognize(pcm, sample_rate=SAMPLE_RATE)
                wers.append(_word_error_rate(ref_p.read_text(encoding="utf-8"), hyp))
            if rttm_p.is_file():
                d_res = _run_production_diarization_on_fixture(
                    pcm,
                    _parse_rttm(rttm_p),
                    model_choice="redimnet2_plus",
                    asnorm_enabled=True,
                )
                ders.append(float(d_res["der_pct"]))
            if tr_p.is_file() and ref_p.is_file():
                chrfs.append(_corpus_chrf_pp([tr_p.read_text(encoding="utf-8")], [ref_p.read_text(encoding="utf-8")]))
    finally:
        if runner is not None:
            runner.unload()
    return {
        "wav_count": len(wavs),
        "corpus_wer": round(float(np.mean(wers)), 4) if wers else "NEEDS_REF_TXT",
        "corpus_der_pct": round(float(np.mean(ders)), 2) if ders else "NEEDS_RTTM_LABELS",
        "corpus_ast_chrf_pp": round(float(np.mean(chrfs)), 2) if chrfs else "NEEDS_TRANSLATION_REFS",
    }


def _render_xspaces_suite_markdown(report: dict[str, Any]) -> str:
    xs = report["xspaces_suite"]
    cohort_n = int(
        report.get("speaker_ab", {}).get("redimnet2_plus", {}).get("asnorm_cohort_speakers", 146) or 146
    )
    lines = [
        "# Real-Audio X Spaces, Mixed-Mic & Bilingual A/B Benchmark Report",
        "",
        f"- Generated: `{datetime.now().isoformat(timespec='seconds')}`",
        f"- GPU: `{report['gpu']}` (`{report['total_vram_mib']} MiB` total VRAM)",
        f"- AS-Norm Cohort: `{cohort_n}` multi-condition centroids (`73` clean + `73` X Spaces codec-augmented from `73` disjoint OpenSLR `dev-clean` + `dev-other` speakers, `K = 30`, `allow_pickle=False`)",
        "- DER Protocol: NIST `0.25 s` boundary collar, multi-speaker crosstalk overlaps included (`20 ms` grid, exact Hungarian speaker mapping)",
        "",
        "## 1. Multi-Speaker Diarization Error Rate (DER) & Convergence",
        "",
        "| Fixture | Duration (s) | True Spk | Model Config | Pred Spk | Auto-Merges | Co-Occur Vetoes | Miss % | FA % | Confusion % | Total DER % | RTF |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for fix_name in ("xspaces_panel_15m", "mixed_mic_boom_5m"):
        f_data = xs[fix_name]
        for row in f_data["diarization_ab"]:
            label = f"`{row['model_choice']}`" + (" + AS-Norm" if row["asnorm_enabled"] else " (Raw/Cal)")
            lines.append(
                f"| `{fix_name}` | {f_data['duration_s']} | {row['ref_speakers']} | {label} | "
                f"{row['session_speakers_final']} | {row['auto_merges_fired']} | {row['cooccur_veto_pairs']} | "
                f"{row['miss_pct']:.2f}% | {row['false_alarm_pct']:.2f}% | {row['confusion_pct']:.2f}% | "
                f"**{row['der_pct']:.2f}%** | {row['diarization_rtf']:.4f} |"
            )

    wer = xs["mixed_mic_boom_5m"]["asr_wer_ab"]
    lines += [
        "",
        "## 2. Pass 1 Streaming vs Pass 2 Cohere-2B Q4F16 WER (`mixed_mic_boom_5m`)",
        "",
        "| Turns | Ref Words | Pass 1 Streaming WER | Pass 2 Cohere-2B WER | WER Delta | Quiet-Boom Pass 1 WER | Quiet-Boom Pass 2 WER | Pass 1 Step p50/p95 (ms) | Pass 2 Turn p50/p95 (ms) | Diff-Guard Rollbacks |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| {wer['evaluated_turns']} | {wer['reference_words']} | {wer['pass1_streaming_wer_pct']:.2f}% | "
        f"**{wer['pass2_cohere_2b_wer_pct']:.2f}%** | **{wer['wer_delta_pct_pts']:+.2f} pp** | "
        f"{wer['quiet_boom_pass1_wer_pct']:.2f}% | **{wer['quiet_boom_pass2_wer_pct']:.2f}%** | "
        f"{wer['pass1_step_100ms_p50_ms']:.2f} / {wer['pass1_step_100ms_p95_ms']:.2f} | "
        f"{wer['pass2_turn_p50_ms']:.2f} / {wer['pass2_turn_p95_ms']:.2f} | {wer['diff_guard_rollbacks']} |",
    ]

    ast = xs["bilingual_code_switch_5m"]["canary_ast"]
    if ast.get("status") == "OK":
        lines += [
            "",
            "## 3. Bilingual ES/EN Dual-Language Subtitles (`bilingual_code_switch_5m`, Canary-1B-v2)",
            "",
            "| Total Turns (ES / EN) | Joint B=2 Infer p50 / p95 (ms) | End-to-End Subtitle Lag p50 / p95 (ms) | Offline Batch-4 (ms/turn) | ES->EN Joint chrF++ | ES->EN Batch-4 chrF++ | All Code-Switched chrF++ |",
            "|---:|---:|---:|---:|---:|---:|---:|",
            f"| {ast['total_turns']} ({ast['spanish_turns']} / {ast['english_turns']}) | "
            f"{ast['joint_b2_infer_p50_ms']:.2f} / {ast['joint_b2_infer_p95_ms']:.2f} | "
            f"**{ast['end_to_end_subtitle_lag_p50_ms']:.2f} / {ast['end_to_end_subtitle_lag_p95_ms']:.2f}** | "
            f"{ast['offline_batch4_ms_per_turn']:.2f} | **{ast['es_to_en_joint_chrf_pp']:.2f}** | "
            f"{ast['es_to_en_batch4_chrf_pp']:.2f} | **{ast['all_code_switched_turns_chrf_pp']:.2f}** |",
        ]

    caps = xs.get("local_real_captures") or []
    if caps:
        lines += [
            "",
            "## 4. Local Workspace Real-Audio Capture Sanity (incl. IEEE Float32 WAV)",
            "",
            "| Clip | Duration (s) | Model | Cohort Loaded | Detected Spk | SNR Quality | Process Time (ms) |",
            "|---|---:|---|---|---:|---:|---:|",
        ]
        for c in caps:
            lines.append(
                f"| `{c['clip']}` | {c['duration_s']} | `{c['model']}` | `{c['cohort_loaded']}` | "
                f"{c['detected_speakers']} | {c['snr_quality']:.3f} | {c['process_ms']:.2f} |"
            )
    return "\n".join(lines) + "\n"


def _default_speech_pcm_16k() -> tuple[np.ndarray, str]:
    if DEFAULT_TEST_WAV.is_file():
        return (
            _load_wav_16k_mono(DEFAULT_TEST_WAV),
            "models/parakeet-unified-en-0.6b-streaming-240ms/test_wavs/0.wav",
        )
    t = np.arange(4 * SAMPLE_RATE, dtype=np.float32) / float(SAMPLE_RATE)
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
    ap.add_argument("--run-xspaces-suite", action="store_true", help="Build and evaluate the 3 real-audio Issue #18 X Spaces fixtures")
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--json-out", type=Path, default=None)
    ap.add_argument("--md-out", type=Path, default=None)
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
        "sample_duration_s": round(float(pcm.size) / float(SAMPLE_RATE), 2),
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

    if args.run_xspaces_suite:
        print(f"[suite] Assembling/loading 3 real-audio Issue #18 fixtures in {CACHE_ROOT} ...", flush=True)
        fixtures = ensure_issue18_fixtures()
        suite_out: dict[str, Any] = {}

        for fix_key in ("xspaces_panel_15m", "mixed_mic_boom_5m"):
            f_meta = fixtures[fix_key]
            fix_pcm = _load_wav_16k_mono(Path(f_meta["wav"]))
            fix_rttm = _parse_rttm(Path(f_meta["rttm"]))
            diar_rows: list[dict[str, Any]] = []
            for m_choice, use_asn in (
                ("redimnet2_b6", False),
                ("redimnet2_b6", True),
                ("redimnet2_plus", False),
                ("redimnet2_plus", True),
            ):
                print(f"[suite] {fix_key}: running {m_choice} (asnorm={use_asn}) ...", flush=True)
                row = _run_production_diarization_on_fixture(
                    fix_pcm,
                    fix_rttm,
                    model_choice=m_choice,
                    asnorm_enabled=use_asn,
                )
                print(
                    f"  -> DER={row['der_pct']:.2f}% (miss={row['miss_pct']:.2f}%, "
                    f"fa={row['false_alarm_pct']:.2f}%, conf={row['confusion_pct']:.2f}%), "
                    f"spk={row['session_speakers_final']}/{row['ref_speakers']}, "
                    f"merges={row['auto_merges_fired']}",
                    flush=True,
                )
                diar_rows.append(row)

            entry_out: dict[str, Any] = {
                "duration_s": f_meta["duration_s"],
                "true_speakers": f_meta["true_speakers"],
                "turn_count": len(f_meta["turns"]),
                "diarization_ab": diar_rows,
            }
            if fix_key == "mixed_mic_boom_5m":
                print("[suite] mixed_mic_boom_5m: running Pass 1 vs Pass 2 Cohere-2B Q4F16 WER ...", flush=True)
                entry_out["asr_wer_ab"] = _eval_mixed_mic_wer_ab(fix_pcm, f_meta["turns"])
            suite_out[fix_key] = entry_out

        bi_meta = fixtures["bilingual_code_switch_5m"]
        bi_pcm = _load_wav_16k_mono(Path(bi_meta["wav"]))
        print("[suite] bilingual_code_switch_5m: running Canary-1B-v2 joint B=2 AST & chrF++ ...", flush=True)
        suite_out["bilingual_code_switch_5m"] = {
            "duration_s": bi_meta["duration_s"],
            "turn_count": len(bi_meta["turns"]),
            "canary_ast": _eval_bilingual_canary_ast(bi_pcm, bi_meta["turns"]),
        }
        suite_out["local_real_captures"] = _eval_local_real_captures()
        report["xspaces_suite"] = suite_out
    else:
        report["fixture_metrics"] = _eval_optional_fixtures(args.fixtures_dir)

    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    print(rendered, flush=True)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        with args.json_out.open("w", encoding="utf-8", newline="\n") as f:
            f.write(rendered + "\n")
    if args.md_out is not None and "xspaces_suite" in report:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        md_txt = _render_xspaces_suite_markdown(report)
        with args.md_out.open("w", encoding="utf-8", newline="\n") as f:
            f.write(md_txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
