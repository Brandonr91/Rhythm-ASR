"""Pure-ONNX Multilingual Streaming Pass 1 Feasibility Benchmark (Issue #19).

Compares the production buffered-streaming English Pass 1 engine
(`ParakeetUnifiedEngine` on `parakeet-unified-en-0.6b-streaming-240ms` at
80 / 160 / 240 ms steps) against buffered sliding-window multilingual
`Parakeet-TDT-0.6B-v3` (`INT8` and `FP32` 25-language FastConformer-TDT ONNX
weights with 3.2 s / 5.6 s fixed-padded CUDA windows and LocalAgreement-2
prefix stabilization) on unseen LibriSpeech English (`test-clean` +
`test-other`) and CC-BY-4.0 `google/fleurs` Spanish utterances.

Hard promotion gates (from Issue #19 / INV-CORE [AUDIO-ASR]):
  1. Streaming GPU step latency p95 <= 40.0 ms
  2. English streaming WER delta <= +0.20 percentage points vs production default
  3. Zero PyTorch imports, $0 local execution, isolated per-PID CUDA VRAM metering
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import soxr

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cuda_env import configure_cuda_dlls, cuda_ort_providers
from engine import SAMPLE_RATE, ParakeetUnifiedEngine

STEP_P95_GATE_MS = 40.0
EN_WER_DELTA_GATE_PP = 0.20
DEFAULT_CACHE_ROOT = Path(
    os.environ.get("RHYTHM_BENCH_CACHE")
    or os.environ.get("PARAKEET_BENCH_CACHE")
    or str(Path.home() / ".cache" / "rhythm-asr-bench")
)


class _NvmlMemoryInfo(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class _NvmlProcessInfoV2(ctypes.Structure):
    _fields_ = [
        ("pid", ctypes.c_uint),
        ("usedGpuMemory", ctypes.c_ulonglong),
        ("gpuInstanceId", ctypes.c_uint),
        ("computeInstanceId", ctypes.c_uint),
    ]


class ProcessVramSampler:
    """Measures isolated subprocess CUDA VRAM via NVML per-PID or WDDM device delta."""

    def __init__(self, pid: int | None = None) -> None:
        self.pid = int(pid if pid is not None else os.getpid())
        self._nvml: Any = None
        self._handle = ctypes.c_void_p()
        try:
            nvml_path = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvml.dll"
            if nvml_path.is_file():
                lib = ctypes.WinDLL(str(nvml_path))
                if lib.nvmlInit_v2() == 0 and lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(self._handle)) == 0:
                    self._nvml = lib
        except Exception:
            self._nvml = None
        self.base_device_mib = self._query_device_used_mib()
        self.peak_device_mib = self.base_device_mib
        self.peak_pid_mib = 0.0

    def _query_device_used_mib(self) -> float:
        if self._nvml is not None:
            try:
                mem = _NvmlMemoryInfo()
                if self._nvml.nvmlDeviceGetMemoryInfo(self._handle, ctypes.byref(mem)) == 0:
                    return float(mem.used) / (1024.0 * 1024.0)
            except Exception:
                pass
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True,
                timeout=4.0,
            ).strip()
            if out:
                return float(out.splitlines()[0].strip())
        except Exception:
            pass
        return 0.0

    def query_current_mib(self) -> float:
        dev_mib = self._query_device_used_mib()
        if dev_mib > self.peak_device_mib:
            self.peak_device_mib = dev_mib

        if self._nvml is not None:
            try:
                count = ctypes.c_uint(64)
                arr = (_NvmlProcessInfoV2 * 64)()
                rc = self._nvml.nvmlDeviceGetComputeRunningProcesses_v2(
                    self._handle, ctypes.byref(count), arr
                )
                if rc == 0:
                    for i in range(int(count.value)):
                        if int(arr[i].pid) == self.pid:
                            used_b = int(arr[i].usedGpuMemory)
                            if 0 < used_b < (1 << 50):
                                mib = used_b / (1024.0 * 1024.0)
                                if mib > self.peak_pid_mib:
                                    self.peak_pid_mib = mib
                                return mib
            except Exception:
                pass
        return max(0.0, self.peak_device_mib - self.base_device_mib)

    @property
    def peak_mib(self) -> float:
        if self.peak_pid_mib > 0.0:
            return self.peak_pid_mib
        return max(0.0, self.peak_device_mib - self.base_device_mib)


def query_gpu_name() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            text=True,
            timeout=4.0,
        ).strip()
        return out.splitlines()[0].strip() if out else "CUDA GPU"
    except Exception:
        return "CUDA GPU"


def load_mono_16k(path: Path) -> np.ndarray:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1).astype(np.float32, copy=False)
    if int(sr) != SAMPLE_RATE and audio.size > 0:
        audio = soxr.resample(audio, int(sr), SAMPLE_RATE).astype(np.float32, copy=False)
    return np.ascontiguousarray(audio, dtype=np.float32)


def estimate_speech_bounds_s(pcm: np.ndarray, sr: int = SAMPLE_RATE) -> tuple[float, float]:
    """Return (speech_start_s, speech_end_s) using 20 ms RMS energy frames."""
    total_s = float(pcm.size) / float(sr)
    frame = max(1, sr // 50)
    n_frames = pcm.size // frame
    if n_frames < 3:
        return 0.0, total_s
    trimmed = pcm[: n_frames * frame].reshape(n_frames, frame)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=1))
    peak_rms = float(np.max(rms)) if rms.size else 0.0
    if peak_rms <= 1e-5:
        return 0.0, total_s
    thr = max(0.004, peak_rms * 0.10)
    idx = np.flatnonzero(rms >= thr)
    if idx.size == 0:
        return 0.0, total_s
    start_s = float(idx[0] * frame) / float(sr)
    end_s = min(total_s, float((idx[-1] + 1) * frame) / float(sr))
    if end_s <= start_s + 0.15:
        return 0.0, total_s
    return start_s, end_s


_APOS_RE = re.compile(r"[\u2018\u2019\u02bc`]")
_TOKEN_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)*", re.UNICODE)


def normalize_words(text: str) -> list[str]:
    norm = unicodedata.normalize("NFKC", text or "").lower()
    norm = _APOS_RE.sub("'", norm)
    return _TOKEN_RE.findall(norm)


def levenshtein_distance(ref: list[str], hyp: list[str]) -> tuple[int, int]:
    """Return (edit_distance, len(ref))."""
    n = len(ref)
    m = len(hyp)
    if n == 0:
        return m, 0
    if m == 0:
        return n, n
    prev = list(range(m + 1))
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        curr[0] = i
        rw = ref[i - 1]
        for j in range(1, m + 1):
            cost = 0 if rw == hyp[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,
                curr[j - 1] + 1,
                prev[j - 1] + cost,
            )
        prev, curr = curr, prev
    return prev[m], n


def norm_anchor_token(word: str) -> str:
    toks = normalize_words(word)
    return "".join(toks)


class SlidingWindowTdtStreamer:
    """Fixed-shape CUDA sliding-window streamer for Parakeet-TDT-0.6B-v3 with LocalAgreement-2."""

    def __init__(
        self,
        model_dir: Path,
        precision: str,
        window_s: float,
        step_ms: int,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.precision = precision
        self.window_s = float(window_s)
        self.step_ms = int(step_ms)
        self.window_samples = int(round(self.window_s * SAMPLE_RATE))
        self.step_samples = int(round((self.step_ms / 1000.0) * SAMPLE_RATE))
        self.active_provider = ""
        self._model: Any = None
        self._fixed_buf = np.zeros(self.window_samples, dtype=np.float32)
        self.reset()

    def load(self) -> float:
        configure_cuda_dlls()
        import onnx_asr
        import onnxruntime as ort

        t0 = time.perf_counter()
        ort.preload_dlls()
        ort.set_default_logger_severity(3)
        avail = ort.get_available_providers()
        if "CUDAExecutionProvider" not in avail:
            raise RuntimeError(f"CUDAExecutionProvider unavailable: {avail}")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        opts.enable_mem_pattern = False
        opts.enable_cpu_mem_arena = False
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opts.add_session_config_entry("session.inter_op.allow_spinning", "0")

        providers = cuda_ort_providers()
        quant = None if self.precision == "fp32" else self.precision
        self._model = onnx_asr.load_model(
            "nemo-parakeet-tdt-0.6b-v3",
            path=self.model_dir,
            quantization=quant,
            sess_options=opts,
            providers=providers,
        )
        inner = getattr(self._model, "asr", self._model)
        self.active_provider = "CUDAExecutionProvider"
        for attr in ("_encoder", "_model", "_session", "_decoder"):
            sess = getattr(inner, attr, None)
            if sess is not None and hasattr(sess, "get_providers"):
                eps = sess.get_providers()
                if eps:
                    self.active_provider = str(eps[0])
                    break
        if self.active_provider != "CUDAExecutionProvider":
            raise RuntimeError(f"TDT-v3 failed to bind CUDAExecutionProvider (got {self.active_provider})")

        # Warm up exact fixed window tensor shape twice so cuDNN conv cache is locked
        self._fixed_buf.fill(0.0)
        self._model.recognize(self._fixed_buf, sample_rate=SAMPLE_RATE)
        self._model.recognize(self._fixed_buf, sample_rate=SAMPLE_RATE)
        self.reset()
        return time.perf_counter() - t0

    def reset(self) -> None:
        self._rolling = np.zeros(0, dtype=np.float32)
        self._total_samples = 0
        self._prev_words: list[str] = []
        self._prev_norms: list[str] = []
        self._last_words: list[str] = []
        self._last_norms: list[str] = []
        self._committed_words: list[str] = []
        self._committed_norms: list[str] = []

    def recognize_offline(self, pcm: np.ndarray) -> str:
        """Full-utterance offline pass (accuracy upper bound without sliding-window truncation)."""
        res = self._model.recognize(pcm, sample_rate=SAMPLE_RATE)
        return str(res).strip() if res is not None else ""

    @staticmethod
    def _anchor_after_committed(committed_norms: list[str], seq_norms: list[str], slid: bool) -> int:
        """Find index in `seq_norms` immediately after the committed prefix/tail."""
        if not committed_norms or not seq_norms:
            return 0
        if not slid:
            # Window still contains utterance start: direct prefix advance
            k = min(len(committed_norms), len(seq_norms))
            i = 0
            while i < k and committed_norms[i] == seq_norms[i]:
                i += 1
            if i == len(committed_norms):
                return i
        # Sliding-window tail anchor: search rightmost suffix of committed_norms inside seq_norms
        tail = committed_norms[-10:]
        m = len(tail)
        max_ngram = min(5, m, len(seq_norms))
        for n in range(max_ngram, 1, -1):
            needle = tail[m - n :]
            for j in range(len(seq_norms) - n, -1, -1):
                if seq_norms[j : j + n] == needle:
                    return j + n
        # Single-token fallback against the very last committed token near left half of window
        last_tok = tail[-1]
        if last_tok:
            search_cap = min(len(seq_norms), 12)
            for j in range(search_cap - 1, -1, -1):
                if seq_norms[j] == last_tok:
                    return j + 1
        return 0

    def step(self, chunk: np.ndarray) -> list[str]:
        if chunk.size == 0:
            return []
        self._total_samples += int(chunk.size)
        if self._rolling.size == 0:
            self._rolling = chunk.copy()
        else:
            self._rolling = np.concatenate([self._rolling, chunk])
        if self._rolling.size > self.window_samples:
            self._rolling = self._rolling[-self.window_samples :]

        self._fixed_buf.fill(0.0)
        n_cur = self._rolling.size
        self._fixed_buf[self.window_samples - n_cur :] = self._rolling

        raw = self._model.recognize(self._fixed_buf, sample_rate=SAMPLE_RATE)
        text = str(raw).strip() if raw is not None else ""
        raw_tokens = [w for w in text.split() if norm_anchor_token(w)]
        curr_norms = [norm_anchor_token(w) for w in raw_tokens]

        slid = self._total_samples > self.window_samples
        # Drop first token when window has slid and nothing committed yet, guarding partial left-edge word
        if slid and not self._committed_norms and len(raw_tokens) > 1:
            raw_tokens = raw_tokens[1:]
            curr_norms = curr_norms[1:]

        emitted: list[str] = []
        if self._prev_norms and curr_norms:
            c_idx = self._anchor_after_committed(self._committed_norms, curr_norms, slid)
            p_idx = self._anchor_after_committed(self._committed_norms, self._prev_norms, slid)

            # If window slid and committed anchor scrolled completely out of curr_norms, align prev & curr directly
            if slid and c_idx == 0 and self._committed_norms:
                # Avoid re-emitting tokens that already appear in recent committed tail
                recent_set = set(self._committed_norms[-6:])
                while c_idx < len(curr_norms) and curr_norms[c_idx] in recent_set:
                    c_idx += 1
                while p_idx < len(self._prev_norms) and self._prev_norms[p_idx] in recent_set:
                    p_idx += 1

            p_rem = self._prev_norms[p_idx:]
            c_rem = curr_norms[c_idx:]
            lcp = 0
            lim = min(len(p_rem), len(c_rem))
            while lcp < lim and p_rem[lcp] == c_rem[lcp]:
                lcp += 1
            if lcp > 0:
                emitted = raw_tokens[c_idx : c_idx + lcp]
                self._committed_words.extend(emitted)
                self._committed_norms.extend(curr_norms[c_idx : c_idx + lcp])

        self._prev_words = raw_tokens
        self._prev_norms = curr_norms
        self._last_words = raw_tokens
        self._last_norms = curr_norms
        return emitted

    def flush(self) -> list[str]:
        if not self._last_words:
            return []
        slid = self._total_samples > self.window_samples
        c_idx = self._anchor_after_committed(self._committed_norms, self._last_norms, slid)
        if slid and c_idx == 0 and self._committed_norms:
            recent_set = set(self._committed_norms[-6:])
            while c_idx < len(self._last_norms) and self._last_norms[c_idx] in recent_set:
                c_idx += 1
        rem = self._last_words[c_idx:]
        if rem:
            self._committed_words.extend(rem)
            self._committed_norms.extend(self._last_norms[c_idx:])
        self._last_words = []
        self._last_norms = []
        return rem


@dataclass
class CandidateSpec:
    candidate_id: str
    family: str
    label: str
    precision: str
    window_s: float
    step_ms: int
    lookahead_ms: int
    min_chunks: int = 2
    right_frames: int = 8
    supports_multilingual: bool = False


CANDIDATES: list[CandidateSpec] = [
    CandidateSpec(
        candidate_id="parakeet_unified_80ms",
        family="parakeet_unified",
        label="ParakeetUnified-0.6B (80 ms step, 80 ms lookahead)",
        precision="fp32",
        window_s=5.6,
        step_ms=80,
        lookahead_ms=80,
        min_chunks=1,
        right_frames=8,
        supports_multilingual=False,
    ),
    CandidateSpec(
        candidate_id="parakeet_unified_160ms_prod",
        family="parakeet_unified",
        label="ParakeetUnified-0.6B (160 ms step, 80 ms lookahead) [PROD DEFAULT]",
        precision="fp32",
        window_s=5.6,
        step_ms=160,
        lookahead_ms=80,
        min_chunks=2,
        right_frames=8,
        supports_multilingual=False,
    ),
    CandidateSpec(
        candidate_id="parakeet_unified_240ms",
        family="parakeet_unified",
        label="ParakeetUnified-0.6B (240 ms step, 160 ms lookahead)",
        precision="fp32",
        window_s=5.6,
        step_ms=240,
        lookahead_ms=160,
        min_chunks=3,
        right_frames=16,
        supports_multilingual=False,
    ),
    CandidateSpec(
        candidate_id="tdt_v3_int8_w32_s240",
        family="tdt_v3_sliding",
        label="Parakeet-TDT-0.6B-v3 INT8 (3.2 s window, 240 ms step, LA-2)",
        precision="int8",
        window_s=3.2,
        step_ms=240,
        lookahead_ms=240,
        supports_multilingual=True,
    ),
    CandidateSpec(
        candidate_id="tdt_v3_int8_w32_s480",
        family="tdt_v3_sliding",
        label="Parakeet-TDT-0.6B-v3 INT8 (3.2 s window, 480 ms step, LA-2)",
        precision="int8",
        window_s=3.2,
        step_ms=480,
        lookahead_ms=480,
        supports_multilingual=True,
    ),
    CandidateSpec(
        candidate_id="tdt_v3_int8_w56_s480",
        family="tdt_v3_sliding",
        label="Parakeet-TDT-0.6B-v3 INT8 (5.6 s window, 480 ms step, LA-2)",
        precision="int8",
        window_s=5.6,
        step_ms=480,
        lookahead_ms=480,
        supports_multilingual=True,
    ),
    CandidateSpec(
        candidate_id="tdt_v3_fp32_w32_s240",
        family="tdt_v3_sliding",
        label="Parakeet-TDT-0.6B-v3 FP32 (3.2 s window, 240 ms step, LA-2)",
        precision="fp32",
        window_s=3.2,
        step_ms=240,
        lookahead_ms=240,
        supports_multilingual=True,
    ),
    CandidateSpec(
        candidate_id="tdt_v3_fp32_w32_s480",
        family="tdt_v3_sliding",
        label="Parakeet-TDT-0.6B-v3 FP32 (3.2 s window, 480 ms step, LA-2)",
        precision="fp32",
        window_s=3.2,
        step_ms=480,
        lookahead_ms=480,
        supports_multilingual=True,
    ),
    CandidateSpec(
        candidate_id="tdt_v3_fp32_w56_s480",
        family="tdt_v3_sliding",
        label="Parakeet-TDT-0.6B-v3 FP32 (5.6 s window, 480 ms step, LA-2)",
        precision="fp32",
        window_s=5.6,
        step_ms=480,
        lookahead_ms=480,
        supports_multilingual=True,
    ),
]


def load_benchmark_corpora(
    cache_root: Path,
    en_per_split: int = 16,
    es_count: int = 24,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    libri_dir = cache_root / "librispeech" / "subset"
    manifest = json.loads((libri_dir / "manifest_max6.json").read_text(encoding="utf-8"))
    tx_map = json.loads((libri_dir / "test_transcripts.json").read_text(encoding="utf-8"))

    en_items: list[dict[str, Any]] = []
    for split in ("test-clean", "test-other"):
        spks = sorted(manifest.get(split, {}).keys())[:en_per_split]
        for spk in spks:
            for flac_str in manifest[split][spk]:
                p = Path(flac_str)
                if not p.is_file():
                    p = libri_dir / split / spk / p.name
                utt_id = p.stem
                if p.is_file() and utt_id in tx_map:
                    en_items.append(
                        {
                            "id": utt_id,
                            "split": split,
                            "path": p,
                            "ref_text": str(tx_map[utt_id]),
                        }
                    )
                    break

    fleurs_dir = cache_root / "fleurs_es_en"
    fleurs_raw = json.loads((fleurs_dir / "parallel_es_en.json").read_text(encoding="utf-8"))
    es_items: list[dict[str, Any]] = []
    for row in fleurs_raw[:es_count]:
        p = Path(row["wav"])
        if not p.is_file():
            p = fleurs_dir / p.name
        if p.is_file():
            es_items.append(
                {
                    "id": f"fleurs_es_{row['id']}",
                    "split": "fleurs-es",
                    "path": p,
                    "ref_text": str(row["es_text"]),
                }
            )

    if not en_items:
        raise FileNotFoundError(f"No unseen English test utterances found under {libri_dir}")
    if not es_items:
        raise FileNotFoundError(f"No Spanish FLEURS utterances found under {fleurs_dir}")
    return en_items, es_items


def percentile_ms(vals: list[float], pct: float) -> float:
    if not vals:
        return 0.0
    arr = np.asarray(vals, dtype=np.float64)
    return float(np.percentile(arr, pct))


def evaluate_corpus_unified(
    engine: ParakeetUnifiedEngine,
    items: list[dict[str, Any]],
    step_ms: int,
    vram: ProcessVramSampler,
) -> dict[str, Any]:
    chunk_samples = int(round((step_ms / 1000.0) * SAMPLE_RATE))
    step_latencies_ms: list[float] = []
    word_lags_ms: list[float] = []
    total_edits = 0
    total_ref_words = 0
    clean_edits = 0
    clean_ref_words = 0
    other_edits = 0
    other_ref_words = 0
    total_audio_s = 0.0

    for idx, item in enumerate(items):
        pcm = load_mono_16k(item["path"])
        dur_s = float(pcm.size) / float(SAMPLE_RATE)
        total_audio_s += dur_s
        sp_start_s, sp_end_s = estimate_speech_bounds_s(pcm)

        engine.reset()
        committed_events: list[tuple[str, float]] = []
        pos = 0
        while pos < pcm.size:
            end = min(pcm.size, pos + chunk_samples)
            chunk = pcm[pos:end]
            prev_center = engine.center
            t0 = time.perf_counter()
            res = engine.feed(chunk, SAMPLE_RATE)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            ran_gpu_step = engine.center > prev_center
            if ran_gpu_step:
                step_latencies_ms.append(dt_ms)
            audio_t_s = float(end) / float(SAMPLE_RATE)
            emit_clock_s = audio_t_s + (dt_ms / 1000.0)
            for w in res.committed:
                committed_events.append((w, emit_clock_s))
            pos = end

        flush_res = engine.flush()
        for w in flush_res.committed:
            committed_events.append((w, dur_s))

        if idx in (0, len(items) // 2, len(items) - 1):
            vram.query_current_mib()

        n_emit = len(committed_events)
        if n_emit > 0:
            span_s = max(0.20, sp_end_s - sp_start_s)
            for k, (_w, t_emit) in enumerate(committed_events):
                est_word_end_s = sp_start_s + span_s * (float(k + 1) / float(n_emit))
                lag_ms = max(0.0, (t_emit - est_word_end_s) * 1000.0)
                word_lags_ms.append(lag_ms)

        hyp_text = " ".join(w for w, _ in committed_events)
        ref_words = normalize_words(item["ref_text"])
        hyp_words = normalize_words(hyp_text)
        ed, n_ref = levenshtein_distance(ref_words, hyp_words)
        total_edits += ed
        total_ref_words += n_ref
        if item["split"] == "test-clean":
            clean_edits += ed
            clean_ref_words += n_ref
        elif item["split"] == "test-other":
            other_edits += ed
            other_ref_words += n_ref

    wer_pct = (100.0 * total_edits / max(1, total_ref_words))
    return {
        "utterances": len(items),
        "audio_seconds": round(total_audio_s, 2),
        "steps_measured": len(step_latencies_ms),
        "step_p50_ms": round(percentile_ms(step_latencies_ms, 50.0), 2),
        "step_p95_ms": round(percentile_ms(step_latencies_ms, 95.0), 2),
        "step_mean_ms": round(float(np.mean(step_latencies_ms)) if step_latencies_ms else 0.0, 2),
        "streaming_wer_pct": round(wer_pct, 2),
        "offline_upper_bound_wer_pct": None,
        "test_clean_wer_pct": round(100.0 * clean_edits / max(1, clean_ref_words), 2) if clean_ref_words else None,
        "test_other_wer_pct": round(100.0 * other_edits / max(1, other_ref_words), 2) if other_ref_words else None,
        "draft_word_lag_p50_ms": round(percentile_ms(word_lags_ms, 50.0), 1),
        "draft_word_lag_p95_ms": round(percentile_ms(word_lags_ms, 95.0), 1),
    }


def evaluate_corpus_tdt(
    streamer: SlidingWindowTdtStreamer,
    items: list[dict[str, Any]],
    vram: ProcessVramSampler,
    *,
    compute_offline_ub: bool = False,
) -> dict[str, Any]:
    """Run pure fixed-shape `[window_samples]` streaming across the entire corpus first.

    Crucially, `recognize_offline(pcm)` is NEVER interleaved between utterances during
    streaming, because variable utterance lengths evict ORT CUDAExecutionProvider's
    1-shape cuDNN Conv cache and artificially inflate step 0 latency on the next item.
    """
    chunk_samples = streamer.step_samples
    step_latencies_ms: list[float] = []
    word_lags_ms: list[float] = []
    total_edits = 0
    total_ref_words = 0
    offline_edits = 0
    clean_edits = 0
    clean_ref_words = 0
    other_edits = 0
    other_ref_words = 0
    total_audio_s = 0.0
    loaded_pcms: list[tuple[np.ndarray, list[str]]] = []

    for idx, item in enumerate(items):
        pcm = load_mono_16k(item["path"])
        dur_s = float(pcm.size) / float(SAMPLE_RATE)
        total_audio_s += dur_s
        sp_start_s, sp_end_s = estimate_speech_bounds_s(pcm)

        streamer.reset()
        committed_events: list[tuple[str, float]] = []
        pos = 0
        while pos < pcm.size:
            end = min(pcm.size, pos + chunk_samples)
            chunk = pcm[pos:end]
            t0 = time.perf_counter()
            emitted = streamer.step(chunk)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            step_latencies_ms.append(dt_ms)
            audio_t_s = float(end) / float(SAMPLE_RATE)
            emit_clock_s = audio_t_s + (dt_ms / 1000.0)
            for w in emitted:
                committed_events.append((w, emit_clock_s))
            pos = end

        flushed = streamer.flush()
        for w in flushed:
            committed_events.append((w, dur_s))

        if idx in (0, len(items) // 2, len(items) - 1):
            vram.query_current_mib()

        n_emit = len(committed_events)
        if n_emit > 0:
            span_s = max(0.20, sp_end_s - sp_start_s)
            for k, (_w, t_emit) in enumerate(committed_events):
                est_word_end_s = sp_start_s + span_s * (float(k + 1) / float(n_emit))
                lag_ms = max(0.0, (t_emit - est_word_end_s) * 1000.0)
                word_lags_ms.append(lag_ms)

        hyp_text = " ".join(w for w, _ in committed_events)
        ref_words = normalize_words(item["ref_text"])
        hyp_words = normalize_words(hyp_text)

        ed, n_ref = levenshtein_distance(ref_words, hyp_words)
        total_edits += ed
        total_ref_words += n_ref
        if item["split"] == "test-clean":
            clean_edits += ed
            clean_ref_words += n_ref
        elif item["split"] == "test-other":
            other_edits += ed
            other_ref_words += n_ref
        if compute_offline_ub:
            loaded_pcms.append((pcm, ref_words))

    off_wer_pct: float | None = None
    if compute_offline_ub:
        # Run full-utterance offline upper bound ONLY after all fixed-shape streaming steps finish.
        # Pad all utterances to a single bucket length (max_len) so cuDNN searches at most once!
        max_len = max((p.size for p, _ in loaded_pcms), default=SAMPLE_RATE)
        pad_buf = np.zeros(max_len, dtype=np.float32)
        streamer.recognize_offline(pad_buf)
        for pcm, ref_words in loaded_pcms:
            pad_buf.fill(0.0)
            pad_buf[: pcm.size] = pcm
            offline_hyp = streamer.recognize_offline(pad_buf)
            off_ed, _ = levenshtein_distance(ref_words, normalize_words(offline_hyp))
            offline_edits += off_ed
        off_wer_pct = round(100.0 * offline_edits / max(1, total_ref_words), 2)

    wer_pct = 100.0 * total_edits / max(1, total_ref_words)
    return {
        "utterances": len(items),
        "audio_seconds": round(total_audio_s, 2),
        "steps_measured": len(step_latencies_ms),
        "step_p50_ms": round(percentile_ms(step_latencies_ms, 50.0), 2),
        "step_p95_ms": round(percentile_ms(step_latencies_ms, 95.0), 2),
        "step_mean_ms": round(float(np.mean(step_latencies_ms)) if step_latencies_ms else 0.0, 2),
        "streaming_wer_pct": round(wer_pct, 2),
        "offline_upper_bound_wer_pct": off_wer_pct,
        "test_clean_wer_pct": round(100.0 * clean_edits / max(1, clean_ref_words), 2) if clean_ref_words else None,
        "test_other_wer_pct": round(100.0 * other_edits / max(1, other_ref_words), 2) if other_ref_words else None,
        "draft_word_lag_p50_ms": round(percentile_ms(word_lags_ms, 50.0), 1),
        "draft_word_lag_p95_ms": round(percentile_ms(word_lags_ms, 95.0), 1),
    }


def run_single_candidate(
    candidate_id: str,
    cache_root: Path,
    en_per_split: int,
    es_count: int,
    *,
    compute_offline_ub: bool = False,
) -> dict[str, Any]:
    spec = next((c for c in CANDIDATES if c.candidate_id == candidate_id), None)
    if spec is None:
        raise ValueError(f"Unknown candidate_id: {candidate_id}")

    en_items, es_items = load_benchmark_corpora(cache_root, en_per_split=en_per_split, es_count=es_count)
    vram = ProcessVramSampler()
    base_dev_mib = vram.base_device_mib

    if spec.family == "parakeet_unified":
        model_dir = REPO_ROOT / "models" / "parakeet-unified-en-0.6b-streaming-240ms"
        engine = ParakeetUnifiedEngine(
            model_dir=model_dir,
            provider="cuda",
            right_frames=spec.right_frames,
            min_chunks=spec.min_chunks,
            use_agc=True,
        )
        load_s = engine.load()
        vram.query_current_mib()
        en_metrics = evaluate_corpus_unified(engine, en_items, spec.step_ms, vram)
        es_metrics = evaluate_corpus_unified(engine, es_items, spec.step_ms, vram)
        provider = engine.active_provider
        vram.query_current_mib()
        engine.unload()
    else:
        model_dir = REPO_ROOT / "models" / "refiner" / "nemo-parakeet-tdt-0.6b-v3"
        streamer = SlidingWindowTdtStreamer(
            model_dir=model_dir,
            precision=spec.precision,
            window_s=spec.window_s,
            step_ms=spec.step_ms,
        )
        load_s = streamer.load()
        vram.query_current_mib()
        # Keep [window_samples] shape locked across BOTH English and Spanish streaming first!
        en_metrics = evaluate_corpus_tdt(streamer, en_items, vram, compute_offline_ub=False)
        es_metrics = evaluate_corpus_tdt(streamer, es_items, vram, compute_offline_ub=False)
        vram.query_current_mib()
        streaming_peak_vram = vram.peak_mib
        if compute_offline_ub:
            for items_sub, target_dict in ((en_items, en_metrics), (es_items, es_metrics)):
                loaded_pcms = [(load_mono_16k(it["path"]), normalize_words(it["ref_text"])) for it in items_sub]
                max_len = max((p.size for p, _ in loaded_pcms), default=SAMPLE_RATE)
                pad_buf = np.zeros(max_len, dtype=np.float32)
                streamer.recognize_offline(pad_buf)
                off_edits = 0
                ref_tot = 0
                for pcm, rw in loaded_pcms:
                    pad_buf.fill(0.0)
                    pad_buf[: pcm.size] = pcm
                    ohyp = streamer.recognize_offline(pad_buf)
                    ed, nr = levenshtein_distance(rw, normalize_words(ohyp))
                    off_edits += ed
                    ref_tot += nr
                target_dict["offline_upper_bound_wer_pct"] = round(100.0 * off_edits / max(1, ref_tot), 2)
        provider = streamer.active_provider

    gc.collect()
    assert "torch" not in sys.modules, "PyTorch import detected in pure-ONNX Pass 1 benchmark!"

    peak_vram = streaming_peak_vram if spec.family != "parakeet_unified" else vram.peak_mib
    all_p95 = max(float(en_metrics["step_p95_ms"]), float(es_metrics["step_p95_ms"]))
    return {
        "spec": asdict(spec),
        "active_provider": provider,
        "load_time_s": round(load_s, 3),
        "device_base_vram_mib": round(base_dev_mib, 1),
        "process_peak_vram_mib": round(peak_vram, 1),
        "english": en_metrics,
        "spanish": es_metrics,
        "combined_step_p95_ms": round(all_p95, 2),
        "pure_onnx_no_torch": "torch" not in sys.modules,
    }


def format_markdown_report(summary: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Multilingual Streaming Pass 1 Feasibility Benchmark (Issue #19)")
    lines.append("")
    lines.append(f"- **Date:** `{summary['date']}`")
    lines.append(f"- **Hardware:** `{summary['gpu_name']}` (`onnxruntime-gpu=={summary['ort_version']}`, zero PyTorch)")
    lines.append(
        f"- **English Corpus:** `{summary['english_utterances']}` unseen LibriSpeech utterances "
        f"(`{summary['en_per_split']}` `test-clean` + `{summary['en_per_split']}` `test-other`, "
        f"`{summary['english_audio_s']:.1f} s` total)"
    )
    lines.append(
        f"- **Spanish Corpus:** `{summary['spanish_utterances']}` CC-BY-4.0 `google/fleurs` Spanish utterances "
        f"(`{summary['spanish_audio_s']:.1f} s` total)"
    )
    lines.append(
        f"- **Default Promotion Gates (`INV-CORE [AUDIO-ASR]`):** "
        f"`step p95 <= {STEP_P95_GATE_MS:.1f} ms` AND "
        f"`English streaming WER delta <= +{EN_WER_DELTA_GATE_PP:.2f} pp` vs `{summary['baseline_id']}`"
    )
    lines.append(f"- **Verdict:** **{summary['verdict']}** - {summary['verdict_reason']}")
    lines.append("")
    lines.append("## 1. End-to-End Streaming Matrix")
    lines.append("")
    lines.append(
        "| Candidate | Precision | Win / Step | Peak VRAM (MiB) | Step p50 / p95 (ms) | "
        "EN Stream WER (%) | EN Delta (pp) | EN Offline UB (%) | ES Stream WER (%) | "
        "ES Offline UB (%) | ES Draft Lag p50 (ms) | Gate Pass |"
    )
    lines.append(
        "| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |"
    )
    for row in summary["results"]:
        sp = row["spec"]
        en = row["english"]
        es = row["spanish"]
        en_ub = f"{en['offline_upper_bound_wer_pct']:.2f}%" if en["offline_upper_bound_wer_pct"] is not None else "n/a"
        es_ub = f"{es['offline_upper_bound_wer_pct']:.2f}%" if es["offline_upper_bound_wer_pct"] is not None else "n/a"
        delta = row["en_wer_delta_vs_prod_pp"]
        delta_s = f"{delta:+.2f}"
        gate_s = "BASELINE" if sp["candidate_id"] == summary["baseline_id"] else ("PASS" if row["passes_promotion_gate"] else "NO-GO")
        lines.append(
            f"| `{sp['candidate_id']}` | `{sp['precision'].upper()}` | "
            f"`{sp['window_s']:.1f}s / {sp['step_ms']}ms` | "
            f"`{row['process_peak_vram_mib']:.0f}` | "
            f"`{en['step_p50_ms']:.2f} / {row['combined_step_p95_ms']:.2f}` | "
            f"`{en['streaming_wer_pct']:.2f}%` | `{delta_s}` | `{en_ub}` | "
            f"`{es['streaming_wer_pct']:.2f}%` | `{es_ub}` | "
            f"`{es['draft_word_lag_p50_ms']:.0f}` | **{gate_s}** |"
        )

    lines.append("")
    lines.append("## 2. English Clean vs Noisy Split Breakdown")
    lines.append("")
    lines.append("| Candidate | `test-clean` Stream WER (%) | `test-other` Stream WER (%) | Step p50 (ms) | Step p95 (ms) |")
    lines.append("| :--- | ---: | ---: | ---: | ---: |")
    for row in summary["results"]:
        sp = row["spec"]
        en = row["english"]
        lines.append(
            f"| `{sp['candidate_id']}` | `{en['test_clean_wer_pct']:.2f}%` | "
            f"`{en['test_other_wer_pct']:.2f}%` | `{en['step_p50_ms']:.2f}` | `{en['step_p95_ms']:.2f}` |"
        )

    lines.append("")
    lines.append("## 3. Architectural Analysis & Production Recommendation")
    lines.append("")
    for bullet in summary["analysis_notes"]:
        lines.append(f"- {bullet}")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Pure-ONNX Multilingual Streaming Pass 1 Benchmark")
    parser.add_argument("--single-candidate", type=str, default="", help="Internal isolated subprocess worker flag")
    parser.add_argument("--single-out", type=str, default="", help="JSON path for isolated subprocess worker")
    parser.add_argument("--compute-offline-ub", action="store_true", help="Compute full-utterance offline upper bound once per precision")
    parser.add_argument("--cache-root", type=str, default=str(DEFAULT_CACHE_ROOT))
    parser.add_argument("--en-per-split", type=int, default=12)
    parser.add_argument("--es-count", type=int, default=16)
    parser.add_argument(
        "--out-stem",
        type=str,
        default=str(REPO_ROOT / "bench_results" / "multilingual_pass1_20261225"),
    )
    args = parser.parse_args()
    cache_root = Path(args.cache_root)

    if args.single_candidate:
        res = run_single_candidate(
            candidate_id=args.single_candidate,
            cache_root=cache_root,
            en_per_split=int(args.en_per_split),
            es_count=int(args.es_count),
            compute_offline_ub=bool(args.compute_offline_ub),
        )
        out_p = Path(args.single_out)
        out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8", newline="\n")
        return 0

    import onnxruntime as ort

    gpu_name = query_gpu_name()
    print(f"Running Multilingual Pass 1 Benchmark on {gpu_name} (ORT {ort.__version__})...")

    results: list[dict[str, Any]] = []
    offline_ub_cache: dict[str, tuple[float | None, float | None]] = {}
    with tempfile.TemporaryDirectory(prefix="pass1_bench_") as tmp_dir:
        for spec in CANDIDATES:
            cid = spec.candidate_id
            need_ub = spec.family == "tdt_v3_sliding" and spec.precision not in offline_ub_cache
            tmp_json = Path(tmp_dir) / f"{cid}.json"
            print(f"  -> Isolated subprocess run: {cid} ...", flush=True)
            cmd = [
                sys.executable,
                "-P",
                str(Path(__file__).resolve()),
                "--single-candidate",
                cid,
                "--single-out",
                str(tmp_json),
                "--cache-root",
                str(cache_root),
                "--en-per-split",
                str(args.en_per_split),
                "--es-count",
                str(args.es_count),
            ]
            if need_ub:
                cmd.append("--compute-offline-ub")
            subprocess.run(cmd, check=True, cwd=str(REPO_ROOT))
            row = json.loads(tmp_json.read_text(encoding="utf-8"))
            if spec.family == "tdt_v3_sliding":
                if need_ub:
                    offline_ub_cache[spec.precision] = (
                        row["english"]["offline_upper_bound_wer_pct"],
                        row["spanish"]["offline_upper_bound_wer_pct"],
                    )
                else:
                    en_ub, es_ub = offline_ub_cache[spec.precision]
                    row["english"]["offline_upper_bound_wer_pct"] = en_ub
                    row["spanish"]["offline_upper_bound_wer_pct"] = es_ub
            results.append(row)
            print(
                f"     done: VRAM={row['process_peak_vram_mib']:.0f} MiB | "
                f"step p50/p95={row['english']['step_p50_ms']:.2f}/{row['combined_step_p95_ms']:.2f} ms | "
                f"EN WER={row['english']['streaming_wer_pct']:.2f}% | "
                f"ES WER={row['spanish']['streaming_wer_pct']:.2f}%",
                flush=True,
            )

    baseline_id = "parakeet_unified_160ms_prod"
    prod_row = next(r for r in results if r["spec"]["candidate_id"] == baseline_id)
    prod_en_wer = float(prod_row["english"]["streaming_wer_pct"])

    passing_multilingual: list[str] = []
    for row in results:
        sp = row["spec"]
        en_wer = float(row["english"]["streaming_wer_pct"])
        delta = round(en_wer - prod_en_wer, 2)
        row["en_wer_delta_vs_prod_pp"] = delta
        p95_ok = float(row["combined_step_p95_ms"]) <= STEP_P95_GATE_MS
        wer_ok = delta <= EN_WER_DELTA_GATE_PP
        is_multi = bool(sp["supports_multilingual"])
        row["passes_step_p95_gate"] = p95_ok
        row["passes_en_wer_gate"] = wer_ok
        row["passes_promotion_gate"] = bool(is_multi and p95_ok and wer_ok)
        if row["passes_promotion_gate"]:
            passing_multilingual.append(sp["candidate_id"])

    best_multi = min(
        (r for r in results if r["spec"]["supports_multilingual"]),
        key=lambda r: (float(r["spanish"]["streaming_wer_pct"]), float(r["combined_step_p95_ms"])),
    )

    if passing_multilingual:
        verdict = "CANDIDATE_ELIGIBLE_PAUSE_FOR_APPROVAL"
        verdict_reason = (
            f"Multilingual candidate(s) {', '.join(passing_multilingual)} met both "
            f"step p95 <= {STEP_P95_GATE_MS:.1f} ms and English WER delta <= +{EN_WER_DELTA_GATE_PP:.2f} pp."
        )
    else:
        verdict = "KEEP_PARAKEET_UNIFIED_DEFAULT"
        verdict_reason = (
            f"Keep `ParakeetUnifiedEngine` (`{baseline_id}`) as production Pass 1 default; "
            f"no sliding-window `Parakeet-TDT-0.6B-v3` configuration met both "
            f"`step p95 <= {STEP_P95_GATE_MS:.1f} ms` and `English WER delta <= +{EN_WER_DELTA_GATE_PP:.2f} pp`."
        )

    analysis_notes = [
        (
            f"Production `{baseline_id}` achieves `{prod_row['english']['step_p50_ms']:.2f} ms` p50 / "
            f"`{prod_row['combined_step_p95_ms']:.2f} ms` p95 GPU step latency at "
            f"`{prod_row['process_peak_vram_mib']:.0f} MiB` isolated CUDA VRAM and "
            f"`{prod_en_wer:.2f}%` English streaming WER, because its streaming encoder processes incremental "
            f"`160 ms` chunks with cached decoder hidden states (`s0`, `s1`) instead of re-encoding the full window."
        ),
        (
            f"English-only `{baseline_id}` yields `{prod_row['spanish']['streaming_wer_pct']:.2f}%` WER on Spanish "
            f"(phonetic English approximations), confirming why non-English sources require either multilingual "
            f"Pass 1 or the existing Pass 2 multilingual refiner/translator (`Parakeet-TDT-0.6B-v3` / `Canary-1B-v2`)."
        ),
        (
            f"Best multilingual sliding-window candidate `{best_multi['spec']['candidate_id']}` cuts live Spanish "
            f"streaming draft WER to `{best_multi['spanish']['streaming_wer_pct']:.2f}%` "
            f"(offline full-utterance upper bound `{best_multi['spanish']['offline_upper_bound_wer_pct']:.2f}%`, "
            f"Spanish draft lag p50 `{best_multi['spanish']['draft_word_lag_p50_ms']:.0f} ms`), with "
            f"`{best_multi['combined_step_p95_ms']:.2f} ms` step p95 and `{best_multi['en_wer_delta_vs_prod_pp']:+.2f} pp` "
            f"English streaming WER delta vs `{baseline_id}` at `{best_multi['process_peak_vram_mib']:.0f} MiB` VRAM."
        ),
        (
            "Why full-utterance offline TDT-v3 beats sliding-window streaming TDT-v3 on WER: `Parakeet-TDT-0.6B-v3` "
            "uses bidirectional full-attention FastConformer layers without stateful KV/activation caching in its "
            "public ONNX export, so causal `3.2 s` / `5.6 s` sliding windows truncate right-context and incur "
            "`O(W)` full-window re-encode cost at every step plus LocalAgreement-2 boundary stabilization lag."
        ),
    ]

    summary: dict[str, Any] = {
        "issue": 19,
        "date": "2026-12-25",
        "gpu_name": gpu_name,
        "ort_version": ort.__version__,
        "pure_onnx_no_torch": "torch" not in sys.modules,
        "baseline_id": baseline_id,
        "gates": {
            "step_p95_max_ms": STEP_P95_GATE_MS,
            "en_wer_delta_max_pp": EN_WER_DELTA_GATE_PP,
        },
        "en_per_split": int(args.en_per_split),
        "english_utterances": int(prod_row["english"]["utterances"]),
        "english_audio_s": float(prod_row["english"]["audio_seconds"]),
        "spanish_utterances": int(prod_row["spanish"]["utterances"]),
        "spanish_audio_s": float(prod_row["spanish"]["audio_seconds"]),
        "verdict": verdict,
        "verdict_reason": verdict_reason,
        "passing_multilingual_candidates": passing_multilingual,
        "analysis_notes": analysis_notes,
        "results": results,
    }

    stem = Path(args.out_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    json_path = stem.with_suffix(".json")
    md_path = stem.with_suffix(".md")
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    md_path.write_text(format_markdown_report(summary), encoding="utf-8", newline="\n")
    print(f"\nSaved JSON -> {json_path}")
    print(f"Saved MD   -> {md_path}")
    print(f"Verdict    -> {verdict}: {verdict_reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
