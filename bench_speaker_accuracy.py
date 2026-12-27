"""Pure-ONNX Speaker Accuracy & AS-Norm A/B Benchmark (RTX 5080 CUDA + CPU).

Compares 6 configurations across 4 real-world acoustic conditions using zero-leakage
OpenSLR LibriSpeech splits (dev-clean + dev-other = 73 cohort speakers;
test-clean + test-other = 73 completely unseen evaluation speakers):
  1. ResNet293-LM (raw cosine baseline)
  2. ResNet293-LM + AS-Norm
  3. ReDimNet2+ (suprim/redimnet2-plus-onnx, dynamic waveform)
  4. ReDimNet2+ + AS-Norm
  5. ReDimNet2-B6 (soniqo/ReDimNet2-B6-ONNX-FP32, 6s window)
  6. ReDimNet2-B6 + AS-Norm

Downloads audio into the configurable benchmark cache directory (`RHYTHM_BENCH_CACHE`,
defaulting to `~/.cache/rhythm-asr-bench/librispeech/`) so the project workspace stays
clean. Saves reproducible Markdown + JSON reports under `bench_results/` and compact
candidate cohort `.npz` files under `<cache>/cohorts/`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
import soundfile as sf
from huggingface_hub import hf_hub_download

from cuda_env import configure_cuda_dlls, cuda_ort_providers
from speaker_id import RESNET293_MODEL, SAMPLE_RATE, kaldi_fbank_80, preprocess_speaker_waveform

ROOT = Path(__file__).resolve().parent
SPEAKER_DIR = ROOT / "models" / "speaker"
RESULTS_DIR = ROOT / "bench_results"
CACHE_ROOT = Path(
    os.environ.get("RHYTHM_BENCH_CACHE")
    or os.environ.get("PARAKEET_BENCH_CACHE")
    or str(Path.home() / ".cache" / "rhythm-asr-bench")
)
LIBRI_DIR = CACHE_ROOT / "librispeech"
ARCHIVES_DIR = LIBRI_DIR / "archives"
EXTRACTED_DIR = LIBRI_DIR / "subset"
COHORT_DIR = CACHE_ROOT / "cohorts"

REDIMNET2_PLUS_MODEL = SPEAKER_DIR / "redimnet2_plus_fp32.onnx"
REDIMNET2_PLUS_REPO = "suprim/redimnet2-plus-onnx"
REDIMNET2_PLUS_REMOTE = "speaker/redimnet2_plus_fp32.onnx"
REDIMNET2_PLUS_SHA256 = "567e20568262b39b1d78fb34d0b783759ce33a8033fb6fdc0436a6bd315e17ec"

REDIMNET2_B6_MODEL = SPEAKER_DIR / "ReDimNet2B6.onnx"
REDIMNET2_B6_REPO = "soniqo/ReDimNet2-B6-ONNX-FP32"
REDIMNET2_B6_REMOTE = "ReDimNet2B6.onnx"
REDIMNET2_B6_SHA256 = "d960e9f713eaba712f44498e82221b6fc12fcd7eaacd367c9eac45d3a6ce59ec"

LIBRI_ARCHIVES = {
    "dev-clean": [
        "https://us.openslr.org/resources/12/dev-clean.tar.gz",
        "https://www.openslr.org/resources/12/dev-clean.tar.gz",
        "https://openslr.elda.org/resources/12/dev-clean.tar.gz",
    ],
    "dev-other": [
        "https://us.openslr.org/resources/12/dev-other.tar.gz",
        "https://www.openslr.org/resources/12/dev-other.tar.gz",
        "https://openslr.elda.org/resources/12/dev-other.tar.gz",
    ],
    "test-clean": [
        "https://us.openslr.org/resources/12/test-clean.tar.gz",
        "https://www.openslr.org/resources/12/test-clean.tar.gz",
        "https://openslr.elda.org/resources/12/test-clean.tar.gz",
    ],
    "test-other": [
        "https://us.openslr.org/resources/12/test-other.tar.gz",
        "https://www.openslr.org/resources/12/test-other.tar.gz",
        "https://openslr.elda.org/resources/12/test-other.tar.gz",
    ],
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def ensure_models() -> dict[str, Path]:
    SPEAKER_DIR.mkdir(parents=True, exist_ok=True)
    if not RESNET293_MODEL.is_file():
        raise FileNotFoundError(f"Missing baseline model: {RESNET293_MODEL}")

    # 1. ReDimNet2+ ONNX (dynamic waveform)
    if not REDIMNET2_PLUS_MODEL.is_file():
        print(f"[download] {REDIMNET2_PLUS_REPO}/{REDIMNET2_PLUS_REMOTE} (~51.0 MB) ...")
        dl = Path(
            hf_hub_download(
                repo_id=REDIMNET2_PLUS_REPO,
                filename=REDIMNET2_PLUS_REMOTE,
                local_dir=str(CACHE_ROOT / "hf_downloads" / "redimnet2_plus"),
            )
        )
        REDIMNET2_PLUS_MODEL.write_bytes(dl.read_bytes())
    got_plus = sha256_file(REDIMNET2_PLUS_MODEL)
    if got_plus != REDIMNET2_PLUS_SHA256:
        raise ValueError(f"SHA-256 mismatch for {REDIMNET2_PLUS_MODEL}: {got_plus} != {REDIMNET2_PLUS_SHA256}")
    print(f"[ok] ReDimNet2+ ONNX verified ({REDIMNET2_PLUS_MODEL.stat().st_size / 1e6:.2f} MB, SHA-256 ok)")

    # 2. ReDimNet2-B6 ONNX (fixed 6 s window)
    if not REDIMNET2_B6_MODEL.is_file():
        print(f"[download] {REDIMNET2_B6_REPO}/{REDIMNET2_B6_REMOTE} (~51.2 MB) ...")
        dl = Path(
            hf_hub_download(
                repo_id=REDIMNET2_B6_REPO,
                filename=REDIMNET2_B6_REMOTE,
                local_dir=str(CACHE_ROOT / "hf_downloads" / "redimnet2_b6"),
            )
        )
        REDIMNET2_B6_MODEL.write_bytes(dl.read_bytes())
    got_b6 = sha256_file(REDIMNET2_B6_MODEL)
    if got_b6 != REDIMNET2_B6_SHA256:
        raise ValueError(f"SHA-256 mismatch for {REDIMNET2_B6_MODEL}: {got_b6} != {REDIMNET2_B6_SHA256}")
    print(f"[ok] ReDimNet2-B6 ONNX verified ({REDIMNET2_B6_MODEL.stat().st_size / 1e6:.2f} MB, SHA-256 ok)")

    return {
        "resnet293": RESNET293_MODEL,
        "redimnet2_plus": REDIMNET2_PLUS_MODEL,
        "redimnet2_b6": REDIMNET2_B6_MODEL,
    }


def _download_file(urls: list[str] | str, dst: Path) -> None:
    url_list = [urls] if isinstance(urls, str) else list(urls)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".partial")
    last_err: Exception | None = None
    for attempt in range(1, 7):
        url = url_list[(attempt - 1) % len(url_list)]
        print(f"[download] (attempt {attempt}) {url} -> {dst} ...")
        req = urllib.request.Request(url, headers={"User-Agent": "parakeet-asr-bench"})
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as out:
                while True:
                    buf = resp.read(1 << 19)
                    if not buf:
                        break
                    out.write(buf)
            tmp.replace(dst)
            dt = time.perf_counter() - t0
            mb = dst.stat().st_size / 1e6
            print(f"[done] {dst.name}: {mb:.1f} MB in {dt:.1f}s ({mb / max(dt, 0.1):.1f} MB/s)")
            return
        except Exception as exc:
            last_err = exc
            print(f"[retry] {url} failed ({exc}); backing off ...")
            time.sleep(min(20, 3 * attempt))
    raise RuntimeError(f"All download attempts failed for {dst.name}: {last_err}")


def ensure_librispeech_subset(max_clips_per_spk: int = 6) -> dict[str, dict[str, list[Path]]]:
    """Download OpenSLR LibriSpeech dev/test tarballs to CACHE_ROOT and extract <= N clips/speaker."""
    ARCHIVES_DIR.mkdir(parents=True, exist_ok=True)
    EXTRACTED_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = EXTRACTED_DIR / f"manifest_max{max_clips_per_spk}.json"
    if manifest_path.is_file():
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        out: dict[str, dict[str, list[Path]]] = {}
        ok = True
        for split, spk_map in raw.items():
            out[split] = {}
            for spk, files in spk_map.items():
                paths = [Path(p) for p in files]
                if not paths or not all(p.is_file() for p in paths):
                    ok = False
                    break
                out[split][spk] = paths
            if not ok:
                break
        if ok and set(out.keys()) == set(LIBRI_ARCHIVES.keys()):
            print(f"[ok] Reusing cached LibriSpeech subset ({manifest_path})")
            return out

    result: dict[str, dict[str, list[Path]]] = {}
    for split, url in LIBRI_ARCHIVES.items():
        arc = ARCHIVES_DIR / f"{split}.tar.gz"
        if not arc.is_file() or arc.stat().st_size < 100_000_000:
            _download_file(url, arc)

        split_dir = EXTRACTED_DIR / split
        split_dir.mkdir(parents=True, exist_ok=True)
        spk_files: dict[str, list[Path]] = {}
        print(f"[extract] Selecting up to {max_clips_per_spk} mid-length clips/speaker from {arc.name} ...")
        with tarfile.open(arc, "r:gz") as tf:
            members = [m for m in tf.getmembers() if m.isfile() and m.name.endswith(".flac")]
            by_spk: dict[str, list[tarfile.TarInfo]] = {}
            for m in members:
                parts = Path(m.name).parts
                # LibriSpeech/<split>/<spk_id>/<chapter_id>/<file>.flac
                if len(parts) < 5:
                    continue
                spk_id = parts[-3]
                # Prefer 35 KB..250 KB FLACs (~2.5s..14s speech) so every clip has solid speech
                if 32_000 <= m.size <= 260_000:
                    by_spk.setdefault(spk_id, []).append(m)
            for spk_id in sorted(by_spk.keys()):
                cands = sorted(by_spk[spk_id], key=lambda x: x.name)
                # Spread picks across chapters/utterances deterministically
                if len(cands) > max_clips_per_spk:
                    idxs = np.linspace(0, len(cands) - 1, max_clips_per_spk, dtype=int)
                    picked = [cands[int(i)] for i in idxs]
                else:
                    picked = cands
                dst_list: list[Path] = []
                for m in picked:
                    out_p = split_dir / spk_id / Path(m.name).name
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    if not out_p.is_file():
                        src_f = tf.extractfile(m)
                        if src_f is not None:
                            out_p.write_bytes(src_f.read())
                    if out_p.is_file():
                        dst_list.append(out_p)
                if len(dst_list) >= 3:
                    spk_files[spk_id] = dst_list
        result[split] = spk_files
        n_clips = sum(len(v) for v in spk_files.values())
        print(f"  {split}: {len(spk_files)} speakers, {n_clips} clips extracted")

    # Strict zero-leakage check between cohort (dev-*) and evaluation (test-*)
    cohort_spks = set(result["dev-clean"]) | set(result["dev-other"])
    eval_spks = set(result["test-clean"]) | set(result["test-other"])
    overlap = cohort_spks & eval_spks
    if overlap:
        raise RuntimeError(f"Speaker leakage detected between dev and test: {overlap}")

    serializable = {
        split: {spk: [str(p) for p in paths] for spk, paths in spk_map.items()}
        for split, spk_map in result.items()
    }
    manifest_path.write_text(json.dumps(serializable, indent=2) + "\n", encoding="utf-8")
    return result


def simulate_x_spaces(pcm: np.ndarray, seed: int) -> np.ndarray:
    """Deterministic X Spaces degradation: bandpass 220..6600 Hz, room echo, 80 Hz boom, AGC compression, mild noise."""
    x = pcm.astype(np.float32, copy=True).reshape(-1)
    n = x.size
    if n < 1024:
        return x
    rng = np.random.default_rng(seed)

    # 1. Multi-tap room reverb / echo (phone / untreated room reflections)
    reverb = x.copy()
    taps = [(288, 0.28), (688, 0.20), (1424, 0.13), (2320, 0.08)]  # 18, 43, 89, 145 ms
    for d, g in taps:
        if d < n:
            reverb[d:] += g * x[:-d]

    # 2. Spectral shaping: Opus/telephony bandpass (220..6600 Hz) + mild 75 Hz room boom
    spec = np.fft.rfft(reverb)
    freqs = np.fft.rfftfreq(n, d=1.0 / float(SAMPLE_RATE))
    resp = np.ones_like(freqs, dtype=np.float32)
    # Roll off sub-180 Hz except a narrow resonant desk boom around 75 Hz
    low_roll = np.clip((freqs - 120.0) / 140.0, 0.15, 1.0)
    boom = 0.45 * np.exp(-0.5 * ((freqs - 75.0) / 18.0) ** 2)
    high_roll = np.where(freqs <= 6400.0, 1.0, np.exp(-((freqs - 6400.0) / 650.0) ** 2))
    resp = (low_roll + boom) * high_roll
    shaped = np.fft.irfft(spec * resp, n=n).astype(np.float32)

    # 3. Dynamic range compression (soft limiter like X Spaces voice AGC)
    rms = float(np.sqrt(np.mean(shaped * shaped)) + 1e-8)
    normed = shaped / (rms * 3.0)
    comp = np.tanh(normed * 1.45).astype(np.float32) * 0.25

    # 4. Mild background room/codec noise floor (~26 dB SNR)
    noise = rng.standard_normal(n).astype(np.float32)
    noise_rms = float(np.sqrt(np.mean(comp * comp)) + 1e-8) * 0.05
    out = comp + noise * noise_rms
    return np.clip(out, -0.98, 0.98).astype(np.float32)


def slice_active_center(pcm: np.ndarray, dur_s: float = 1.5) -> np.ndarray:
    """Extract a `dur_s` slice centered on the highest-energy speech region."""
    target = int(round(dur_s * SAMPLE_RATE))
    x = pcm.astype(np.float32, copy=False).reshape(-1)
    if x.size <= target:
        return x
    hop = 1600
    best_pos = (x.size - target) // 2
    best_e = -1.0
    for pos in range(0, x.size - target + 1, hop):
        seg = x[pos : pos + target]
        e = float(np.mean(seg * seg))
        if e > best_e:
            best_e = e
            best_pos = pos
    return x[best_pos : best_pos + target].copy()


def _query_gpu_vram_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return -1


def _l2_norm(v: np.ndarray) -> np.ndarray:
    v = v.astype(np.float32, copy=False).reshape(-1)
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32, copy=False) if n > 1e-8 else v


class SpeakerModelRunner:
    """Unified pure-ONNX inference wrapper for ResNet293-LM, ReDimNet2+, and ReDimNet2-B6."""

    def __init__(self, kind: str, model_path: Path, provider: str = "cuda") -> None:
        self.kind = kind
        self.model_path = Path(model_path)
        self.provider = provider
        self._sess = None
        self._in_name = ""
        self._out_name = ""
        self.active_ep = ""
        self.emb_dim = 0

    def load(self) -> float:
        configure_cuda_dlls()
        import onnxruntime as ort

        t0 = time.perf_counter()
        if self.provider == "cuda":
            ort.preload_dlls()
        ort.set_default_logger_severity(3)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
        providers = cuda_ort_providers() if self.provider == "cuda" else ["CPUExecutionProvider"]
        self._sess = ort.InferenceSession(str(self.model_path), opts, providers=providers)
        self.active_ep = self._sess.get_providers()[0]
        self._in_name = self._sess.get_inputs()[0].name
        self._out_name = self._sess.get_outputs()[0].name
        emb = self.embed(np.zeros(40000, dtype=np.float32))
        self.emb_dim = int(emb.size)
        return time.perf_counter() - t0

    def unload(self) -> None:
        self._sess = None
        gc.collect()

    REDIMNET_PLUS_WIN = 96000  # fixed 6.0 s window avoids ORT CUDA 1-shape cuDNN cache eviction

    @classmethod
    def _fit_fixed(cls, x: np.ndarray, win: int) -> np.ndarray:
        """Fit variable speech onto a single fixed window via speech tiling or center-crop."""
        n = x.size
        if n == win:
            return x
        if n < win:
            reps = int(np.ceil(win / max(1, n)))
            return np.tile(x, reps)[:win].astype(np.float32, copy=False)
        start = (n - win) // 2
        return x[start : start + win].astype(np.float32, copy=False)

    def embed(self, pcm_16k: np.ndarray) -> np.ndarray:
        assert self._sess is not None
        x = pcm_16k.astype(np.float32, copy=False).reshape(-1)
        if self.kind == "resnet293":
            _norm_x, _q = preprocess_speaker_waveform(x)
            feats = kaldi_fbank_80(x)
            out = self._sess.run([self._out_name], {self._in_name: feats[None, :, :]})[0][0]
            return _l2_norm(out)
        if self.kind == "redimnet2_plus":
            # Apply production <80 Hz boom high-pass + RMS leveler before fixed [1, 96000] inference
            norm_x, _q = preprocess_speaker_waveform(x)
            src_x = norm_x if norm_x.size >= 3200 else x
            buf = self._fit_fixed(src_x, self.REDIMNET_PLUS_WIN)
            out = self._sess.run([self._out_name], {self._in_name: buf[None, :]})[0][0]
            return _l2_norm(out)
        if self.kind == "redimnet2_b6":
            norm_x, _q = preprocess_speaker_waveform(x)
            src_x = norm_x if norm_x.size >= 3200 else x
            buf = self._fit_fixed(src_x, 96000)
            out = self._sess.run([self._out_name], {self._in_name: buf[None, :]})[0][0]
            return _l2_norm(out)
        raise ValueError(f"Unknown model kind: {self.kind}")


def compute_asnorm_stats(emb: np.ndarray, cohort: np.ndarray, top_k: int) -> tuple[float, float]:
    """Compute top-K adaptive imposter mean and std against a (N, D) L2-normalized cohort."""
    sims = cohort @ emb
    k = min(max(5, int(top_k)), sims.size)
    if k < sims.size:
        top = np.partition(sims, sims.size - k)[-k:]
    else:
        top = sims
    mu = float(np.mean(top))
    sd = float(np.std(top))
    return mu, max(sd, 1e-4)


def compute_metrics(pos_scores: np.ndarray, neg_scores: np.ndarray) -> dict[str, float]:
    """Compute EER (%), EER threshold, FRR@1%FAR (false-split rate at 1% false-merge), and ROC AUC."""
    pos = np.sort(pos_scores.astype(np.float64))
    neg = np.sort(neg_scores.astype(np.float64))
    n_pos = pos.size
    n_neg = neg.size
    thresholds = np.unique(np.concatenate([pos, neg]))

    # For threshold t: accept if score >= t
    # FAR(t) = P(neg >= t), FRR(t) = P(pos < t)
    frr = np.searchsorted(pos, thresholds, side="left") / float(n_pos)
    far = (n_neg - np.searchsorted(neg, thresholds, side="left")) / float(n_neg)

    diff = np.abs(far - frr)
    eer_idx = int(np.argmin(diff))
    eer = 0.5 * (float(far[eer_idx]) + float(frr[eer_idx]))
    eer_thr = float(thresholds[eer_idx])

    # False-Split Rate (FRR) when False-Merge Rate (FAR) <= 1.0%
    valid_far1 = np.flatnonzero(far <= 0.01)
    if valid_far1.size > 0:
        idx1 = int(valid_far1[0])  # lowest threshold achieving FAR <= 1%
        frr_at_far1 = float(frr[idx1])
        thr_at_far1 = float(thresholds[idx1])
    else:
        frr_at_far1 = 1.0
        thr_at_far1 = float(thresholds[-1])

    # ROC AUC via trapezoidal rule over (FAR ascending)
    order = np.argsort(far)
    tpr = 1.0 - frr[order]
    far_sorted = far[order]
    trap_fn = getattr(np, "trapezoid", None) or np.trapz
    auc = float(trap_fn(tpr, far_sorted))

    return {
        "eer_pct": round(eer * 100.0, 3),
        "frr_at_1pct_far_pct": round(frr_at_far1 * 100.0, 3),
        "eer_threshold": round(eer_thr, 4),
        "thr_at_1pct_far": round(thr_at_far1, 4),
        "auc": round(auc, 5),
        "pos_mean": round(float(np.mean(pos)), 4),
        "neg_mean": round(float(np.mean(neg)), 4),
        "n_pos": int(n_pos),
        "n_neg": int(n_neg),
    }


def measure_vram_subprocess(kind: str, model_path: Path) -> dict[str, Any]:
    """Measure isolated RTX 5080 CUDA load time, peak VRAM delta, and 2.5s/5.0s latency in a fresh process."""
    code = f"""
import json, time, numpy as np
from pathlib import Path
from bench_speaker_accuracy import SpeakerModelRunner, _query_gpu_vram_mib

v0 = _query_gpu_vram_mib()
r = SpeakerModelRunner({kind!r}, Path({str(model_path)!r}), provider='cuda')
load_s = r.load()
w25 = np.random.default_rng(1).standard_normal(40000).astype(np.float32) * 0.05
w50 = np.random.default_rng(2).standard_normal(80000).astype(np.float32) * 0.05
for _ in range(3):
    r.embed(w25); r.embed(w50)
t25 = []
for _ in range(25):
    t0 = time.perf_counter(); r.embed(w25); t25.append((time.perf_counter()-t0)*1000)
t50 = []
for _ in range(25):
    t0 = time.perf_counter(); r.embed(w50); t50.append((time.perf_counter()-t0)*1000)
v1 = _query_gpu_vram_mib()
ep = r.active_ep
dim = r.emb_dim
r.unload()

# CPU quick latency
rc = SpeakerModelRunner({kind!r}, Path({str(model_path)!r}), provider='cpu')
rc.load()
rc.embed(w25)
tc25 = []
for _ in range(8):
    t0 = time.perf_counter(); rc.embed(w25); tc25.append((time.perf_counter()-t0)*1000)
rc.unload()

print(json.dumps({{
    'ep': ep,
    'dim': dim,
    'load_s': round(load_s, 3),
    'vram_before_mib': v0,
    'vram_after_mib': v1,
    'vram_delta_mib': (v1 - v0) if (v0 >= 0 and v1 >= 0) else -1,
    'cuda_2_5s_median_ms': round(float(np.median(t25)), 2),
    'cuda_5_0s_median_ms': round(float(np.median(t50)), 2),
    'cpu_2_5s_median_ms': round(float(np.median(tc25)), 2),
}}))
"""
    out = subprocess.check_output([sys.executable, "-c", code], cwd=str(ROOT), text=True, timeout=180)
    return json.loads(out.strip().splitlines()[-1])


def load_pcm_16k(path: Path) -> np.ndarray:
    wav, sr = sf.read(str(path), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != SAMPLE_RATE:
        import soxr

        wav = soxr.resample(wav, sr, SAMPLE_RATE).astype(np.float32, copy=False)
    return wav.astype(np.float32, copy=False)


def evaluate_model(
    kind: str,
    model_path: Path,
    subset: dict[str, dict[str, list[Path]]],
    asnorm_k: int = 30,
) -> dict[str, Any]:
    print(f"\n==================== Evaluating {kind} ({model_path.name}) ====================")
    perf = measure_vram_subprocess(kind, model_path)
    print(
        f"[perf] ep={perf['ep']}, dim={perf['dim']}, vram_delta={perf['vram_delta_mib']} MiB, "
        f"CUDA 2.5s={perf['cuda_2_5s_median_ms']} ms, CUDA 5.0s={perf['cuda_5_0s_median_ms']} ms, "
        f"CPU 2.5s={perf['cpu_2_5s_median_ms']} ms"
    )

    runner = SpeakerModelRunner(kind, model_path, provider="cuda")
    runner.load()
    try:
        # 1. Build disjoint AS-Norm imposter cohort from dev-clean + dev-other (73 speakers)
        cohort_spks: list[np.ndarray] = []
        cohort_utts: list[np.ndarray] = []
        for split in ("dev-clean", "dev-other"):
            for spk, paths in sorted(subset[split].items()):
                embs = []
                for p in paths[:3]:
                    embs.append(runner.embed(load_pcm_16k(p)))
                cohort_utts.extend(embs)
                cohort_spks.append(_l2_norm(np.mean(np.stack(embs, axis=0), axis=0)))
        cohort_mat = np.stack(cohort_spks, axis=0).astype(np.float32)  # (73, D)
        cohort_utt_mat = np.stack(cohort_utts, axis=0).astype(np.float32)  # (~219, D)

        COHORT_DIR.mkdir(parents=True, exist_ok=True)
        cohort_file = COHORT_DIR / f"asnorm_cohort_{kind}.npz"
        np.savez_compressed(
            cohort_file,
            speaker_centroids=cohort_mat,
            utterance_embs=cohort_utt_mat,
        )

        # 2. Extract embeddings for all 73 unseen eval speakers (test-clean + test-other)
        eval_data: dict[str, dict[str, dict[str, Any]]] = {"test-clean": {}, "test-other": {}}
        for split in ("test-clean", "test-other"):
            for spk, paths in sorted(subset[split].items()):
                pcms = [load_pcm_16k(p) for p in paths]
                # Enroll on utterance 0; test on remaining utterances
                enroll_emb = runner.embed(pcms[0])
                enroll_xsp_emb = runner.embed(simulate_x_spaces(pcms[0], seed=(int(spk) * 31)))
                clean_embs = [runner.embed(w) for w in pcms[1:]]
                xsp_embs = [
                    runner.embed(simulate_x_spaces(w, seed=(int(spk) * 31 + idx)))
                    for idx, w in enumerate(pcms[1:], start=1)
                ]
                short_embs = [runner.embed(slice_active_center(w, dur_s=1.5)) for w in pcms[1:]]
                eval_data[split][spk] = {
                    "enroll": enroll_emb,
                    "enroll_xsp": enroll_xsp_emb,
                    "clean": clean_embs,
                    "xspaces": xsp_embs,
                    "short15": short_embs,
                }
    finally:
        runner.unload()

    # Precompute AS-Norm cohort stats (using speaker-centroid cohort N=73, top_k=30)
    def score_scenario(
        spks_list: list[tuple[str, dict[str, Any]]],
        enroll_key: str,
        test_key: str,
        use_asnorm: bool,
    ) -> dict[str, float]:
        # Precompute stats per unique vector so scoring stays < 10 ms
        enroll_stats: dict[str, tuple[float, float]] = {}
        test_stats: dict[tuple[str, int], tuple[float, float]] = {}
        if use_asnorm:
            for spk, d in spks_list:
                enroll_stats[spk] = compute_asnorm_stats(d[enroll_key], cohort_mat, asnorm_k)
                for ti, te in enumerate(d[test_key]):
                    test_stats[(spk, ti)] = compute_asnorm_stats(te, cohort_mat, asnorm_k)

        def pair_score(e_spk: str, e_vec: np.ndarray, t_spk: str, t_idx: int, t_vec: np.ndarray) -> float:
            s = float(np.dot(e_vec, t_vec))
            if not use_asnorm:
                return s
            mu_e, sd_e = enroll_stats[e_spk]
            mu_t, sd_t = test_stats[(t_spk, t_idx)]
            return 0.5 * ((s - mu_e) / sd_e + (s - mu_t) / sd_t)

        pos: list[float] = []
        neg: list[float] = []
        rng = np.random.default_rng(20261222)

        for i, (spk_i, di) in enumerate(spks_list):
            e_vec = di[enroll_key]
            # Positive trials: enroll vs all held-out utterances of same speaker
            for ti, t_vec in enumerate(di[test_key]):
                pos.append(pair_score(spk_i, e_vec, spk_i, ti, t_vec))
            # Negative trials: enroll vs 1 utterance from every other speaker (all-pairs imposter coverage)
            for j, (spk_j, dj) in enumerate(spks_list):
                if j == i:
                    continue
                ti = int(rng.integers(0, len(dj[test_key])))
                neg.append(pair_score(spk_i, e_vec, spk_j, ti, dj[test_key][ti]))

        return compute_metrics(np.array(pos, dtype=np.float64), np.array(neg, dtype=np.float64))

    clean_spks = list(eval_data["test-clean"].items())
    other_spks = list(eval_data["test-other"].items())
    all_spks = clean_spks + other_spks

    scenarios = {
        "1_clean_studio": (clean_spks, "enroll", "clean"),
        "2_noisy_other": (other_spks, "enroll", "clean"),
        "3_xspaces_cross_channel": (all_spks, "enroll", "xspaces"),
        "4_xspaces_same_channel": (all_spks, "enroll_xsp", "xspaces"),
        "5_short_1_5s": (all_spks, "enroll", "short15"),
    }

    res_raw: dict[str, dict[str, float]] = {}
    res_as: dict[str, dict[str, float]] = {}
    for sc_name, (spks_list, e_key, t_key) in scenarios.items():
        res_raw[sc_name] = score_scenario(spks_list, e_key, t_key, use_asnorm=False)
        res_as[sc_name] = score_scenario(spks_list, e_key, t_key, use_asnorm=True)

    # Measure cross-channel threshold drift between Clean Studio and X Spaces (normalized by score separation)
    def calc_drift(sc_map: dict[str, dict[str, float]]) -> float:
        thr_clean = sc_map["1_clean_studio"]["eer_threshold"]
        thr_xsp = sc_map["3_xspaces_cross_channel"]["eer_threshold"]
        sep = max(1e-4, sc_map["1_clean_studio"]["pos_mean"] - sc_map["1_clean_studio"]["neg_mean"])
        return round(abs(thr_clean - thr_xsp) / sep * 100.0, 2)

    return {
        "kind": kind,
        "model_file": model_path.name,
        "perf": perf,
        "cohort_speakers": int(cohort_mat.shape[0]),
        "asnorm_top_k": int(asnorm_k),
        "raw": res_raw,
        "asnorm": res_as,
        "raw_cross_channel_drift_pct_sep": calc_drift(res_raw),
        "asnorm_cross_channel_drift_pct_sep": calc_drift(res_as),
    }


def write_report(all_results: list[dict[str, Any]], out_md: Path, out_json: Path) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8", newline="\n") as fj:
        fj.write(json.dumps(all_results, indent=2) + "\n")

    lines: list[str] = [
        "# Pure-ONNX Speaker Accuracy & AS-Norm A/B Benchmark (RTX 5080)",
        "",
        f"- Generated: `{datetime.now().isoformat(timespec='seconds')}`",
        "- Cohort Split: OpenSLR LibriSpeech `dev-clean` + `dev-other` (`73` distinct speakers, zero overlap with eval)",
        "- Evaluation Split: OpenSLR LibriSpeech `test-clean` (`40` speakers) + `test-other` (`33` speakers) = `73` unseen speakers",
        "- CUDA Note: ONNX Runtime CUDA EP caches only 1 Conv input shape at a time; both `ReDimNet2+` and `ReDimNet2-B6` use a fixed `6.0 s` (`96000`-sample) speech-tiled/center-cropped window to eliminate 2.4-3.5 s cuDNN shape-change evictions.",
        "",
        "## 1. Runtime & Resource Footprint",
        "",
        "| Model | File | Dim | EP | Peak VRAM Delta (MiB) | CUDA 2.5s (ms) | CUDA 5.0s (ms) | CPU 2.5s (ms) |",
        "|---|---|---:|---|---:|---:|---:|---:|",
    ]
    for r in all_results:
        p = r["perf"]
        lines.append(
            f"| `{r['kind']}` | `{r['model_file']}` | {p['dim']} | `{p['ep']}` | "
            f"{p['vram_delta_mib']} | {p['cuda_2_5s_median_ms']} | {p['cuda_5_0s_median_ms']} | {p['cpu_2_5s_median_ms']} |"
        )

    lines += [
        "",
        "## 2. Accuracy Across All 5 Scenarios (Lower EER & Lower False-Split @ 1% False-Merge = Better)",
        "",
        "| Config | Clean EER% | Noisy EER% | X Spaces Cross-Ch EER% | X Spaces Same-Ch EER% | Short 1.5s EER% | X Spaces Cross False-Split @ 1% FM | Short 1.5s False-Split @ 1% FM | Cross-Ch Thr Drift (% sep) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in all_results:
        for mode, label, drift_k in (
            ("raw", f"`{r['kind']}` (Raw Cosine)", "raw_cross_channel_drift_pct_sep"),
            ("asnorm", f"`{r['kind']}` + AS-Norm (K={r['asnorm_top_k']})", "asnorm_cross_channel_drift_pct_sep"),
        ):
            m = r[mode]
            lines.append(
                f"| {label} | {m['1_clean_studio']['eer_pct']:.2f}% | {m['2_noisy_other']['eer_pct']:.2f}% | "
                f"{m['3_xspaces_cross_channel']['eer_pct']:.2f}% | {m['4_xspaces_same_channel']['eer_pct']:.2f}% | "
                f"{m['5_short_1_5s']['eer_pct']:.2f}% | "
                f"{m['3_xspaces_cross_channel']['frr_at_1pct_far_pct']:.2f}% | "
                f"{m['5_short_1_5s']['frr_at_1pct_far_pct']:.2f}% | {r[drift_k]:.2f}% |"
            )

    lines += [
        "",
        "## 3. Optimal EER Thresholds (Calibration Reference)",
        "",
        "| Config | Clean EER Thr | Noisy EER Thr | X Spaces Cross Thr | X Spaces Same Thr | Short 1.5s EER Thr |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in all_results:
        for mode, label in (("raw", f"`{r['kind']}` (Raw)"), ("asnorm", f"`{r['kind']}` + AS-Norm")):
            m = r[mode]
            lines.append(
                f"| {label} | {m['1_clean_studio']['eer_threshold']:.4f} | {m['2_noisy_other']['eer_threshold']:.4f} | "
                f"{m['3_xspaces_cross_channel']['eer_threshold']:.4f} | {m['4_xspaces_same_channel']['eer_threshold']:.4f} | "
                f"{m['5_short_1_5s']['eer_threshold']:.4f} |"
            )

    with out_md.open("w", encoding="utf-8", newline="\n") as fm:
        fm.write("\n".join(lines) + "\n")
    print(f"\n[saved] {out_md}")
    print(f"[saved] {out_json}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark ResNet293-LM vs ReDimNet2+ vs ReDimNet2-B6 (+ AS-Norm)")
    parser.add_argument("--max-clips", type=int, default=6, help="Clips extracted per speaker (default: 6)")
    parser.add_argument("--asnorm-k", type=int, default=30, help="Top-K cohort imposters for AS-Norm (default: 30)")
    parser.add_argument("--download-only", action="store_true", help="Only download/verify models and extract LibriSpeech cache")
    args = parser.parse_args()

    models = ensure_models()
    subset = ensure_librispeech_subset(max_clips_per_spk=args.max_clips)
    if args.download_only:
        print("[done] Models and LibriSpeech benchmark cache ready.")
        return 0

    all_results: list[dict[str, Any]] = []
    for kind in ("resnet293", "redimnet2_plus", "redimnet2_b6"):
        all_results.append(evaluate_model(kind, models[kind], subset, asnorm_k=args.asnorm_k))

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_md = RESULTS_DIR / f"speaker_ab_{ts}.md"
    out_json = RESULTS_DIR / f"speaker_ab_{ts}.json"
    write_report(all_results, out_md, out_json)
    print("\n" + out_md.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
