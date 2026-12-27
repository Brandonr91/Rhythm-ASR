"""Pro Local ONNX Speaker Identification:
  - ReDimNet2+ LMFT (51 MB, 192-D, low-VRAM X Spaces calibrated default) & ReDimNet2-B6 on CUDA
  - WeSpeaker ResNet293-LM (109 MB, 256-D) on CUDA & CAM++ (29 MB) on CPU
  - Streaming Silero VAD v5 (~2 MB ONNX) on CPU to filter out music, clicks, and silence
  - Pyannote Segmentation 3.0 (~5.7 MB ONNX) on CPU for overlap masking & instant turn slicing
  - Quality-weighted centroid + multi-exemplar speaker memory with duplicate auto-merge
  - 2nd-pass full-utterance speaker verification & persistent saved voiceprints (voiceprints.json)
"""

from __future__ import annotations

import inspect
import json
import logging
import math
import os
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from cuda_env import configure_cuda_dlls, cuda_ort_providers, make_cuda_shrink_run_options

logger = logging.getLogger("parakeet_speaker")

SAMPLE_RATE = 16000
ROOT_DIR = Path(__file__).resolve().parent
REDIMNET2_B6_MODEL = ROOT_DIR / "models" / "speaker" / "ReDimNet2B6.onnx"
REDIMNET2_B6_WIN = 96000  # 6.0 s fixed waveform input contract for ReDimNet2B6 / ReDimNet2+
REDIMNET2_PLUS_MODEL = ROOT_DIR / "models" / "speaker" / "redimnet2_plus_fp32.onnx"
RESNET293_MODEL = ROOT_DIR / "models" / "speaker" / "wespeaker_en_voxceleb_resnet293_LM.onnx"
CAMPPLUS_MODEL = ROOT_DIR / "models" / "speaker" / "wespeaker_en_voxceleb_CAM++_LM.onnx"
DEFAULT_SPEAKER_MODEL = REDIMNET2_PLUS_MODEL
DEFAULT_VAD_MODEL = ROOT_DIR / "models" / "vad" / "silero_vad.onnx"
DEFAULT_SEG_MODEL = ROOT_DIR / "models" / "speaker" / "pyannote-segmentation-3.0" / "model.onnx"
COHORTS_DIR = ROOT_DIR / "models" / "speaker" / "cohorts"
VOICEPRINTS_FILE = ROOT_DIR / "voiceprints.json"

SPEAKER_MODEL_VERSIONS: dict[str, str] = {
    "ReDimNet2B6.onnx": "redimnet2_b6:v1:192d",
    "redimnet2_plus_fp32.onnx": "redimnet2_plus:lmft_v1:192d",
    "wespeaker_en_voxceleb_resnet293_LM.onnx": "resnet293_lm:v1:256d",
    "wespeaker_en_voxceleb_CAM++_LM.onnx": "campplus_lm:v1:512d",
}


def canonical_speaker_model_version(model_filename: str, dim: int) -> str:
    """Return explicit version tag for an embedding model so 192-D B6 and ReDimNet2+ never mix."""
    name = (model_filename or "").strip()
    if name in SPEAKER_MODEL_VERSIONS:
        return SPEAKER_MODEL_VERSIONS[name]
    low = name.lower()
    if "redimnet2_plus" in low:
        return f"redimnet2_plus:lmft_v1:{int(dim)}d"
    if "redimnet2b6" in low:
        return f"redimnet2_b6:v1:{int(dim)}d"
    if "resnet293" in low:
        return f"resnet293_lm:v1:{int(dim)}d"
    if "cam++" in low or "campplus" in low:
        return f"campplus_lm:v1:{int(dim)}d"
    return f"{low or 'unknown'}:v1:{int(dim)}d"

SPEAKER_PALETTE = (
    "#FF8ECAE6",  # Speaker 1: soft sky blue
    "#FFFFD166",  # Speaker 2: warm amber
    "#FFA8E6CF",  # Speaker 3: soft mint
    "#FFFFB3C6",  # Speaker 4: soft rose
    "#FFCDB4DB",  # Speaker 5: soft lavender
    "#FF90E0EF",  # Speaker 6: light cyan
    "#FFF4A261",  # Speaker 7: soft peach
    "#FFBDE0FE",  # Speaker 8: pale azure
    "#FFC7F9CC",  # Speaker 9: light sage
    "#FFFFCAD4",  # Speaker 10: blush pink
    "#FFE9C46A",  # Speaker 11: golden sand
    "#FFA2D2FF",  # Speaker 12: periwinkle
    "#FFD8F3DC",  # Speaker 13: honeydew
    "#FFF28482",  # Speaker 14: soft coral
    "#FFD6CCC2",  # Speaker 15: warm stone
    "#FFE0AAFF",  # Speaker 16: soft orchid
)


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 1127.0 * np.log(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (np.exp(mel / 1127.0) - 1.0)


def _build_kaldi_mel_matrix(
    sr: int = SAMPLE_RATE,
    n_fft: int = 512,
    n_mels: int = 80,
    low_freq: float = 20.0,
    high_freq: float = 7600.0,
) -> np.ndarray:
    n_bins = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sr / 2.0, n_bins, dtype=np.float64)
    low_mel = _hz_to_mel(np.array(low_freq))
    high_mel = _hz_to_mel(np.array(high_freq))
    mel_points = np.linspace(low_mel, high_mel, n_mels + 2, dtype=np.float64)
    hz_points = _mel_to_hz(mel_points)

    fb = np.zeros((n_bins, n_mels), dtype=np.float32)
    for m in range(n_mels):
        left, center, right = hz_points[m], hz_points[m + 1], hz_points[m + 2]
        up = (fft_freqs - left) / max(center - left, 1e-12)
        down = (right - fft_freqs) / max(right - center, 1e-12)
        fb[:, m] = np.maximum(0.0, np.minimum(up, down)).astype(np.float32)
    return fb


_MEL_FBANK = _build_kaldi_mel_matrix()
_POVEY_WIN = (np.hanning(400).astype(np.float32) ** 0.85).astype(np.float32)


def _highpass_boom(x: np.ndarray, sr: int = SAMPLE_RATE, low_hz: float = 55.0, high_hz: float = 95.0) -> np.ndarray:
    """Zero-phase FFT high-pass filter stripping <80 Hz room boom and desk resonance."""
    n = x.size
    if n < 64:
        return x
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sr))
    gain = np.ones_like(freqs, dtype=np.float32)
    gain[freqs <= low_hz] = 0.0
    trans = (freqs > low_hz) & (freqs < high_hz)
    if np.any(trans):
        phase = (freqs[trans] - low_hz) / (high_hz - low_hz)
        gain[trans] = (0.5 - 0.5 * np.cos(np.pi * phase)).astype(np.float32)
    spec *= gain
    return np.fft.irfft(spec, n=n).astype(np.float32, copy=False)


def preprocess_speaker_waveform(
    pcm_16k: np.ndarray,
    *,
    target_rms: float = 0.08,
    min_rms: float = 0.0025,
    max_gain: float = 6.0,
) -> tuple[np.ndarray, float]:
    """Normalize 16 kHz mono speech before waveform speaker embedding extraction.

    Applies DC-offset removal, <80 Hz room-boom high-pass filtering, silence/clipping/click
    SNR quality scoring, and bounded RMS gain normalization with soft tanh peak protection.
    Returns `(normalized_pcm_16k, snr_quality_0_to_1)`.
    """
    x = pcm_16k.astype(np.float32, copy=False).reshape(-1)
    if x.size == 0:
        return np.zeros(0, dtype=np.float32), 0.0
    if not np.all(np.isfinite(x)):
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)

    # 1. Strip DC bias and <80 Hz desk/room boom
    y = (x - float(np.mean(x))).astype(np.float32, copy=False)
    if y.size >= 512:
        y = _highpass_boom(y)

    rms = float(np.sqrt(np.mean(y * y)))
    if not math.isfinite(rms) or rms < (min_rms * 0.5):
        return np.zeros(0, dtype=np.float32), 0.0

    # 2. Estimate signal quality (voiced frame ratio, clipping penalty, click crest penalty)
    abs_y = np.abs(y)
    peak = float(np.max(abs_y))
    clip_ratio = float(np.mean(abs_y >= 0.985))
    frame_len = 320  # 20 ms at 16 kHz
    n_frames = y.size // frame_len
    if n_frames >= 3:
        framed = y[: n_frames * frame_len].reshape(n_frames, frame_len)
        f_rms = np.sqrt(np.mean(framed * framed, axis=1))
        noise_floor = float(np.percentile(f_rms, 15))
        voiced_ratio = float(np.mean(f_rms >= max(min_rms, rms * 0.35)))
        snr_db = 20.0 * math.log10(max(rms, 1e-6) / max(noise_floor, 1e-5))
        snr_factor = min(1.0, max(0.35, (snr_db + 3.0) / 18.0))
    else:
        voiced_ratio = 1.0 if rms >= min_rms else 0.5
        snr_factor = 0.75

    crest = peak / max(rms, 1e-6)
    clip_penalty = max(0.35, 1.0 - 4.0 * clip_ratio) if clip_ratio > 0.01 else 1.0
    click_penalty = 0.65 if crest > 16.0 else 1.0
    voiced_factor = min(1.0, max(0.40, voiced_ratio / 0.55))
    snr_q = float(max(0.20, min(1.0, snr_factor * voiced_factor * clip_penalty * click_penalty)))

    # 3. Smooth RMS loudness normalization for codec / quiet-mic invariance (crucial for ReDimNet2+)
    gain = max(0.5, min(float(max_gain), float(target_rms) / max(rms, 1e-6)))
    scaled = (y * gain).astype(np.float32, copy=False)
    if float(np.max(np.abs(scaled))) > 0.95:
        scaled = np.tanh(scaled).astype(np.float32, copy=False)
    return scaled, snr_q


def kaldi_fbank_80(pcm_16k: np.ndarray) -> np.ndarray:
    """Compute WeSpeaker/Kaldi 80-bin log-mel fbank with 80 Hz boom filter and global mean subtraction."""
    x = pcm_16k.astype(np.float32, copy=False).reshape(-1)
    if x.size < 400:
        return np.zeros((0, 80), dtype=np.float32)

    x = _highpass_boom(x) * 32768.0
    frames = np.lib.stride_tricks.sliding_window_view(x, 400)[::160].copy()
    frames -= frames.mean(axis=1, keepdims=True)
    frames[:, 1:] = frames[:, 1:] - 0.97 * frames[:, :-1]
    frames[:, 0] *= 0.03
    frames *= _POVEY_WIN

    power = np.abs(np.fft.rfft(frames, n=512, axis=1)).astype(np.float32) ** 2
    mel_e = np.maximum(power @ _MEL_FBANK, 1e-10)
    feats = np.log(mel_e).astype(np.float32)
    feats -= feats.mean(axis=0, keepdims=True)
    return feats


def speaker_color(speaker_id: str) -> str:
    if not speaker_id:
        return "#FFEAEAEA"
    digits = "".join(ch for ch in speaker_id if ch.isdigit())
    idx = (int(digits) - 1) if digits else (abs(hash(speaker_id)) % len(SPEAKER_PALETTE))
    return SPEAKER_PALETTE[idx % len(SPEAKER_PALETTE)]


class SileroStreamVad:
    """Stateful streaming Silero VAD v5 ONNX wrapper (32 ms / 512-sample frames on CPU)."""

    HOP = 512
    CONTEXT = 64
    _EMPTY_F32 = np.zeros(0, dtype=np.float32)

    def __init__(self, model_path: Path = DEFAULT_VAD_MODEL, threshold: float = 0.45) -> None:
        self.model_path = Path(model_path)
        self.threshold = float(threshold)
        self._sess = None
        self._sr_arr = np.array([SAMPLE_RATE], dtype=np.int64)
        self._inp_buf = np.zeros((1, self.CONTEXT + self.HOP), dtype=np.float32)
        self._out_names = ["output", "stateN"]
        self.reset()

    def is_available(self) -> bool:
        return self.model_path.is_file()

    def load(self) -> bool:
        if self._sess is not None:
            return True
        if not self.model_path.is_file():
            return False
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
        self._sess = ort.InferenceSession(
            str(self.model_path), opts, providers=["CPUExecutionProvider"]
        )
        self.reset()
        return True

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._ctx = np.zeros(self.CONTEXT, dtype=np.float32)
        self._rem = np.zeros(0, dtype=np.float32)
        self.last_prob = 0.0

    def extract_speech(self, pcm_16k: np.ndarray) -> tuple[np.ndarray, float]:
        """Filter incoming 16 kHz audio through Silero VAD; returns (speech_pcm, max_prob)."""
        if self._sess is None or pcm_16k.size == 0:
            return pcm_16k, 1.0

        chunk_f32 = pcm_16k.astype(np.float32, copy=False)
        rem_n = self._rem.size
        if rem_n + chunk_f32.size < self.HOP:
            self._rem = np.concatenate([self._rem, chunk_f32]) if rem_n > 0 else chunk_f32.copy()
            self.last_prob = 0.0
            return self._EMPTY_F32, 0.0

        buf = np.concatenate([self._rem, chunk_f32]) if rem_n > 0 else chunk_f32
        kept: list[np.ndarray] = []
        max_prob = 0.0
        pos = 0
        sr_arr = self._sr_arr
        inp_buf = self._inp_buf
        out_names = self._out_names
        ctx_n = self.CONTEXT
        hop_n = self.HOP
        while pos + hop_n <= buf.size:
            chunk = buf[pos : pos + hop_n]
            inp_buf[0, :ctx_n] = self._ctx
            inp_buf[0, ctx_n:] = chunk
            out, new_state = self._sess.run(
                out_names,
                {"input": inp_buf, "state": self._state, "sr": sr_arr},
            )
            self._state = new_state
            self._ctx = chunk[-ctx_n:]
            prob = float(out[0, 0])
            if prob > max_prob:
                max_prob = prob
            if prob >= self.threshold:
                kept.append(chunk)
            pos += hop_n

        self._rem = buf[pos:].copy() if pos < buf.size else self._EMPTY_F32
        self.last_prob = max_prob
        if not kept:
            return self._EMPTY_F32, max_prob
        if len(kept) == 1:
            return kept[0].copy(), max_prob
        return np.concatenate(kept), max_prob


class PyannoteSegmenter:
    """CPU ONNX runner for pyannote-segmentation-3.0 (7-class powerset: silence, 3 speakers, 3 overlaps).

    Runs asynchronously on CPU (~4-6.5 ms for 3-5 s windows, 0 VRAM) to:
      1. Mask simultaneous multi-speaker overlaps so crosstalk never pollutes voiceprints.
      2. Slice only the active speaker's clean frames at turn boundaries without waiting for silence.
    """

    RF_SHIFT = 270      # 16.875 ms per frame at 16 kHz
    RF_SIZE = 991       # ~61.9 ms receptive field
    MAX_WIN_SAMPLES = 10 * SAMPLE_RATE
    MIN_SINGLE_CONF = 0.70
    MIN_GATED_FRAMES = 60  # ~1.01 s minimum before falling back to ungated argmax
    DEFAULT_COLLAR_MS = 120
    DEFAULT_MIN_TURN_S = 0.45

    def __init__(
        self,
        model_path: Path = DEFAULT_SEG_MODEL,
        min_confidence: float = MIN_SINGLE_CONF,
        collar_ms: int = DEFAULT_COLLAR_MS,
        min_turn_s: float = DEFAULT_MIN_TURN_S,
    ) -> None:
        self.model_path = Path(model_path)
        self.min_confidence = float(min_confidence)
        self.collar_ms = max(0, min(400, int(collar_ms)))
        self.min_turn_s = max(0.20, min(2.00, float(min_turn_s)))
        self._sess = None
        self._in_name = "x"
        self._out_name = "y"

    def configure(
        self,
        *,
        collar_ms: int | None = None,
        min_turn_s: float | None = None,
    ) -> None:
        if collar_ms is not None:
            self.collar_ms = max(0, min(400, int(collar_ms)))
        if min_turn_s is not None:
            self.min_turn_s = max(0.20, min(2.00, float(min_turn_s)))

    @classmethod
    def smooth_classes_and_collar(
        cls,
        classes: np.ndarray,
        collar_frames: int = 7,
        spike_frames: int = 3,
    ) -> np.ndarray:
        """Suppress <=50ms micro-flicker spikes and bridge same-speaker intra-turn silence collars.

        Never bridges across overlap classes (4..6) or distinct single-speaker classes (1..3).
        """
        n = int(classes.size)
        if n <= 2 or (collar_frames <= 0 and spike_frames <= 0):
            return classes
        out = classes.copy()

        # Pass 1: absorb isolated micro-spikes (<= spike_frames) flanked by identical classes
        if spike_frames > 0:
            i = 0
            while i < n:
                j = i + 1
                c_cur = int(out[i])
                while j < n and int(out[j]) == c_cur:
                    j += 1
                run_len = j - i
                if run_len <= spike_frames and c_cur <= 3 and i > 0 and j < n:
                    c_left = int(out[i - 1])
                    c_right = int(out[j])
                    if c_left == c_right and c_left <= 3:
                        out[i:j] = c_left
                i = j

        # Pass 2: bridge brief silence collars (class == 0) flanked by the SAME single speaker (1..3)
        if collar_frames > 0:
            i = 0
            while i < n:
                if int(out[i]) != 0:
                    i += 1
                    continue
                j = i + 1
                while j < n and int(out[j]) == 0:
                    j += 1
                gap_len = j - i
                if gap_len <= collar_frames and i > 0 and j < n:
                    c_left = int(out[i - 1])
                    c_right = int(out[j])
                    if 1 <= c_left <= 3 and c_left == c_right:
                        out[i:j] = c_left
                i = j
        return out

    def is_available(self) -> bool:
        return self.model_path.is_file()

    def load(self) -> bool:
        if self._sess is not None:
            return True
        if not self.model_path.is_file():
            return False
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
        sess = ort.InferenceSession(
            str(self.model_path), opts, providers=["CPUExecutionProvider"]
        )
        self._in_name = sess.get_inputs()[0].name
        self._out_name = sess.get_outputs()[0].name
        self._sess = sess
        return True

    def unload(self) -> None:
        self._sess = None

    def _classify(self, pcm_16k: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        sess = self._sess
        if sess is None or pcm_16k.size < self.RF_SIZE + self.RF_SHIFT:
            return None
        wav = pcm_16k.astype(np.float32, copy=False).reshape(-1)
        if wav.size > self.MAX_WIN_SAMPLES:
            wav = wav[-self.MAX_WIN_SAMPLES :]
        y = sess.run([self._out_name], {self._in_name: wav[None, None, :]})[0][0]
        # pyannote-segmentation-3.0 outputs log-probabilities (sum(exp(y)) == 1.0)
        probs = np.exp(np.clip(y, -40.0, 0.0))
        classes = np.argmax(probs, axis=-1)
        top_probs = np.max(probs, axis=-1)
        return classes, top_probs

    @classmethod
    def _extract_class_audio(
        cls,
        wav: np.ndarray,
        classes: np.ndarray,
        target_cls: int,
        top_probs: np.ndarray | None = None,
        min_conf: float = 0.0,
    ) -> np.ndarray:
        """Extract contiguous sample runs matching target_cls, confidence-gated when enough speech remains."""
        mask = classes == target_cls
        if not np.any(mask):
            return np.zeros(0, dtype=np.float32)
        if top_probs is not None and min_conf > 0.0:
            gated = mask & (top_probs >= min_conf)
            if int(np.sum(gated)) >= cls.MIN_GATED_FRAMES:
                mask = gated
        padded = np.concatenate(([False], mask, [False]))
        diff = np.diff(padded.astype(np.int8))
        starts = np.flatnonzero(diff == 1)
        ends = np.flatnonzero(diff == -1)
        n = wav.size
        pieces: list[np.ndarray] = []
        for s_f, e_f in zip(starts, ends):
            s_idx = int(s_f) * cls.RF_SHIFT
            e_idx = min(int(e_f) * cls.RF_SHIFT + cls.RF_SHIFT, n)
            if e_idx > s_idx:
                pieces.append(wav[s_idx:e_idx])
        if not pieces:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(pieces)

    def analyze_tail_with_boundary(
        self,
        pcm_16k: np.ndarray,
        tail_s: float = 2.6,
        *,
        collar_ms: int | None = None,
        min_turn_s: float | None = None,
    ) -> tuple[np.ndarray, float, bool, float]:
        """Analyze rolling speech window; returns (clean_active_pcm, overlap_ratio, speaker_changed, change_age_s).

        - `clean_active_pcm`: frames from the tail belonging solely to the current active speaker.
        - `overlap_ratio`: fraction of tail speech frames classified as multi-speaker overlap (classes 4..6).
        - `speaker_changed`: True if a different single-speaker class was clearly active earlier in the window.
        - `change_age_s`: seconds elapsed from the detected single-speaker switch boundary to the window end.
        """
        wav = pcm_16k.astype(np.float32, copy=False).reshape(-1)
        if self._sess is None or wav.size < SAMPLE_RATE:
            return wav[-int(tail_s * SAMPLE_RATE) :], 0.0, False, 0.0
        if wav.size > self.MAX_WIN_SAMPLES:
            wav = wav[-self.MAX_WIN_SAMPLES :]

        classified = self._classify(wav)
        if classified is None:
            return wav[-int(tail_s * SAMPLE_RATE) :], 0.0, False, 0.0
        raw_classes, top_probs = classified
        if raw_classes.size == 0:
            return wav[-int(tail_s * SAMPLE_RATE) :], 0.0, False, 0.0

        eff_collar_ms = self.collar_ms if collar_ms is None else max(0, min(400, int(collar_ms)))
        eff_min_turn_s = self.min_turn_s if min_turn_s is None else max(0.20, min(2.00, float(min_turn_s)))
        collar_frames = int(round((eff_collar_ms / 1000.0) * SAMPLE_RATE / self.RF_SHIFT))
        classes = self.smooth_classes_and_collar(raw_classes, collar_frames=collar_frames, spike_frames=3)

        tail_frames = max(1, int(round(tail_s * SAMPLE_RATE / self.RF_SHIFT)))
        tail_start_f = max(0, classes.size - tail_frames)
        tail_cls = classes[tail_start_f:]
        tail_probs = top_probs[tail_start_f:]

        speech_frames = int(np.sum(tail_cls >= 1))
        if speech_frames == 0:
            return np.zeros(0, dtype=np.float32), 0.0, False, 0.0
        ov_frames = int(np.sum(tail_cls >= 4))
        ov_ratio = float(ov_frames) / float(speech_frames)

        # Find the dominant single-speaker class at the most recent ~1.6 s of the tail
        recent_frames = min(tail_cls.size, 95)
        recent_cls = tail_cls[-recent_frames:]
        recent_single = recent_cls[(recent_cls >= 1) & (recent_cls <= 3)]
        if recent_single.size == 0:
            return np.zeros(0, dtype=np.float32), ov_ratio, False, 0.0

        min_turn_frames = max(12, int(round(eff_min_turn_s * SAMPLE_RATE / self.RF_SHIFT)))
        dom_cls = int(np.bincount(recent_single).argmax())
        nz_single = np.flatnonzero((recent_cls >= 1) & (recent_cls <= 3))
        if nz_single.size > 0:
            last_cls = int(recent_cls[nz_single[-1]])
            run_len = 0
            for idx in range(int(nz_single[-1]), -1, -1):
                c = int(recent_cls[idx])
                if c == last_cls:
                    run_len += 1
                elif c == 0:
                    continue
                else:
                    break
            if run_len >= min_turn_frames:
                dom_cls = last_cls

        # Detect whether a different single speaker had >= ~85% of min_turn_s earlier in the full window
        min_other_frames = max(12, int(round(max(0.28, eff_min_turn_s * 0.88) * SAMPLE_RATE / self.RF_SHIFT)))
        other_mask = (classes >= 1) & (classes <= 3) & (classes != dom_cls)
        other_single_frames = int(np.sum(other_mask))
        speaker_changed = other_single_frames >= min_other_frames

        change_age_s = 0.0
        if speaker_changed:
            other_idxs = np.flatnonzero(other_mask)
            dom_after = np.flatnonzero((classes == dom_cls) & (np.arange(classes.size) > int(other_idxs[-1])))
            if dom_after.size > 0:
                switch_f = int(dom_after[0])
                change_age_s = max(0.0, float(classes.size - switch_f) * self.RF_SHIFT / float(SAMPLE_RATE))

        # Extract ONLY high-confidence frames of dom_cls inside the tail slice
        tail_sample_offset = tail_start_f * self.RF_SHIFT
        tail_wav = wav[tail_sample_offset:]
        clean_pcm = self._extract_class_audio(
            tail_wav,
            tail_cls,
            dom_cls,
            top_probs=tail_probs,
            min_conf=self.min_confidence,
        )
        return clean_pcm, ov_ratio, speaker_changed, change_age_s

    def analyze_tail(
        self,
        pcm_16k: np.ndarray,
        tail_s: float = 2.6,
    ) -> tuple[np.ndarray, float, bool]:
        clean_pcm, ov_ratio, speaker_changed, _age = self.analyze_tail_with_boundary(pcm_16k, tail_s=tail_s)
        return clean_pcm, ov_ratio, speaker_changed

    def extract_dominant_utterance_with_share(self, pcm_16k: np.ndarray) -> tuple[np.ndarray, float, float]:
        """Filter a finalized utterance to its dominant clean speaker; returns (clean_pcm, ov_ratio, dominant_share)."""
        wav = pcm_16k.astype(np.float32, copy=False).reshape(-1)
        if self._sess is None or wav.size < SAMPLE_RATE:
            return wav, 0.0, 1.0
        if wav.size > self.MAX_WIN_SAMPLES:
            wav = wav[-self.MAX_WIN_SAMPLES :]

        classified = self._classify(wav)
        if classified is None:
            return wav, 0.0, 1.0
        raw_classes, top_probs = classified
        if raw_classes.size == 0:
            return wav, 0.0, 1.0

        collar_frames = int(round((self.collar_ms / 1000.0) * SAMPLE_RATE / self.RF_SHIFT))
        classes = self.smooth_classes_and_collar(raw_classes, collar_frames=collar_frames, spike_frames=3)

        speech_frames = int(np.sum(classes >= 1))
        if speech_frames == 0:
            return np.zeros(0, dtype=np.float32), 0.0, 0.0
        ov_frames = int(np.sum(classes >= 4))
        ov_ratio = float(ov_frames) / float(speech_frames)

        single = classes[(classes >= 1) & (classes <= 3)]
        if single.size == 0:
            return np.zeros(0, dtype=np.float32), ov_ratio, 0.0
        counts = np.bincount(single)
        dom_cls = int(counts.argmax())
        dom_share = float(counts[dom_cls]) / float(single.size)
        clean_pcm = self._extract_class_audio(
            wav,
            classes,
            dom_cls,
            top_probs=top_probs,
            min_conf=self.min_confidence,
        )
        return clean_pcm, ov_ratio, dom_share

    def extract_dominant_utterance(self, pcm_16k: np.ndarray) -> tuple[np.ndarray, float]:
        clean_pcm, ov_ratio, _share = self.extract_dominant_utterance_with_share(pcm_16k)
        return clean_pcm, ov_ratio


@dataclass
class SpeakerProfile:
    speaker_id: str
    exemplars: list[np.ndarray] = field(default_factory=list)
    qualities: list[float] = field(default_factory=list)
    centroid: np.ndarray | None = None
    centroid_weight: float = 0.0
    saved: bool = False
    seen_in_session: bool = True
    count: int = 1
    last_seen_t: float = 0.0
    session_exemplars: list[np.ndarray] = field(default_factory=list)
    session_qualities: list[float] = field(default_factory=list)
    _ex_mat: np.ndarray | None = field(default=None, init=False, repr=False, compare=False)

    MAX_SESSION_ADAPTERS = 2
    SESSION_ADAPTER_WEIGHT = 0.55
    OUTLIER_LOO_THRESH = 0.48
    OUTLIER_CLUSTER_COHESION = 0.58

    def __post_init__(self) -> None:
        if self.exemplars:
            if len(self.qualities) != len(self.exemplars):
                default_q = 1.0 if self.saved else 0.7
                self.qualities = [default_q for _ in self.exemplars]
            if self.session_exemplars and len(self.session_qualities) != len(self.session_exemplars):
                self.session_qualities = [0.75 for _ in self.session_exemplars]
            self._sync_ex_mat()
            if self.centroid is None:
                self._recompute_centroid()

    def _sync_ex_mat(self) -> np.ndarray | None:
        if not self.exemplars and not self.session_exemplars:
            self._ex_mat = None
            return None
        all_vecs = [*self.exemplars, *self.session_exemplars] if self.session_exemplars else self.exemplars
        self._ex_mat = np.ascontiguousarray(np.stack(all_vecs, axis=0), dtype=np.float32)
        return self._ex_mat

    def _get_ex_mat(self) -> np.ndarray | None:
        total_n = len(self.exemplars) + len(self.session_exemplars)
        if total_n == 0:
            self._ex_mat = None
            return None
        if self._ex_mat is None or self._ex_mat.shape[0] != total_n:
            return self._sync_ex_mat()
        return self._ex_mat

    def _recompute_centroid(self) -> None:
        if not self.exemplars and not self.session_exemplars:
            self.centroid = None
            self.centroid_weight = 0.0
            self._ex_mat = None
            return
        w_list = [max(0.2, float(q)) for q in self.qualities]
        if self.session_exemplars:
            w_list.extend(self.SESSION_ADAPTER_WEIGHT * max(0.2, float(sq)) for sq in self.session_qualities)
        weights = np.array(w_list, dtype=np.float32)
        stacked = self._sync_ex_mat()
        assert stacked is not None
        mean_v = (stacked * weights[:, None]).sum(axis=0)
        norm = float(np.linalg.norm(mean_v))
        if norm > 1e-8:
            self.centroid = (mean_v / norm).astype(np.float32, copy=False)
            self.centroid_weight = float(weights.sum())
        else:
            base = self.exemplars[0] if self.exemplars else self.session_exemplars[0]
            self.centroid = base.copy()
            self.centroid_weight = float(weights[0])

    def similarity(self, emb: np.ndarray) -> float:
        mat = self._get_ex_mat()
        if mat is None:
            return -1.0
        dots = mat @ emb
        n_ex = dots.shape[0]
        if n_ex == 1:
            top_sim = float(dots[0])
        elif n_ex == 2:
            top_sim = 0.5 * float(dots[0] + dots[1])
        else:
            m1 = -2.0
            m2 = -2.0
            for v in dots.tolist():
                if v >= m1:
                    m2 = m1
                    m1 = v
                elif v > m2:
                    m2 = v
            top_sim = 0.5 * (m1 + m2)
        if self.centroid is not None:
            c_sim = float(np.dot(emb, self.centroid))
            return 0.5 * c_sim + 0.5 * top_sim
        return top_sim

    def _evict_cold_start_outlier(self) -> bool:
        """Evict a single noisy cold-start outlier exemplar once >=4 cohesive exemplars exist."""
        n = len(self.exemplars)
        if n < 4:
            return False
        worst_idx = -1
        worst_loo = 1.0
        for k in range(n):
            if self.qualities[k] >= 0.82:
                continue
            other_idxs = [i for i in range(n) if i != k]
            other_vecs = np.stack([self.exemplars[i] for i in other_idxs], axis=0)
            other_w = np.array([max(0.2, float(self.qualities[i])) for i in other_idxs], dtype=np.float32)
            mean_o = (other_vecs * other_w[:, None]).sum(axis=0)
            norm_o = float(np.linalg.norm(mean_o))
            if norm_o <= 1e-8:
                continue
            mean_o = (mean_o / norm_o).astype(np.float32, copy=False)
            loo = float(np.dot(self.exemplars[k], mean_o))
            if loo < self.OUTLIER_LOO_THRESH and loo < worst_loo:
                # Verify remaining exemplars form a cohesive cluster before evicting
                pair_dots = other_vecs @ other_vecs.T
                m_cnt = other_vecs.shape[0]
                off_diag_mean = float((np.sum(pair_dots) - m_cnt) / max(1, m_cnt * (m_cnt - 1)))
                if off_diag_mean >= self.OUTLIER_CLUSTER_COHESION:
                    worst_loo = loo
                    worst_idx = k
        if worst_idx >= 0:
            self.exemplars.pop(worst_idx)
            self.qualities.pop(worst_idx)
            return True
        return False

    def _prune_farthest_first(self, max_exemplars: int) -> None:
        if len(self.exemplars) <= max_exemplars:
            return
        anchor_idx = int(np.argmax(self.qualities))
        chosen = [anchor_idx]
        remaining = [i for i in range(len(self.exemplars)) if i != anchor_idx]
        while len(chosen) < max_exemplars and remaining:
            best_cand = min(
                remaining,
                key=lambda idx: max(float(np.dot(self.exemplars[idx], self.exemplars[c])) for c in chosen),
            )
            chosen.append(best_cand)
            remaining.remove(best_cand)
        self.exemplars = [self.exemplars[i] for i in chosen]
        self.qualities = [self.qualities[i] for i in chosen]

    def maybe_add_session_adapter(
        self,
        emb: np.ndarray,
        quality: float = 0.78,
        max_adapters: int = MAX_SESSION_ADAPTERS,
    ) -> bool:
        """Attach a RAM-only live channel-adapter exemplar to a saved profile without dirtying disk."""
        if not self.saved or not self.exemplars or max_adapters <= 0:
            return False
        q = float(max(0.2, min(1.0, quality)))
        if q < 0.72:
            return False
        mat = self._get_ex_mat()
        max_sim = float(np.max(mat @ emb)) if mat is not None else max(float(np.dot(emb, ex)) for ex in self.exemplars)
        if max_sim >= 0.93 or max_sim < 0.56:
            return False
        if len(self.session_exemplars) < max_adapters:
            self.session_exemplars.append(emb.copy())
            self.session_qualities.append(q)
        else:
            weak_i = int(np.argmin(self.session_qualities))
            self.session_exemplars[weak_i] = emb.copy()
            self.session_qualities[weak_i] = q
        self._recompute_centroid()
        return True

    def maybe_add_exemplar(self, emb: np.ndarray, max_exemplars: int = 8, quality: float = 0.7) -> bool:
        self.count += 1
        if self.saved:
            return bool(self.maybe_add_session_adapter(emb, quality=quality))
        q = float(max(0.2, min(1.0, quality)))
        if not self.exemplars:
            self.exemplars.append(emb.copy())
            self.qualities.append(q)
            self._recompute_centroid()
            return True

        # Allow replacing a single low-quality cold-start anchor once cleaner speech arrives
        if len(self.exemplars) == 1 and self.qualities[0] < 0.75 and q >= self.qualities[0] + 0.12:
            self.exemplars[0] = emb.copy()
            self.qualities[0] = q
            self._recompute_centroid()
            return True

        mat = self._get_ex_mat()
        dots = (mat @ emb) if mat is not None else np.array([float(np.dot(emb, ex)) for ex in self.exemplars], dtype=np.float32)
        best_k = int(np.argmax(dots))
        max_sim = float(dots[best_k])
        # Only add if distinct enough to capture vocal/channel variety; otherwise refine anchor quality
        if max_sim < 0.93:
            self.exemplars.append(emb.copy())
            self.qualities.append(q)
            self._evict_cold_start_outlier()
            if len(self.exemplars) > max_exemplars:
                self._prune_farthest_first(max_exemplars)
            self._recompute_centroid()
            return True
        if best_k < len(self.qualities) and q > self.qualities[best_k]:
            self.qualities[best_k] = min(1.0, 0.5 * self.qualities[best_k] + 0.5 * q)
            self._recompute_centroid()
            return True
        return False

    def absorb_manual_exemplar(self, emb: np.ndarray, max_exemplars: int = 8, quality: float = 0.85) -> bool:
        """Explicit human-verified exemplar merge (enriches persisted exemplars cleanly)."""
        q = float(max(0.5, min(1.0, quality)))
        if not self.exemplars:
            self.exemplars.append(emb.copy())
            self.qualities.append(q)
            self._recompute_centroid()
            return True
        max_sim = max(float(np.dot(emb, ex)) for ex in self.exemplars)
        if max_sim >= 0.96:
            return False
        self.exemplars.append(emb.copy())
        self.qualities.append(q)
        if len(self.exemplars) > max_exemplars:
            self._prune_farthest_first(max_exemplars)
        self._recompute_centroid()
        return True


class SpeakerDiarizer:
    """Online voice-embedding speaker tracker with ResNet293-LM GPU, Silero VAD,
    pyannote-segmentation-3.0 CPU overlap/turn slicing, duplicate auto-merge, and Pass 2 polish.
    """

    SPEECH_RMS_THRESH = 0.008
    MIN_EVAL_S = 1.5
    MIN_SEG_CLEAN_S = 1.0
    MAX_BUF_S = 4.5
    MAX_SEG_BUF_S = 6.0
    EVAL_INTERVAL_S = 0.45
    PAUSE_RESET_S = 0.55
    MAX_EXEMPLARS = 8
    SWITCH_MARGIN = 0.06
    CLEARLY_NEW_DROP = 0.20
    OVERLAP_SKIP_RATIO = 0.25
    MERGE_CENTROID_MARGIN = 0.08
    MERGE_EXEMPLAR_MARGIN = 0.10
    ORPHAN_MAX_COUNT = 6            # multi-turn early splits remain eligible for convergence
    ORPHAN_MAX_EXEMPLARS = 4
    COOCCUR_VETO_STRIKES = 2        # 2 in-window distinct switches (or 1 overlap switch) veto auto-merge
    MAX_COOCCUR_PAIRS = 256
    PASS2_MERGE_SWEEP_EVERY = 8
    LRU_EVICT_BRIEF_COUNT = 2       # 1-2 turn phantom/brief guest slots recycle faster
    LRU_EVICT_BRIEF_IDLE_S = 900.0  # recycle brief 1-2 turn unnamed guests idle > 15 min
    LRU_EVICT_IDLE_S = 3600.0       # retain established 3+ turn unnamed guests for 60 min
    PASS2_DOMINANT_SHARE_MIN = 0.68 # prevent clobbering 2-speaker straddled utterances in Pass 2
    MAX_ASNORM_CACHE = 128          # flat O(1) memory cap on cached profile AS-Norm cohort stats

    def __init__(
        self,
        model_path: Path | None = None,
        threshold: float = 0.52,
        max_speakers: int = 8,
        model_choice: str = "redimnet2_plus",
        provider: str = "cuda",
        use_vad: bool = True,
        use_segmentation: bool = True,
        collar_ms: int = 120,
        min_turn_s: float = 0.45,
        ambiguity_margin: float = 0.035,
        enroll_min_quality: float = 0.52,
        asnorm_enabled: bool = True,
        asnorm_top_k: int = 30,
        strict_cuda: bool = True,
        voiceprints_path: Path = VOICEPRINTS_FILE,
        on_utterance_speaker: Callable[[int, str], None] | None = None,
        on_speaker_merged: Callable[[str, str], None] | None = None,
        on_turn_boundary: Callable[[str, str, float, int], None] | None = None,
    ) -> None:
        self.model_choice = model_choice
        self.requested_provider = provider
        self.use_vad = bool(use_vad)
        self.use_segmentation = bool(use_segmentation)
        self.collar_ms = max(0, min(400, int(collar_ms)))
        self.min_turn_s = max(0.20, min(2.00, float(min_turn_s)))
        self.ambiguity_margin = max(0.0, min(0.25, float(ambiguity_margin)))
        self.enroll_min_quality = max(0.20, min(0.95, float(enroll_min_quality)))
        self.asnorm_enabled = bool(asnorm_enabled)
        self.asnorm_top_k = max(5, int(asnorm_top_k))
        self.strict_cuda = bool(strict_cuda)
        self.voiceprints_path = Path(voiceprints_path)
        self.model_path = Path(model_path) if model_path is not None else self._resolve_model_path(model_choice)
        self.threshold = float(threshold)
        self.max_speakers = max(2, int(max_speakers))
        self.on_utterance_speaker = on_utterance_speaker
        self.on_speaker_merged = on_speaker_merged
        self.on_turn_boundary = on_turn_boundary

        self._lock = threading.Lock()
        self._sess = None
        self.active_provider = ""
        self.active_model_name = ""
        self.active_model_version = ""
        self.emb_dim = 0
        self._input_mode = "fbank_80"
        self._supports_batch = False
        self._cohort_mat: np.ndarray | None = None
        self._asnorm_centroid_cache: OrderedDict[bytes, tuple[float, float]] = OrderedDict()
        self._profiles_model = ""
        self._profiles_model_name = ""
        self._profiles_dim = 0
        self._in_name = "feats"
        self._out_name = "embs"

        self.vad = SileroStreamVad(DEFAULT_VAD_MODEL)
        self._vad_ready = False

        self.segmenter = PyannoteSegmenter(
            DEFAULT_SEG_MODEL,
            collar_ms=self.collar_ms,
            min_turn_s=self.min_turn_s,
        )
        self._seg_ready = False

        self._profiles: list[SpeakerProfile] = []
        self._custom_names: dict[str, str] = {}
        self._speakers_ver: int = 0
        self._utt_cb_sig_cache: tuple[object, bool] | None = None
        self._next_guest_num: int = 1
        self._active_id: str = ""
        self._pending_id: str = ""
        self._pending_hits: int = 0

        self._speech_chunks: deque[np.ndarray] = deque()
        self._speech_len: int = 0
        self._seg_chunks: deque[np.ndarray] = deque()
        self._seg_len: int = 0
        self._last_speech_t: float = 0.0
        self._last_eval_t: float = 0.0
        self._after_pause: bool = True

        # Dedicated background thread handling both live speaker eval and Pass 2 utterance polish
        self._load_lock = threading.Lock()
        self._sess_lock = threading.Lock()
        self._vad_lock = threading.Lock()
        self._vp_file_lock = threading.Lock()
        self._saved_names_cache: list[str] | None = None
        self._eval_lock = threading.Lock()
        self._eval_evt = threading.Event()
        self._eval_stop = threading.Event()
        self._eval_pending: tuple[np.ndarray, np.ndarray, bool, int, float] | None = None
        self._utt_q: deque[tuple[int, np.ndarray, int]] = deque(maxlen=8)
        self._eval_gen: int = 0
        self._load_gen: int = 0
        self._eval_thread: threading.Thread | None = None
        self.on_telemetry: Callable[[str, dict], None] | None = None
        self.debug_attribution_trace: bool = False
        self._pending_merge_telemetry: list[dict] = []
        self._pending_merge_eval_telemetry: list[dict] = []
        self._merge_eval_last_sig: dict[tuple[str, str], tuple[str, float, float, int, int]] = {}
        self._cooccur_veto: OrderedDict[tuple[str, str], int] = OrderedDict()
        self._pass2_sweep_counter: int = 0

    @staticmethod
    def short_model_tag(model_name_or_choice: str) -> str:
        low = (model_name_or_choice or "").lower()
        if "redimnet2_plus" in low or "redimnet2+" in low:
            return "ReDimNet2+"
        if "redimnet2" in low:
            return "ReDimNet2-B6"
        if "resnet293" in low:
            return "ResNet293"
        return "CAM++"

    @staticmethod
    def expected_model_token(choice: str) -> str:
        c = (choice or "").strip().lower()
        if c == "redimnet2_plus":
            return "redimnet2_plus"
        if c == "redimnet2_b6":
            return "redimnet2b6"
        if c == "resnet293":
            return "resnet293"
        return "cam++"

    @staticmethod
    def canonical_choice_spec(choice: str) -> tuple[str, int]:
        c = (choice or "").strip().lower()
        if c == "redimnet2_plus":
            return (REDIMNET2_PLUS_MODEL.name, 192)
        if c == "resnet293":
            return (RESNET293_MODEL.name, 256)
        if c == "campplus":
            return (CAMPPLUS_MODEL.name, 512)
        return (REDIMNET2_B6_MODEL.name, 192)

    @staticmethod
    def _resolve_model_path(choice: str) -> Path:
        c = (choice or "").strip().lower()
        if c == "redimnet2_plus" and REDIMNET2_PLUS_MODEL.is_file():
            return REDIMNET2_PLUS_MODEL
        if c == "redimnet2_b6" and REDIMNET2_B6_MODEL.is_file():
            return REDIMNET2_B6_MODEL
        if c == "resnet293" and RESNET293_MODEL.is_file():
            return RESNET293_MODEL
        if c == "campplus" and CAMPPLUS_MODEL.is_file():
            return CAMPPLUS_MODEL
        for fallback in (REDIMNET2_PLUS_MODEL, REDIMNET2_B6_MODEL, RESNET293_MODEL, CAMPPLUS_MODEL):
            if fallback.is_file():
                return fallback
        return REDIMNET2_B6_MODEL if c == "redimnet2_b6" else REDIMNET2_PLUS_MODEL

    def is_available(self) -> bool:
        return self._resolve_model_path(self.model_choice).is_file() or self.model_path.is_file()

    @property
    def is_loaded(self) -> bool:
        with self._sess_lock:
            return self._sess is not None

    def _ensure_aux_models(self) -> None:
        """Lazily load Silero VAD and PyannoteSegmenter if toggled on after initial load."""
        with self._lock:
            want_vad = self.use_vad
            want_seg = self.use_segmentation and self.use_vad
        if want_seg and not self._seg_ready and self.segmenter.is_available():
            try:
                seg_ok = self.segmenter.load()
            except Exception as exc:
                logger.warning("Could not load pyannote-segmentation-3.0; falling back to Silero VAD: %s", exc)
                seg_ok = False
            with self._sess_lock:
                if self._sess is not None:
                    self._seg_ready = seg_ok
        if want_vad and not self._vad_ready and self.vad.is_available():
            with self._vad_lock:
                if self._sess is not None:
                    self._vad_ready = self.vad.load()

    def load(self) -> float:
        with self._load_lock:
            return self._load_locked()

    def _load_locked(self) -> float:
        target_path = self._resolve_model_path(self.model_choice)
        if not target_path.is_file():
            target_path = self.model_path
        if not target_path.is_file():
            raise FileNotFoundError(
                f"Speaker embedding model missing: {target_path}. "
                "Run download_pro_models.py to download it."
            )

        name_low = target_path.name.lower()
        req_choice = (self.model_choice or "redimnet2_plus").strip().lower()
        req_tok = self.expected_model_token(req_choice)
        if req_tok not in name_low:
            logger.warning(
                "Requested speaker_model=%r weights missing on disk; resolved fallback %s",
                self.model_choice,
                target_path.name,
            )
        is_redimnet = ("redimnet2b6" in name_low) or ("redimnet2_plus" in name_low)
        is_gpu_arch = is_redimnet or ("resnet293" in name_low)
        if (
            self.requested_provider == "cuda"
            and self.strict_cuda
            and req_choice in ("redimnet2_b6", "redimnet2_plus", "resnet293")
            and not is_gpu_arch
        ):
            raise RuntimeError(
                f"Requested CUDA GPU speaker_model={self.model_choice!r}, but only CPU model "
                f"{target_path.name} is installed (strict_cuda=True)."
            )
        want_gpu = (self.requested_provider == "cuda") and is_gpu_arch
        want_ep = "CUDAExecutionProvider" if want_gpu else "CPUExecutionProvider"

        if (
            self._sess is not None
            and self.active_model_name == target_path.name
            and self.active_provider == want_ep
        ):
            self._ensure_aux_models()
            with self._lock:
                self._refresh_asnorm_cohort_locked()
            return 0.0

        configure_cuda_dlls()
        import onnxruntime as ort

        with self._lock:
            load_gen = self._load_gen
        t0 = time.perf_counter()
        if want_gpu:
            ort.preload_dlls()
        ort.set_default_logger_severity(3)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opts.add_session_config_entry("session.inter_op.allow_spinning", "0")

        providers = cuda_ort_providers() if want_gpu else ["CPUExecutionProvider"]
        sess = ort.InferenceSession(str(target_path), opts, providers=providers)
        active_prov = sess.get_providers()[0]
        if want_gpu and active_prov != "CUDAExecutionProvider":
            if self.strict_cuda:
                raise RuntimeError(
                    f"Speaker model {target_path.name} failed to attach to CUDA "
                    f"(fell back to {active_prov}); silent CPU fallback blocked."
                )
            logger.warning(
                "Speaker model %s fell back from CUDA to %s",
                target_path.name,
                active_prov,
            )
        inp_meta = sess.get_inputs()[0]
        in_name = inp_meta.name
        out_name = sess.get_outputs()[0].name
        is_waveform_96k = is_redimnet or (
            len(inp_meta.shape) == 2
            and (inp_meta.shape[-1] == REDIMNET2_B6_WIN or not isinstance(inp_meta.shape[-1], int))
        )
        supports_batch = not (len(inp_meta.shape) >= 1 and inp_meta.shape[0] == 1)
        input_mode = "waveform_96k" if is_waveform_96k else "fbank_80"

        if is_waveform_96k:
            dummy = np.zeros((1, REDIMNET2_B6_WIN), dtype=np.float32)
        else:
            dummy = np.zeros((1, 100, 80), dtype=np.float32)
        shrink_ro = (
            make_cuda_shrink_run_options(ort)
            if active_prov == "CUDAExecutionProvider"
            else None
        )
        out = sess.run([out_name], {in_name: dummy}, run_options=shrink_ro)[0]
        emb_dim = int(out.shape[-1])
        model_ver = canonical_speaker_model_version(target_path.name, emb_dim)

        seg_ok = False
        if self.use_segmentation and self.use_vad and self.segmenter.is_available():
            try:
                seg_ok = self.segmenter.load()
            except Exception as exc:
                logger.warning("Could not load pyannote-segmentation-3.0; falling back to Silero VAD: %s", exc)
                seg_ok = False

        with self._sess_lock:
            with self._lock:
                stale = load_gen != self._load_gen
            if stale:
                if seg_ok:
                    self.segmenter.unload()
                logger.info("Discarded stale speaker model load (%s)", target_path.name)
                return 0.0
            self._sess = sess
            self.active_provider = active_prov
            self.active_model_name = target_path.name
            self.active_model_version = model_ver
            self._in_name = in_name
            self._out_name = out_name
            self._input_mode = input_mode
            self._supports_batch = supports_batch
            self.emb_dim = emb_dim
            self._seg_ready = seg_ok

        # Reset active session profiles if switching to a different embedding architecture/version
        with self._lock:
            if self._profiles and self._profiles_model != model_ver:
                self._profiles.clear()
                self._custom_names.clear()
                self._pending_merge_telemetry.clear()
                self._pending_merge_eval_telemetry.clear()
                self._merge_eval_last_sig.clear()
                self._cooccur_veto.clear()
                self._pass2_sweep_counter = 0
                self._speakers_ver += 1
                self._next_guest_num = 1
                self._active_id = ""
                self._pending_id = ""
                self._pending_hits = 0
            self._profiles_model = model_ver
            self._profiles_model_name = target_path.name
            self._profiles_dim = emb_dim
            self._refresh_asnorm_cohort_locked()

        with self._vad_lock:
            with self._lock:
                stale = load_gen != self._load_gen
            if stale:
                self._vad_ready = False
                return 0.0
            if self.use_vad and self.vad.is_available():
                self._vad_ready = self.vad.load()
            else:
                self._vad_ready = False

        with self._lock:
            if load_gen != self._load_gen:
                return 0.0

        self.load_saved_voiceprints()
        self._start_eval_worker()

        dt = time.perf_counter() - t0
        logger.info(
            "Loaded speaker model %s (dim=%d, ep=%s, vad=%s, seg=%s) in %.2fs",
            self.active_model_name,
            self.emb_dim,
            self.active_provider,
            self._vad_ready,
            self._seg_ready,
            dt,
        )
        return dt

    def _start_eval_worker(self) -> None:
        with self._eval_lock:
            if self._eval_thread is not None and self._eval_thread.is_alive():
                return
            self._eval_stop.clear()
            self._eval_thread = threading.Thread(
                target=self._eval_loop, daemon=True, name="parakeet-speaker-eval"
            )
            self._eval_thread.start()

    @property
    def eval_gen(self) -> int:
        with self._lock:
            return self._eval_gen

    def clear_pending_utterances(self) -> None:
        """Invalidate queued Pass 2 utterance speaker-polish jobs across clear/reset."""
        with self._lock:
            self._eval_gen += 1
        with self._eval_lock:
            self._utt_q.clear()

    def _stop_eval_worker(self) -> None:
        with self._eval_lock:
            self._eval_stop.set()
            self._eval_pending = None
            self._utt_q.clear()
            t = self._eval_thread
            self._eval_thread = None
            self._eval_evt.set()
        if t is not None and t.is_alive():
            t.join(timeout=2.0)

    def _run_live_eval(
        self,
        speech_buf: np.ndarray,
        seg_buf: np.ndarray,
        was_post_pause: bool,
        job_gen: int,
        eval_t: float = 0.0,
    ) -> str:
        eval_pcm = speech_buf
        ov_ratio = 0.0
        post_pause = was_post_pause
        seg_changed = False
        change_age_s = 0.0
        prev_active = self.current_speaker_id

        if self._seg_ready and self.use_vad and seg_buf.size >= SAMPLE_RATE:
            clean_pcm, ov_ratio, seg_changed, change_age_s = self.segmenter.analyze_tail_with_boundary(
                seg_buf,
                tail_s=self.MAX_BUF_S,
                collar_ms=self.collar_ms,
                min_turn_s=self.min_turn_s,
            )
            if ov_ratio > self.OVERLAP_SKIP_RATIO:
                return prev_active
            if clean_pcm.size >= int(self.MIN_SEG_CLEAN_S * SAMPLE_RATE):
                rms = float(np.sqrt(np.mean(clean_pcm * clean_pcm)))
                if rms < self.SPEECH_RMS_THRESH * 0.75:
                    return prev_active
                eval_pcm = clean_pcm
                if seg_changed:
                    post_pause = True
            elif seg_changed:
                # A turn switch just started (< 1.0 s accumulated); wait rather than blending old + new
                return prev_active

        in_win_sw = bool(seg_changed and 0.12 <= change_age_s <= (self.MAX_BUF_S + 0.5))
        co_ov = bool(ov_ratio >= 0.14)
        dur_s = float(eval_pcm.size) / float(SAMPLE_RATE)
        t_inf = time.perf_counter()
        emb, snr_q = self.extract_embedding_with_quality(eval_pcm)
        infer_ms = (time.perf_counter() - t_inf) * 1000.0
        if emb is None:
            return prev_active
        quality = min(1.0, (dur_s / 3.0) * max(0.0, 1.0 - ov_ratio) * snr_q)
        telem: dict | None = {} if self.on_telemetry is not None else None
        sp_id, merges = self._assign(
            emb,
            post_pause=post_pause,
            quality=quality,
            allow_instant_new=False,
            expected_gen=job_gen,
            telemetry_out=telem,
            speech_s=dur_s,
            in_window_switch=in_win_sw,
            cooccur_overlap=co_ov,
        )
        if telem and self.on_telemetry is not None:
            telem["source"] = "live"
            telem["speech_s"] = round(dur_s, 2)
            telem["ov_ratio"] = round(ov_ratio, 3)
            telem["quality"] = round(quality, 3)
            telem["change_age_s"] = round(change_age_s, 3)
            telem["infer_ms"] = round(infer_ms, 2)
            try:
                self.on_telemetry("speaker_eval", telem)
            except Exception:
                pass
        self._emit_merges(merges)
        eff_prev = prev_active
        for old_m, keep_m in merges:
            if eff_prev == old_m:
                eff_prev = keep_m
            if sp_id == old_m:
                sp_id = keep_m
        if (
            self.on_turn_boundary is not None
            and eval_t > 0.0
            and in_win_sw
            and eff_prev
            and sp_id
            and sp_id != eff_prev
        ):
            boundary_t = max(0.0, float(eval_t) - float(change_age_s) - 0.08)
            try:
                self.on_turn_boundary(eff_prev, sp_id, boundary_t, job_gen)
            except Exception as exc:
                logger.debug("on_turn_boundary callback failed (%s -> %s): %s", eff_prev, sp_id, exc)
        return sp_id or self.current_speaker_id

    def _eval_loop(self) -> None:
        while not self._eval_stop.is_set():
            utt_job: tuple[int, np.ndarray, int] | None = None
            live_job: tuple[np.ndarray, np.ndarray, bool, int, float] | None = None
            with self._eval_lock:
                if self._utt_q:
                    utt_job = self._utt_q.popleft()
                elif self._eval_pending is not None:
                    live_job = self._eval_pending
                    self._eval_pending = None
                else:
                    self._eval_evt.clear()

            if utt_job is None and live_job is None:
                self._eval_evt.wait(timeout=0.5)
                continue
            if self._eval_stop.is_set():
                break

            if utt_job is not None:
                entry_idx, utt_pcm, job_gen = utt_job
                try:
                    sp_id = self.identify_utterance(utt_pcm, expected_gen=job_gen)
                    cb = self.on_utterance_speaker
                    if sp_id and cb is not None:
                        cached_sig = self._utt_cb_sig_cache
                        if cached_sig is not None and cached_sig[0] is cb:
                            pass_gen = cached_sig[1]
                        else:
                            pass_gen = False
                            try:
                                params = list(inspect.signature(cb).parameters.values())
                                pos_count = sum(
                                    1
                                    for p in params
                                    if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                                )
                                pass_gen = pos_count >= 3 or any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
                            except (TypeError, ValueError):
                                pass_gen = False
                            self._utt_cb_sig_cache = (cb, pass_gen)
                        if pass_gen:
                            cb(entry_idx, sp_id, job_gen)  # type: ignore[call-arg]
                        else:
                            cb(entry_idx, sp_id)
                except Exception as exc:
                    logger.debug("Async Pass 2 speaker polish skipped for entry %d: %s", entry_idx, exc)
                continue

            if live_job is not None:
                speech_buf, seg_buf, was_post_pause, job_gen, eval_t = live_job
                try:
                    self._run_live_eval(speech_buf, seg_buf, was_post_pause, job_gen, eval_t=eval_t)
                except Exception as exc:
                    logger.debug("Async speaker eval skipped: %s", exc)

    def unload(self) -> None:
        """Stop async eval worker and explicitly release speaker, VAD & segmentation ONNX sessions."""
        with self._lock:
            self._eval_gen += 1
            self._load_gen += 1
        self._stop_eval_worker()
        with self._sess_lock:
            with self._vad_lock:
                with self._lock:
                    prev_name = self.active_model_name
                    if self._profiles and prev_name:
                        self._profiles_model_name = prev_name
                        if self.active_model_version:
                            self._profiles_model = self.active_model_version
                        if self.emb_dim > 0:
                            self._profiles_dim = self.emb_dim
                    self._sess = None
                    self.active_provider = ""
                    self.active_model_name = ""
                    self.active_model_version = ""
                    self.emb_dim = 0
                    self._supports_batch = False
                    self._cohort_mat = None
                    self._asnorm_centroid_cache.clear()
                    self.vad._sess = None
                    self._vad_ready = False
                    self.segmenter.unload()
                    self._seg_ready = False
                    self._speech_chunks.clear()
                    self._speech_len = 0
                    self._seg_chunks.clear()
                    self._seg_len = 0
        if prev_name:
            logger.info("Unloaded speaker model %s", prev_name)

    def configure(
        self,
        threshold: float,
        max_speakers: int,
        model_choice: str | None = None,
        provider: str | None = None,
        use_vad: bool | None = None,
        use_segmentation: bool | None = None,
        collar_ms: int | None = None,
        min_turn_s: float | None = None,
        ambiguity_margin: float | None = None,
        enroll_min_quality: float | None = None,
        asnorm_enabled: bool | None = None,
        strict_cuda: bool | None = None,
    ) -> None:
        with self._lock:
            self.threshold = float(threshold)
            self.max_speakers = max(2, int(max_speakers))
            if model_choice is not None:
                self.model_choice = model_choice
                if self._sess is None and self._profiles:
                    want_tok = self.expected_model_token(self.model_choice)
                    have_name = (self._profiles_model_name or self.active_model_name).lower()
                    if have_name and want_tok not in have_name:
                        self._profiles.clear()
                        self._custom_names.clear()
                        self._cooccur_veto.clear()
                        self._pass2_sweep_counter = 0
                        self._speakers_ver += 1
                        self._next_guest_num = 1
                        self._active_id = ""
                        self._pending_id = ""
                        self._pending_hits = 0
                        self._profiles_model = ""
                        self._profiles_model_name = ""
                        self._profiles_dim = 0
            if provider is not None:
                self.requested_provider = provider
            if use_vad is not None:
                self.use_vad = bool(use_vad)
            if use_segmentation is not None:
                self.use_segmentation = bool(use_segmentation)
            if collar_ms is not None:
                self.collar_ms = max(0, min(400, int(collar_ms)))
            if min_turn_s is not None:
                self.min_turn_s = max(0.20, min(2.00, float(min_turn_s)))
            self.segmenter.configure(collar_ms=self.collar_ms, min_turn_s=self.min_turn_s)
            if ambiguity_margin is not None:
                self.ambiguity_margin = max(0.0, min(0.25, float(ambiguity_margin)))
            if enroll_min_quality is not None:
                self.enroll_min_quality = max(0.20, min(0.95, float(enroll_min_quality)))
            if asnorm_enabled is not None:
                self.asnorm_enabled = bool(asnorm_enabled)
                self._refresh_asnorm_cohort_locked()
            if strict_cuda is not None:
                self.strict_cuda = bool(strict_cuda)
        if self.is_loaded and (use_vad or use_segmentation):
            self._ensure_aux_models()

    def _refresh_asnorm_cohort_locked(self) -> None:
        """Load optional L2-normalized AS-Norm imposter cohort matching active_model_name."""
        self._asnorm_centroid_cache.clear()
        if not self.asnorm_enabled or not self.active_model_name or self.emb_dim <= 0:
            self._cohort_mat = None
            return
        low = self.active_model_name.lower()
        if "redimnet2_plus" in low:
            kind = "redimnet2_plus"
        elif "redimnet2b6" in low:
            kind = "redimnet2_b6"
        elif "resnet293" in low:
            kind = "resnet293"
        else:
            self._cohort_mat = None
            return
        search_dirs = [COHORTS_DIR]
        env_dir = os.environ.get("RHYTHM_ASR_COHORT_DIR", "").strip()
        if env_dir:
            search_dirs.append(Path(env_dir))
        for d in search_dirs:
            cand = d / f"asnorm_cohort_{kind}.npz"
            if not cand.is_file():
                continue
            try:
                with np.load(str(cand), allow_pickle=False) as npz:
                    mat = np.asarray(npz["speaker_centroids"], dtype=np.float32)
                    if mat.ndim == 2 and mat.shape[1] == self.emb_dim and mat.shape[0] >= 5:
                        norms = np.linalg.norm(mat, axis=1, keepdims=True)
                        mat = np.divide(mat, np.maximum(norms, 1e-8)).astype(np.float32, copy=False)
                        self._cohort_mat = mat
                        return
            except Exception as exc:
                logger.debug("Could not load AS-Norm cohort %s: %s", cand, exc)
        self._cohort_mat = None

    def _asnorm_stats_locked(self, vec: np.ndarray) -> tuple[float, float] | None:
        cohort = self._cohort_mat
        if cohort is None or not self.asnorm_enabled:
            return None
        sims = cohort @ vec
        k = min(max(5, self.asnorm_top_k), sims.size)
        top = np.partition(sims, sims.size - k)[-k:] if k < sims.size else sims
        mu = float(np.mean(top))
        sd = max(float(np.std(top)), 1e-4)
        return mu, sd

    def _is_redimnet2_plus_locked(self) -> bool:
        mname = (self.active_model_name or self._profiles_model_name).lower()
        return "redimnet2_plus" in mname

    def _calibrate_raw_cosine_locked(self, raw_cos: float) -> float:
        """Align ReDimNet2+ raw cosine distribution onto the unified [0.35..0.80] threshold scale."""
        val = float(raw_cos)
        if not math.isfinite(val):
            return 0.0
        if not self._is_redimnet2_plus_locked():
            return float(max(-1.0, min(1.0, val)))
        cal = (0.06 + 0.94 * val) if val >= 0.0 else (0.06 + 1.06 * val)
        return float(max(-1.0, min(1.0, cal)))

    def _cached_asnorm_stats_locked(self, vec: np.ndarray) -> tuple[float, float] | None:
        if self._cohort_mat is None or not self.asnorm_enabled:
            return None
        ckey = vec.tobytes()
        stats = self._asnorm_centroid_cache.get(ckey)
        if stats is None:
            stats = self._asnorm_stats_locked(vec)
            if stats is None:
                return None
            self._asnorm_centroid_cache[ckey] = stats
            while len(self._asnorm_centroid_cache) > self.MAX_ASNORM_CACHE:
                self._asnorm_centroid_cache.popitem(last=False)
        else:
            self._asnorm_centroid_cache.move_to_end(ckey)
        return stats

    @staticmethod
    def _map_asnorm_z(z: float) -> float:
        # Calibrated non-saturating mapping from 73-speaker OpenSLR X Spaces benchmark:
        # z=3.70 (~1% FAR on X Spaces same-channel) -> 0.52, z=5.31 -> 0.62, z=5.96 -> 0.66,
        # z=8.04 (X Spaces cross-channel pos_mean) -> 0.789 without hard clamping top-1/top-2 margins.
        return float(max(-1.0, min(1.0, 0.52 + 0.062 * (z - 3.70))))

    def _score_raw_pair_locked(
        self,
        raw_sim: float,
        stats_a: tuple[float, float] | None,
        stats_b: tuple[float, float] | None,
    ) -> float:
        if stats_a is None or stats_b is None or self._cohort_mat is None:
            return self._calibrate_raw_cosine_locked(raw_sim)
        mu_a, sd_a = stats_a
        mu_b, sd_b = stats_b
        z = 0.5 * ((raw_sim - mu_a) / sd_a + (raw_sim - mu_b) / sd_b)
        return self._map_asnorm_z(z)

    def _score_profile_locked(
        self,
        prof: SpeakerProfile,
        emb: np.ndarray,
        emb_stats: tuple[float, float] | None,
    ) -> float:
        raw_sim = prof.similarity(emb)
        if emb_stats is None or prof.centroid is None or self._cohort_mat is None:
            return self._calibrate_raw_cosine_locked(raw_sim)
        p_stats = self._cached_asnorm_stats_locked(prof.centroid)
        if p_stats is None:
            return self._calibrate_raw_cosine_locked(raw_sim)
        return self._score_raw_pair_locked(raw_sim, emb_stats, p_stats)

    def reset(self, keep_saved: bool = True) -> None:
        with self._eval_lock:
            self._eval_pending = None
            self._utt_q.clear()
        with self._vad_lock:
            with self._lock:
                self._eval_gen += 1
                self._speakers_ver += 1
                self._profiles.clear()
                self._custom_names.clear()
                self._pending_merge_telemetry.clear()
                self._pending_merge_eval_telemetry.clear()
                self._merge_eval_last_sig.clear()
                self._cooccur_veto.clear()
                self._pass2_sweep_counter = 0
                self._next_guest_num = 1
                self._active_id = ""
                self._pending_id = ""
                self._pending_hits = 0
                self._speech_chunks.clear()
                self._speech_len = 0
                self._seg_chunks.clear()
                self._seg_len = 0
                self._last_speech_t = 0.0
                self._last_eval_t = 0.0
                self._after_pause = True
                self._pending_merge_telemetry.clear()
                self._asnorm_centroid_cache.clear()
                self.vad.reset()
        if keep_saved:
            self.load_saved_voiceprints()

    def _write_voiceprints_json(self, data: dict) -> None:
        """Write compact UTF-8/LF JSON (~4x smaller than indented float-per-line JSON)."""
        def _round_entry(obj: dict) -> dict:
            out_e = dict(obj)
            if isinstance(out_e.get("exemplars"), list):
                out_e["exemplars"] = [
                    [round(float(x), 6) for x in vec] if isinstance(vec, list) else vec
                    for vec in out_e["exemplars"]
                ]
            if isinstance(out_e.get("qualities"), list):
                out_e["qualities"] = [round(float(q), 4) for q in out_e["qualities"]]
            if isinstance(out_e.get("variants"), dict):
                out_e["variants"] = {
                    str(mk): (_round_entry(mv) if isinstance(mv, dict) else mv)
                    for mk, mv in out_e["variants"].items()
                }
            return out_e

        parts: list[str] = ["{"]
        items = list(data.items())
        for idx, (k, entry) in enumerate(items):
            comma = "," if idx < len(items) - 1 else ""
            compact_entry = _round_entry(entry) if isinstance(entry, dict) else entry
            val_json = json.dumps(compact_entry, separators=(",", ":"))
            parts.append(f"  {json.dumps(k)}: {val_json}{comma}")
        parts.append("}")
        payload = "\n".join(parts) + "\n"
        tmp = self.voiceprints_path.with_suffix(".tmp")
        try:
            self.voiceprints_path.parent.mkdir(parents=True, exist_ok=True)
            with tmp.open("w", encoding="utf-8", newline="\n") as f:
                f.write(payload)
            tmp.replace(self.voiceprints_path)
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass
            raise

    @staticmethod
    def _select_voiceprint_variant(
        entry: dict,
        want_model: str,
        want_version: str,
        want_dim: int,
    ) -> dict | None:
        """Select strictly version-compatible vector bank so B6 and ReDimNet2+ 192-D vectors never mix."""
        candidates: list[dict] = []
        variants = entry.get("variants")
        if isinstance(variants, dict) and isinstance(variants.get(want_model), dict):
            candidates.append(variants[want_model])
        candidates.append(entry)
        for cand in candidates:
            if cand.get("model") != want_model or int(cand.get("dim", 0)) != want_dim:
                continue
            c_ver = str(cand.get("model_version") or "").strip()
            if c_ver and want_version and c_ver != want_version:
                continue
            if isinstance(cand.get("exemplars"), list):
                return cand
        return None

    # -- persistent saved voiceprints --------------------------------------------------
    def load_saved_voiceprints(self) -> int:
        if not self.voiceprints_path.is_file() or self.emb_dim <= 0:
            return 0
        try:
            data = json.loads(self.voiceprints_path.read_text(encoding="utf-8-sig"))
        except Exception as exc:
            logger.warning("Could not read voiceprints.json: %s", exc)
            return 0
        if not isinstance(data, dict):
            return 0
        with self._vp_file_lock:
            self._saved_names_cache = sorted(str(k) for k in data.keys())

        want_ver = self.active_model_version or canonical_speaker_model_version(self.active_model_name, self.emb_dim)
        loaded = 0
        with self._lock:
            if self.active_model_name:
                self._profiles_model_name = self.active_model_name
            if want_ver and not want_ver.startswith("unknown:"):
                self._profiles_model = want_ver
            if self.emb_dim > 0:
                self._profiles_dim = self.emb_dim
            existing_names = {self._custom_names.get(p.speaker_id, p.speaker_id) for p in self._profiles}
            existing_ids = {p.speaker_id for p in self._profiles}
            for name, entry in data.items():
                if not isinstance(entry, dict):
                    continue
                matched = self._select_voiceprint_variant(entry, self.active_model_name, want_ver, self.emb_dim)
                if matched is None:
                    continue
                clean_name = str(name).strip()
                if not clean_name or clean_name in existing_names or clean_name in existing_ids:
                    continue
                raw_ex = matched.get("exemplars", [])
                raw_qs = matched.get("qualities", [])
                vecs: list[np.ndarray] = []
                qs: list[float] = []
                for idx_v, v in enumerate(raw_ex):
                    if not isinstance(v, list) or len(v) != self.emb_dim:
                        continue
                    arr = np.asarray(v, dtype=np.float32)
                    if not np.all(np.isfinite(arr)):
                        continue
                    norm = float(np.linalg.norm(arr))
                    if norm <= 1e-8:
                        continue
                    vecs.append((arr / norm).astype(np.float32, copy=False))
                    qv = 1.0
                    if isinstance(raw_qs, list) and idx_v < len(raw_qs):
                        try:
                            qv = max(0.2, min(1.0, float(raw_qs[idx_v])))
                        except (TypeError, ValueError):
                            qv = 1.0
                    qs.append(qv)
                    if len(vecs) >= self.MAX_EXEMPLARS:
                        break
                if not vecs:
                    continue
                sp_id = clean_name
                self._profiles.append(
                    SpeakerProfile(
                        sp_id,
                        exemplars=vecs,
                        qualities=qs,
                        saved=True,
                        seen_in_session=False,
                        count=len(vecs),
                    )
                )
                self._custom_names[sp_id] = clean_name
                existing_names.add(clean_name)
                existing_ids.add(sp_id)
                loaded += 1
            if loaded > 0:
                self._speakers_ver += 1
        return loaded

    def save_voiceprint(self, speaker_id: str) -> str:
        with self._lock:
            prof = next((p for p in self._profiles if p.speaker_id == speaker_id), None)
            if prof is None or not prof.exemplars:
                raise ValueError(f"Speaker {speaker_id!r} has no voiceprint yet.")
            name = self._custom_names.get(speaker_id, speaker_id).strip()
            kept_pairs = list(zip(prof.exemplars[: self.MAX_EXEMPLARS], prof.qualities[: self.MAX_EXEMPLARS]))
            vecs = [[round(float(x), 6) for x in ex] for ex, _ in kept_pairs]
            quals = [round(max(0.2, min(1.0, float(q))), 4) for _, q in kept_pairs]
            vec_dim = len(vecs[0]) if vecs else 0
            cur_model = (self.active_model_name or self._profiles_model_name).strip()
            cur_dim = int(self.emb_dim or self._profiles_dim or vec_dim)
            if not cur_model and self.model_choice:
                spec_model, spec_dim = self.canonical_choice_spec(self.model_choice)
                if cur_dim == spec_dim:
                    cur_model = spec_model
            cur_ver = (
                self.active_model_version
                or self._profiles_model
                or (canonical_speaker_model_version(cur_model, cur_dim) if cur_model and cur_dim > 0 else "")
            )
            if (
                not cur_model
                or cur_dim <= 0
                or cur_dim != vec_dim
                or not cur_ver
                or cur_ver.startswith("unknown:")
            ):
                raise RuntimeError(
                    f"Cannot save voiceprint for {speaker_id!r}: embedding model provenance is unknown."
                )
            self._profiles_model_name = cur_model
            self._profiles_model = cur_ver
            self._profiles_dim = cur_dim
            if not prof.seen_in_session or not prof.saved:
                self._speakers_ver += 1
            prof.saved = True
            prof.seen_in_session = True

        with self._vp_file_lock:
            data: dict = {}
            if self.voiceprints_path.is_file():
                try:
                    raw = json.loads(self.voiceprints_path.read_text(encoding="utf-8-sig"))
                    if not isinstance(raw, dict):
                        raise ValueError("voiceprints.json root must be a JSON object")
                    data = raw
                except Exception as exc:
                    stamp = time.strftime("%Y%m%d-%H%M%S")
                    backup = self.voiceprints_path.with_name(f"{self.voiceprints_path.name}.corrupt.{stamp}")
                    try:
                        backup.write_bytes(self.voiceprints_path.read_bytes())
                    except Exception:
                        pass
                    logger.error(
                        "Refusing to overwrite unreadable voiceprints.json (backed up to %s): %s",
                        backup.name,
                        exc,
                    )
                    raise RuntimeError(
                        f"Could not read existing voiceprints.json; backed up to {backup.name} to prevent data loss."
                    ) from exc

            # Preserve existing variants from other speaker models so B6 <-> ReDimNet2+ rollback is lossless
            prev_entry = data.get(name)
            variants: dict[str, dict] = {}
            if isinstance(prev_entry, dict):
                prev_vars = prev_entry.get("variants")
                if isinstance(prev_vars, dict):
                    for mk, mv in prev_vars.items():
                        if isinstance(mv, dict) and isinstance(mv.get("exemplars"), list):
                            variants[str(mk)] = dict(mv)
                prev_model = str(prev_entry.get("model") or "").strip()
                prev_dim = int(prev_entry.get("dim", 0) or 0)
                if (
                    prev_model
                    and prev_dim > 0
                    and isinstance(prev_entry.get("exemplars"), list)
                    and prev_model not in variants
                ):
                    variants[prev_model] = {
                        "model": prev_model,
                        "model_version": str(
                            prev_entry.get("model_version")
                            or canonical_speaker_model_version(prev_model, prev_dim)
                        ),
                        "dim": prev_dim,
                        "qualities": prev_entry.get("qualities")
                        if isinstance(prev_entry.get("qualities"), list)
                        else [1.0 for _ in prev_entry["exemplars"]],
                        "exemplars": prev_entry["exemplars"],
                    }

            cur_variant = {
                "model": cur_model,
                "model_version": cur_ver,
                "dim": cur_dim,
                "qualities": quals,
                "exemplars": vecs,
            }
            if cur_model:
                variants[cur_model] = dict(cur_variant)
            new_entry = dict(cur_variant)
            if len(variants) > 1:
                new_entry["variants"] = variants
            data[name] = new_entry
            self._write_voiceprints_json(data)
            self._saved_names_cache = sorted(str(k) for k in data.keys())
        return name

    def list_saved_voiceprints_detail(self) -> list[dict]:
        """Return per-voiceprint model version metadata for SpeakersTab compatibility badges."""
        if self.active_model_name:
            cur_model = self.active_model_name
            cur_dim = self.emb_dim or self.canonical_choice_spec(self.model_choice)[1]
            cur_ver = self.active_model_version or canonical_speaker_model_version(cur_model, cur_dim)
        else:
            cur_model, cur_dim = self.canonical_choice_spec(self.model_choice)
            cur_ver = canonical_speaker_model_version(cur_model, cur_dim)
        with self._vp_file_lock:
            if not self.voiceprints_path.is_file():
                self._saved_names_cache = []
                return []
            try:
                raw = json.loads(self.voiceprints_path.read_text(encoding="utf-8-sig"))
            except Exception:
                return []
            if not isinstance(raw, dict):
                return []
            self._saved_names_cache = sorted(str(k) for k in raw.keys())

        details: list[dict] = []
        for name in sorted(raw.keys(), key=lambda s: str(s).lower()):
            entry = raw.get(name)
            if not isinstance(entry, dict):
                continue
            stored_models: list[str] = []
            top_m = str(entry.get("model") or "").strip()
            if top_m:
                stored_models.append(top_m)
            variants = entry.get("variants")
            if isinstance(variants, dict):
                for mk, mv in variants.items():
                    mks = str(mk).strip()
                    if mks and isinstance(mv, dict) and mks not in stored_models:
                        stored_models.append(mks)
            if cur_dim > 0:
                matched = self._select_voiceprint_variant(entry, cur_model, cur_ver, cur_dim)
            else:
                matched = (
                    variants.get(cur_model)
                    if (isinstance(variants, dict) and isinstance(variants.get(cur_model), dict))
                    else (entry if top_m == cur_model else None)
                )
            ex_cnt = len(matched.get("exemplars", [])) if isinstance(matched, dict) else len(entry.get("exemplars", []))
            details.append(
                {
                    "name": str(name),
                    "active_for_model": matched is not None,
                    "active_model_tag": self.short_model_tag(cur_model),
                    "stored_model_tags": [self.short_model_tag(m) for m in stored_models],
                    "exemplar_count": int(ex_cnt),
                }
            )
        return details

    def list_saved_voiceprints(self) -> list[str]:
        with self._vp_file_lock:
            if self._saved_names_cache is not None:
                return list(self._saved_names_cache)
            if not self.voiceprints_path.is_file():
                self._saved_names_cache = []
                return []
            try:
                raw = json.loads(self.voiceprints_path.read_text(encoding="utf-8-sig"))
                if isinstance(raw, dict):
                    self._saved_names_cache = sorted(str(k) for k in raw.keys())
                    return list(self._saved_names_cache)
            except Exception:
                pass
            return []

    def delete_voiceprint(self, name: str) -> bool:
        with self._vp_file_lock:
            if not self.voiceprints_path.is_file():
                return False
            try:
                raw = json.loads(self.voiceprints_path.read_text(encoding="utf-8-sig"))
                if not isinstance(raw, dict) or name not in raw:
                    return False
                del raw[name]
                self._write_voiceprints_json(raw)
                self._saved_names_cache = sorted(str(k) for k in raw.keys())
            except Exception:
                return False
        with self._lock:
            for idx, p in enumerate(list(self._profiles)):
                lbl = self._custom_names.get(p.speaker_id, p.speaker_id)
                if p.saved and lbl == name:
                    if not p.seen_in_session:
                        self._profiles.remove(p)
                        self._custom_names.pop(p.speaker_id, None)
                    else:
                        p.saved = False
                    self._speakers_ver += 1
                    break
        return True

    @property
    def speakers_version(self) -> int:
        """Monotonic counter incremented whenever visible speakers or display names change."""
        return self._speakers_ver

    # -- speaker naming & queries ------------------------------------------------------
    def rename(self, speaker_id: str, new_name: str) -> None:
        clean = new_name.strip()
        with self._lock:
            if clean:
                self._custom_names[speaker_id] = clean
            else:
                self._custom_names.pop(speaker_id, None)
            self._speakers_ver += 1

    def find_speaker_by_name(self, name: str, exclude_id: str = "") -> str | None:
        """Find another active speaker whose display name matches `name` (case-insensitive)."""
        needle = name.strip().lower()
        if not needle:
            return None
        with self._lock:
            for p in self._profiles:
                if p.speaker_id == exclude_id:
                    continue
                label = self._custom_names.get(p.speaker_id, p.speaker_id).strip().lower()
                if label == needle:
                    return p.speaker_id
        return None

    def merge_speakers(
        self,
        source_id: str,
        target_id: str,
        persist_saved: bool = True,
    ) -> tuple[str, str, str, str, bool]:
        """Manually merge `source_id` into `target_id`, absorbing diverse vocal exemplars.

        Returns `(source_id, source_label, target_id, target_label, voiceprint_persisted)`.
        """
        if not source_id or not target_id or source_id == target_id:
            raise ValueError("Choose two distinct speakers to merge.")

        should_persist = False
        with self._lock:
            src_idx = next((i for i, p in enumerate(self._profiles) if p.speaker_id == source_id), None)
            tgt_idx = next((i for i, p in enumerate(self._profiles) if p.speaker_id == target_id), None)
            if src_idx is None or tgt_idx is None:
                raise ValueError(f"Speaker not found (source={source_id!r}, target={target_id!r}).")

            src = self._profiles[src_idx]
            tgt = self._profiles[tgt_idx]
            src_label = self._custom_names.get(source_id, source_id)
            tgt_label = self._custom_names.get(target_id, target_id)

            absorbed = 0
            for ex, qv in zip(src.exemplars, src.qualities):
                if tgt.absorb_manual_exemplar(ex, max_exemplars=self.MAX_EXEMPLARS, quality=max(0.80, float(qv))):
                    absorbed += 1
            tgt.count += src.count
            tgt.seen_in_session = True
            tgt.last_seen_t = max(tgt.last_seen_t, src.last_seen_t)
            should_persist = bool(persist_saved and tgt.saved and absorbed > 0)

            self._profiles.pop(src_idx)
            self._custom_names.pop(source_id, None)
            self._remap_cooccur_locked(source_id, target_id, drop_only=False)
            self._speakers_ver += 1
            if self._active_id == source_id:
                self._active_id = target_id
            if self._pending_id == source_id:
                self._pending_id = target_id
                self._pending_hits = 0

        persisted = False
        if should_persist:
            try:
                self.save_voiceprint(target_id)
                persisted = True
            except Exception as exc:
                logger.warning("Could not persist enriched voiceprint for %s: %s", target_id, exc)

        logger.info(
            "Manually merged %s (%s) -> %s (%s) [absorbed=%d, saved_updated=%s]",
            source_id,
            src_label,
            target_id,
            tgt_label,
            absorbed,
            persisted,
        )
        return source_id, src_label, target_id, tgt_label, persisted

    def display_name(self, speaker_id: str) -> str:
        if not speaker_id:
            return ""
        with self._lock:
            return self._custom_names.get(speaker_id, speaker_id)

    def list_speakers(self, include_unseen_saved: bool = False) -> list[tuple[str, str]]:
        with self._lock:
            return [
                (p.speaker_id, self._custom_names.get(p.speaker_id, p.speaker_id))
                for p in self._profiles
                if include_unseen_saved or p.seen_in_session
            ]

    def rank_merge_targets(self, source_id: str) -> list[tuple[str, str, float, bool]]:
        """Return candidate merge targets sorted by live voice similarity descending.

        Returns `[(target_id, target_label, similarity_0_to_1, is_unseen_saved), ...]`.
        Includes all active session speakers plus every saved voiceprint from
        voiceprints.json so any speaker can always be merged into an existing voiceprint.
        """
        if not source_id:
            return []
        with self._lock:
            src = next((p for p in self._profiles if p.speaker_id == source_id), None)
            if src is None:
                return []
            ranked: list[tuple[str, str, float, bool]] = []
            for p in self._profiles:
                if p.speaker_id == source_id:
                    continue
                sim = 0.0
                if src.centroid is not None and p.centroid is not None:
                    s_a = self._calibrate_raw_cosine_locked(float(p.similarity(src.centroid)))
                    s_b = self._calibrate_raw_cosine_locked(float(src.similarity(p.centroid)))
                    sim = max(0.0, min(1.0, max(s_a, s_b)))
                is_unseen_saved = bool(p.saved and not p.seen_in_session)
                label = self._custom_names.get(p.speaker_id, p.speaker_id)
                ranked.append((p.speaker_id, label, sim, is_unseen_saved))
            ranked.sort(key=lambda item: (-item[2], item[3], item[1].lower()))
            return ranked

    def rank_all_merge_targets(self) -> dict[str, list[tuple[str, str, float, bool]]]:
        """Vectorized single-lock merge-candidate ranking across all visible session speakers."""
        with self._lock:
            profs = self._profiles
            n = len(profs)
            if n == 0:
                return {}
            labels = [self._custom_names.get(p.speaker_id, p.speaker_id) for p in profs]
            unseen_saved = [bool(p.saved and not p.seen_in_session) for p in profs]
            visible_idxs = [i for i, p in enumerate(profs) if p.seen_in_session]
            if not visible_idxs:
                return {}
            if n == 1:
                return {profs[visible_idxs[0]].speaker_id: []}

            # Build (n, dim) centroid matrix and compute all p_i.similarity(p_j.centroid) via batched GEMM
            valid_c = [i for i, p in enumerate(profs) if p.centroid is not None and p.exemplars]
            dir_sim = np.zeros((n, n), dtype=np.float32)
            if len(valid_c) >= 2:
                dim = profs[valid_c[0]].centroid.shape[0]  # type: ignore[union-attr]
                same_dim = all(profs[i].centroid.shape[0] == dim for i in valid_c)  # type: ignore[union-attr]
                if same_dim:
                    c_mat = np.stack([profs[i].centroid for i in valid_c], axis=0).astype(np.float32, copy=False)  # type: ignore[arg-type]
                    c_dots = c_mat @ c_mat.T
                    for loc_a, idx_a in enumerate(valid_c):
                        ex_mat = profs[idx_a]._get_ex_mat()
                        if ex_mat is None:
                            continue
                        ex_dots = ex_mat @ c_mat.T  # (E_a, M)
                        e_cnt = ex_dots.shape[0]
                        if e_cnt == 1:
                            top_row = ex_dots[0]
                        elif e_cnt == 2:
                            top_row = 0.5 * (ex_dots[0] + ex_dots[1])
                        else:
                            part = np.partition(ex_dots, -2, axis=0)
                            top_row = 0.5 * (part[-1] + part[-2])
                        row_scores = 0.5 * c_dots[loc_a] + 0.5 * top_row
                        for loc_b, idx_b in enumerate(valid_c):
                            val = self._calibrate_raw_cosine_locked(float(row_scores[loc_b]))
                            dir_sim[idx_a, idx_b] = val
                else:
                    for idx_a in valid_c:
                        pa = profs[idx_a]
                        for idx_b in valid_c:
                            if idx_a == idx_b:
                                continue
                            val = self._calibrate_raw_cosine_locked(float(pa.similarity(profs[idx_b].centroid)))  # type: ignore[arg-type]
                            dir_sim[idx_a, idx_b] = val

            sym_mat = np.clip(np.maximum(dir_sim, dir_sim.T), 0.0, 1.0)
            out: dict[str, list[tuple[str, str, float, bool]]] = {}
            for src_i in visible_idxs:
                row = sym_mat[src_i]
                ranked = [
                    (profs[j].speaker_id, labels[j], float(row[j]), unseen_saved[j])
                    for j in range(n)
                    if j != src_i
                ]
                ranked.sort(key=lambda item: (-item[2], item[3], item[1].lower()))
                out[profs[src_i].speaker_id] = ranked
            return out

    @property
    def current_speaker_id(self) -> str:
        with self._lock:
            return self._active_id

    @staticmethod
    def _fit_waveform_96k(x: np.ndarray) -> np.ndarray:
        if x.size < REDIMNET2_B6_WIN:
            reps = int(np.ceil(REDIMNET2_B6_WIN / x.size))
            return np.tile(x, reps)[:REDIMNET2_B6_WIN].astype(np.float32, copy=False)
        if x.size > REDIMNET2_B6_WIN:
            start = (x.size - REDIMNET2_B6_WIN) // 2
            return x[start : start + REDIMNET2_B6_WIN].astype(np.float32, copy=False)
        return x.astype(np.float32, copy=False)

    def extract_embedding_with_quality(self, pcm_16k: np.ndarray) -> tuple[np.ndarray | None, float]:
        with self._sess_lock:
            sess = self._sess
            if sess is None:
                return None, 0.0
            mode = self._input_mode
            in_name = self._in_name
            out_name = self._out_name

        raw_x = pcm_16k.astype(np.float32, copy=False).reshape(-1)
        if raw_x.size < 3200:
            raise ValueError("Audio window too short for speaker embedding")

        if mode == "waveform_96k":
            norm_x, snr_q = preprocess_speaker_waveform(raw_x)
            if norm_x.size < 3200:
                return None, 0.0
            inp = self._fit_waveform_96k(norm_x)[None, :]
        else:
            _norm_x, snr_q = preprocess_speaker_waveform(raw_x)
            if snr_q <= 0.0:
                return None, 0.0
            feats = kaldi_fbank_80(raw_x)
            if feats.shape[0] < 20:
                raise ValueError("Audio window too short for speaker embedding")
            inp = feats[None, :, :]

        with self._sess_lock:
            if self._sess is None or self._sess is not sess:
                return None, 0.0
            emb = sess.run([out_name], {in_name: inp})[0][0]
        if not np.all(np.isfinite(emb)):
            return None, 0.0
        norm = float(np.linalg.norm(emb))
        if norm <= 1e-8:
            return None, 0.0
        return (emb / norm).astype(np.float32, copy=False), snr_q

    def extract_embeddings_batch(
        self,
        windows: list[np.ndarray],
        *,
        preserve_cuda_shape_cache: bool = True,
    ) -> list[tuple[np.ndarray, float]]:
        """Extract L2-normalized speaker embeddings across multiple windows.

        Note: ONNX Runtime CUDA EP caches only 1 Conv input shape workspace at a time on
        ReDimNet2; keeping `preserve_cuda_shape_cache=True` on live CUDA sessions runs fixed
        `[1, 96000]` slices to avoid 2.4-3.5 s cuDNN re-autotune stalls when interleaving
        with live `feed_audio()` calls.
        """
        if not windows:
            return []
        with self._sess_lock:
            sess = self._sess
            if sess is None:
                return []
            mode = self._input_mode
            can_batch = self._supports_batch
            active_ep = self.active_provider
            in_name = self._in_name
            out_name = self._out_name

        if mode == "waveform_96k":
            prepared: list[np.ndarray] = []
            quals: list[float] = []
            for w in windows:
                rx = w.astype(np.float32, copy=False).reshape(-1)
                if rx.size < 3200:
                    continue
                nx, sq = preprocess_speaker_waveform(rx)
                if nx.size < 3200:
                    continue
                prepared.append(self._fit_waveform_96k(nx))
                quals.append(sq)
            if not prepared:
                return []
            use_stacked_batch = (
                can_batch
                and len(prepared) > 1
                and not (preserve_cuda_shape_cache and active_ep == "CUDAExecutionProvider")
            )
            with self._sess_lock:
                if self._sess is None or self._sess is not sess:
                    return []
                if use_stacked_batch:
                    batch_inp = np.stack(prepared, axis=0).astype(np.float32, copy=False)
                    raw_embs = sess.run([out_name], {in_name: batch_inp})[0]
                else:
                    raw_embs = [sess.run([out_name], {in_name: p[None, :]})[0][0] for p in prepared]
            out_list: list[tuple[np.ndarray, float]] = []
            for emb, sq in zip(raw_embs, quals):
                if not np.all(np.isfinite(emb)):
                    continue
                nrm = float(np.linalg.norm(emb))
                if nrm > 1e-8:
                    out_list.append(((emb / nrm).astype(np.float32, copy=False), sq))
            return out_list

        # Fallback for variable-frame fbank_80 models (or equal-length batching when shapes match)
        fbank_items: list[tuple[np.ndarray, float]] = []
        for w in windows:
            emb, sq = self.extract_embedding_with_quality(w)
            if emb is not None:
                fbank_items.append((emb, sq))
        return fbank_items

    def extract_embedding(self, pcm_16k: np.ndarray) -> np.ndarray | None:
        emb, _snr_q = self.extract_embedding_with_quality(pcm_16k)
        return emb

    def submit_utterance(self, entry_index: int, pcm_16k: np.ndarray) -> bool:
        """Queue a finalized utterance for asynchronous 2nd-pass full-utterance speaker verification."""
        if pcm_16k.size < SAMPLE_RATE:
            return False
        with self._lock:
            gen = self._eval_gen
        with self._eval_lock:
            if self._eval_stop.is_set() or self._eval_thread is None or self._sess is None:
                return False
            self._utt_q.append((int(entry_index), pcm_16k.astype(np.float32, copy=True), gen))
            self._eval_evt.set()
            return True

    def identify_utterance(self, pcm_16k: np.ndarray, expected_gen: int | None = None) -> str:
        """2nd-pass full-utterance speaker verification (runs on clean dominant speaker audio)."""
        if pcm_16k.size < SAMPLE_RATE:
            return ""
        wav = pcm_16k.astype(np.float32, copy=False).reshape(-1)
        ov_ratio = 0.0
        clean_pcm = wav

        if self._seg_ready and self.use_vad:
            clean_pcm, ov_ratio, dom_share = self.segmenter.extract_dominant_utterance_with_share(wav)
            if (
                ov_ratio > 0.35
                or dom_share < self.PASS2_DOMINANT_SHARE_MIN
                or clean_pcm.size < int(self.MIN_SEG_CLEAN_S * SAMPLE_RATE)
            ):
                return ""
        else:
            rms = float(np.sqrt(np.mean(wav * wav)))
            if rms < self.SPEECH_RMS_THRESH:
                return ""

        rms = float(np.sqrt(np.mean(clean_pcm * clean_pcm)))
        if rms < self.SPEECH_RMS_THRESH * 0.75:
            return ""

        clean_s = float(clean_pcm.size) / float(SAMPLE_RATE)
        t_inf = time.perf_counter()
        if clean_pcm.size >= int(7.5 * SAMPLE_RATE):
            # Multi-window batched extraction across head + tail (and center if >= 13 s)
            wins = [clean_pcm[:REDIMNET2_B6_WIN], clean_pcm[-REDIMNET2_B6_WIN:]]
            if clean_pcm.size >= int(13.0 * SAMPLE_RATE):
                mid = (clean_pcm.size - REDIMNET2_B6_WIN) // 2
                wins.insert(1, clean_pcm[mid : mid + REDIMNET2_B6_WIN])
            batch_out = self.extract_embeddings_batch(wins)
            if not batch_out:
                return ""
            w_arr = np.array([max(0.2, sq) for _, sq in batch_out], dtype=np.float32)
            e_stack = np.stack([e for e, _ in batch_out], axis=0)
            mean_e = (e_stack * w_arr[:, None]).sum(axis=0)
            e_norm = float(np.linalg.norm(mean_e))
            emb = (mean_e / e_norm).astype(np.float32, copy=False) if e_norm > 1e-8 else batch_out[0][0]
            snr_q = float(np.mean(w_arr))
        else:
            emb, snr_q = self.extract_embedding_with_quality(clean_pcm)
        infer_ms = (time.perf_counter() - t_inf) * 1000.0
        if emb is None:
            return ""

        quality = min(1.0, 0.75 + 0.25 * min(1.0, clean_s / 5.0)) * max(0.0, 1.0 - ov_ratio) * snr_q
        telem: dict | None = {} if self.on_telemetry is not None else None
        sp_id, merges = self._assign(
            emb,
            post_pause=True,
            quality=quality,
            allow_instant_new=(clean_s >= 3.5 and ov_ratio < 0.10),
            expected_gen=expected_gen,
            telemetry_out=telem,
            speech_s=clean_s,
        )
        if telem and self.on_telemetry is not None:
            telem["source"] = "pass2"
            telem["speech_s"] = round(clean_s, 2)
            telem["ov_ratio"] = round(ov_ratio, 3)
            telem["quality"] = round(quality, 3)
            telem["infer_ms"] = round(infer_ms, 2)
            try:
                self.on_telemetry("speaker_eval", telem)
            except Exception:
                pass
        with self._lock:
            self._pass2_sweep_counter += 1
            run_sweep = (not merges) and (len(self._profiles) >= 2) and (
                (self._pass2_sweep_counter % self.PASS2_MERGE_SWEEP_EVERY) == 0
            )
            if run_sweep:
                merges = self._maybe_merge_duplicates_locked()
        for old_m, keep_m in merges:
            if sp_id == old_m:
                sp_id = keep_m
        self._emit_merges(merges)
        return sp_id

    def feed_audio(self, pcm_16k: np.ndarray, now: float, sync: bool = False) -> str:
        """Feed 16 kHz mono audio; returns active speaker_id immediately (<0.2 ms non-blocking)."""
        if pcm_16k.size == 0:
            return self.current_speaker_id

        chunk = pcm_16k.astype(np.float32, copy=False)
        with self._vad_lock:
            if self._sess is None:
                return self.current_speaker_id
            if self.use_vad and self._vad_ready:
                speech_chunk, _prob = self.vad.extract_speech(chunk)
                has_speech = speech_chunk.size > 0
            else:
                flat_c = chunk if chunk.ndim == 1 else chunk.reshape(-1)
                rms = math.sqrt(float(np.dot(flat_c, flat_c)) / float(flat_c.size))
                has_speech = rms >= self.SPEECH_RMS_THRESH
                speech_chunk = chunk if has_speech else SileroStreamVad._EMPTY_F32

            if not has_speech:
                if self._last_speech_t and (now - self._last_speech_t >= self.PAUSE_RESET_S):
                    self._after_pause = True
                    self._speech_chunks.clear()
                    self._speech_len = 0
                    self._seg_chunks.clear()
                    self._seg_len = 0
                elif self._seg_len > 0:
                    # Keep short intra-speech pauses intact in the segmentation timeline
                    self._seg_chunks.append(chunk)
                    self._seg_len += chunk.size
                    max_seg = int(self.MAX_SEG_BUF_S * SAMPLE_RATE)
                    while self._seg_len > max_seg and len(self._seg_chunks) > 1:
                        if self._seg_len - self._seg_chunks[0].size < max_seg:
                            break
                        self._seg_len -= self._seg_chunks.popleft().size
                return self.current_speaker_id

            self._last_speech_t = now
            self._speech_chunks.append(speech_chunk)
            self._speech_len += speech_chunk.size
            max_samples = int(self.MAX_BUF_S * SAMPLE_RATE)
            while self._speech_len > max_samples and len(self._speech_chunks) > 1:
                if self._speech_len - self._speech_chunks[0].size < max_samples:
                    break
                dropped = self._speech_chunks.popleft()
                self._speech_len -= dropped.size

            self._seg_chunks.append(chunk)
            self._seg_len += chunk.size
            max_seg = int(self.MAX_SEG_BUF_S * SAMPLE_RATE)
            while self._seg_len > max_seg and len(self._seg_chunks) > 1:
                if self._seg_len - self._seg_chunks[0].size < max_seg:
                    break
                self._seg_len -= self._seg_chunks.popleft().size

            min_samples = int(
                (self.MIN_SEG_CLEAN_S if (self._seg_ready and self.use_vad) else self.MIN_EVAL_S)
                * SAMPLE_RATE
            )
            if self._speech_len < min_samples:
                return self.current_speaker_id
            if not self._after_pause and (now - self._last_eval_t < self.EVAL_INTERVAL_S):
                return self.current_speaker_id

            self._last_eval_t = now
            was_post_pause = self._after_pause
            self._after_pause = False

            eval_buf = np.concatenate(list(self._speech_chunks))
            if eval_buf.size > max_samples:
                eval_buf = eval_buf[-max_samples:].copy()
                self._speech_chunks.clear()
                self._speech_chunks.append(eval_buf)
                self._speech_len = eval_buf.size

            seg_buf = np.concatenate(list(self._seg_chunks)) if self._seg_chunks else eval_buf
            if seg_buf.size > max_seg:
                seg_buf = seg_buf[-max_seg:].copy()
                self._seg_chunks.clear()
                self._seg_chunks.append(seg_buf)
                self._seg_len = seg_buf.size

            with self._lock:
                gen = self._eval_gen

        if sync:
            return self._run_live_eval(eval_buf, seg_buf, was_post_pause, gen, eval_t=float(now))

        # Never resurrect worker after unload(); preserve any pending post_pause=True flag
        with self._eval_lock:
            if self._eval_stop.is_set() or self._eval_thread is None or self._sess is None:
                return self.current_speaker_id
            prev_pp = (
                self._eval_pending[2]
                if (self._eval_pending is not None and self._eval_pending[3] == gen)
                else False
            )
            self._eval_pending = (eval_buf.copy(), seg_buf.copy(), was_post_pause or prev_pp, gen, float(now))
            self._eval_evt.set()
        return self.current_speaker_id

    def _emit_merges(self, merges: list[tuple[str, str]]) -> None:
        with self._lock:
            pending_telem = list(self._pending_merge_telemetry) if self._pending_merge_telemetry else []
            if pending_telem:
                self._pending_merge_telemetry.clear()
            pending_eval = (
                list(self._pending_merge_eval_telemetry) if self._pending_merge_eval_telemetry else []
            )
            if pending_eval:
                self._pending_merge_eval_telemetry.clear()
        if self.on_telemetry is not None:
            for item in pending_telem:
                try:
                    self.on_telemetry("speaker_merge", item)
                except Exception:
                    pass
            for item in pending_eval:
                try:
                    self.on_telemetry("speaker_merge_eval", item)
                except Exception:
                    pass
        cb_merge = self.on_speaker_merged
        if cb_merge is None or not merges:
            return
        for old_id, keep_id in merges:
            try:
                cb_merge(old_id, keep_id)
            except Exception as exc:
                logger.debug("on_speaker_merged callback failed (%s -> %s): %s", old_id, keep_id, exc)

    def _record_merge_reject_locked(
        self,
        keep_p: SpeakerProfile,
        drop_p: SpeakerProfile,
        reason: str,
        c_val: float,
        c_thresh: float,
        ex_val: float,
        e_thresh: float,
        sym_val: float,
        o_thresh: float,
        orphan_flag: bool,
    ) -> None:
        pair = (
            (keep_p.speaker_id, drop_p.speaker_id)
            if keep_p.speaker_id <= drop_p.speaker_id
            else (drop_p.speaker_id, keep_p.speaker_id)
        )
        prev = self._merge_eval_last_sig.get(pair)
        if (
            prev is not None
            and prev[0] == reason
            and prev[3] == keep_p.count
            and prev[4] == drop_p.count
            and abs(c_val - prev[1]) < 0.015
            and abs(ex_val - prev[2]) < 0.015
        ):
            return
        self._merge_eval_last_sig[pair] = (reason, c_val, ex_val, keep_p.count, drop_p.count)
        self._pending_merge_eval_telemetry.append(
            {
                "decision": "rejected",
                "reject_reason": reason,
                "keep_id": keep_p.speaker_id,
                "drop_id": drop_p.speaker_id,
                "centroid_sim": round(c_val, 3),
                "c_thresh": round(c_thresh, 3),
                "c_margin": round(c_val - c_thresh, 3),
                "exemplar_sim": round(ex_val, 3),
                "e_thresh": round(e_thresh, 3),
                "e_margin": round(ex_val - e_thresh, 3),
                "sym_sim": round(sym_val, 3),
                "orphan_thresh": round(o_thresh, 3),
                "sym_margin": round(sym_val - o_thresh, 3) if orphan_flag else 0.0,
                "is_orphan": orphan_flag,
                "keep_count": int(keep_p.count),
                "drop_count": int(drop_p.count),
            }
        )

    @staticmethod
    def _cooccur_key(sp_a: str, sp_b: str) -> tuple[str, str]:
        return (sp_a, sp_b) if sp_a <= sp_b else (sp_b, sp_a)

    def _record_cooccurrence_locked(self, sp_a: str, sp_b: str, *, with_overlap: bool = False) -> int:
        if not sp_a or not sp_b or sp_a == sp_b:
            return 0
        key = self._cooccur_key(sp_a, sp_b)
        inc = self.COOCCUR_VETO_STRIKES if with_overlap else 1
        new_val = int(self._cooccur_veto.get(key, 0)) + inc
        self._cooccur_veto[key] = new_val
        self._cooccur_veto.move_to_end(key)
        while len(self._cooccur_veto) > self.MAX_COOCCUR_PAIRS:
            self._cooccur_veto.popitem(last=False)
        return new_val

    def record_cooccurrence(self, sp_a: str, sp_b: str, *, with_overlap: bool = False) -> int:
        """Record in-window speaker alternation/overlap evidence to veto unsafe auto-merges."""
        with self._lock:
            return self._record_cooccurrence_locked(sp_a, sp_b, with_overlap=with_overlap)

    def _is_pair_vetoed_locked(self, sp_a: str, sp_b: str) -> bool:
        if not sp_a or not sp_b or sp_a == sp_b:
            return False
        return int(self._cooccur_veto.get(self._cooccur_key(sp_a, sp_b), 0)) >= self.COOCCUR_VETO_STRIKES

    def _remap_cooccur_locked(self, old_id: str, keep_id: str = "", *, drop_only: bool = False) -> None:
        if not old_id or not self._cooccur_veto:
            return
        updates: list[tuple[tuple[str, str], int]] = []
        to_remove: list[tuple[str, str]] = []
        for (a, b), strikes in self._cooccur_veto.items():
            if a != old_id and b != old_id:
                continue
            to_remove.append((a, b))
            if drop_only or not keep_id:
                continue
            other = b if a == old_id else a
            if other and other != keep_id:
                updates.append((self._cooccur_key(keep_id, other), strikes))
        for k in to_remove:
            self._cooccur_veto.pop(k, None)
        for nk, st in updates:
            self._cooccur_veto[nk] = max(int(self._cooccur_veto.get(nk, 0)), int(st))

    def _maybe_merge_duplicates_locked(self, *, focus_id: str | None = None) -> list[tuple[str, str]]:
        """Merge unsaved unnamed duplicate session speakers whose centroids & exemplars converged.

        Caller MUST hold `self._lock`. When `focus_id` is given (live single-speaker updates),
        scans only O(S) pairs involving `focus_id` instead of all O(S^2) pairs.
        Returns list of `(dropped_id, canonical_id)` pairs.
        """
        merges: list[tuple[str, str]] = []
        if len(self._profiles) < 2:
            return merges

        c_thresh = max(self.threshold + self.MERGE_CENTROID_MARGIN, 0.62)
        e_thresh = max(self.threshold + self.MERGE_EXEMPLAR_MARGIN, 0.66)
        audit_merge = bool(self.debug_attribution_trace and self.on_telemetry is not None)
        near_c_floor = max(0.50, c_thresh - 0.10)
        near_e_floor = max(0.54, e_thresh - 0.10)
        active_focus = focus_id

        merged_any = True
        while merged_any and len(self._profiles) >= 2:
            merged_any = False
            for i in range(len(self._profiles)):
                for j in range(i + 1, len(self._profiles)):
                    pi = self._profiles[i]
                    pj = self._profiles[j]
                    if active_focus is not None and pi.speaker_id != active_focus and pj.speaker_id != active_focus:
                        continue
                    if pi.centroid is None or pj.centroid is None:
                        continue
                    # Never merge two saved/user-named speakers; prefer keeping saved/named/older
                    i_protected = pi.saved or (pi.speaker_id in self._custom_names)
                    j_protected = pj.saved or (pj.speaker_id in self._custom_names)
                    if i_protected and j_protected:
                        if audit_merge:
                            c_prot = float(np.dot(pi.centroid, pj.centroid))
                            if c_prot >= near_c_floor:
                                mat_i = pi._get_ex_mat()
                                mat_j = pj._get_ex_mat()
                                ex_prot = (
                                    float(np.max(mat_i @ mat_j.T))
                                    if (mat_i is not None and mat_j is not None)
                                    else c_prot
                                )
                                self._record_merge_reject_locked(
                                    pi,
                                    pj,
                                    "both_protected",
                                    c_prot,
                                    c_thresh,
                                    ex_prot,
                                    e_thresh,
                                    0.0,
                                    max(self.threshold + 0.10, 0.65),
                                    False,
                                )
                        continue

                    if j_protected and not i_protected:
                        keep, drop, drop_idx = pj, pi, i
                    elif i_protected and not j_protected:
                        keep, drop, drop_idx = pi, pj, j
                    elif pj.count > pi.count and len(pi.exemplars) <= 2:
                        keep, drop, drop_idx = pj, pi, i
                    else:
                        keep, drop, drop_idx = pi, pj, j

                    raw_c_dot = float(np.dot(keep.centroid, drop.centroid))
                    keep_c_stats = self._cached_asnorm_stats_locked(keep.centroid)
                    drop_c_stats = self._cached_asnorm_stats_locked(drop.centroid)
                    c_sim = self._score_raw_pair_locked(raw_c_dot, keep_c_stats, drop_c_stats)
                    keep_mat = keep._get_ex_mat()
                    drop_mat = drop._get_ex_mat()
                    if keep_mat is not None and drop_mat is not None:
                        cross_dots = (keep_mat @ drop_mat.T).ravel()
                        max_ex_raw = float(np.max(cross_dots))
                        if cross_dots.size >= 2:
                            top2_part = np.partition(cross_dots, cross_dots.size - 2)[-2:]
                            top2_raw = 0.5 * float(top2_part[0] + top2_part[1])
                        else:
                            top2_raw = max_ex_raw
                        max_ex_sim = self._score_raw_pair_locked(max_ex_raw, keep_c_stats, drop_c_stats)
                        top2_ex_sim = self._score_raw_pair_locked(top2_raw, keep_c_stats, drop_c_stats)
                    else:
                        max_ex_sim = c_sim
                        top2_ex_sim = c_sim

                    orphan_thresh = max(self.threshold + 0.10, 0.65)
                    is_orphan = (
                        drop.count <= self.ORPHAN_MAX_COUNT
                        and len(drop.exemplars) <= self.ORPHAN_MAX_EXEMPLARS
                        and not drop.saved
                    )

                    # Acoustic co-occurrence veto: never auto-merge speakers who alternated/overlapped in-window
                    if self._is_pair_vetoed_locked(keep.speaker_id, drop.speaker_id):
                        if audit_merge and (c_sim >= near_c_floor or max_ex_sim >= near_e_floor):
                            self._record_merge_reject_locked(
                                keep,
                                drop,
                                "cooccur_vetoed",
                                c_sim,
                                c_thresh,
                                max_ex_sim,
                                e_thresh,
                                0.0,
                                orphan_thresh,
                                is_orphan,
                            )
                        continue

                    need_sym = is_orphan or (
                        not drop.saved and c_sim >= max(self.threshold + 0.04, 0.58)
                    )
                    if need_sym:
                        sym_sim = max(
                            self._score_profile_locked(keep, drop.centroid, drop_c_stats),
                            self._score_profile_locked(drop, keep.centroid, keep_c_stats),
                        )
                    else:
                        sym_sim = 0.0

                    std_pass = c_sim >= c_thresh and max_ex_sim >= e_thresh
                    orphan_pass = is_orphan and (
                        (drop.count <= 2 and sym_sim >= orphan_thresh)
                        or (
                            drop.count > 2
                            and sym_sim >= max(self.threshold + 0.09, 0.64)
                            and top2_ex_sim >= max(self.threshold + 0.10, 0.65)
                            and c_sim >= max(self.threshold + 0.04, 0.58)
                        )
                    )
                    bridge_pass = (
                        not drop.saved
                        and c_sim >= max(self.threshold + 0.05, 0.59)
                        and top2_ex_sim >= max(self.threshold + 0.14, 0.68)
                        and sym_sim >= max(self.threshold + 0.10, 0.64)
                    )
                    if not (std_pass or orphan_pass or bridge_pass):
                        if audit_merge and (
                            c_sim >= near_c_floor
                            or max_ex_sim >= near_e_floor
                            or (is_orphan and sym_sim >= max(0.55, orphan_thresh - 0.10))
                        ):
                            if c_sim >= c_thresh and max_ex_sim < e_thresh:
                                rej_reason = "exemplar_below_thresh"
                            elif is_orphan and sym_sim >= max(0.55, orphan_thresh - 0.10) and c_sim < c_thresh:
                                rej_reason = "orphan_sym_below_thresh"
                            else:
                                rej_reason = "centroid_below_thresh"
                            self._record_merge_reject_locked(
                                keep,
                                drop,
                                rej_reason,
                                c_sim,
                                c_thresh,
                                max_ex_sim,
                                e_thresh,
                                sym_sim,
                                orphan_thresh,
                                is_orphan,
                            )
                        continue

                    if not keep.saved:
                        prev_keep_cnt = keep.count
                        for ex, qv in zip(drop.exemplars, drop.qualities):
                            keep.maybe_add_exemplar(ex, max_exemplars=self.MAX_EXEMPLARS, quality=qv)
                        keep.count = prev_keep_cnt + drop.count
                    else:
                        keep.count += drop.count
                        if drop.exemplars:
                            best_d_i = int(np.argmax(drop.qualities)) if drop.qualities else 0
                            best_d_q = drop.qualities[best_d_i] if best_d_i < len(drop.qualities) else 0.78
                            keep.maybe_add_session_adapter(drop.exemplars[best_d_i], quality=max(0.75, best_d_q))
                    keep.seen_in_session = keep.seen_in_session or drop.seen_in_session
                    keep.last_seen_t = max(keep.last_seen_t, drop.last_seen_t)
                    old_id = drop.speaker_id
                    keep_id = keep.speaker_id
                    keep_cnt = int(keep.count)
                    drop_cnt = int(drop.count)
                    self._profiles.pop(drop_idx)
                    self._remap_cooccur_locked(old_id, keep_id, drop_only=False)
                    self._speakers_ver += 1
                    if self._active_id == old_id:
                        self._active_id = keep_id
                    if self._pending_id == old_id:
                        self._pending_id = keep_id
                    if active_focus == old_id:
                        active_focus = keep_id
                    merges.append((old_id, keep_id))
                    if self.on_telemetry is not None:
                        self._pending_merge_telemetry.append({
                            "old_id": old_id,
                            "keep_id": keep_id,
                            "centroid_sim": round(c_sim, 3),
                            "exemplar_sim": round(max_ex_sim, 3),
                            "sym_sim": round(sym_sim, 3),
                            "reason": "auto",
                        })
                        if audit_merge:
                            trig_name = (
                                "standard_convergence"
                                if std_pass
                                else ("orphan_split" if orphan_pass else "exemplar_bridge")
                            )
                            self._pending_merge_eval_telemetry.append(
                                {
                                    "decision": "merged",
                                    "trigger": trig_name,
                                    "keep_id": keep_id,
                                    "drop_id": old_id,
                                    "centroid_sim": round(c_sim, 3),
                                    "c_thresh": round(c_thresh, 3),
                                    "c_margin": round(c_sim - c_thresh, 3),
                                    "exemplar_sim": round(max_ex_sim, 3),
                                    "e_thresh": round(e_thresh, 3),
                                    "e_margin": round(max_ex_sim - e_thresh, 3),
                                    "sym_sim": round(sym_sim, 3),
                                    "orphan_thresh": round(orphan_thresh, 3),
                                    "sym_margin": round(sym_sim - orphan_thresh, 3) if is_orphan else 0.0,
                                    "is_orphan": is_orphan,
                                    "keep_count": keep_cnt,
                                    "drop_count": drop_cnt,
                                }
                            )
                    logger.info(
                        "Auto-merged duplicate speaker %s -> %s (centroid=%.3f, exemplar=%.3f, sym=%.3f)",
                        old_id,
                        keep_id,
                        c_sim,
                        max_ex_sim,
                        sym_sim,
                    )
                    merged_any = True
                    break
                if merged_any:
                    break
        return merges

    def _assign(
        self,
        emb: np.ndarray,
        post_pause: bool,
        quality: float = 0.7,
        allow_instant_new: bool = False,
        expected_gen: int | None = None,
        telemetry_out: dict | None = None,
        speech_s: float = 2.0,
        in_window_switch: bool = False,
        cooccur_overlap: bool = False,
    ) -> tuple[str, list[tuple[str, str]]]:
        with self._lock:
            if expected_gen is not None and expected_gen != self._eval_gen:
                return "", []
            now_t = time.monotonic()
            if not self._profiles:
                sp = SpeakerProfile(
                    self._next_speaker_id_locked(),
                    exemplars=[emb.copy()],
                    qualities=[max(0.2, min(1.0, float(quality)))],
                    saved=False,
                    count=1,
                    last_seen_t=now_t,
                )
                self._profiles.append(sp)
                self._speakers_ver += 1
                self._active_id = sp.speaker_id
                self._pending_id = ""
                self._pending_hits = 0
                if telemetry_out is not None:
                    telemetry_out.update({
                        "top1_id": sp.speaker_id,
                        "top1_sim": -1.0,
                        "top2_id": "",
                        "top2_sim": -1.0,
                        "margin": 0.0,
                        "decision": "new",
                        "active_speakers": 1,
                    })
                    if self.debug_attribution_trace:
                        telemetry_out.update({
                            "prev_active_id": "",
                            "new_active_id": sp.speaker_id,
                            "switched": False,
                            "active_sim": -1.0,
                            "switch_margin": 0.0,
                            "switch_reason": "first_speaker",
                            "post_pause": bool(post_pause),
                            "speech_s": round(float(speech_s), 2),
                            "quality": round(float(quality), 3),
                            "enrolled": True,
                            "pending_id": "",
                            "pending_hits": 0,
                        })
                return self._active_id, []

            emb_stats = self._asnorm_stats_locked(emb)
            sims = [self._score_profile_locked(p, emb, emb_stats) for p in self._profiles]
            order = sorted(range(len(sims)), key=lambda i: sims[i], reverse=True)
            best_idx = order[0]
            best_sim = sims[best_idx]
            best_prof = self._profiles[best_idx]
            second_idx = order[1] if len(order) > 1 else -1
            second_sim = sims[second_idx] if second_idx >= 0 else -1.0
            second_id = self._profiles[second_idx].speaker_id if second_idx >= 0 else ""
            top12_margin = (best_sim - second_sim) if second_idx >= 0 else 1.0
            is_ambiguous = (
                second_idx >= 0
                and second_sim >= (self.threshold - 0.03)
                and top12_margin < self.ambiguity_margin
            )
            min_q = self.enroll_min_quality
            prev_active_id = self._active_id

            active_sim = -1.0
            for idx_p, prof in enumerate(self._profiles):
                if prof.speaker_id == prev_active_id:
                    active_sim = sims[idx_p]
                    break

            def _record(decision: str, switch_reason: str = "", enrolled: bool = False) -> None:
                if telemetry_out is not None:
                    telemetry_out.update({
                        "top1_id": best_prof.speaker_id,
                        "top1_sim": round(float(best_sim), 3),
                        "top2_id": second_id,
                        "top2_sim": round(float(second_sim), 3),
                        "margin": round(float(best_sim - second_sim), 3) if second_idx >= 0 else 0.0,
                        "ambiguous": bool(is_ambiguous),
                        "decision": decision,
                        "active_speakers": len(self._profiles),
                    })
                    if self.debug_attribution_trace:
                        telemetry_out.update({
                            "prev_active_id": prev_active_id,
                            "new_active_id": self._active_id,
                            "switched": bool(prev_active_id and self._active_id and prev_active_id != self._active_id),
                            "active_sim": round(float(active_sim), 3),
                            "switch_margin": round(float(best_sim - active_sim), 3) if active_sim > -0.99 else 0.0,
                            "switch_reason": switch_reason or decision,
                            "post_pause": bool(post_pause),
                            "speech_s": round(float(speech_s), 2),
                            "quality": round(float(quality), 3),
                            "enrolled": bool(enrolled),
                            "pending_id": self._pending_id,
                            "pending_hits": int(self._pending_hits),
                        })

            if best_sim >= self.threshold:
                cand_id = best_prof.speaker_id
                if cand_id == self._active_id:
                    best_prof.last_seen_t = now_t
                    self._pending_id = ""
                    self._pending_hits = 0
                    if not is_ambiguous and best_sim >= self.threshold + 0.02 and quality >= min_q:
                        if not best_prof.saved:
                            mutated = best_prof.maybe_add_exemplar(emb, self.MAX_EXEMPLARS, quality=quality)
                            merges = (
                                self._maybe_merge_duplicates_locked(focus_id=best_prof.speaker_id)
                                if (mutated or best_prof.count <= 2)
                                else []
                            )
                            _record("same", "same_speaker", enrolled=bool(mutated))
                            return self._active_id, merges
                        adapted = (
                            best_sim >= self.threshold + 0.05
                            and best_prof.maybe_add_session_adapter(emb, quality=quality)
                        )
                        merges = (
                            self._maybe_merge_duplicates_locked(focus_id=best_prof.speaker_id)
                            if (adapted and len(self._profiles) >= 2)
                            else []
                        )
                        _record("same", "same_speaker", enrolled=bool(adapted))
                        return self._active_id, merges
                    _record("same", "same_speaker", enrolled=False)
                    return self._active_id, []

                # Hysteresis: ignore near-tie flips caused by room echo / tone shifts
                margin = best_sim - active_sim
                if self._active_id and active_sim >= (self.threshold - 0.05) and margin < self.SWITCH_MARGIN:
                    self._pending_id = ""
                    self._pending_hits = 0
                    _record("hold", "hysteresis_margin_low")
                    return self._active_id, []

                # Top-1 vs Top-2 ambiguity rejection: never commit a 1-shot switch or update
                # centroids when two candidate speakers score within speaker_ambiguity_margin.
                if not is_ambiguous and (
                    (post_pause and margin >= self.SWITCH_MARGIN)
                    or (best_sim >= self.threshold + 0.08 and margin >= self.SWITCH_MARGIN)
                ):
                    sw_reason = "post_pause_1shot" if (post_pause and margin >= self.SWITCH_MARGIN) else "high_conf_1shot"
                    if not best_prof.seen_in_session:
                        self._speakers_ver += 1
                    best_prof.seen_in_session = True
                    best_prof.last_seen_t = now_t
                    self._active_id = cand_id
                    self._pending_id = ""
                    self._pending_hits = 0
                    if in_window_switch and prev_active_id and prev_active_id != cand_id:
                        self._record_cooccurrence_locked(prev_active_id, cand_id, with_overlap=cooccur_overlap)
                    if best_sim >= self.threshold + 0.04 and quality >= max(0.55, min_q):
                        if not best_prof.saved:
                            mutated = best_prof.maybe_add_exemplar(emb, self.MAX_EXEMPLARS, quality=quality)
                            merges = (
                                self._maybe_merge_duplicates_locked(focus_id=best_prof.speaker_id)
                                if (mutated or best_prof.count <= 2)
                                else []
                            )
                            _record("match", sw_reason, enrolled=bool(mutated))
                            return self._active_id, merges
                        adapted = (
                            best_sim >= self.threshold + 0.06
                            and best_prof.maybe_add_session_adapter(emb, quality=quality)
                        )
                        merges = (
                            self._maybe_merge_duplicates_locked(focus_id=best_prof.speaker_id)
                            if (adapted and len(self._profiles) >= 2)
                            else []
                        )
                        _record("match", sw_reason, enrolled=bool(adapted))
                        return self._active_id, merges
                    _record("match", sw_reason, enrolled=False)
                    return self._active_id, []

                if self._pending_id == cand_id:
                    self._pending_hits += 1
                else:
                    self._pending_id = cand_id
                    self._pending_hits = 1
                if self._pending_hits >= 2:
                    if not best_prof.seen_in_session:
                        self._speakers_ver += 1
                    best_prof.seen_in_session = True
                    best_prof.last_seen_t = now_t
                    self._active_id = cand_id
                    self._pending_id = ""
                    self._pending_hits = 0
                    if in_window_switch and prev_active_id and prev_active_id != cand_id:
                        self._record_cooccurrence_locked(prev_active_id, cand_id, with_overlap=cooccur_overlap)
                    merges_2h = (
                        self._maybe_merge_duplicates_locked(focus_id=best_prof.speaker_id)
                        if (best_prof.saved and len(self._profiles) >= 2 and quality >= min_q)
                        else []
                    )
                    _record("match", "pending_2hit")
                    return self._active_id, merges_2h
                else:
                    _record(
                        "ambiguous_hold" if is_ambiguous else "hold",
                        "ambiguous_top12" if is_ambiguous else "pending_1of2",
                    )
                return self._active_id, []

            session_guest_count = sum(1 for p in self._profiles if not p.saved)
            # Deadband guard: scores within 0.05 below threshold (e.g. 0.47..0.52 at 0.52)
            # are almost always expressive-voice dips of an existing speaker, not a new person.
            new_deadband = self.threshold - 0.05
            if best_sim >= new_deadband:
                if not self._active_id:
                    if not best_prof.seen_in_session:
                        self._speakers_ver += 1
                    best_prof.seen_in_session = True
                    best_prof.last_seen_t = now_t
                    self._active_id = best_prof.speaker_id
                    self._pending_id = ""
                    self._pending_hits = 0
                    _record("match", "deadband_initial_match")
                else:
                    _record("hold", "new_deadband_hold")
                return self._active_id, []

            evict_idx: int | None = None
            can_spawn = session_guest_count < self.max_speakers
            if not can_spawn and best_sim < (self.threshold - 0.08):
                evict_idx = self._find_lru_evict_idx_locked(now_t)
                can_spawn = evict_idx is not None

            if can_spawn:
                # Phantom-speaker guard: require 2 consecutive hits in live Pass 1,
                # or a long strongly-dissimilar Pass 2 utterance (best_sim < threshold - 0.12),
                # or allow immediate Speaker 1 when no speaker has been seen yet this session.
                first_in_session = not any(p.seen_in_session for p in self._profiles)
                strong_new = allow_instant_new and (best_sim < (self.threshold - 0.12))
                if strong_new or (first_in_session and evict_idx is None):
                    new_id = self._spawn_guest_locked(emb, quality, now_t, evict_idx)
                    self._active_id = new_id
                    self._pending_id = ""
                    self._pending_hits = 0
                    if in_window_switch and prev_active_id and prev_active_id != new_id:
                        self._record_cooccurrence_locked(prev_active_id, new_id, with_overlap=cooccur_overlap)
                    _record("new", "new_speaker_instant", enrolled=True)
                    return self._active_id, []

                if self._pending_id == "__new__":
                    self._pending_hits += 1
                    if self._pending_hits >= 2:
                        new_id = self._spawn_guest_locked(emb, quality, now_t, evict_idx)
                        self._active_id = new_id
                        self._pending_id = ""
                        self._pending_hits = 0
                        if in_window_switch and prev_active_id and prev_active_id != new_id:
                            self._record_cooccurrence_locked(prev_active_id, new_id, with_overlap=cooccur_overlap)
                        _record("new", "new_speaker_2hit", enrolled=True)
                    else:
                        _record("hold", "pending_new_1of2")
                    return self._active_id, []
                self._pending_id = "__new__"
                self._pending_hits = 1
                _record("hold", "pending_new_1of2")
                return self._active_id, []

            if not self._active_id or (best_sim - active_sim) >= self.SWITCH_MARGIN:
                if not best_prof.seen_in_session:
                    self._speakers_ver += 1
                best_prof.seen_in_session = True
                best_prof.last_seen_t = now_t
                self._active_id = best_prof.speaker_id
                if in_window_switch and prev_active_id and prev_active_id != self._active_id:
                    self._record_cooccurrence_locked(prev_active_id, self._active_id, with_overlap=cooccur_overlap)
                _record("match", "cap_fallback_switch")
            else:
                _record("hold", "cap_fallback_hold")
            return self._active_id, []

    def _find_lru_evict_idx_locked(self, now_t: float) -> int | None:
        """Find oldest idle unnamed guest slot eligible for LRU recycling when guest pool is full.

        Brief 1-2 turn slots (likely noise/echo glitches) become eligible after 15 min and are
        always evicted before established 3+ turn speakers, which are retained for 60 min.
        Named speakers and saved voiceprints are never evicted.
        """
        best_i: int | None = None
        best_key: tuple[int, float, int] | None = None
        for idx, p in enumerate(self._profiles):
            if p.saved or p.speaker_id in self._custom_names or p.speaker_id == self._active_id:
                continue
            if p.last_seen_t <= 0.0:
                continue
            idle_s = now_t - p.last_seen_t
            is_brief = p.count <= self.LRU_EVICT_BRIEF_COUNT
            min_idle = self.LRU_EVICT_BRIEF_IDLE_S if is_brief else self.LRU_EVICT_IDLE_S
            if idle_s < min_idle:
                continue
            key = (0 if is_brief else 1, p.last_seen_t, p.count)
            if best_key is None or key < best_key:
                best_key = key
                best_i = idx
        return best_i

    def _spawn_guest_locked(
        self,
        emb: np.ndarray,
        quality: float,
        now_t: float,
        evict_idx: int | None = None,
    ) -> str:
        evicted_info: tuple[str, float, int] | None = None
        if evict_idx is not None and 0 <= evict_idx < len(self._profiles):
            evicted = self._profiles.pop(evict_idx)
            self._remap_cooccur_locked(evicted.speaker_id, drop_only=True)
            evicted_info = (evicted.speaker_id, max(0.0, now_t - evicted.last_seen_t), evicted.count)
        new_id = self._next_speaker_id_locked()
        self._profiles.append(
            SpeakerProfile(
                new_id,
                exemplars=[emb.copy()],
                qualities=[max(0.2, min(1.0, float(quality)))],
                saved=False,
                seen_in_session=True,
                count=1,
                last_seen_t=now_t,
            )
        )
        self._speakers_ver += 1
        if evicted_info is not None:
            logger.info(
                "Recycled stale guest speaker %s (idle %.0fs, count=%d) -> %s",
                evicted_info[0],
                evicted_info[1],
                evicted_info[2],
                new_id,
            )
        return new_id

    def _next_speaker_id_locked(self) -> str:
        used = {p.speaker_id for p in self._profiles}
        idx = max(1, int(self._next_guest_num))
        while f"Speaker {idx}" in used:
            idx += 1
        self._next_guest_num = idx + 1
        return f"Speaker {idx}"

    # --- Issue #28 Phase 2: Pass 3B 5-Minute Retroactive Speaker Re-Clustering Hooks ---

    def extract_turn_embedding_for_pass3b(
        self,
        pcm_16k: np.ndarray,
    ) -> tuple[np.ndarray | None, float, float, float]:
        """Extract clean-speech L2-normalized embedding + (quality, ov_ratio, dom_share) for Pass 3B.

        Preserves the single [1, 96000] CUDA Conv shape cache so background Pass 3B sweeps never
        trigger cuDNN re-autotune stalls on live feed_audio() calls.
        """
        if not self.is_loaded or pcm_16k is None:
            return None, 0.0, 0.0, 1.0
        wav = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)
        if wav.size < int(1.0 * SAMPLE_RATE):
            return None, 0.0, 0.0, 1.0

        ov_ratio = 0.0
        dom_share = 1.0
        clean_pcm = wav
        if self._seg_ready and self.use_vad:
            try:
                clean_pcm, ov_ratio, dom_share = self.segmenter.extract_dominant_utterance_with_share(wav)
            except Exception:
                clean_pcm, ov_ratio, dom_share = wav, 0.0, 1.0
            if clean_pcm.size < int(self.MIN_SEG_CLEAN_S * SAMPLE_RATE):
                return None, 0.0, float(ov_ratio), float(dom_share)

        rms = float(np.sqrt(np.mean(clean_pcm * clean_pcm))) if clean_pcm.size > 0 else 0.0
        if rms < self.SPEECH_RMS_THRESH * 0.70:
            return None, 0.0, float(ov_ratio), float(dom_share)

        if clean_pcm.size >= int(7.5 * SAMPLE_RATE):
            wins = [clean_pcm[:REDIMNET2_B6_WIN], clean_pcm[-REDIMNET2_B6_WIN:]]
            if clean_pcm.size >= int(13.0 * SAMPLE_RATE):
                mid = (clean_pcm.size - REDIMNET2_B6_WIN) // 2
                wins.insert(1, clean_pcm[mid : mid + REDIMNET2_B6_WIN])
            batch_out = self.extract_embeddings_batch(wins, preserve_cuda_shape_cache=True)
            if not batch_out:
                return None, 0.0, float(ov_ratio), float(dom_share)
            w_arr = np.array([max(0.2, sq) for _, sq in batch_out], dtype=np.float32)
            e_stack = np.stack([e for e, _ in batch_out], axis=0)
            mean_e = (e_stack * w_arr[:, None]).sum(axis=0)
            e_norm = float(np.linalg.norm(mean_e))
            if not np.isfinite(e_norm) or e_norm <= 1e-8:
                return None, 0.0, float(ov_ratio), float(dom_share)
            emb = (mean_e / e_norm).astype(np.float32, copy=False)
            snr_q = float(np.mean([sq for _, sq in batch_out]))
        else:
            batch_out = self.extract_embeddings_batch([clean_pcm], preserve_cuda_shape_cache=True)
            if not batch_out:
                return None, 0.0, float(ov_ratio), float(dom_share)
            emb, snr_q = batch_out[0]

        dur_s = float(clean_pcm.size) / float(SAMPLE_RATE)
        dur_q = min(1.0, max(0.30, dur_s / 3.5))
        qual = float(max(0.20, min(1.0, 0.55 * snr_q + 0.45 * dur_q)))
        return emb, qual, float(ov_ratio), float(dom_share)

    def get_pass3b_cluster_context(self) -> dict[str, Any]:
        """Return a thread-safe immutable snapshot of session speaker metadata and co-occurrence vetoes."""
        with self._lock:
            profiles: dict[str, dict[str, Any]] = {}
            label_to_id: dict[str, str] = {}
            vetoed: set[tuple[str, str]] = set()
            for p in self._profiles:
                sp_id = p.speaker_id
                disp = self._custom_names.get(sp_id, sp_id)
                profiles[sp_id] = {
                    "saved": bool(p.saved),
                    "named": bool(sp_id in self._custom_names),
                    "count": int(p.count),
                    "display_name": disp,
                    "seen": bool(p.seen_in_session),
                    "has_centroid": bool(p.centroid is not None),
                }
                if disp:
                    label_to_id[disp] = sp_id
            for sp_id in profiles:
                label_to_id.setdefault(sp_id, sp_id)
            sp_ids = list(profiles.keys())
            for i in range(len(sp_ids)):
                for j in range(i + 1, len(sp_ids)):
                    a, b = sp_ids[i], sp_ids[j]
                    if self._is_pair_vetoed_locked(a, b):
                        vetoed.add((a, b) if a < b else (b, a))
            return {
                "profiles": profiles,
                "label_to_id": label_to_id,
                "vetoed_pairs": frozenset(vetoed),
                "threshold": float(self.threshold),
                "active_model": str(self.active_model_name or self.model_choice or ""),
                "active_provider": str(self.active_provider or self.requested_provider or "cpu"),
                "asnorm_enabled": bool(self.asnorm_enabled),
            }

    def score_embeddings_pair(self, emb_a: np.ndarray, emb_b: np.ndarray) -> float:
        """Compute AS-Norm-calibrated (or raw-calibrated) similarity between two unit embeddings."""
        raw_sim = float(np.dot(emb_a, emb_b))
        with self._lock:
            stats_a = self._cached_asnorm_stats_locked(emb_a)
            stats_b = self._cached_asnorm_stats_locked(emb_b)
            return self._score_raw_pair_locked(raw_sim, stats_a, stats_b)

    def score_embedding_against_profiles(self, emb: np.ndarray) -> dict[str, float]:
        """Score a unit embedding against all active/saved session speaker profiles."""
        out: dict[str, float] = {}
        with self._lock:
            emb_stats = self._cached_asnorm_stats_locked(emb)
            for p in self._profiles:
                if p.centroid is None or (not p.seen_in_session and not p.saved):
                    continue
                out[p.speaker_id] = float(self._score_profile_locked(p, emb, emb_stats))
        return out

    def apply_pass3b_merge(
        self,
        drop_id: str,
        keep_id: str,
        *,
        avg_sim: float = 0.0,
        top2_sim: float = 0.0,
    ) -> tuple[str, str, str, str] | None:
        """Atomically re-verify vetoes and merge a ghost speaker into `keep_id` for Pass 3B.

        Never writes to voiceprints.json automatically (RAM-only session adaptation for saved
        profiles) and never merges two saved/user-named speakers or co-occurrence vetoed pairs.
        Returns `(actual_drop_id, actual_drop_label, actual_keep_id, actual_keep_label)` or None.
        """
        if not drop_id or not keep_id or drop_id == keep_id:
            return None
        telem_payload: dict[str, Any] | None = None
        with self._lock:
            d_idx = next((i for i, p in enumerate(self._profiles) if p.speaker_id == drop_id), None)
            k_idx = next((i for i, p in enumerate(self._profiles) if p.speaker_id == keep_id), None)
            if d_idx is None or k_idx is None:
                return None
            drop_p = self._profiles[d_idx]
            keep_p = self._profiles[k_idx]
            drop_prot = bool(drop_p.saved or (drop_p.speaker_id in self._custom_names))
            keep_prot = bool(keep_p.saved or (keep_p.speaker_id in self._custom_names))
            if drop_prot and keep_prot:
                return None
            if drop_prot and not keep_prot:
                keep_p, drop_p = drop_p, keep_p
                k_idx, d_idx = d_idx, k_idx
            actual_drop_id = drop_p.speaker_id
            actual_keep_id = keep_p.speaker_id
            if self._is_pair_vetoed_locked(actual_drop_id, actual_keep_id):
                return None
            drop_label = self._custom_names.get(actual_drop_id, actual_drop_id)
            keep_label = self._custom_names.get(actual_keep_id, actual_keep_id)

            if not keep_p.saved:
                prev_cnt = keep_p.count
                for ex, qv in zip(drop_p.exemplars, drop_p.qualities):
                    keep_p.maybe_add_exemplar(ex, max_exemplars=self.MAX_EXEMPLARS, quality=qv)
                keep_p.count = prev_cnt + drop_p.count
            else:
                keep_p.count += drop_p.count
                if drop_p.exemplars:
                    best_i = int(np.argmax(drop_p.qualities)) if drop_p.qualities else 0
                    best_q = drop_p.qualities[best_i] if best_i < len(drop_p.qualities) else 0.78
                    keep_p.maybe_add_session_adapter(drop_p.exemplars[best_i], quality=max(0.75, best_q))

            keep_p.seen_in_session = keep_p.seen_in_session or drop_p.seen_in_session
            keep_p.last_seen_t = max(keep_p.last_seen_t, drop_p.last_seen_t)
            self._profiles.pop(d_idx)
            self._custom_names.pop(actual_drop_id, None)
            self._remap_cooccur_locked(actual_drop_id, actual_keep_id, drop_only=False)
            self._speakers_ver += 1
            if self._active_id == actual_drop_id:
                self._active_id = actual_keep_id
            if self._pending_id == actual_drop_id:
                self._pending_id = actual_keep_id
            if self.on_telemetry is not None:
                telem_payload = {
                    "old_id": actual_drop_id,
                    "keep_id": actual_keep_id,
                    "centroid_sim": round(float(avg_sim), 3),
                    "exemplar_sim": round(float(top2_sim), 3),
                    "sym_sim": round(float(avg_sim), 3),
                    "reason": "pass3b_recluster",
                }
        if telem_payload is not None and self.on_telemetry is not None:
            try:
                self.on_telemetry("speaker_merge", telem_payload)
            except Exception:
                pass
        logger.info(
            "Pass 3B re-cluster merged %s -> %s (avg=%.3f, top2=%.3f)",
            actual_drop_id,
            actual_keep_id,
            avg_sim,
            top2_sim,
        )
        return actual_drop_id, drop_label, actual_keep_id, keep_label
