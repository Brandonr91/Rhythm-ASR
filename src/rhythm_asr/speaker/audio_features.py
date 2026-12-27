"""Speaker model paths, version tags, DSP preprocessing, Kaldi 80-mel fbank, and speaker palette."""

from __future__ import annotations

import math
import numpy as np

from rhythm_asr.paths import APP_ROOT

SAMPLE_RATE = 16000
ROOT_DIR = APP_ROOT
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
