"""Pure-ONNX Runtime runner for Cohere Transcribe 2 (2B and 450M Nano).

Zero PyTorch / Transformers dependencies:
  - Exact Slaney 128-mel log filterbank + pre-emphasis + ddof=1 z-score normalization
    matching Hugging Face's official `CohereAsrFeatureExtractor`.
  - Energy-based chunking for audio > 30 s (matching `max_audio_clip_s=35`, `overlap=5`).
  - Dynamic-shape KV-cached greedy decoding on `encoder_model` + `decoder_model_merged`
    (auto-detects fp16 / fp32 tensor dtypes and 4-layer Nano vs. 8-layer 2B decoders).
  - Pure-Python BPE `tokenizer.json` decoder with `<|clean|>` filler-free English prompt
    and UTF-8 `<0xHH>` byte-fallback decoding.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from rhythm_asr.cuda_env import configure_cuda_dlls, cuda_ort_providers

logger = logging.getLogger("parakeet_cohere_refiner")

SAMPLE_RATE = 16000
N_FFT = 512
WIN_LENGTH = 400
HOP_LENGTH = 160
N_MELS = 128
PREEMPHASIS = 0.97
DITHER = 1e-5
LOG_ZERO_GUARD = float(2**-24)
NORM_EPS = 1e-5
MAX_AUDIO_CLIP_S = 35.0
OVERLAP_SEARCH_S = 5.0
MIN_ENERGY_WIN = 1600

_BYTE_TOKEN_RE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")


def _hz_to_mel_slaney(freqs: np.ndarray) -> np.ndarray:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    mels = freqs / f_sp
    log_mask = freqs >= min_log_hz
    mels = np.where(log_mask, min_log_mel + np.log(np.maximum(freqs, min_log_hz) / min_log_hz) / logstep, mels)
    return mels


def _mel_to_hz_slaney(mels: np.ndarray) -> np.ndarray:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    freqs = mels * f_sp
    log_mask = mels >= min_log_mel
    freqs = np.where(log_mask, min_log_hz * np.exp(logstep * (mels - min_log_mel)), freqs)
    return freqs


def _build_slaney_mel_filters(
    n_fft: int = N_FFT,
    n_mels: int = N_MELS,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Build exact Slaney-scaled, Slaney-normalized (n_bins, n_mels) float32 filterbank."""
    n_bins = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sr / 2.0, n_bins, dtype=np.float64)
    mel_min = float(_hz_to_mel_slaney(np.array(0.0)))
    mel_max = float(_hz_to_mel_slaney(np.array(sr / 2.0)))
    mel_pts = np.linspace(mel_min, mel_max, n_mels + 2, dtype=np.float64)
    hz_pts = _mel_to_hz_slaney(mel_pts)
    fdiff = np.diff(hz_pts)

    lower = (fft_freqs[:, None] - hz_pts[None, :n_mels]) / np.maximum(fdiff[None, :n_mels], 1e-12)
    upper = (hz_pts[None, 2 : n_mels + 2] - fft_freqs[:, None]) / np.maximum(fdiff[None, 1 : n_mels + 1], 1e-12)
    fb = np.maximum(0.0, np.minimum(lower, upper))

    enorm = 2.0 / np.maximum(hz_pts[2 : n_mels + 2] - hz_pts[:n_mels], 1e-12)
    fb *= enorm[None, :]
    return fb.astype(np.float32)


_SLANEY_FBANK = _build_slaney_mel_filters()
_HANN_WIN_512 = np.pad(np.hanning(WIN_LENGTH), (56, 56)).astype(np.float32)


def extract_cohere_features(pcm_16k: np.ndarray) -> np.ndarray:
    """Compute (1, frames, 128) float32 features matching CohereAsrFeatureExtractor."""
    x = pcm_16k.astype(np.float32, copy=True).reshape(-1)
    n_samples = x.size
    if n_samples == 0:
        return np.zeros((1, 0, N_MELS), dtype=np.float32)

    # Deterministic length-seeded dither matching CohereAsrFeatureExtractor._apply_dither
    if DITHER > 0.0:
        rng = np.random.default_rng(n_samples)
        x += (DITHER * rng.standard_normal(n_samples)).astype(np.float32)

    # Pre-emphasis: x[0] unchanged, x[1:] = x[1:] - 0.97 * x[:-1]
    if n_samples > 1:
        emph = np.empty_like(x)
        emph[0] = x[0]
        emph[1:] = x[1:] - PREEMPHASIS * x[:-1]
    else:
        emph = x

    # Centered constant-padded STFT (pad by n_fft // 2 on both sides)
    pad = N_FFT // 2
    padded = np.pad(emph, (pad, pad), mode="constant")
    n_stft_frames = (padded.size - N_FFT) // HOP_LENGTH + 1
    frames = np.lib.stride_tricks.sliding_window_view(padded, N_FFT)[::HOP_LENGTH][:n_stft_frames] * _HANN_WIN_512
    fft_c = np.fft.rfft(frames, N_FFT)
    spec_power = (fft_c.real * fft_c.real + fft_c.imag * fft_c.imag).astype(np.float32)
    mel = np.log(spec_power @ _SLANEY_FBANK + LOG_ZERO_GUARD).astype(np.float32)

    # Match features_lengths = floor_divide(audio_len + n_fft - n_fft, hop_length)
    valid_frames = max(1, min(mel.shape[0], n_samples // HOP_LENGTH))
    valid_mel = mel[:valid_frames]
    mean = valid_mel.mean(axis=0, keepdims=True)
    if valid_frames > 1:
        var = ((valid_mel - mean) ** 2).sum(axis=0, keepdims=True) / float(valid_frames - 1)
        std = np.sqrt(var)
    else:
        std = np.zeros_like(mean)
    normed = (valid_mel - mean) / (std + NORM_EPS)
    if valid_frames < mel.shape[0]:
        out = np.zeros_like(mel)
        out[:valid_frames] = normed
    else:
        out = normed
    return np.ascontiguousarray(out[None, :, :], dtype=np.float32)


def _split_long_audio(pcm_16k: np.ndarray) -> list[np.ndarray]:
    """Split clips > 30 s at quiet energy valleys within the 5 s search window."""
    fast_limit = int(round((MAX_AUDIO_CLIP_S - OVERLAP_SEARCH_S) * SAMPLE_RATE))
    if pcm_16k.size <= fast_limit:
        return [pcm_16k]

    chunk_size = int(round(MAX_AUDIO_CLIP_S * SAMPLE_RATE))
    search_ctx = int(round(OVERLAP_SEARCH_S * SAMPLE_RATE))
    total = pcm_16k.size
    chunks: list[np.ndarray] = []
    idx = 0
    while idx < total:
        if idx + chunk_size >= total:
            chunks.append(pcm_16k[idx:total])
            break
        search_start = max(idx, idx + chunk_size - search_ctx)
        search_end = min(idx + chunk_size, total)
        span_end = max(search_start + MIN_ENERGY_WIN, search_end)
        n_wins = max(1, (span_end - search_start) // MIN_ENERGY_WIN)
        if n_wins > 1:
            win_slice = pcm_16k[search_start : search_start + n_wins * MIN_ENERGY_WIN].reshape(
                n_wins, MIN_ENERGY_WIN
            )
            energies = np.einsum("ij,ij->i", win_slice, win_slice)
            best = search_start + int(np.argmin(energies)) * MIN_ENERGY_WIN
        else:
            best = search_start
        split_pt = max(idx + 1, min(best, total))
        chunks.append(pcm_16k[idx:split_pt])
        idx = split_pt
    return [c for c in chunks if c.size > 0]


def _join_chunk_transcripts(parts: list[str], max_overlap_words: int = 5) -> str:
    """Join multi-chunk >30 s transcripts while stripping repeated boundary words."""
    if not parts:
        return ""
    from rhythm_asr.text_format import dedupe_boundary_overlap

    merged = parts[0].strip()
    for nxt in parts[1:]:
        nxt_s = nxt.strip()
        if not nxt_s:
            continue
        if not merged:
            merged = nxt_s
            continue
        tail = dedupe_boundary_overlap(
            merged,
            nxt_s,
            max_overlap_words=max_overlap_words,
            allow_single_word=True,
            allow_empty=True,
        )
        if tail:
            merged = f"{merged} {tail}"
    return merged.strip()


DEFAULT_COHERE_TRAINED_LANGS: frozenset[str] = frozenset(
    {"ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"}
)


class _CohereTokenizer:
    """Minimal pure-Python decoder for Cohere Transcribe 2 tokenizer.json."""

    def __init__(self, tokenizer_path: Path) -> None:
        raw = json.loads(tokenizer_path.read_text(encoding="utf-8"))
        self.supported_langs: frozenset[str] = DEFAULT_COHERE_TRAINED_LANGS
        proc_path = tokenizer_path.parent / "processor_config.json"
        if proc_path.is_file():
            try:
                proc_raw = json.loads(proc_path.read_text(encoding="utf-8"))
                lang_slot = (proc_raw.get("prompt_slots") or {}).get("language") or {}
                vals = lang_slot.get("values")
                if isinstance(vals, (list, tuple, set)):
                    parsed = frozenset(
                        str(v).strip().lower() for v in vals if str(v).strip()
                    ) - {"unklang", "auto"}
                    if parsed:
                        self.supported_langs = parsed
                elif isinstance(vals, dict):
                    parsed = frozenset(
                        str(k).strip().lower() for k in vals.keys() if str(k).strip()
                    ) - {"unklang", "auto"}
                    if parsed:
                        self.supported_langs = parsed
            except Exception:
                pass
        vocab = raw.get("model", {}).get("vocab", {})
        self.tok_to_id: dict[str, int] = {}
        self.id_to_tok: dict[int, str] = {}
        if isinstance(vocab, dict):
            for tok, idx in vocab.items():
                i = int(idx)
                self.tok_to_id[tok] = i
                self.id_to_tok[i] = tok
        elif isinstance(vocab, list):
            for idx, item in enumerate(vocab):
                tok = item[0] if isinstance(item, list) else str(item)
                self.tok_to_id[tok] = idx
                self.id_to_tok[idx] = tok

        self.special_ids: set[int] = set()
        for entry in raw.get("added_tokens", []):
            cid = int(entry["id"])
            content = str(entry["content"])
            self.tok_to_id[content] = cid
            self.id_to_tok[cid] = content
            if entry.get("special", False):
                self.special_ids.add(cid)

        self.eos_id = self.tok_to_id.get("<|endoftext|>", 3)
        self.nospeech_id = self.tok_to_id.get("<|nospeech|>", 1)

    def build_prompt_ids(self, language: str = "en", mode: str = "clean", pnc: bool = True) -> list[int]:
        lang_norm = (language or "").strip().lower()
        if not lang_norm or lang_norm == "auto" or lang_norm not in self.supported_langs:
            lang_tok = "<|unklang|>"
        else:
            lang_tok = f"<|{lang_norm}|>"
            if lang_tok not in self.tok_to_id:
                lang_tok = "<|unklang|>"
        tokens = [
            "\u2581",
            "<|startofcontext|>",
            "<|startoftranscript|>",
            "<|pnc|>" if pnc else "<|nopnc|>",
            f"<|{mode}|>",
            lang_tok,
        ]
        ids: list[int] = []
        for t in tokens:
            if t not in self.tok_to_id:
                raise KeyError(f"Required Cohere prompt token missing from tokenizer.json: {t!r}")
            ids.append(self.tok_to_id[t])
        return ids

    def decode(self, token_ids: list[int]) -> str:
        out_parts: list[str] = []
        byte_buf = bytearray()

        def flush_bytes() -> None:
            if byte_buf:
                out_parts.append(byte_buf.decode("utf-8", errors="replace"))
                byte_buf.clear()

        for tid in token_ids:
            if tid in self.special_ids or tid == self.eos_id or tid == self.nospeech_id:
                continue
            tok = self.id_to_tok.get(tid, "")
            if not tok:
                continue
            m = _BYTE_TOKEN_RE.match(tok)
            if m:
                byte_buf.append(int(m.group(1), 16))
            else:
                flush_bytes()
                out_parts.append(tok.replace("\u2581", " "))
        flush_bytes()
        text = "".join(out_parts)
        if text.startswith(" "):
            text = text[1:]
        return text.strip()


def _log_softmax_1d(logits_1d: np.ndarray) -> np.ndarray:
    """Numerically stable float32 log-softmax over a 1D vocabulary logit vector."""
    x = np.asarray(logits_1d, dtype=np.float32).reshape(-1)
    m = float(np.max(x))
    shifted = x - m
    lse = float(np.log(np.sum(np.exp(shifted), dtype=np.float64)))
    return (shifted - lse).astype(np.float32, copy=False)


def _beam_length_norm(log_prob: float, length: int, alpha: float = 0.6) -> float:
    """Wu et al. (GNMT) length-normalized beam score."""
    denom = ((5.0 + float(max(1, int(length)))) / 6.0) ** float(alpha)
    return float(log_prob) / denom


def _select_top_k_indices(arr_1d: np.ndarray, k: int) -> np.ndarray:
    """Return indices of top-k largest entries in descending order in O(V) time."""
    n = int(arr_1d.size)
    if n == 0 or k <= 0:
        return np.empty((0,), dtype=np.int64)
    kk = min(n, int(k))
    if kk >= n:
        return np.argsort(-arr_1d)
    part = np.argpartition(-arr_1d, kk - 1)[:kk]
    return part[np.argsort(-arr_1d[part])]


def _ort_type_to_numpy(ort_type: str) -> Any:
    return np.float16 if "float16" in ort_type else np.float32


class CohereTranscribeOnnx:
    """ONNX Runtime GPU/CPU runner for Cohere Transcribe 2 (2B or 450M Nano)."""

    def __init__(
        self,
        model_dir: Path,
        precision: str = "q4f16",
        provider: str = "cuda",
        language: str = "en",
        transcript_mode: str = "clean",
    ) -> None:
        self.model_dir = Path(model_dir)
        self.precision = precision
        self.requested_provider = provider
        self.language = language
        self.transcript_mode = transcript_mode
        self.active_provider = ""
        self._enc = None
        self._dec = None
        self._tok: _CohereTokenizer | None = None
        self._prompt_ids: list[int] = []
        self._kv_specs: list[tuple[str, str, int, int, Any]] = []  # (in_name, out_name, heads, head_dim, np_dtype)
        self._dec_kv_specs: list[tuple[str, str, int, int, Any]] = []
        self._enc_kv_specs: list[tuple[str, str, int, int, Any]] = []
        self._empty_kv_ovs: list[tuple[str, Any]] = []
        self._empty_kv_cpu: dict[str, np.ndarray] = {}
        self._prompt_arr_cache: dict[str, np.ndarray] = {}
        self._token_bufs: tuple[np.ndarray, np.ndarray] = (
            np.empty((1, 1), dtype=np.int64),
            np.empty((1, 1), dtype=np.int64),
        )
        self._logits_cpu_buf: np.ndarray | None = None
        self._logits_cpu_ov: Any = None
        self._dec_out_names: tuple[str, ...] = ()
        self._enc_out_dtype: Any = np.float32
        self._dec_enc_dtype: Any = np.float16
        self._enc_out_name: str = "last_hidden_state"
        self._ort: Any = None
        self._shrink_run_opts: Any = None
        self._call_count: int = 0
        self._shrink_next: bool = False
        self._unloaded: bool = False
        self._infer_lock = threading.Lock()

    @staticmethod
    def resolve_onnx_paths(model_dir: Path, precision: str) -> tuple[Path, Path] | None:
        if precision not in ("fp32", "q4f16", "q4"):
            return None
        onnx_dir = Path(model_dir) / "onnx"
        suffix = "" if precision == "fp32" else f"_{precision}"
        enc = onnx_dir / f"encoder_model{suffix}.onnx"
        enc_data = onnx_dir / f"encoder_model{suffix}.onnx_data"
        dec = onnx_dir / f"decoder_model_merged{suffix}.onnx"
        dec_data = onnx_dir / f"decoder_model_merged{suffix}.onnx_data"
        if (
            enc.is_file()
            and enc_data.is_file()
            and dec.is_file()
            and dec_data.is_file()
            and (Path(model_dir) / "tokenizer.json").is_file()
        ):
            return (enc, dec)
        return None

    def load(self) -> None:
        paths = self.resolve_onnx_paths(self.model_dir, self.precision)
        if paths is None:
            raise FileNotFoundError(
                f"Cohere Transcribe ONNX files missing in {self.model_dir} (precision={self.precision})."
            )
        enc_path, dec_path = paths
        configure_cuda_dlls()
        import onnxruntime as ort

        if self.requested_provider == "cuda":
            ort.preload_dlls()
        ort.set_default_logger_severity(3)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        # Dynamic-shape encoder + KV-cached decoder: disable static memory pattern & CPU arena
        # so variable utterance/decode lengths do not cause unbounded RSS/VRAM growth.
        opts.enable_mem_pattern = False
        opts.enable_cpu_mem_arena = False
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opts.add_session_config_entry("session.inter_op.allow_spinning", "0")

        providers = cuda_ort_providers() if self.requested_provider == "cuda" else ["CPUExecutionProvider"]
        enc_sess = ort.InferenceSession(str(enc_path), opts, providers=providers)
        dec_sess = ort.InferenceSession(str(dec_path), opts, providers=providers)
        shrink_opts = None
        if (
            enc_sess.get_providers()[0] == "CUDAExecutionProvider"
            and dec_sess.get_providers()[0] == "CUDAExecutionProvider"
        ):
            try:
                ro = ort.RunOptions()
                ro.add_run_config_entry("memory.enable_memory_arena_shrinkage", "gpu:0")
                shrink_opts = ro
            except Exception:
                shrink_opts = None

        tok = _CohereTokenizer(self.model_dir / "tokenizer.json")
        prompt_ids = tok.build_prompt_ids(language=self.language, mode=self.transcript_mode, pnc=True)

        enc_out = enc_sess.get_outputs()[0]
        enc_out_name = enc_out.name
        enc_out_dtype = _ort_type_to_numpy(enc_out.type)
        dec_ins = dec_sess.get_inputs()
        dec_out_objs = dec_sess.get_outputs()
        dec_outs = [o.name for o in dec_out_objs]
        logits_out_obj = next((o for o in dec_out_objs if o.name == "logits"), dec_out_objs[0])
        logits_dtype = _ort_type_to_numpy(logits_out_obj.type)
        logits_vocab_dim = (
            int(logits_out_obj.shape[-1])
            if (len(logits_out_obj.shape) == 3 and isinstance(logits_out_obj.shape[-1], int))
            else 0
        )
        kv_specs: list[tuple[str, str, int, int, Any]] = []
        dec_kv_specs: list[tuple[str, str, int, int, Any]] = []
        enc_kv_specs: list[tuple[str, str, int, int, Any]] = []
        dec_enc_dtype: Any = np.float16
        for inp in dec_ins:
            if inp.name == "encoder_hidden_states":
                dec_enc_dtype = _ort_type_to_numpy(inp.type)
            elif inp.name.startswith("past_key_values."):
                out_name = inp.name.replace("past_key_values.", "present.", 1)
                if out_name in dec_outs:
                    heads = int(inp.shape[1]) if isinstance(inp.shape[1], int) else 4
                    hdim = int(inp.shape[3]) if isinstance(inp.shape[3], int) else 128
                    spec = (inp.name, out_name, heads, hdim, _ort_type_to_numpy(inp.type))
                    kv_specs.append(spec)
                    if ".encoder." in inp.name:
                        enc_kv_specs.append(spec)
                    else:
                        dec_kv_specs.append(spec)

        enc_ep = enc_sess.get_providers()[0]
        dec_ep = dec_sess.get_providers()[0]
        both_cuda = enc_ep == "CUDAExecutionProvider" and dec_ep == "CUDAExecutionProvider"
        if self.requested_provider == "cuda" and not both_cuda:
            logger.warning(
                "Cohere Transcribe %s fell back from CUDA (encoder=%s, decoder=%s); using CPU decode path",
                self.precision,
                enc_ep,
                dec_ep,
            )
        empty_kv_cpu = {
            in_name: np.zeros((1, heads, 0, hdim), dtype=dt)
            for in_name, _out_name, heads, hdim, dt in kv_specs
        }
        empty_kv_ovs: list[tuple[str, Any]] = []
        logits_cpu_buf: np.ndarray | None = None
        logits_cpu_ov: Any = None
        if both_cuda:
            for in_name, _out_name, heads, hdim, dt in (*dec_kv_specs, *enc_kv_specs):
                empty_kv_ovs.append(
                    (in_name, ort.OrtValue.ortvalue_from_numpy(np.zeros((1, heads, 0, hdim), dtype=dt), "cuda", 0))
                )
            if logits_vocab_dim > 0:
                logits_cpu_buf = np.empty((1, 1, logits_vocab_dim), dtype=logits_dtype)
                logits_cpu_ov = ort.OrtValue.ortvalue_from_numpy(logits_cpu_buf)
        base_lang_key = (self.language or "en").strip().lower()
        with self._infer_lock:
            self._enc = enc_sess
            self._dec = dec_sess
            self._tok = tok
            self._prompt_ids = prompt_ids
            self._prompt_arr_cache = {
                base_lang_key: np.ascontiguousarray(np.array([prompt_ids], dtype=np.int64))
            }
            self._enc_out_name = enc_out_name
            self._enc_out_dtype = enc_out_dtype
            self._dec_enc_dtype = dec_enc_dtype
            self._kv_specs = kv_specs
            self._dec_kv_specs = dec_kv_specs
            self._enc_kv_specs = enc_kv_specs
            self._dec_out_names = tuple(out_name for _in_name, out_name, _h, _d, _dt in dec_kv_specs)
            self._empty_kv_cpu = empty_kv_cpu
            self._empty_kv_ovs = empty_kv_ovs
            self._logits_cpu_buf = logits_cpu_buf
            self._logits_cpu_ov = logits_cpu_ov
            self._ort = ort
            self._shrink_run_opts = shrink_opts if both_cuda else None
            self._call_count = 0
            self._shrink_next = False
            self._unloaded = False
            self.active_provider = "CUDAExecutionProvider" if both_cuda else enc_ep

    def unload(self) -> None:
        with self._infer_lock:
            self._unloaded = True
            self._enc = None
            self._dec = None
            self._tok = None
            self._kv_specs = []
            self._dec_kv_specs = []
            self._enc_kv_specs = []
            self._dec_out_names = ()
            self._empty_kv_ovs = []
            self._logits_cpu_buf = None
            self._logits_cpu_ov = None
            self._empty_kv_cpu = {}
            self._prompt_arr_cache = {}
            self._ort = None
            self._shrink_run_opts = None
            self._call_count = 0
            self._shrink_next = False
            self.active_provider = ""

    @staticmethod
    def _repetition_loop_trim_len(
        generated: list[int],
        min_repeats: int = 4,
        max_period: int = 8,
    ) -> int:
        """Return total token count of a trailing >=4x decode loop (period 1..8), or 0 if clean."""
        n = len(generated)
        for period in range(1, max_period + 1):
            need = period * min_repeats
            if n < need:
                continue
            unit = generated[n - period :]
            if all(generated[n - (k + 1) * period : n - k * period] == unit for k in range(1, min_repeats)):
                return need
        return 0

    @classmethod
    def _has_repetition_loop(
        cls,
        generated: list[int],
        min_repeats: int = 4,
        max_period: int = 8,
    ) -> bool:
        """Detect degenerate greedy decode loops (e.g. AAAA or multi-token phrase loops)."""
        return cls._repetition_loop_trim_len(generated, min_repeats=min_repeats, max_period=max_period) > 0

    def _resolve_prompt_array(self, language: str | None = None) -> np.ndarray:
        assert self._tok is not None
        key = (language if language is not None else (self.language or "en")).strip().lower()
        cached = self._prompt_arr_cache.get(key)
        if cached is not None:
            return cached
        pids = self._resolve_prompt_ids(language)
        arr = np.ascontiguousarray(np.array([pids], dtype=np.int64))
        if len(self._prompt_arr_cache) < 32:
            self._prompt_arr_cache[key] = arr
        return arr

    def _resolve_prompt_ids(self, language: str | None = None) -> list[int]:
        assert self._tok is not None
        if language is None:
            return self._prompt_ids
        lang_norm = language.strip().lower()
        if lang_norm == (self.language or "").strip().lower():
            return self._prompt_ids
        return self._tok.build_prompt_ids(language=lang_norm, mode=self.transcript_mode, pnc=True)

    def _recognize_chunk_cpu(
        self,
        feats: np.ndarray,
        max_new_tokens: int,
        prompt_ids: list[int] | None = None,
        deadline: float | None = None,
    ) -> str:
        assert self._enc is not None and self._dec is not None and self._tok is not None
        enc_hidden = self._enc.run([self._enc_out_name], {"input_features": feats})[0]
        if deadline is not None and time.perf_counter() > deadline:
            raise TimeoutError("Cohere CPU encode exceeded refine_timeout_s")
        if enc_hidden.dtype != self._dec_enc_dtype:
            enc_hidden = enc_hidden.astype(self._dec_enc_dtype, copy=False)

        dec_out_names = ["logits", *[spec[1] for spec in self._kv_specs]]
        if self._empty_kv_cpu and len(self._empty_kv_cpu) == len(self._kv_specs):
            kv_state: dict[str, np.ndarray] = dict(self._empty_kv_cpu)
        else:
            kv_state = {
                in_name: np.zeros((1, heads, 0, hdim), dtype=dt)
                for in_name, _out_name, heads, hdim, dt in self._kv_specs
            }

        generated: list[int] = []
        pids = prompt_ids if prompt_ids is not None else self._prompt_ids
        input_ids = np.array([pids], dtype=np.int64)
        eos_id = self._tok.eos_id
        nospeech_id = self._tok.nospeech_id
        step_buf = np.empty((1, 1), dtype=np.int64)

        for step in range(max_new_tokens):
            if deadline is not None and (step & 3) == 0 and time.perf_counter() > deadline:
                raise TimeoutError("Cohere CPU decode exceeded refine_timeout_s")
            feeds: dict[str, Any] = {
                "input_ids": input_ids,
                "encoder_hidden_states": enc_hidden,
            }
            feeds.update(kv_state)
            outputs = self._dec.run(dec_out_names, feeds)
            logits = outputs[0]
            next_id = int(np.argmax(logits[0, -1]))
            if next_id == eos_id or next_id == nospeech_id:
                break
            generated.append(next_id)
            loop_trim = self._repetition_loop_trim_len(generated)
            if loop_trim > 0:
                keep_n = len(generated) - loop_trim
                logger.warning(
                    "Aborted Cohere CPU decode repetition loop (%d tokens, salvaged=%d)",
                    len(generated),
                    max(0, keep_n),
                )
                return self._tok.decode(generated[:keep_n]) if keep_n >= 4 else ""
            for idx, (in_name, _out_name, _h, _d, _dt) in enumerate(self._kv_specs, start=1):
                kv_state[in_name] = outputs[idx]
            step_buf[0, 0] = next_id
            input_ids = step_buf

        return self._tok.decode(generated)

    def _recognize_chunk_cuda_iobinding(
        self,
        feats: np.ndarray,
        max_new_tokens: int,
        prompt_ids: list[int] | None = None,
        prompt_arr: np.ndarray | None = None,
        deadline: float | None = None,
    ) -> str:
        """Keep encoder_hidden_states and KV caches GPU-resident across all decode tokens.

        Uses dedicated prefill + ping-pong decode IOBindings so no IOBinding's outputs
        are ever overwritten or cleared while still bound as inputs to an active step.
        """
        assert self._enc is not None and self._dec is not None and self._tok is not None and self._ort is not None
        ort = self._ort

        dec_specs = self._dec_kv_specs
        enc_specs = self._enc_kv_specs
        n_dec = len(dec_specs)
        eos_id = self._tok.eos_id
        nospeech_id = self._tok.nospeech_id
        generated: list[int] = []

        self._call_count += 1
        do_shrink = (
            self._shrink_run_opts is not None
            and (self._shrink_next or (self._call_count % 8) == 0)
        )
        self._shrink_next = False
        enc_run_opts = self._shrink_run_opts if do_shrink else None
        enc_io = None
        io_prefill = None
        io_ping = None
        io_pong = None
        try:
            # 1. Run encoder once and keep hidden states resident on CUDA
            feats_c = np.ascontiguousarray(feats)
            if self._enc_out_dtype == self._dec_enc_dtype:
                enc_io = self._enc.io_binding()
                enc_io.bind_cpu_input("input_features", feats_c)
                enc_io.bind_output(self._enc_out_name, "cuda", 0)
                if enc_run_opts is not None:
                    self._enc.run_with_iobinding(enc_io, run_options=enc_run_opts)
                else:
                    self._enc.run_with_iobinding(enc_io)
                enc_hidden_ov = enc_io.get_outputs()[0]
            else:
                enc_hidden = self._enc.run(
                    [self._enc_out_name], {"input_features": feats_c}, run_options=enc_run_opts
                )[0]
                enc_hidden = np.ascontiguousarray(enc_hidden.astype(self._dec_enc_dtype, copy=False))
                enc_hidden_ov = ort.OrtValue.ortvalue_from_numpy(enc_hidden, "cuda", 0)

            if deadline is not None and time.perf_counter() > deadline:
                raise TimeoutError("Cohere CUDA encode exceeded refine_timeout_s")

            # 2. Step 0 (prefill): compute initial logits + decoder KV + constant encoder KV on CUDA
            io_prefill = self._dec.io_binding()
            if prompt_arr is None:
                pids = prompt_ids if prompt_ids is not None else self._prompt_ids
                prompt_arr = np.ascontiguousarray(np.array([pids], dtype=np.int64))
            io_prefill.bind_cpu_input("input_ids", prompt_arr)
            io_prefill.bind_ortvalue_input("encoder_hidden_states", enc_hidden_ov)

            expected_kv_len = n_dec + len(enc_specs)
            if len(self._empty_kv_ovs) == expected_kv_len:
                for in_name, ov_z in self._empty_kv_ovs:
                    io_prefill.bind_ortvalue_input(in_name, ov_z)
            else:
                for in_name, _out_name, heads, hdim, dt in (*dec_specs, *enc_specs):
                    ov_z = ort.OrtValue.ortvalue_from_numpy(np.zeros((1, heads, 0, hdim), dtype=dt), "cuda", 0)
                    io_prefill.bind_ortvalue_input(in_name, ov_z)

            logits_ov = self._logits_cpu_ov
            logits_buf = self._logits_cpu_buf
            io_prefill.bind_output("logits", "cpu")
            for _in_name, out_name, _h, _d, _dt in (*dec_specs, *enc_specs):
                io_prefill.bind_output(out_name, "cuda", 0)

            if enc_run_opts is not None:
                self._dec.run_with_iobinding(io_prefill, run_options=enc_run_opts)
            else:
                self._dec.run_with_iobinding(io_prefill)
            prefill_outs = io_prefill.get_outputs()
            logits = prefill_outs[0].numpy()
            next_id = int(np.argmax(logits[0, -1]))
            if next_id == eos_id or next_id == nospeech_id:
                return ""
            generated.append(next_id)

            dec_kv_ovs = list(prefill_outs[1 : 1 + n_dec])
            enc_kv_ovs = list(prefill_outs[1 + n_dec :])

            # 3. Prepare ping-pong decode IOBindings with static encoder_hidden_states & encoder KV
            io_ping = self._dec.io_binding()
            io_pong = self._dec.io_binding()
            for io_b in (io_ping, io_pong):
                io_b.bind_ortvalue_input("encoder_hidden_states", enc_hidden_ov)
                for k, (in_name, _out_name, _h, _d, _dt) in enumerate(enc_specs):
                    io_b.bind_ortvalue_input(in_name, enc_kv_ovs[k])

            # 4. Decode steps 1..N: ping-pong GPU decoder KV caches with pre-allocated host logits OrtValue
            token_bufs = self._token_bufs
            dec_in_names = tuple(spec[0] for spec in dec_specs)
            dec_out_names = self._dec_out_names or tuple(spec[1] for spec in dec_specs)
            for step in range(max_new_tokens - 1):
                if deadline is not None and (step & 3) == 0 and time.perf_counter() > deadline:
                    raise TimeoutError("Cohere CUDA decode exceeded refine_timeout_s")
                slot = step & 1
                io_cur = io_ping if slot == 0 else io_pong
                tok_buf = token_bufs[slot]
                tok_buf[0, 0] = next_id
                io_cur.bind_cpu_input("input_ids", tok_buf)
                for k, in_name in enumerate(dec_in_names):
                    io_cur.bind_ortvalue_input(in_name, dec_kv_ovs[k])

                # Reset dynamic KV output allocation on io_cur (dec_kv_ovs live in the other slot)
                io_cur.clear_binding_outputs()
                if logits_ov is not None and logits_buf is not None:
                    io_cur.bind_ortvalue_output("logits", logits_ov)
                else:
                    io_cur.bind_output("logits", "cpu")
                for out_name in dec_out_names:
                    io_cur.bind_output(out_name, "cuda", 0)

                self._dec.run_with_iobinding(io_cur)
                step_outs = io_cur.get_outputs()
                if logits_ov is not None and logits_buf is not None:
                    next_id = int(np.argmax(logits_buf[0, 0]))
                else:
                    logits = step_outs[0].numpy()
                    next_id = int(np.argmax(logits[0, -1]))
                if next_id == eos_id or next_id == nospeech_id:
                    break
                generated.append(next_id)
                loop_trim = self._repetition_loop_trim_len(generated)
                if loop_trim > 0:
                    keep_n = len(generated) - loop_trim
                    logger.warning(
                        "Aborted Cohere CUDA decode repetition loop (%d tokens, salvaged=%d)",
                        len(generated),
                        max(0, keep_n),
                    )
                    return self._tok.decode(generated[:keep_n]) if keep_n >= 4 else ""
                dec_kv_ovs = list(step_outs[1:])
        finally:
            for io_b in (io_pong, io_ping, io_prefill, enc_io):
                if io_b is not None:
                    io_b.clear_binding_inputs()
                    io_b.clear_binding_outputs()
            # Schedule immediate CUDA arena shrinkage on the next call after any long utterance
            # so peak encoder + decoder KV allocations are reclaimed as soon as they are freed.
            if self._shrink_run_opts is not None and (len(generated) >= 36 or feats.shape[1] >= 600):
                self._shrink_next = True

        return self._tok.decode(generated)

    def _recognize_chunk_cpu_beam(
        self,
        feats: np.ndarray,
        max_new_tokens: int,
        beam_size: int = 3,
        prompt_ids: list[int] | None = None,
        deadline: float | None = None,
        cancel_evt: threading.Event | None = None,
        yield_check: Any = None,
    ) -> str:
        """Single-encode, sequential B=1 KV-cached beam search on CPU (for fixed-batch Cohere ONNX)."""
        assert self._enc is not None and self._dec is not None and self._tok is not None
        k_beams = max(2, min(4, int(beam_size)))
        if cancel_evt is not None and cancel_evt.is_set():
            raise InterruptedError("Cohere CPU beam decode cancelled")
        if yield_check is not None and yield_check():
            raise InterruptedError("Cohere CPU beam decode yielded to Pass 2")

        enc_hidden = self._enc.run([self._enc_out_name], {"input_features": feats})[0]
        if deadline is not None and time.perf_counter() > deadline:
            raise TimeoutError("Cohere CPU beam encode exceeded timeout")
        if enc_hidden.dtype != self._dec_enc_dtype:
            enc_hidden = enc_hidden.astype(self._dec_enc_dtype, copy=False)

        dec_out_names = ["logits", *[spec[1] for spec in self._kv_specs]]
        if self._empty_kv_cpu and len(self._empty_kv_cpu) == len(self._kv_specs):
            kv_init: dict[str, np.ndarray] = dict(self._empty_kv_cpu)
        else:
            kv_init = {
                in_name: np.zeros((1, heads, 0, hdim), dtype=dt)
                for in_name, _out_name, heads, hdim, dt in self._kv_specs
            }

        pids = prompt_ids if prompt_ids is not None else self._prompt_ids
        eos_id = self._tok.eos_id
        nospeech_id = self._tok.nospeech_id
        feeds0: dict[str, Any] = {
            "input_ids": np.array([pids], dtype=np.int64),
            "encoder_hidden_states": enc_hidden,
        }
        feeds0.update(kv_init)
        outs0 = self._dec.run(dec_out_names, feeds0)
        lp0 = _log_softmax_1d(outs0[0][0, -1])
        top0 = _select_top_k_indices(lp0, k_beams + 2)
        if top0.size == 0 or int(top0[0]) in (eos_id, nospeech_id):
            return ""
        base_kv = {
            in_name: outs0[idx]
            for idx, (in_name, _out_name, _h, _d, _dt) in enumerate(self._kv_specs, start=1)
        }
        enc_kv_const = {in_name: base_kv[in_name] for in_name, *_ in self._enc_kv_specs}
        dec_kv_0 = {in_name: base_kv[in_name] for in_name, *_ in self._dec_kv_specs}
        dec_only_out_names = ["logits", *[spec[1] for spec in self._dec_kv_specs]]

        active: list[tuple[float, list[int], dict[str, np.ndarray]]] = []
        finished: list[tuple[float, list[int]]] = []
        salvaged: list[tuple[float, list[int]]] = []
        for tid_np in top0:
            tid = int(tid_np)
            if tid == nospeech_id:
                continue
            sc = float(lp0[tid])
            if tid == eos_id:
                continue
            active.append((sc, [tid], dec_kv_0))
            if len(active) >= k_beams:
                break
        if not active:
            return ""

        step_buf = np.empty((1, 1), dtype=np.int64)
        for step in range(max_new_tokens - 1):
            if cancel_evt is not None and cancel_evt.is_set():
                raise InterruptedError("Cohere CPU beam decode cancelled")
            if yield_check is not None and yield_check():
                raise InterruptedError("Cohere CPU beam decode yielded to Pass 2")
            if deadline is not None and time.perf_counter() > deadline:
                raise TimeoutError("Cohere CPU beam decode exceeded timeout")

            step_cands: list[tuple[float, bool, list[int], dict[str, np.ndarray] | None]] = []
            for b_score, b_toks, b_dec_kv in active:
                step_buf[0, 0] = b_toks[-1]
                feeds: dict[str, Any] = {
                    "input_ids": step_buf,
                    "encoder_hidden_states": enc_hidden,
                }
                feeds.update(enc_kv_const)
                feeds.update(b_dec_kv)
                outs = self._dec.run(dec_only_out_names, feeds)
                lp = _log_softmax_1d(outs[0][0, -1])
                new_dec_kv = {
                    in_name: outs[idx]
                    for idx, (in_name, _out_name, _h, _d, _dt) in enumerate(self._dec_kv_specs, start=1)
                }
                for tid_np in _select_top_k_indices(lp, k_beams + 2):
                    tid = int(tid_np)
                    new_sc = b_score + float(lp[tid])
                    if tid == eos_id or tid == nospeech_id:
                        step_cands.append((new_sc, True, b_toks, None))
                        continue
                    nxt_toks = b_toks + [tid]
                    trim = self._repetition_loop_trim_len(nxt_toks)
                    if trim > 0:
                        keep_n = len(nxt_toks) - trim
                        if keep_n >= 4:
                            salvaged.append((new_sc, nxt_toks[:keep_n]))
                        continue
                    step_cands.append((new_sc, False, nxt_toks, new_dec_kv))
            if not step_cands:
                active = []
                break
            step_cands.sort(key=lambda item: _beam_length_norm(item[0], len(item[2])), reverse=True)
            next_active: list[tuple[float, list[int], dict[str, np.ndarray]]] = []
            for rank_i, (cand_sc, is_eos, cand_toks, cand_kv) in enumerate(step_cands):
                if is_eos:
                    if rank_i < k_beams:
                        finished.append((cand_sc, cand_toks))
                else:
                    if len(next_active) < k_beams and cand_kv is not None:
                        next_active.append((cand_sc, cand_toks, cand_kv))
                if len(next_active) >= k_beams and rank_i >= k_beams - 1:
                    break
            active = next_active
            if not active:
                break
            if len(finished) >= k_beams:
                finished.sort(key=lambda item: _beam_length_norm(item[0], len(item[1])), reverse=True)
                worst_fin = _beam_length_norm(finished[k_beams - 1][0], len(finished[k_beams - 1][1]))
                best_act_ub = _beam_length_norm(active[0][0], max_new_tokens)
                if worst_fin >= best_act_ub:
                    break

        pool = list(finished) + [(s, t) for s, t, _ in active]
        if not pool:
            pool = salvaged
        if not pool:
            return ""
        best_toks = max(pool, key=lambda item: _beam_length_norm(item[0], len(item[1])))[1]
        return self._tok.decode(best_toks)

    def _recognize_chunk_cuda_beam(
        self,
        feats: np.ndarray,
        max_new_tokens: int,
        beam_size: int = 3,
        prompt_ids: list[int] | None = None,
        prompt_arr: np.ndarray | None = None,
        deadline: float | None = None,
        cancel_evt: threading.Event | None = None,
        yield_check: Any = None,
    ) -> str:
        """Single-encode, GPU-resident sequential B=1 KV-cached beam search on CUDA."""
        assert self._enc is not None and self._dec is not None and self._tok is not None and self._ort is not None
        ort = self._ort
        k_beams = max(2, min(4, int(beam_size)))
        dec_specs = self._dec_kv_specs
        enc_specs = self._enc_kv_specs
        n_dec = len(dec_specs)
        eos_id = self._tok.eos_id
        nospeech_id = self._tok.nospeech_id
        dec_in_names = tuple(spec[0] for spec in dec_specs)
        dec_out_names = self._dec_out_names or tuple(spec[1] for spec in dec_specs)
        logits_ov = self._logits_cpu_ov
        logits_buf = self._logits_cpu_buf

        if cancel_evt is not None and cancel_evt.is_set():
            raise InterruptedError("Cohere CUDA beam decode cancelled")
        if yield_check is not None and yield_check():
            raise InterruptedError("Cohere CUDA beam decode yielded to Pass 2")

        self._call_count += 1
        do_shrink = (
            self._shrink_run_opts is not None
            and (self._shrink_next or (self._call_count % 8) == 0)
        )
        self._shrink_next = False
        enc_run_opts = self._shrink_run_opts if do_shrink else None
        enc_io = None
        io_prefill = None
        live_step_ios: set[Any] = set()
        try:
            feats_c = np.ascontiguousarray(feats)
            if self._enc_out_dtype == self._dec_enc_dtype:
                enc_io = self._enc.io_binding()
                enc_io.bind_cpu_input("input_features", feats_c)
                enc_io.bind_output(self._enc_out_name, "cuda", 0)
                if enc_run_opts is not None:
                    self._enc.run_with_iobinding(enc_io, run_options=enc_run_opts)
                else:
                    self._enc.run_with_iobinding(enc_io)
                enc_hidden_ov = enc_io.get_outputs()[0]
            else:
                enc_hidden = self._enc.run(
                    [self._enc_out_name], {"input_features": feats_c}, run_options=enc_run_opts
                )[0]
                enc_hidden = np.ascontiguousarray(enc_hidden.astype(self._dec_enc_dtype, copy=False))
                enc_hidden_ov = ort.OrtValue.ortvalue_from_numpy(enc_hidden, "cuda", 0)

            if cancel_evt is not None and cancel_evt.is_set():
                raise InterruptedError("Cohere CUDA beam decode cancelled")
            if yield_check is not None and yield_check():
                raise InterruptedError("Cohere CUDA beam decode yielded to Pass 2")
            if deadline is not None and time.perf_counter() > deadline:
                raise TimeoutError("Cohere CUDA beam encode exceeded timeout")

            # Step 0 prefill once (shared encoder KV + initial prompt decoder KV)
            io_prefill = self._dec.io_binding()
            if prompt_arr is None:
                pids = prompt_ids if prompt_ids is not None else self._prompt_ids
                prompt_arr = np.ascontiguousarray(np.array([pids], dtype=np.int64))
            io_prefill.bind_cpu_input("input_ids", prompt_arr)
            io_prefill.bind_ortvalue_input("encoder_hidden_states", enc_hidden_ov)
            expected_kv_len = n_dec + len(enc_specs)
            if len(self._empty_kv_ovs) == expected_kv_len:
                for in_name, ov_z in self._empty_kv_ovs:
                    io_prefill.bind_ortvalue_input(in_name, ov_z)
            else:
                for in_name, _out_name, heads, hdim, dt in (*dec_specs, *enc_specs):
                    ov_z = ort.OrtValue.ortvalue_from_numpy(np.zeros((1, heads, 0, hdim), dtype=dt), "cuda", 0)
                    io_prefill.bind_ortvalue_input(in_name, ov_z)
            io_prefill.bind_output("logits", "cpu")
            for _in_name, out_name, _h, _d, _dt in (*dec_specs, *enc_specs):
                io_prefill.bind_output(out_name, "cuda", 0)
            if enc_run_opts is not None:
                self._dec.run_with_iobinding(io_prefill, run_options=enc_run_opts)
            else:
                self._dec.run_with_iobinding(io_prefill)
            prefill_outs = io_prefill.get_outputs()
            lp0 = _log_softmax_1d(prefill_outs[0].numpy()[0, -1])
            top0 = _select_top_k_indices(lp0, k_beams + 2)
            if top0.size == 0 or int(top0[0]) in (eos_id, nospeech_id):
                return ""

            dec_kv_0 = list(prefill_outs[1 : 1 + n_dec])
            enc_kv_ovs = list(prefill_outs[1 + n_dec :])

            # Active beam tuple: (cum_log_prob, token_ids, dec_kv_ovs, owner_io_or_none)
            active: list[tuple[float, list[int], list[Any], Any]] = []
            finished: list[tuple[float, list[int]]] = []
            salvaged: list[tuple[float, list[int]]] = []
            for tid_np in top0:
                tid = int(tid_np)
                if tid in (eos_id, nospeech_id):
                    continue
                active.append((float(lp0[tid]), [tid], dec_kv_0, None))
                if len(active) >= k_beams:
                    break
            if not active:
                return ""

            for step in range(max_new_tokens - 1):
                if cancel_evt is not None and cancel_evt.is_set():
                    raise InterruptedError("Cohere CUDA beam decode cancelled")
                if yield_check is not None and yield_check():
                    raise InterruptedError("Cohere CUDA beam decode yielded to Pass 2")
                if deadline is not None and time.perf_counter() > deadline:
                    raise TimeoutError("Cohere CUDA beam decode exceeded timeout")

                step_cands: list[tuple[float, bool, list[int], list[Any] | None, Any]] = []
                step_created_ios: list[Any] = []
                for b_score, b_toks, b_dec_kv, _b_owner in active:
                    io_step = self._dec.io_binding()
                    live_step_ios.add(io_step)
                    step_created_ios.append(io_step)
                    tok_arr = np.array([[b_toks[-1]]], dtype=np.int64)
                    io_step.bind_cpu_input("input_ids", tok_arr)
                    io_step.bind_ortvalue_input("encoder_hidden_states", enc_hidden_ov)
                    for k_enc, (in_name, *_rest) in enumerate(enc_specs):
                        io_step.bind_ortvalue_input(in_name, enc_kv_ovs[k_enc])
                    for k_dec, in_name in enumerate(dec_in_names):
                        io_step.bind_ortvalue_input(in_name, b_dec_kv[k_dec])
                    if logits_ov is not None and logits_buf is not None:
                        io_step.bind_ortvalue_output("logits", logits_ov)
                    else:
                        io_step.bind_output("logits", "cpu")
                    for out_name in dec_out_names:
                        io_step.bind_output(out_name, "cuda", 0)

                    self._dec.run_with_iobinding(io_step)
                    step_outs = io_step.get_outputs()
                    io_step.clear_binding_inputs()
                    if logits_ov is not None and logits_buf is not None:
                        lp = _log_softmax_1d(logits_buf[0, 0])
                    else:
                        lp = _log_softmax_1d(step_outs[0].numpy()[0, -1])
                    step_kv = list(step_outs[1:])

                    for tid_np in _select_top_k_indices(lp, k_beams + 2):
                        tid = int(tid_np)
                        new_sc = b_score + float(lp[tid])
                        if tid == eos_id or tid == nospeech_id:
                            step_cands.append((new_sc, True, b_toks, None, None))
                            continue
                        nxt_toks = b_toks + [tid]
                        trim = self._repetition_loop_trim_len(nxt_toks)
                        if trim > 0:
                            keep_n = len(nxt_toks) - trim
                            if keep_n >= 4:
                                salvaged.append((new_sc, nxt_toks[:keep_n]))
                            continue
                        step_cands.append((new_sc, False, nxt_toks, step_kv, io_step))

                prev_owners = {b[3] for b in active if b[3] is not None}
                next_active: list[tuple[float, list[int], list[Any], Any]] = []
                if step_cands:
                    step_cands.sort(key=lambda item: _beam_length_norm(item[0], len(item[2])), reverse=True)
                    for rank_i, (cand_sc, is_eos, cand_toks, cand_kv, cand_io) in enumerate(step_cands):
                        if is_eos:
                            if rank_i < k_beams:
                                finished.append((cand_sc, cand_toks))
                        else:
                            if len(next_active) < k_beams and cand_kv is not None:
                                next_active.append((cand_sc, cand_toks, cand_kv, cand_io))
                        if len(next_active) >= k_beams and rank_i >= k_beams - 1:
                            break
                kept_owners = {b[3] for b in next_active if b[3] is not None}
                for dead_io in (prev_owners | set(step_created_ios)) - kept_owners:
                    try:
                        dead_io.clear_binding_inputs()
                        dead_io.clear_binding_outputs()
                    except Exception:
                        pass
                    live_step_ios.discard(dead_io)
                active = next_active
                if not active:
                    break
                if len(finished) >= k_beams:
                    finished.sort(key=lambda item: _beam_length_norm(item[0], len(item[1])), reverse=True)
                    worst_fin = _beam_length_norm(finished[k_beams - 1][0], len(finished[k_beams - 1][1]))
                    best_act_ub = _beam_length_norm(active[0][0], max_new_tokens)
                    if worst_fin >= best_act_ub:
                        break

            pool = list(finished) + [(s, t) for s, t, _, _ in active]
            if not pool:
                pool = salvaged
            if not pool:
                return ""
            best_toks = max(pool, key=lambda item: _beam_length_norm(item[0], len(item[1])))[1]
            return self._tok.decode(best_toks)
        finally:
            for io_b in list(live_step_ios):
                try:
                    io_b.clear_binding_inputs()
                    io_b.clear_binding_outputs()
                except Exception:
                    pass
            live_step_ios.clear()
            for io_b in (io_prefill, enc_io):
                if io_b is not None:
                    try:
                        io_b.clear_binding_inputs()
                        io_b.clear_binding_outputs()
                    except Exception:
                        pass
            # Always schedule CUDA BFC arena shrinkage after multi-beam decode (even on early yield)
            if self._shrink_run_opts is not None:
                self._shrink_next = True

    def _recognize_chunk(
        self,
        pcm_16k: np.ndarray,
        prompt_ids: list[int] | None = None,
        prompt_arr: np.ndarray | None = None,
        deadline: float | None = None,
        beam_size: int = 1,
        cancel_evt: threading.Event | None = None,
        yield_check: Any = None,
    ) -> str:
        assert self._enc is not None and self._dec is not None and self._tok is not None
        feats = extract_cohere_features(pcm_16k)
        if feats.shape[1] == 0:
            return ""

        dur_s = pcm_16k.size / float(SAMPLE_RATE)
        max_new_tokens = min(384, max(28, int(dur_s * 9.5) + 20))
        b_sz = max(1, min(4, int(beam_size)))

        if b_sz >= 2:
            if self.active_provider == "CUDAExecutionProvider" and self._ort is not None:
                return self._recognize_chunk_cuda_beam(
                    feats,
                    max_new_tokens,
                    beam_size=b_sz,
                    prompt_ids=prompt_ids,
                    prompt_arr=prompt_arr,
                    deadline=deadline,
                    cancel_evt=cancel_evt,
                    yield_check=yield_check,
                )
            return self._recognize_chunk_cpu_beam(
                feats,
                max_new_tokens,
                beam_size=b_sz,
                prompt_ids=prompt_ids,
                deadline=deadline,
                cancel_evt=cancel_evt,
                yield_check=yield_check,
            )

        if self.active_provider == "CUDAExecutionProvider" and self._ort is not None:
            return self._recognize_chunk_cuda_iobinding(
                feats,
                max_new_tokens,
                prompt_ids=prompt_ids,
                prompt_arr=prompt_arr,
                deadline=deadline,
            )
        return self._recognize_chunk_cpu(feats, max_new_tokens, prompt_ids=prompt_ids, deadline=deadline)

    def recognize(
        self,
        pcm_16k: np.ndarray,
        sample_rate: int = SAMPLE_RATE,
        *,
        language: str | None = None,
        deadline: float | None = None,
        beam_size: int = 1,
        cancel_evt: threading.Event | None = None,
        yield_check: Any = None,
    ) -> str:
        audio = pcm_16k.astype(np.float32, copy=False).reshape(-1)
        if audio.size == 0:
            return ""
        if self._enc is None and not self._unloaded:
            self.load()
        chunks = _split_long_audio(audio)
        with self._infer_lock:
            if self._enc is None or self._dec is None or self._tok is None:
                return ""
            pids = self._resolve_prompt_ids(language)
            parr = self._resolve_prompt_array(language)
            parts: list[str] = []
            for ch in chunks:
                if cancel_evt is not None and cancel_evt.is_set():
                    raise InterruptedError("Cohere decode cancelled")
                if yield_check is not None and yield_check():
                    raise InterruptedError("Cohere decode yielded to Pass 2")
                if deadline is not None and time.perf_counter() > deadline:
                    raise TimeoutError("Cohere chunk loop exceeded refine_timeout_s")
                txt = self._recognize_chunk(
                    ch,
                    prompt_ids=pids,
                    prompt_arr=parr,
                    deadline=deadline,
                    beam_size=beam_size,
                    cancel_evt=cancel_evt,
                    yield_check=yield_check,
                ).strip()
                if txt:
                    parts.append(txt)
            return _join_chunk_transcripts(parts)
