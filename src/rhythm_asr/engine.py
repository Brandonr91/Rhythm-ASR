"""Buffered-streaming NVIDIA Parakeet-unified 0.6B engine on onnxruntime-gpu.

Architecture:
  - encoder.onnx runs on CUDAExecutionProvider with configurable step latency:
      min_chunks=1 (80 ms Ultra-Fast) | 2 (160 ms Fast) | 3 (240 ms Balanced)
    and aligned right-context lookahead:
      right_frames=8 (80 ms Fast) | 16 (160 ms Standard)
    over a 5.6 s left context window.
  - decoder.onnx and joiner.onnx run on CPUExecutionProvider (avoids GPU sync overhead).
  - Optional smooth RMS AudioLeveler (AGC) lifts quiet X Spaces / YouTube speakers
    without clipping loud voices.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

import numpy as np
import soxr

from rhythm_asr.cuda_env import configure_cuda_dlls, cuda_ort_providers, make_cuda_shrink_run_options

SAMPLE_RATE = 16000
HOP = 160              # 10 ms per feature frame
SUB = 8                # 8 feature frames = 80 ms per encoder frame
LEFT_FRAMES = 560      # 5.6 s left context (matches export metadata)
RIGHT_FRAMES = 8       # default: 80 ms lookahead (must be 8 or 16 for 8x subsampling alignment)
MIN_CHUNKS = 2         # default: 2 encoder frames = 160 ms per GPU step
MAX_CHUNKS = 8         # catch-up cap if audio queues up
MAX_SYMBOLS = 10       # max emitted tokens per encoder frame
FLUSH_S = 0.5          # trailing silence to emit final words
PHRASE_GAP_S = 0.8     # pause length that starts a new printed line


class AudioLeveler:
    """Smooth RMS automatic gain control (AGC) with soft tanh peak protection."""

    def __init__(self, target_rms: float = 0.08, min_gain: float = 0.5, max_gain: float = 6.0) -> None:
        self.target_rms = target_rms
        self.min_gain = min_gain
        self.max_gain = max_gain
        self.gain = 1.0

    def reset(self) -> None:
        self.gain = 1.0

    def process(self, audio: np.ndarray) -> np.ndarray:
        if audio.size == 0:
            return audio
        flat = audio if audio.ndim == 1 else audio.reshape(-1)
        rms = math.sqrt(float(np.dot(flat, flat)) / float(flat.size))
        if rms > 0.005:
            desired = max(self.min_gain, min(self.max_gain, self.target_rms / rms))
            alpha = 0.25 if desired < self.gain else 0.08  # fast attack, smooth release
            self.gain = (1.0 - alpha) * self.gain + alpha * desired
        scaled = audio * self.gain
        peak = max(-float(audio.min()), float(audio.max())) * self.gain
        if peak > 0.95:
            scaled = np.tanh(scaled).astype(np.float32, copy=False)
        return scaled.astype(np.float32, copy=False)


@dataclass
class StepResult:
    committed: list[str]
    pending: str
    new_phrase: bool


class ParakeetUnifiedEngine:
    @staticmethod
    def _normalize_right_frames(val: int) -> int:
        """Snap lookahead to valid 8x-subsampling-aligned non-zero sizes (8=80ms or 16=160ms)."""
        return 8 if int(val) < 12 else 16

    def __init__(
        self,
        model_dir: Path,
        provider: str = "cuda",
        left_frames: int = LEFT_FRAMES,
        right_frames: int = RIGHT_FRAMES,
        min_chunks: int = MIN_CHUNKS,
        use_agc: bool = True,
    ):
        self.model_dir = Path(model_dir)
        self.requested_provider = provider
        self.active_provider = ""
        self.left = left_frames - (left_frames % SUB)
        self.right_frames = self._normalize_right_frames(right_frames)
        self.min_chunks = max(1, min(3, int(min_chunks)))
        self.use_agc = bool(use_agc)
        self.leveler = AudioLeveler()
        self._loaded = False
        self._tok_arr = np.zeros((1, 1), dtype=np.int32)
        self._len1_arr = np.array([1], dtype=np.int32)
        self._enc_len_arr = np.zeros((1,), dtype=np.int64)
        self._enc_in_flat = np.zeros(128 * (self.left + MAX_CHUNKS * SUB + 16), dtype=np.float32)
        self.enc_out: list[str] = ["outputs"]
        self.dec_out_names: list[str] = []
        self.joi_in: list[str] = ["encoder_outputs", "decoder_outputs"]
        self.joi_out: list[str] = ["outputs"]
        self._pre_buf = np.zeros(8192, dtype=np.float32)
        self._pre_start = 0
        self._pre_end = 256
        self._feat_buf = np.zeros((2048, 128), dtype=np.float32)
        self._feat_start = 0
        self._feat_end = 0

    @property
    def feats(self) -> np.ndarray:
        return self._feat_buf[self._feat_start : self._feat_end]

    def configure(
        self,
        min_chunks: int | None = None,
        right_frames: int | None = None,
        use_agc: bool | None = None,
    ) -> None:
        if min_chunks is not None:
            self.min_chunks = max(1, min(3, int(min_chunks)))
        if right_frames is not None:
            self.right_frames = self._normalize_right_frames(right_frames)
        if use_agc is not None:
            self.use_agc = bool(use_agc)

    def load(self) -> float:
        configure_cuda_dlls()
        import onnxruntime as ort

        t0 = time.perf_counter()
        if self.requested_provider == "cuda":
            ort.preload_dlls()
            avail = ort.get_available_providers()
            if "CUDAExecutionProvider" not in avail:
                raise RuntimeError(f"CUDAExecutionProvider unavailable (found: {avail})")
        ort.set_default_logger_severity(3)

        def make_opts(threads: int) -> ort.SessionOptions:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = threads
            opts.inter_op_num_threads = 1
            opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
            opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
            return opts

        enc_providers = (
            cuda_ort_providers()
            if self.requested_provider == "cuda"
            else ["CPUExecutionProvider"]
        )
        self.enc = ort.InferenceSession(
            str(self.model_dir / "encoder.onnx"), make_opts(2), providers=enc_providers
        )
        self.active_provider = self.enc.get_providers()[0]
        if self.requested_provider == "cuda" and self.active_provider != "CUDAExecutionProvider":
            raise RuntimeError(f"Encoder failed to attach to CUDA (fell back to {self.active_provider})")

        self.dec = ort.InferenceSession(
            str(self.model_dir / "decoder.onnx"), make_opts(1), providers=["CPUExecutionProvider"]
        )
        self.joi = ort.InferenceSession(
            str(self.model_dir / "joiner.onnx"), make_opts(1), providers=["CPUExecutionProvider"]
        )
        self.enc_out = [o.name for o in self.enc.get_outputs()]
        self.dec_in = [i.name for i in self.dec.get_inputs()]
        self.dec_out_names = [o.name for o in self.dec.get_outputs()]
        self.joi_in = [i.name for i in self.joi.get_inputs()]
        self.joi_out = [o.name for o in self.joi.get_outputs()]

        self.tokens: dict[int, str] = {}
        for line in (self.model_dir / "tokens.txt").read_text(encoding="utf-8").splitlines():
            tok, idx = line.rsplit(" ", 1)
            self.tokens[int(idx)] = tok
        self.blank = len(self.tokens) - 1

        with files("onnx_asr.preprocessors").joinpath("data").joinpath("fbanks.npz").open("rb") as f:
            self.fbank = np.load(f)["nemo128"].astype(np.float32)  # (257, 128)
        self.window = np.pad(np.hanning(400), (56, 56)).astype(np.float32)

        self.reset()

        # Warm up CUDA kernels on the active step shape so first live caption is instant
        warm_len = self.left + self.min_chunks * SUB + self.right_frames
        warm = np.zeros((1, 128, warm_len), dtype=np.float32)
        self.enc.run(None, {"audio_signal": warm, "length": np.array([warm_len], dtype=np.int64)})
        # Warm full feed -> STFT -> encoder -> decoder -> joiner path to eliminate cold-start spike
        self.reset()
        warm_samples = max(
            int(SAMPLE_RATE * 0.25),
            (self.min_chunks * SUB + self.right_frames + 1) * HOP + 512,
        )
        self.feed(np.zeros(warm_samples, dtype=np.float32), SAMPLE_RATE, bypass_agc=True)
        # Reclaim transient post-warmup CUDA BFC arena blocks without affecting steady-state latency
        if self.active_provider == "CUDAExecutionProvider":
            shrink_ro = make_cuda_shrink_run_options(ort)
            if shrink_ro is not None:
                self.enc.run(
                    None,
                    {"audio_signal": warm, "length": np.array([warm_len], dtype=np.int64)},
                    run_options=shrink_ro,
                )
        self.reset()

        self._loaded = True
        return time.perf_counter() - t0

    def unload(self) -> None:
        """Explicitly release ONNX Runtime CUDA/CPU sessions to free VRAM immediately."""
        for attr in ("enc", "dec", "joi"):
            if hasattr(self, attr):
                setattr(self, attr, None)
        self.active_provider = ""
        self._loaded = False

    def reset(self) -> None:
        self.leveler.reset()
        self._pre_buf[:256].fill(0.0)
        self._pre_start = 0
        self._pre_end = 256
        self.pre_at = -256
        self.last_sample = 0.0
        self._feat_start = 0
        self._feat_end = 0
        self.feat_at = 0
        self.n_feats = 0
        self.center = 0
        self.s0 = np.zeros((2, 1, 640), dtype=np.float32)
        self.s1 = np.zeros((2, 1, 640), dtype=np.float32)
        self.dec_out, self.n0, self.n1 = self._decode_step(self.blank, self.s0, self.s1)
        self.word = ""
        self.last_token_t = 0.0
        self.has_words_in_phrase = False

    def feed(self, pcm: np.ndarray, sample_rate: int = SAMPLE_RATE, *, bypass_agc: bool = False) -> StepResult:
        if pcm.ndim > 1:
            pcm = pcm.mean(axis=1)
        audio = pcm.astype(np.float32, copy=False)
        if sample_rate != SAMPLE_RATE and audio.size > 0:
            audio = soxr.resample(audio, sample_rate, SAMPLE_RATE).astype(np.float32, copy=False)
        if self.use_agc and not bypass_agc and audio.size > 0:
            audio = self.leveler.process(audio)

        self._extract_features(audio)
        committed: list[str] = []
        new_phrase = False
        while True:
            rf = self.right_frames
            ready = self.n_feats - rf - self.center
            chunks = min(MAX_CHUNKS, ready // SUB)
            if chunks < self.min_chunks:
                break
            words, phrase_break = self._run_step(chunks, rf)
            committed.extend(words)
            new_phrase = new_phrase or phrase_break
        return StepResult(committed=committed, pending=self.word, new_phrase=new_phrase)

    def flush(self) -> StepResult:
        # Bypass AGC on trailing flush silence without mutating self.use_agc across threads
        res = self.feed(np.zeros(int(SAMPLE_RATE * FLUSH_S), dtype=np.float32), SAMPLE_RATE, bypass_agc=True)
        committed = list(res.committed)
        if self.word:
            committed.append(self.word)
            self.word = ""
        return StepResult(committed=committed, pending="", new_phrase=res.new_phrase)

    def _extract_features(self, audio: np.ndarray) -> None:
        n_in = audio.size
        if n_in:
            if self._pre_end + n_in > self._pre_buf.size:
                active = self._pre_end - self._pre_start
                needed = active + n_in
                if needed > self._pre_buf.size:
                    new_buf = np.empty(max(needed * 2, 8192), dtype=np.float32)
                    new_buf[:active] = self._pre_buf[self._pre_start : self._pre_end]
                    self._pre_buf = new_buf
                else:
                    self._pre_buf[:active] = self._pre_buf[self._pre_start : self._pre_end]
                self._pre_start = 0
                self._pre_end = active
            e = self._pre_end
            self._pre_buf[e] = audio[0] - 0.97 * self.last_sample
            if n_in > 1:
                self._pre_buf[e + 1 : e + n_in] = audio[1:] - 0.97 * audio[:-1]
            self.last_sample = float(audio[-1])
            self._pre_end = e + n_in

        pre_len = self._pre_end - self._pre_start
        end_sample = self.pre_at + pre_len
        n_ready = (end_sample - 256) // HOP + 1 - self.n_feats
        if n_ready <= 0:
            return

        first = self.n_feats * HOP - 256 - self.pre_at
        span_start = self._pre_start + first
        span = self._pre_buf[span_start : span_start + (n_ready - 1) * HOP + 512]
        frames = np.lib.stride_tricks.sliding_window_view(span, 512)[::HOP][:n_ready] * self.window
        fft_c = np.fft.rfft(frames, 512)
        spec = (fft_c.real * fft_c.real + fft_c.imag * fft_c.imag).astype(np.float32)
        mel = np.log(spec @ self.fbank + 2**-24).astype(np.float32)

        if self._feat_end + n_ready > self._feat_buf.shape[0]:
            active_f = self._feat_end - self._feat_start
            needed_f = active_f + n_ready
            if needed_f > self._feat_buf.shape[0]:
                new_f = np.empty((max(needed_f * 2, 2048), 128), dtype=np.float32)
                new_f[:active_f] = self._feat_buf[self._feat_start : self._feat_end]
                self._feat_buf = new_f
            else:
                self._feat_buf[:active_f] = self._feat_buf[self._feat_start : self._feat_end]
            self._feat_start = 0
            self._feat_end = active_f
        self._feat_buf[self._feat_end : self._feat_end + n_ready] = mel
        self._feat_end += n_ready
        self.n_feats += n_ready

        keep_from = self.n_feats * HOP - 256 - self.pre_at
        if keep_from > 0:
            self._pre_start += keep_from
            self.pre_at += keep_from

        drop = (self.center - self.left) - self.feat_at
        if drop > 0:
            self._feat_start += drop
            self.feat_at += drop

    def _run_step(self, chunks: int, right_frames: int | None = None) -> tuple[list[str], bool]:
        rf = self.right_frames if right_frames is None else right_frames
        c = self.center
        a = c - self.left
        b = c + chunks * SUB + rf
        f0 = self._feat_start + max(0, a - self.feat_at)
        f1 = self._feat_start + (b - self.feat_at)
        w = self._feat_buf[f0:f1]
        if a < 0:
            w = np.concatenate([np.zeros((-a, 128), dtype=np.float32), w])
        w = (w - w.mean(0, keepdims=True)) / (w.std(0, keepdims=True) + 1e-5)

        t_len = w.shape[0]
        need_elems = 128 * t_len
        if need_elems > self._enc_in_flat.size:
            self._enc_in_flat = np.zeros(max(need_elems, self._enc_in_flat.size * 2), dtype=np.float32)
        enc_in = self._enc_in_flat[:need_elems].reshape((1, 128, t_len))
        np.copyto(enc_in[0], w.T, casting="unsafe")
        self._enc_len_arr[0] = t_len
        enc = self.enc.run(
            self.enc_out,
            {
                "audio_signal": enc_in,
                "length": self._enc_len_arr,
            },
        )[0]

        first = self.left // SUB
        committed: list[str] = []
        new_phrase = False
        joi_in0, joi_in1 = self.joi_in[0], self.joi_in[1]
        joi_out = self.joi_out
        for f in range(first, first + chunks):
            et = np.ascontiguousarray(enc[:, :, f : f + 1])
            for _ in range(MAX_SYMBOLS):
                logits = self.joi.run(
                    joi_out, {joi_in0: et, joi_in1: self.dec_out}
                )[0]
                idx = int(np.argmax(logits.reshape(-1)[: self.blank + 1]))
                if idx == self.blank:
                    break
                self.s0, self.s1 = self.n0, self.n1
                self.dec_out, self.n0, self.n1 = self._decode_step(idx, self.s0, self.s1)
                t = (c + (f - first) * SUB) * HOP / SAMPLE_RATE
                words, broke = self._consume_token(self.tokens.get(idx, ""), t)
                committed.extend(words)
                new_phrase = new_phrase or broke
        self.center = c + chunks * SUB
        return committed, new_phrase

    def _decode_step(self, token: int, s0: np.ndarray, s1: np.ndarray):
        self._tok_arr[0, 0] = token
        out = self.dec.run(
            self.dec_out_names or None,
            {
                self.dec_in[0]: self._tok_arr,
                self.dec_in[1]: self._len1_arr,
                self.dec_in[2]: s0,
                self.dec_in[3]: s1,
            },
        )
        return out[0], out[2], out[3]

    def _consume_token(self, tok: str, t: float) -> tuple[list[str], bool]:
        if not tok or (tok.startswith("<") and tok.endswith(">")):
            return [], False
        text = tok[1:] if tok.startswith("\u2581") else tok
        if text and not any(ch.isalnum() for ch in text):
            if self.word:
                self.word += text
            return [], False

        new_phrase = False
        if t - self.last_token_t >= PHRASE_GAP_S and self.has_words_in_phrase:
            new_phrase = True
            self.has_words_in_phrase = False
        self.last_token_t = t

        committed: list[str] = []
        if tok.startswith("\u2581"):
            if self.word:
                committed.append(self.word)
            self.word = text
            self.has_words_in_phrase = True
        else:
            self.word += text
        return committed, new_phrase
