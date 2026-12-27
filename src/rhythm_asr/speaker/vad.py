"""Stateful streaming Silero VAD v5 ONNX wrapper on CPU."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from rhythm_asr.speaker.audio_features import DEFAULT_VAD_MODEL, SAMPLE_RATE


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
