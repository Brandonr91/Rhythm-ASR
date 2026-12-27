"""CPU ONNX runner for pyannote-segmentation-3.0 overlap masking and turn slicing."""

from __future__ import annotations

import logging
from pathlib import Path
import numpy as np

from rhythm_asr.speaker.audio_features import DEFAULT_SEG_MODEL, SAMPLE_RATE

logger = logging.getLogger("parakeet_speaker")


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
