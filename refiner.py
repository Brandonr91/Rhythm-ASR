"""Asynchronous 2nd-pass offline transcript & overlay refiner on RTX 5080 CUDA.

Supports:
  - Cohere Transcribe 2 (2B) ("cohere-2b"): Q4F16 (~1.54 GB, 4.97% WER, native Clean Mode)
  - Cohere Transcribe 2 Nano (450M) ("cohere-nano"): FP32 (~1.80 GB, 5.77% WER, Clean Mode) or Q4F16
  - Parakeet TDT 0.6B v2 ("tdt-v2"): English-only FP32 / INT8
  - Parakeet TDT 0.6B v3 ("tdt-v3"): Multilingual FP32 (~2.48 GB) or INT8
  - NVIDIA Canary-1B-v2 ("canary-1b"): 1.0B parameter FP32 offline model
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from pathlib import Path
from typing import Callable

import numpy as np

from cohere_refiner import CohereTranscribeOnnx
from cuda_env import configure_cuda_dlls, cuda_ort_providers

logger = logging.getLogger("parakeet_refiner")

REFINER_ROOT = Path(__file__).resolve().parent / "models" / "refiner"
DEFAULT_REFINER_DIR = REFINER_ROOT / "nemo-parakeet-tdt-0.6b-v3"
TDT_V2_REFINER_DIR = REFINER_ROOT / "nemo-parakeet-tdt-0.6b-v2"
CANARY_REFINER_DIR = REFINER_ROOT / "nemo-canary-1b-v2"
COHERE_2B_REFINER_DIR = REFINER_ROOT / "cohere-transcribe-2.0"
COHERE_NANO_REFINER_DIR = REFINER_ROOT / "cohere-transcribe-2.0-nano"


class TranscriptRefiner:
    """Runs offline Cohere 2B/Nano, Parakeet TDT v2/v3, or Canary-1B-v2 asynchronously."""

    def __init__(
        self,
        model_dir: Path = DEFAULT_REFINER_DIR,
        provider: str = "cuda",
        model_kind: str = "tdt-v3",
        precision: str = "fp32",
        on_refined: Callable[[int, str], None] | None = None,
    ) -> None:
        self.tdt_dir = Path(model_dir)
        self.tdt_v2_dir = TDT_V2_REFINER_DIR
        self.canary_dir = CANARY_REFINER_DIR
        self.cohere_2b_dir = COHERE_2B_REFINER_DIR
        self.cohere_nano_dir = COHERE_NANO_REFINER_DIR
        self.requested_provider = provider
        self.requested_model = model_kind
        self.requested_precision = precision
        self.on_refined = on_refined
        self._model: object | None = None
        self.active_provider = ""
        self.active_model = ""
        self.active_precision = ""
        self._q: queue.Queue = queue.Queue(maxsize=8)
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._gen: int = 0
        self._prewarm_pending: bool = False
        self.on_telemetry: Callable[[str, dict], None] | None = None

    def configure(
        self,
        provider: str | None = None,
        model_kind: str | None = None,
        precision: str | None = None,
    ) -> None:
        changed = False
        if provider is not None and provider != self.requested_provider:
            self.requested_provider = provider
            changed = True
        if model_kind is not None and model_kind != self.requested_model:
            self.requested_model = model_kind
            changed = True
        if precision is not None and precision != self.requested_precision:
            self.requested_precision = precision
            changed = True
        if changed:
            self.unload()

    def unload(self) -> None:
        """Stop worker thread, drain pending jobs, and release the ONNX refiner session."""
        with self._lock:
            self._gen += 1
            self._prewarm_pending = False
        self.stop()
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        prev = f"{self.active_model}/{self.active_precision}" if self.active_model else ""
        with self._lock:
            model = self._model
            self._model = None
            self.active_provider = ""
            self.active_model = ""
            self.active_precision = ""
        if model is not None and hasattr(model, "unload"):
            try:
                model.unload()  # type: ignore[union-attr]
            except Exception:
                pass
        if prev:
            logger.info("Unloaded 2nd-pass refiner (%s)", prev)

    def _has_cohere(self, model_dir: Path, precision: str) -> bool:
        return CohereTranscribeOnnx.resolve_onnx_paths(model_dir, precision) is not None

    def _has_canary_fp32(self) -> bool:
        return (
            (self.canary_dir / "vocab.txt").is_file()
            and (self.canary_dir / "encoder-model.onnx").is_file()
            and (self.canary_dir / "encoder-model.onnx.data").is_file()
            and (self.canary_dir / "decoder-model.onnx").is_file()
        )

    def _has_tdt_dir(self, d: Path, precision: str) -> bool:
        if not (d / "vocab.txt").is_file():
            return False
        if precision == "int8":
            return (d / "encoder-model.int8.onnx").is_file()
        if precision == "fp32":
            return (d / "encoder-model.onnx").is_file() and (d / "encoder-model.onnx.data").is_file()
        return False

    def _resolve_target(self) -> tuple[str, str, Path] | None:
        """Return (model_kind, precision, model_dir) for the best available target."""
        req_m = self.requested_model
        req_p = self.requested_precision

        if req_m == "cohere-2b":
            for p in (req_p, "q4f16", "q4", "fp32"):
                if self._has_cohere(self.cohere_2b_dir, p):
                    return ("cohere-2b", p, self.cohere_2b_dir)
        elif req_m == "cohere-nano":
            for p in (req_p, "fp32", "q4f16", "q4"):
                if self._has_cohere(self.cohere_nano_dir, p):
                    return ("cohere-nano", p, self.cohere_nano_dir)
        elif req_m == "tdt-v2":
            for p in (req_p, "fp32", "int8"):
                if p != "fp16" and self._has_tdt_dir(self.tdt_v2_dir, p):
                    return ("tdt-v2", p, self.tdt_v2_dir)
        elif req_m == "canary-1b" and self._has_canary_fp32():
            return ("canary-1b", "fp32", self.canary_dir)
        elif req_m == "tdt-v3":
            for p in (req_p, "fp32", "int8"):
                if self._has_tdt_dir(self.tdt_dir, p):
                    return ("tdt-v3", p, self.tdt_dir)

        # Fallback scan across installed refiner weights
        for kind, d, precs in (
            ("cohere-2b", self.cohere_2b_dir, ("q4f16", "q4", "fp32")),
            ("cohere-nano", self.cohere_nano_dir, ("fp32", "q4f16", "q4")),
            ("tdt-v2", self.tdt_v2_dir, ("fp32", "int8")),
            ("tdt-v3", self.tdt_dir, ("fp32", "int8")),
        ):
            for p in precs:
                if kind.startswith("cohere-"):
                    if self._has_cohere(d, p):
                        return (kind, p, d)
                elif self._has_tdt_dir(d, p):
                    return (kind, p, d)
        if self._has_canary_fp32():
            return ("canary-1b", "fp32", self.canary_dir)
        return None

    def is_available(self) -> bool:
        return self._resolve_target() is not None

    def load(self, expected_gen: int | None = None) -> float:
        with self._lock:
            if self._model is not None:
                return 0.0
            gen = self._gen if expected_gen is None else expected_gen
        target = self._resolve_target()
        if target is None:
            raise FileNotFoundError(
                f"2nd-pass refiner model missing under {REFINER_ROOT}. "
                "Run download_pro_models.py to download it."
            )
        kind, prec, target_dir = target
        t0 = time.perf_counter()

        if kind in ("cohere-2b", "cohere-nano"):
            runner = CohereTranscribeOnnx(
                model_dir=target_dir,
                precision=prec,
                provider=self.requested_provider,
                language="en",
                transcript_mode="clean",
            )
            runner.load()
            with self._lock:
                if self._stop_evt.is_set() or gen != self._gen:
                    stale = True
                else:
                    stale = False
            if stale:
                try:
                    runner.unload()
                except Exception:
                    pass
                logger.info("Discarded stale 2nd-pass refiner load (%s/%s)", kind, prec)
                return 0.0
            # Warm up GPU kernels on 1s dummy audio
            runner.recognize(np.zeros(16000, dtype=np.float32), sample_rate=16000)
            with self._lock:
                if self._stop_evt.is_set() or gen != self._gen:
                    stale = True
                else:
                    self._model = runner
                    self.active_provider = runner.active_provider
                    self.active_model = kind
                    self.active_precision = prec
                    stale = False
            if stale:
                try:
                    runner.unload()
                except Exception:
                    pass
                logger.info("Discarded stale 2nd-pass refiner after warmup (%s/%s)", kind, prec)
                return 0.0
            dt = time.perf_counter() - t0
            logger.info("Loaded 2nd-pass refiner %s (%s, %s) in %.2fs", kind, prec, self.active_provider, dt)
            return dt

        configure_cuda_dlls()
        import onnx_asr
        import onnxruntime as ort

        if self.requested_provider == "cuda":
            ort.preload_dlls()
        ort.set_default_logger_severity(3)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opts.add_session_config_entry("session.inter_op.allow_spinning", "0")

        providers = (
            cuda_ort_providers()
            if self.requested_provider == "cuda"
            else ["CPUExecutionProvider"]
        )
        onnx_name = {
            "canary-1b": "nemo-canary-1b-v2",
            "tdt-v2": "nemo-parakeet-tdt-0.6b-v2",
            "tdt-v3": "nemo-parakeet-tdt-0.6b-v3",
        }[kind]
        quant_arg = None if prec == "fp32" else prec
        loaded_model = onnx_asr.load_model(
            onnx_name,
            path=target_dir,
            quantization=quant_arg,
            sess_options=opts,
            providers=providers,
        )
        first_ep = providers[0]
        active_prov = first_ep[0] if isinstance(first_ep, tuple) else first_ep

        # Warm up GPU kernels on 1s dummy audio
        dummy = np.zeros(16000, dtype=np.float32)
        if kind == "canary-1b":
            loaded_model.recognize(dummy, sample_rate=16000, language="en")
        else:
            loaded_model.recognize(dummy, sample_rate=16000)

        with self._lock:
            if self._stop_evt.is_set() or gen != self._gen:
                stale = True
            else:
                self._model = loaded_model
                self.active_provider = active_prov
                self.active_model = kind
                self.active_precision = prec
                stale = False
        if stale:
            logger.info("Discarded stale 2nd-pass refiner load (%s/%s)", kind, prec)
            return 0.0

        dt = time.perf_counter() - t0
        logger.info("Loaded 2nd-pass refiner %s (%s, %s) in %.2fs", kind, prec, self.active_provider, dt)
        return dt

    def refine_audio(self, pcm_16k: np.ndarray) -> str:
        if self._model is None:
            self.load()
        audio = pcm_16k.astype(np.float32, copy=False)
        if self.active_model == "canary-1b":
            text = self._model.recognize(audio, sample_rate=16000, language="en")
        else:
            text = self._model.recognize(audio, sample_rate=16000)
        return str(text).strip()

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="parakeet-refiner")
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        try:
            self._q.put_nowait(None)
        except queue.Full:
            pass
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        if self._thread and not self._thread.is_alive():
            self._thread = None

    def prewarm_async(self) -> bool:
        """Queue an asynchronous background load/warmup on the refiner thread so sentence #1 is instant."""
        with self._lock:
            if self._model is not None or self._prewarm_pending:
                return False
        if not self.is_available():
            return False
        if not (self._thread and self._thread.is_alive()):
            self.start()
        with self._lock:
            if self._model is not None or self._prewarm_pending:
                return False
            self._prewarm_pending = True
        try:
            self._q.put_nowait((-1, None, 0.0, ""))
            return True
        except queue.Full:
            with self._lock:
                self._prewarm_pending = False
            return False

    def submit(
        self,
        entry_index: int,
        pcm_16k: np.ndarray,
        raw_s: float = 0.0,
        pass1_text: str = "",
    ) -> bool:
        if pcm_16k.size < 16000:
            return False
        if not (self._thread and self._thread.is_alive()):
            self.start()
        try:
            self._q.put_nowait((entry_index, pcm_16k.copy(), float(raw_s), str(pass1_text)))
            return True
        except queue.Full:
            if self.on_telemetry is not None:
                try:
                    self.on_telemetry(
                        "refiner_job",
                        {
                            "entry_idx": int(entry_index),
                            "raw_s": round(float(raw_s), 2),
                            "trimmed_s": round(float(pcm_16k.size) / 16000.0, 2),
                            "queue_depth": self._q.qsize(),
                            "dropped": True,
                        },
                    )
                except Exception:
                    pass
            return False

    def _loop(self) -> None:
        while not self._stop_evt.is_set():
            try:
                item = self._q.get(timeout=0.5)
            except queue.Empty:
                continue
            if item is None:
                break
            entry_idx, pcm_16k, raw_s, pass1_text = item
            if pcm_16k is None:
                try:
                    with self._lock:
                        gen = self._gen
                        already = self._model is not None
                    if not already and not self._stop_evt.is_set():
                        self.load(expected_gen=gen)
                except Exception as exc:
                    logger.warning("2nd-pass background pre-warm skipped: %s", exc)
                finally:
                    with self._lock:
                        self._prewarm_pending = False
                continue
            try:
                t0 = time.perf_counter()
                polished = self.refine_audio(pcm_16k)
                infer_ms = (time.perf_counter() - t0) * 1000.0
                if polished and self.on_refined:
                    self.on_refined(entry_idx, polished)
                if self.on_telemetry is not None:
                    trimmed_s = float(pcm_16k.size) / 16000.0
                    try:
                        self.on_telemetry(
                            "refiner_job",
                            {
                                "entry_idx": int(entry_idx),
                                "raw_s": round(raw_s if raw_s > 0 else trimmed_s, 2),
                                "trimmed_s": round(trimmed_s, 2),
                                "infer_ms": round(infer_ms, 1),
                                "rtf": round((infer_ms / 1000.0) / max(0.01, trimmed_s), 4),
                                "queue_depth": self._q.qsize(),
                                "dropped": False,
                                "pass1_text": pass1_text,
                                "pass2_text": polished,
                                "changed": bool(polished and polished != pass1_text),
                            },
                        )
                    except Exception:
                        pass
            except Exception as exc:
                logger.warning("2nd-pass refine failed for entry %d: %s", entry_idx, exc)
                if self.on_telemetry is not None:
                    try:
                        self.on_telemetry(
                            "refiner_error",
                            {
                                "entry_idx": int(entry_idx),
                                "trimmed_s": round(float(pcm_16k.size) / 16000.0, 2),
                                "error": str(exc)[:200],
                            },
                        )
                    except Exception:
                        pass
