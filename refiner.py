"""Asynchronous 2nd-pass offline transcript & overlay refiner on RTX 5080 CUDA.

Supports:
  - Cohere Transcribe 2 (2B) ("cohere-2b"): Q4F16 (~1.54 GB, 4.97% WER, native Clean Mode)
  - Cohere Transcribe 2 Nano (450M) ("cohere-nano"): FP32 (~1.80 GB, 5.77% WER, Clean Mode) or Q4F16
  - Parakeet TDT 0.6B v2 ("tdt-v2"): English-only FP32 / INT8
  - Parakeet TDT 0.6B v3 ("tdt-v3"): Multilingual FP32 (~2.48 GB) or INT8
  - NVIDIA Canary-1B-v2 ("canary-1b"): 1.0B parameter FP32 offline model
"""

from __future__ import annotations

import inspect
import logging
import queue
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from cohere_refiner import CohereTranscribeOnnx
from cuda_env import configure_cuda_dlls, cuda_ort_providers

logger = logging.getLogger("parakeet_refiner")

# NVIDIA Canary-1B-v2 trained 25-language European ASR/AST matrix (vocab.txt reserves 185 placeholder
# ISO tokens including <|he|>, <|yi|>, <|ar|>, <|zh|>, <|ja|>, <|ko|> that have zero trained weights).
CANARY_ASR_LANGS: frozenset[str] = frozenset(
    {
        "bg", "hr", "cs", "da", "nl", "en", "et", "fi", "fr", "de",
        "el", "hu", "it", "lv", "lt", "mt", "pl", "pt", "ro", "sk",
        "sl", "es", "sv", "ru", "uk",
    }
)
_NON_CANARY_SCRIPT_RE = re.compile(r"[\u0590-\u06FF\u3040-\u9FFF\uAC00-\uD7AF]")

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
        source_language: str = "en",
        dual_subtitles_enabled: bool = False,
        target_language: str = "en",
        dual_translator: str = "auto",
        on_refined: Callable[[int, str], None] | None = None,
        on_translated: Callable[[int, str, str], None] | None = None,
        llm_translate_fn: Callable[[str, str, str], str] | None = None,
    ) -> None:
        self.tdt_dir = Path(model_dir)
        self.tdt_v2_dir = TDT_V2_REFINER_DIR
        self.canary_dir = CANARY_REFINER_DIR
        self.cohere_2b_dir = COHERE_2B_REFINER_DIR
        self.cohere_nano_dir = COHERE_NANO_REFINER_DIR
        self.requested_provider = provider
        self.requested_model = model_kind
        self.requested_precision = precision
        self.source_language = (source_language or "en").strip().lower()
        self.dual_subtitles_enabled = bool(dual_subtitles_enabled)
        self.target_language = (target_language or "en").strip().lower()
        self.dual_translator = (dual_translator or "auto").strip().lower()
        self.on_refined = on_refined
        self.on_translated = on_translated
        self.llm_translate_fn = llm_translate_fn
        self._model: object | None = None
        self.active_provider = ""
        self.active_model = ""
        self.active_precision = ""
        self._q: queue.Queue = queue.Queue(maxsize=8)
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._tr_q: queue.Queue = queue.Queue(maxsize=8)
        self._tr_stop_evt = threading.Event()
        self._tr_thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._gen: int = 0
        self._turn_epoch: int = 0
        self._epoch_cancel_evt = threading.Event()
        self._prewarm_pending: bool = False
        self.on_telemetry: Callable[[str, dict], None] | None = None

    def current_epoch(self) -> int:
        with self._lock:
            return self._turn_epoch

    def bump_epoch(self) -> int:
        """Invalidate pending/in-flight turn callbacks across clear_transcript() or stop()."""
        with self._lock:
            self._turn_epoch += 1
            self._epoch_cancel_evt.set()
            self._epoch_cancel_evt = threading.Event()
            new_ep = self._turn_epoch
        # Drain pending LLM translation queue items from old epoch
        while True:
            try:
                self._tr_q.get_nowait()
            except queue.Empty:
                break
        # Drain pending ONNX turn items from old epoch while preserving prewarm sentinels (-1)
        kept_prewarm: list[tuple] = []
        while True:
            try:
                item = self._q.get_nowait()
            except queue.Empty:
                break
            if item is None:
                try:
                    self._q.put_nowait(None)
                except queue.Full:
                    pass
                break
            if isinstance(item, tuple) and len(item) >= 2 and item[0] == -1 and item[1] is None:
                kept_prewarm.append(item)
        for pw in kept_prewarm:
            try:
                self._q.put_nowait(pw)
            except queue.Full:
                pass
        return new_ep

    def configure(
        self,
        provider: str | None = None,
        model_kind: str | None = None,
        precision: str | None = None,
        source_language: str | None = None,
        dual_subtitles_enabled: bool | None = None,
        target_language: str | None = None,
        dual_translator: str | None = None,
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
        if source_language is not None:
            self.source_language = source_language.strip().lower() or "en"
        dual_disabled_now = False
        if dual_subtitles_enabled is not None:
            new_dual = bool(dual_subtitles_enabled)
            if self.dual_subtitles_enabled and not new_dual:
                dual_disabled_now = True
            self.dual_subtitles_enabled = new_dual
        if target_language is not None:
            self.target_language = target_language.strip().lower() or "en"
        if dual_translator is not None:
            self.dual_translator = dual_translator.strip().lower() or "auto"
        if dual_disabled_now:
            self._stop_tr_worker()
        if changed:
            self.unload()

    def unload(self) -> None:
        """Stop worker thread, invalidate epoch, drain pending jobs, and release the ONNX refiner session."""
        self.bump_epoch()
        with self._lock:
            self._gen += 1
            self._prewarm_pending = False
        self._stop_refiner_worker()
        if not self.dual_subtitles_enabled:
            self._stop_tr_worker()
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        prev = f"{self.active_model}/{self.active_precision}" if self.active_model else ""
        with self._infer_lock:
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
                if (expected_gen is not None and self._stop_evt.is_set()) or gen != self._gen:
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
                if (expected_gen is not None and self._stop_evt.is_set()) or gen != self._gen:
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
        opts.enable_mem_pattern = False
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
        inner_asr = getattr(loaded_model, "asr", loaded_model)
        for sess_attr in ("_encoder", "_model", "_session", "_decoder"):
            sess_obj = getattr(inner_asr, sess_attr, None)
            if sess_obj is not None and hasattr(sess_obj, "get_providers"):
                try:
                    real_eps = sess_obj.get_providers()
                    if real_eps:
                        active_prov = str(real_eps[0])
                        break
                except Exception:
                    pass
        if self.requested_provider == "cuda" and active_prov != "CUDAExecutionProvider":
            logger.warning(
                "2nd-pass refiner %s (%s) fell back from CUDA to %s",
                kind,
                prec,
                active_prov,
            )

        # Warm up GPU kernels on 1s dummy audio
        dummy = np.zeros(16000, dtype=np.float32)
        if kind == "canary-1b":
            loaded_model.recognize(dummy, sample_rate=16000, language="en")
        else:
            loaded_model.recognize(dummy, sample_rate=16000)

        with self._lock:
            if (expected_gen is not None and self._stop_evt.is_set()) or gen != self._gen:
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

    def _canary_tokens(self) -> dict[str, int] | None:
        if self._model is None:
            return None
        inner = getattr(self._model, "asr", self._model)
        tokens = getattr(inner, "_tokens", None)
        return tokens if isinstance(tokens, dict) else None

    def _canary_supports_lang(self, lang_code: str) -> bool:
        tokens = self._canary_tokens()
        if tokens is None:
            return False
        code = (lang_code or "").strip().lower()
        if not code or code == "auto":
            return "<|unklang|>" in tokens
        return code in CANARY_ASR_LANGS and f"<|{code}|>" in tokens

    def _canary_supports_ast_pair(self, src_code: str, tgt_code: str, hint_text: str = "") -> bool:
        """Return True only when Canary-1B-v2 has trained AST weights for (src -> tgt)."""
        src = (src_code or "en").strip().lower()
        tgt = (tgt_code or "en").strip().lower()
        if tgt not in CANARY_ASR_LANGS or not self._canary_supports_lang(tgt):
            return False
        if not self._canary_supports_lang(src):
            return False
        if src != "auto" and src == tgt:
            return False
        # Canary-1B-v2 AST is trained specifically on X -> en and en -> X pairs across its 25 European languages
        if src != "en" and tgt != "en":
            return False
        if src == "auto" and hint_text and _NON_CANARY_SCRIPT_RE.search(hint_text):
            return False
        return True

    def refine_audio(self, pcm_16k: np.ndarray) -> str:
        if self._model is None:
            self.load()
        audio = pcm_16k.astype(np.float32, copy=False)
        src = (self.source_language or "en").strip().lower()
        with self._infer_lock:
            model = self._model
            active_m = self.active_model
            if model is None:
                return ""
            if active_m in ("cohere-2b", "cohere-nano"):
                text = model.recognize(audio, sample_rate=16000, language=src)  # type: ignore[union-attr]
            elif active_m == "canary-1b":
                c_src = (
                    ("unklang" if src == "auto" else src)
                    if self._canary_supports_lang(src)
                    else "en"
                )
                text = model.recognize(  # type: ignore[union-attr]
                    audio,
                    sample_rate=16000,
                    language=c_src,
                    target_language=c_src,
                )
            else:
                text = model.recognize(audio, sample_rate=16000)  # type: ignore[union-attr]
        return str(text).strip()

    def _can_try_canary_ast(self, pcm_16k: np.ndarray, hint_text: str = "") -> bool:
        if not self.dual_subtitles_enabled:
            return False
        mode = (self.dual_translator or "auto").strip().lower()
        if mode not in ("auto", "canary_ast"):
            return False
        if self.active_model != "canary-1b" or self._model is None or pcm_16k.size < 16000:
            return False
        src = (self.source_language or "en").strip().lower()
        tgt = (self.target_language or "en").strip().lower()
        return self._canary_supports_ast_pair(src, tgt, hint_text=hint_text)

    def _run_canary_ast(self, pcm_16k: np.ndarray, polished_text: str) -> tuple[str, str]:
        src = (self.source_language or "en").strip().lower()
        tgt = (self.target_language or "en").strip().lower()
        c_src = "unklang" if src == "auto" else src
        audio = pcm_16k.astype(np.float32, copy=False)
        with self._infer_lock:
            model = self._model
            if model is None or self.active_model != "canary-1b":
                return "", ""
            ast_out = str(
                model.recognize(  # type: ignore[union-attr]
                    audio,
                    sample_rate=16000,
                    language=c_src,
                    target_language=tgt,
                )
            ).strip()
        if ast_out and ast_out.lower() != (polished_text or "").strip().lower():
            return ast_out, tgt
        return "", ""

    def _invoke_llm_translate(
        self,
        text: str,
        src: str,
        tgt: str,
        cancel_evt: threading.Event | None = None,
    ) -> str:
        fn = self.llm_translate_fn
        if fn is None or not text.strip():
            return ""
        try:
            sig = inspect.signature(fn)
            if len(sig.parameters) >= 4:
                out = fn(text, src, tgt, cancel_evt)  # type: ignore[call-arg]
            else:
                out = fn(text, src, tgt)
        except (ValueError, TypeError):
            out = fn(text, src, tgt)
        if out and out.strip().lower() != text.strip().lower():
            return out.strip()
        return ""

    def translate_turn(
        self,
        pcm_16k: np.ndarray,
        polished_text: str,
        cancel_evt: threading.Event | None = None,
    ) -> tuple[str, str]:
        """Produce (translated_text, target_lang_code) via Canary-1B-v2 native AST or Local LLM."""
        if not self.dual_subtitles_enabled:
            return "", ""
        src = (self.source_language or "en").strip().lower()
        tgt = (self.target_language or "en").strip().lower()
        if src != "auto" and src == tgt:
            return "", ""
        mode = (self.dual_translator or "auto").strip().lower()

        # 1. Native Canary-1B-v2 Speech-to-Text Translation (0 extra VRAM, ~45 ms on GPU)
        if mode in ("auto", "canary_ast"):
            if self._can_try_canary_ast(pcm_16k, hint_text=polished_text):
                ast_out, ast_tgt = self._run_canary_ast(pcm_16k, polished_text)
                if ast_out:
                    return ast_out, ast_tgt
            if mode == "canary_ast":
                return "", ""

        # 2. Local / Configured LLM Subtitle Translator (supports all 16 languages incl. Hebrew & Yiddish)
        if mode in ("auto", "local_llm") and self.llm_translate_fn is not None and polished_text.strip():
            translated = self._invoke_llm_translate(polished_text, src, tgt, cancel_evt=cancel_evt)
            if translated:
                return translated, tgt
        return "", ""

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="parakeet-refiner")
        self._thread.start()

    def _ensure_tr_worker(self) -> None:
        if self._tr_thread and self._tr_thread.is_alive():
            return
        self._tr_stop_evt.clear()
        self._tr_thread = threading.Thread(
            target=self._tr_loop,
            daemon=True,
            name="rhythm-llm-translator",
        )
        self._tr_thread.start()

    def _stop_refiner_worker(self) -> None:
        self._stop_evt.set()
        try:
            self._q.put_nowait(None)
        except queue.Full:
            pass
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        if self._thread and not self._thread.is_alive():
            self._thread = None

    def _stop_tr_worker(self) -> None:
        self._tr_stop_evt.set()
        with self._lock:
            self._epoch_cancel_evt.set()
        try:
            self._tr_q.put_nowait(None)
        except queue.Full:
            try:
                self._tr_q.get_nowait()
                self._tr_q.put_nowait(None)
            except Exception:
                pass
        if self._tr_thread and self._tr_thread.is_alive():
            self._tr_thread.join(timeout=1.5)
        if self._tr_thread and not self._tr_thread.is_alive():
            self._tr_thread = None

    def stop(self) -> None:
        self.bump_epoch()
        with self._lock:
            self._gen += 1
        self._stop_refiner_worker()
        self._stop_tr_worker()

    @staticmethod
    def _accepts_extra_arg(cb: Callable[..., Any], target_argc: int) -> bool:
        try:
            params = list(inspect.signature(cb).parameters.values())
        except (TypeError, ValueError):
            return False
        if any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params):
            return True
        pos_count = sum(
            1
            for p in params
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        )
        return pos_count >= target_argc

    def _emit_refined(self, entry_idx: int, polished: str, job_epoch: int) -> None:
        cb = self.on_refined
        if cb is None:
            return
        if self._accepts_extra_arg(cb, 3):
            cb(entry_idx, polished, job_epoch)  # type: ignore[call-arg]
        else:
            cb(entry_idx, polished)

    def _emit_translated(self, entry_idx: int, translated: str, lang_code: str, job_epoch: int) -> None:
        cb = self.on_translated
        if cb is None:
            return
        if self._accepts_extra_arg(cb, 4):
            cb(entry_idx, translated, lang_code, job_epoch)  # type: ignore[call-arg]
        else:
            cb(entry_idx, translated, lang_code)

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
            ep = self._turn_epoch
            ce = self._epoch_cancel_evt
        try:
            self._q.put_nowait((-1, None, 0.0, "", ep, ce))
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
        with self._lock:
            ep = self._turn_epoch
            ce = self._epoch_cancel_evt
        try:
            self._q.put_nowait((entry_index, pcm_16k.copy(), float(raw_s), str(pass1_text), ep, ce))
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

    def _enqueue_llm_translation(
        self,
        entry_index: int,
        text: str,
        job_epoch: int,
        cancel_evt: threading.Event,
    ) -> bool:
        clean = (text or "").strip()
        if not clean or not self.dual_subtitles_enabled or self.llm_translate_fn is None:
            return False
        mode = (self.dual_translator or "auto").strip().lower()
        if mode not in ("auto", "local_llm"):
            return False
        src = (self.source_language or "en").strip().lower()
        tgt = (self.target_language or "en").strip().lower()
        if src != "auto" and src == tgt:
            return False
        self._ensure_tr_worker()
        payload = (int(entry_index), clean, src, tgt, int(job_epoch), cancel_evt)
        try:
            self._tr_q.put_nowait(payload)
            return True
        except queue.Full:
            # Drop oldest untranslated item so live subtitles stay current without blocking ONNX
            try:
                self._tr_q.get_nowait()
            except queue.Empty:
                pass
            try:
                self._tr_q.put_nowait(payload)
                return True
            except queue.Full:
                return False

    def submit_text_translation(self, entry_index: int, text: str) -> bool:
        """Queue an asynchronous text-only LLM subtitle translation without touching the ONNX queue."""
        with self._lock:
            ep = self._turn_epoch
            ce = self._epoch_cancel_evt
        return self._enqueue_llm_translation(int(entry_index), text, ep, ce)

    def _tr_loop(self) -> None:
        while not self._tr_stop_evt.is_set():
            try:
                item = self._tr_q.get(timeout=0.5)
            except queue.Empty:
                continue
            if item is None:
                break
            entry_idx, src_text, src_lang, tgt_lang, job_epoch, cancel_evt = item
            if (
                self._tr_stop_evt.is_set()
                or cancel_evt.is_set()
                or not self.dual_subtitles_enabled
                or job_epoch != self.current_epoch()
            ):
                continue
            try:
                translated = self._invoke_llm_translate(
                    src_text,
                    src_lang,
                    tgt_lang,
                    cancel_evt=cancel_evt,
                )
                if (
                    translated
                    and not self._tr_stop_evt.is_set()
                    and not cancel_evt.is_set()
                    and self.dual_subtitles_enabled
                    and job_epoch == self.current_epoch()
                    and self.on_translated is not None
                ):
                    self._emit_translated(entry_idx, translated, tgt_lang, job_epoch)
            except InterruptedError:
                pass
            except Exception as tr_exc:
                logger.debug("LLM dual-subtitle translation skipped for entry %d: %s", entry_idx, tr_exc)

    def _loop(self) -> None:
        while not self._stop_evt.is_set():
            try:
                item = self._q.get(timeout=0.5)
            except queue.Empty:
                continue
            if item is None:
                break
            entry_idx, pcm_16k, raw_s, pass1_text, job_epoch, cancel_evt = item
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
            if self._stop_evt.is_set() or cancel_evt.is_set() or job_epoch != self.current_epoch():
                continue
            try:
                t0 = time.perf_counter()
                polished = ""
                try:
                    polished = self.refine_audio(pcm_16k)
                except Exception as ref_exc:
                    logger.warning("2nd-pass refine failed for entry %d: %s", entry_idx, ref_exc)
                    if self.on_telemetry is not None:
                        try:
                            self.on_telemetry(
                                "refiner_error",
                                {
                                    "entry_idx": int(entry_idx),
                                    "trimmed_s": round(float(pcm_16k.size) / 16000.0, 2),
                                    "error": str(ref_exc)[:200],
                                },
                            )
                        except Exception:
                            pass
                infer_ms = (time.perf_counter() - t0) * 1000.0
                if self._stop_evt.is_set() or cancel_evt.is_set() or job_epoch != self.current_epoch():
                    continue
                # Guard against severe Pass 2 truncation or runaway hallucination vs. Pass 1
                if polished and pass1_text:
                    p1_words = len(pass1_text.split())
                    p2_words = len(polished.split())
                    if p1_words >= 6 and (p2_words < int(p1_words * 0.35) or p2_words > int(p1_words * 3.5)):
                        logger.warning(
                            "Rejected Pass 2 outlier for entry %d (pass1=%d words, pass2=%d words); keeping Pass 1",
                            entry_idx,
                            p1_words,
                            p2_words,
                        )
                        polished = ""
                if polished and self.on_refined:
                    self._emit_refined(entry_idx, polished, job_epoch)
                tr_source_text = polished or pass1_text
                if tr_source_text and self.dual_subtitles_enabled and self.on_translated is not None:
                    mode = (self.dual_translator or "auto").strip().lower()
                    handled_ast = False
                    if mode in ("auto", "canary_ast") and self._can_try_canary_ast(
                        pcm_16k, hint_text=tr_source_text
                    ):
                        try:
                            ast_out, tgt_code = self._run_canary_ast(pcm_16k, tr_source_text)
                            if (
                                ast_out
                                and tgt_code
                                and not self._stop_evt.is_set()
                                and not cancel_evt.is_set()
                                and job_epoch == self.current_epoch()
                            ):
                                self._emit_translated(entry_idx, ast_out, tgt_code, job_epoch)
                                handled_ast = True
                        except Exception as tr_exc:
                            logger.debug(
                                "Canary AST dual-subtitle translation skipped for entry %d: %s",
                                entry_idx,
                                tr_exc,
                            )
                    if not handled_ast and mode in ("auto", "local_llm"):
                        self._enqueue_llm_translation(
                            entry_idx,
                            tr_source_text,
                            job_epoch,
                            cancel_evt,
                        )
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
