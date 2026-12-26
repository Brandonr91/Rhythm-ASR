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
from collections import OrderedDict, deque
from pathlib import Path
from typing import Any, Callable

import numpy as np

from cohere_refiner import CohereTranscribeOnnx
from cuda_env import configure_cuda_dlls, cuda_ort_providers
from text_format import passes_refiner_diff_guard
from transcript_analyzer import sanitize_subtitle_translation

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


def _release_onnx_asr_sessions(model_obj: Any) -> None:
    """Deterministically clear ONNX Runtime session references inside refiner wrappers."""
    if model_obj is None:
        return
    if hasattr(model_obj, "unload"):
        try:
            model_obj.unload()
        except Exception:
            pass
    targets = [model_obj]
    inner_asr = getattr(model_obj, "asr", None)
    if inner_asr is not None and inner_asr is not model_obj:
        targets.append(inner_asr)
    for pre_attr in ("preprocessor", "_preprocessor"):
        pre_obj = getattr(model_obj, pre_attr, None)
        if pre_obj is not None and pre_obj not in targets:
            targets.append(pre_obj)
    for obj in targets:
        for attr in ("_encoder", "_decoder", "_joiner", "_preprocessor", "_model", "_session"):
            if hasattr(obj, attr):
                try:
                    setattr(obj, attr, None)
                except Exception:
                    pass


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
        translation_mode: str = "bilingual",
        target_language: str = "en",
        target_language_secondary: str = "es",
        dual_translator: str = "auto",
        dual_context_lines: int = 2,
        refine_timeout_s: float = 6.0,
        min_word_retention: float = 0.40,
        on_refined: Callable[[int, str], None] | None = None,
        on_translated: Callable[..., None] | None = None,
        llm_translate_fn: Callable[..., str] | None = None,
        llm_bilingual_fn: Callable[..., tuple[str, str]] | None = None,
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
        tm_clean = (translation_mode or "bilingual").strip().lower()
        self.translation_mode = tm_clean if tm_clean in ("single", "bilingual") else "bilingual"
        self.target_language = (target_language or "en").strip().lower()
        self.target_language_secondary = (target_language_secondary or "es").strip().lower()
        self.dual_translator = (dual_translator or "auto").strip().lower()
        self.dual_context_lines = max(0, min(4, int(dual_context_lines)))
        self.refine_timeout_s = max(1.0, min(20.0, float(refine_timeout_s)))
        self.min_word_retention = max(0.0, min(0.85, float(min_word_retention)))
        self.on_refined = on_refined
        self.on_translated = on_translated
        self.llm_translate_fn = llm_translate_fn
        self.llm_bilingual_fn = llm_bilingual_fn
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
        self._tr_cfg_gen: int = 0
        self._epoch_cancel_evt = threading.Event()
        self._tr_cancel_evt = threading.Event()
        self._prewarm_pending: bool = False
        self._tr_context: deque[str] = deque(maxlen=4)
        self._translated_src_norm: OrderedDict[int, str] = OrderedDict()
        self._llm_fn_sig_cache: tuple[object, int, bool] | None = None
        self._llm_bi_sig_cache: tuple[object, int] | None = None
        self.on_telemetry: Callable[[str, dict], None] | None = None
        self.debug_attribution_trace: bool = False

    def current_epoch(self) -> int:
        with self._lock:
            return self._turn_epoch

    def current_tr_gen(self) -> int:
        with self._lock:
            return self._tr_cfg_gen

    def bump_epoch(self) -> int:
        """Invalidate pending/in-flight turn callbacks across clear_transcript() or stop()."""
        with self._lock:
            self._turn_epoch += 1
            self._epoch_cancel_evt.set()
            self._epoch_cancel_evt = threading.Event()
            self._tr_cancel_evt.set()
            self._tr_cancel_evt = threading.Event()
            self._tr_context.clear()
            self._translated_src_norm.clear()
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
        translation_mode: str | None = None,
        target_language: str | None = None,
        target_language_secondary: str | None = None,
        dual_translator: str | None = None,
        dual_context_lines: int | None = None,
        refine_timeout_s: float | None = None,
        min_word_retention: float | None = None,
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
        tr_reset_needed = False
        dual_disabled_now = False
        dual_enabled_now = False
        with self._lock:
            if source_language is not None:
                new_src = source_language.strip().lower() or "en"
                if new_src != self.source_language:
                    tr_reset_needed = True
                self.source_language = new_src
            if dual_subtitles_enabled is not None:
                new_dual = bool(dual_subtitles_enabled)
                if self.dual_subtitles_enabled and not new_dual:
                    dual_disabled_now = True
                elif not self.dual_subtitles_enabled and new_dual:
                    dual_enabled_now = True
                self.dual_subtitles_enabled = new_dual
            if translation_mode is not None:
                new_tm = translation_mode.strip().lower()
                new_tm = new_tm if new_tm in ("single", "bilingual") else "bilingual"
                if new_tm != self.translation_mode:
                    tr_reset_needed = True
                self.translation_mode = new_tm
            if target_language is not None:
                new_tgt = target_language.strip().lower() or "en"
                if new_tgt != self.target_language:
                    tr_reset_needed = True
                self.target_language = new_tgt
            if target_language_secondary is not None:
                new_tgt2 = target_language_secondary.strip().lower() or "es"
                if new_tgt2 != self.target_language_secondary:
                    tr_reset_needed = True
                self.target_language_secondary = new_tgt2
            if dual_translator is not None:
                new_mode = dual_translator.strip().lower() or "auto"
                if new_mode != self.dual_translator:
                    tr_reset_needed = True
                self.dual_translator = new_mode
            if dual_context_lines is not None:
                self.dual_context_lines = max(0, min(4, int(dual_context_lines)))
                if self.dual_context_lines == 0:
                    self._tr_context.clear()
            if dual_disabled_now or dual_enabled_now or tr_reset_needed:
                self._tr_cfg_gen += 1
        if refine_timeout_s is not None:
            self.refine_timeout_s = max(1.0, min(20.0, float(refine_timeout_s)))
        if min_word_retention is not None:
            self.min_word_retention = max(0.0, min(0.85, float(min_word_retention)))
        if dual_disabled_now:
            self._stop_tr_worker()
        elif dual_enabled_now or tr_reset_needed:
            with self._lock:
                self._tr_cancel_evt.set()
                self._tr_cancel_evt = threading.Event()
                self._translated_src_norm.clear()
            while True:
                try:
                    self._tr_q.get_nowait()
                except queue.Empty:
                    break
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
            if model is not None:
                _release_onnx_asr_sessions(model)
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
        opts.enable_cpu_mem_arena = False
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
            _release_onnx_asr_sessions(loaded_model)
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

    @staticmethod
    def _norm_tr_key(text: str) -> str:
        return " ".join((text or "").split()).strip().lower()

    def _record_tr_context(self, src_text: str) -> None:
        clean = " ".join((src_text or "").split()).strip()
        if not clean:
            return
        with self._lock:
            if self.dual_context_lines <= 0:
                self._tr_context.clear()
                return
            if not self._tr_context or self._tr_context[-1].lower() != clean.lower():
                self._tr_context.append(clean)

    def _snapshot_tr_context(self, exclude_text: str = "") -> tuple[str, ...]:
        ex_low = " ".join((exclude_text or "").split()).strip().lower()
        with self._lock:
            limit = self.dual_context_lines
            if limit <= 0 or not self._tr_context:
                return ()
            items = [c for c in self._tr_context if c.lower() != ex_low]
            return tuple(items[-limit:])

    def _mark_translated_source_locked(self, entry_idx: int, src_text: str) -> bool:
        """Caller MUST hold self._lock. Record normalized source text; return False if duplicate."""
        norm = self._norm_tr_key(src_text)
        if not norm:
            return False
        if self._translated_src_norm.get(entry_idx) == norm:
            return False
        self._translated_src_norm[entry_idx] = norm
        self._translated_src_norm.move_to_end(entry_idx)
        while len(self._translated_src_norm) > 64:
            self._translated_src_norm.popitem(last=False)
        return True

    def _mark_translated_source(self, entry_idx: int, src_text: str) -> bool:
        """Record normalized source text translated for `entry_idx`; returns False if already identical."""
        with self._lock:
            return self._mark_translated_source_locked(entry_idx, src_text)

    @staticmethod
    def _has_canary_token_loop(tokens: list[int], min_repeats: int = 4, max_period: int = 6) -> int:
        """Return number of trailing loop tokens to strip when a 4x token loop occurs (0 if clean)."""
        n = len(tokens)
        for period in range(1, max_period + 1):
            need = period * min_repeats
            if n < need:
                continue
            unit = tokens[n - period :]
            if all(tokens[n - (k + 1) * period : n - k * period] == unit for k in range(1, min_repeats)):
                return period * (min_repeats - 1)
        return 0

    def _has_native_canary_sessions(self) -> bool:
        if self._model is None or self.active_model != "canary-1b":
            return False
        inner = getattr(self._model, "asr", self._model)
        return all(
            hasattr(inner, attr)
            for attr in (
                "_preprocessor",
                "_encoder",
                "_decoder",
                "_tokens",
                "_vocab",
                "_eos_token_id",
                "_transcribe_input",
                "_decode_tokens",
            )
        )

    def _decode_canary_encoded_locked(
        self,
        enc_emb: np.ndarray,
        enc_mask: np.ndarray,
        lang_pairs: list[tuple[str, str]],
        max_new_tokens: int,
        deadline: float | None = None,
    ) -> list[str]:
        """Run Canary decoder across `B` prompt rows with GPU-resident IOBinding when on CUDA."""
        inner = getattr(self._model, "asr", self._model)
        b_size = len(lang_pairs)
        if enc_emb.shape[0] == 1 and b_size > 1:
            enc_emb_b = np.ascontiguousarray(np.repeat(enc_emb, b_size, axis=0), dtype=np.float32)
            enc_mask_b = np.ascontiguousarray(np.repeat(enc_mask, b_size, axis=0), dtype=np.int64)
        else:
            enc_emb_b = np.ascontiguousarray(enc_emb, dtype=np.float32)
            enc_mask_b = np.ascontiguousarray(enc_mask, dtype=np.int64)

        prompt = np.repeat(inner._transcribe_input, b_size, axis=0).astype(np.int64, copy=True)
        for row_i, (src_l, tgt_l) in enumerate(lang_pairs):
            prompt[row_i, 4] = inner._tokens[f"<|{src_l}|>"]
            prompt[row_i, 5] = inner._tokens[f"<|{tgt_l}|>"]
            prompt[row_i, 6] = inner._tokens["<|pnc|>"]

        dec_sess = inner._decoder
        shapes = {x.name: x.shape for x in dec_sess.get_inputs()}
        n_layers = int(shapes["decoder_mems"][0])
        d_model = int(shapes["decoder_mems"][3])
        eos_id = int(inner._eos_token_id)
        generated: list[list[int]] = [[] for _ in range(b_size)]
        finished = [False] * b_size

        use_cuda_io = self.active_provider == "CUDAExecutionProvider"
        if use_cuda_io:
            import onnxruntime as ort

            io_prefill = None
            io_ping = None
            io_pong = None
            try:
                enc_emb_ov = ort.OrtValue.ortvalue_from_numpy(enc_emb_b, "cuda", 0)
                enc_mask_ov = ort.OrtValue.ortvalue_from_numpy(enc_mask_b, "cuda", 0)
                empty_mems_ov = ort.OrtValue.ortvalue_from_numpy(
                    np.zeros((n_layers, b_size, 0, d_model), dtype=np.float32), "cuda", 0
                )
                io_prefill = dec_sess.io_binding()
                io_prefill.bind_cpu_input("input_ids", np.ascontiguousarray(prompt))
                io_prefill.bind_ortvalue_input("encoder_embeddings", enc_emb_ov)
                io_prefill.bind_ortvalue_input("encoder_mask", enc_mask_ov)
                io_prefill.bind_ortvalue_input("decoder_mems", empty_mems_ov)
                io_prefill.bind_output("logits", "cpu")
                io_prefill.bind_output("decoder_hidden_states", "cuda", 0)
                dec_sess.run_with_iobinding(io_prefill)
                p_outs = io_prefill.get_outputs()
                logits = p_outs[0].numpy()
                mems_ov = p_outs[1]

                next_ids = np.argmax(logits[:, -1], axis=-1).astype(np.int64)
                for b in range(b_size):
                    tid = int(next_ids[b])
                    if tid == eos_id:
                        finished[b] = True
                    else:
                        generated[b].append(tid)

                if not all(finished):
                    io_ping = dec_sess.io_binding()
                    io_pong = dec_sess.io_binding()
                    for io_b in (io_ping, io_pong):
                        io_b.bind_ortvalue_input("encoder_embeddings", enc_emb_ov)
                        io_b.bind_ortvalue_input("encoder_mask", enc_mask_ov)
                    tok_bufs = (
                        np.empty((b_size, 1), dtype=np.int64),
                        np.empty((b_size, 1), dtype=np.int64),
                    )
                    for step in range(max_new_tokens - 1):
                        if all(finished):
                            break
                        if deadline is not None and (step & 3) == 0 and time.perf_counter() > deadline:
                            raise TimeoutError("Canary CUDA decode exceeded refine_timeout_s")
                        slot = step & 1
                        io_cur = io_ping if slot == 0 else io_pong
                        tbuf = tok_bufs[slot]
                        for b in range(b_size):
                            tbuf[b, 0] = eos_id if finished[b] else next_ids[b]
                        io_cur.bind_cpu_input("input_ids", tbuf)
                        io_cur.bind_ortvalue_input("decoder_mems", mems_ov)
                        io_cur.clear_binding_outputs()
                        io_cur.bind_output("logits", "cpu")
                        io_cur.bind_output("decoder_hidden_states", "cuda", 0)
                        dec_sess.run_with_iobinding(io_cur)
                        s_outs = io_cur.get_outputs()
                        logits = s_outs[0].numpy()
                        mems_ov = s_outs[1]
                        next_ids = np.argmax(logits[:, -1], axis=-1).astype(np.int64)
                        for b in range(b_size):
                            if finished[b]:
                                continue
                            tid = int(next_ids[b])
                            if tid == eos_id:
                                finished[b] = True
                            else:
                                generated[b].append(tid)
                                strip_n = self._has_canary_token_loop(generated[b])
                                if strip_n > 0:
                                    del generated[b][-strip_n:]
                                    finished[b] = True
            finally:
                for io_b in (io_pong, io_ping, io_prefill):
                    if io_b is not None:
                        io_b.clear_binding_inputs()
                        io_b.clear_binding_outputs()
        else:
            mems = np.zeros((n_layers, b_size, 0, d_model), dtype=np.float32)
            cur_in = prompt
            for _step in range(max_new_tokens):
                if all(finished):
                    break
                if deadline is not None and (_step & 3) == 0 and time.perf_counter() > deadline:
                    raise TimeoutError("Canary CPU decode exceeded refine_timeout_s")
                logits, mems = dec_sess.run(
                    ["logits", "decoder_hidden_states"],
                    {
                        "input_ids": cur_in,
                        "encoder_embeddings": enc_emb_b,
                        "encoder_mask": enc_mask_b,
                        "decoder_mems": mems,
                    },
                )
                next_ids = np.argmax(logits[:, -1], axis=-1).astype(np.int64)
                cur_in = np.empty((b_size, 1), dtype=np.int64)
                for b in range(b_size):
                    cur_in[b, 0] = eos_id if finished[b] else next_ids[b]
                    if finished[b]:
                        continue
                    tid = int(next_ids[b])
                    if tid == eos_id:
                        finished[b] = True
                    else:
                        generated[b].append(tid)
                        strip_n = self._has_canary_token_loop(generated[b])
                        if strip_n > 0:
                            del generated[b][-strip_n:]
                            finished[b] = True

        texts: list[str] = []
        vocab = inner._vocab
        for row_ids in generated:
            clean_ids = [tid for tid in row_ids if not str(vocab.get(tid, "")).startswith("<|")]
            res_obj = inner._decode_tokens(clean_ids, None, None)
            txt = getattr(res_obj, "text", str(res_obj))
            texts.append(str(txt).strip())
        return texts

    def _detect_canary_langs_locked(
        self,
        enc_emb: np.ndarray,
        enc_mask: np.ndarray,
    ) -> list[str]:
        """1-step 4-token Canary-1B-v2 decoder LID probe across trained CANARY_ASR_LANGS (~1.5 ms)."""
        inner = getattr(self._model, "asr", self._model)
        b_size = int(enc_emb.shape[0])
        candidates = [
            (lc, int(inner._tokens[f"<|{lc}|>"]))
            for lc in sorted(CANARY_ASR_LANGS)
            if f"<|{lc}|>" in inner._tokens
        ]
        if not candidates or inner._transcribe_input.shape[1] < 4:
            return ["en"] * b_size
        dec_sess = inner._decoder
        shapes = {x.name: x.shape for x in dec_sess.get_inputs()}
        n_layers = int(shapes["decoder_mems"][0])
        d_model = int(shapes["decoder_mems"][3])
        prefix4 = np.repeat(inner._transcribe_input[:, :4], b_size, axis=0).astype(np.int64, copy=True)
        empty_mems = np.zeros((n_layers, b_size, 0, d_model), dtype=np.float32)

        if self.active_provider == "CUDAExecutionProvider":
            import onnxruntime as ort

            io_lid = dec_sess.io_binding()
            try:
                enc_ov = ort.OrtValue.ortvalue_from_numpy(np.ascontiguousarray(enc_emb, dtype=np.float32), "cuda", 0)
                mask_ov = ort.OrtValue.ortvalue_from_numpy(np.ascontiguousarray(enc_mask, dtype=np.int64), "cuda", 0)
                mem_ov = ort.OrtValue.ortvalue_from_numpy(empty_mems, "cuda", 0)
                io_lid.bind_cpu_input("input_ids", prefix4)
                io_lid.bind_ortvalue_input("encoder_embeddings", enc_ov)
                io_lid.bind_ortvalue_input("encoder_mask", mask_ov)
                io_lid.bind_ortvalue_input("decoder_mems", mem_ov)
                io_lid.bind_output("logits", "cpu")
                io_lid.bind_output("decoder_hidden_states", "cuda", 0)
                dec_sess.run_with_iobinding(io_lid)
                logits4 = io_lid.get_outputs()[0].numpy()
            finally:
                io_lid.clear_binding_inputs()
                io_lid.clear_binding_outputs()
        else:
            logits4, _ = dec_sess.run(
                ["logits", "decoder_hidden_states"],
                {
                    "input_ids": prefix4,
                    "encoder_embeddings": np.ascontiguousarray(enc_emb, dtype=np.float32),
                    "encoder_mask": np.ascontiguousarray(enc_mask, dtype=np.int64),
                    "decoder_mems": empty_mems,
                },
            )

        out_langs: list[str] = []
        for r_i in range(b_size):
            row_logits = logits4[r_i, -1]
            best_lc = max(
                candidates,
                key=lambda item: float(row_logits[item[1]]) if item[1] < row_logits.shape[0] else -1e9,
            )[0]
            out_langs.append(best_lc)
        return out_langs

    def _refine_and_optional_canary_ast(
        self,
        pcm_16k: np.ndarray,
        *,
        want_ast: bool,
        same_lang_out: list[bool] | None = None,
    ) -> tuple[str, str, str]:
        """Single-encode Canary-1B-v2 ASR (+ optional simultaneous B=2 AST translation)."""
        audio = pcm_16k.astype(np.float32, copy=False).reshape(-1)
        src = (self.source_language or "en").strip().lower()
        tgt = (self.target_language or "en").strip().lower()
        c_src = ("unklang" if src == "auto" else src) if self._canary_supports_lang(src) else "en"
        dur_s = float(audio.size) / 16000.0
        max_toks = min(256, max(48, int(dur_s * 12) + 32))
        deadline = time.perf_counter() + self.refine_timeout_s

        with self._infer_lock:
            model = self._model
            if model is None or self.active_model != "canary-1b":
                return "", "", ""
            if self._has_native_canary_sessions():
                try:
                    inner = getattr(model, "asr", model)
                    feats, feat_lens = inner._preprocessor(
                        audio[None, :],
                        np.array([audio.size], dtype=np.int64),
                    )
                    enc_emb, enc_mask = inner._encode(feats, feat_lens)
                    if time.perf_counter() > deadline:
                        raise TimeoutError("Canary encode exceeded refine_timeout_s")
                    eff_src = (
                        self._detect_canary_langs_locked(enc_emb, enc_mask)[0]
                        if src == "auto"
                        else c_src
                    )
                    if want_ast and eff_src == tgt and same_lang_out is not None:
                        same_lang_out.append(True)
                    run_ast = bool(
                        want_ast
                        and eff_src != tgt
                        and self._canary_supports_ast_pair(eff_src, tgt)
                    )
                    pairs = [(eff_src, eff_src), (eff_src, tgt)] if run_ast else [(eff_src, eff_src)]
                    outs = self._decode_canary_encoded_locked(
                        enc_emb,
                        enc_mask,
                        pairs,
                        max_toks,
                        deadline=deadline,
                    )
                    asr_txt = outs[0] if outs else ""
                    ast_raw = outs[1] if (run_ast and len(outs) > 1) else ""
                    ast_clean = (
                        sanitize_subtitle_translation(ast_raw, source_text=asr_txt, target_lang=tgt)
                        if ast_raw
                        else ""
                    )
                    return asr_txt, ast_clean, (tgt if ast_clean else "")
                except TimeoutError:
                    raise
                except Exception as fast_exc:
                    logger.debug("Fast Canary IOBinding path fell back to adapter.recognize: %s", fast_exc)

            asr_txt = str(
                model.recognize(  # type: ignore[union-attr]
                    audio,
                    sample_rate=16000,
                    language=c_src,
                    target_language=c_src,
                )
            ).strip()
            ast_clean = ""
            if want_ast:
                ast_raw = str(
                    model.recognize(  # type: ignore[union-attr]
                        audio,
                        sample_rate=16000,
                        language=c_src,
                        target_language=tgt,
                    )
                ).strip()
                ast_clean = sanitize_subtitle_translation(ast_raw, source_text=asr_txt, target_lang=tgt)
            return asr_txt, ast_clean, (tgt if ast_clean else "")

    def translate_audio_batch_offline(
        self,
        pcm_batch: list[np.ndarray],
        *,
        max_batch_size: int = 4,
    ) -> list[tuple[str, str]]:
        """Duration-sorted dynamic batch translation on Canary-1B-v2 for offline multi-turn jobs."""
        if not pcm_batch or not self.dual_subtitles_enabled:
            return [("", "") for _ in pcm_batch]
        if self._model is None and self.requested_model == "canary-1b" and self._has_canary_fp32():
            self.load()
        src = (self.source_language or "en").strip().lower()
        tgt = (self.target_language or "en").strip().lower()
        if not self._canary_supports_ast_pair(src, tgt):
            return [("", "") for _ in pcm_batch]
        c_src = "unklang" if src == "auto" else src
        b_cap = max(1, min(8, int(max_batch_size)))

        indexed = [
            (i, np.asarray(w, dtype=np.float32).reshape(-1))
            for i, w in enumerate(pcm_batch)
        ]
        valid = [(i, w) for i, w in indexed if w.size >= 8000]
        results: list[tuple[str, str]] = [("", "") for _ in pcm_batch]
        if not valid:
            return results
        valid.sort(key=lambda item: item[1].size)

        with self._infer_lock:
            model = self._model
            if model is None or self.active_model != "canary-1b":
                return results
            native = self._has_native_canary_sessions()
            inner = getattr(model, "asr", model)
            for start in range(0, len(valid), b_cap):
                chunk = valid[start : start + b_cap]
                if native:
                    max_len = max(w.size for _, w in chunk)
                    padded = np.zeros((len(chunk), max_len), dtype=np.float32)
                    lens = np.empty((len(chunk),), dtype=np.int64)
                    for r_i, (_orig_i, w) in enumerate(chunk):
                        padded[r_i, : w.size] = w
                        lens[r_i] = w.size
                    feats, feat_lens = inner._preprocessor(padded, lens)
                    enc_emb, enc_mask = inner._encode(feats, feat_lens)
                    max_toks = min(256, max(48, int((max_len / 16000.0) * 12) + 32))
                    if src == "auto":
                        row_srcs = self._detect_canary_langs_locked(enc_emb, enc_mask)
                    else:
                        row_srcs = [c_src] * len(chunk)
                    active_rows = [
                        r_idx
                        for r_idx, rs in enumerate(row_srcs)
                        if rs != tgt and self._canary_supports_ast_pair(rs, tgt)
                    ]
                    outs = [""] * len(chunk)
                    if active_rows:
                        sub_outs = self._decode_canary_encoded_locked(
                            enc_emb[active_rows],
                            enc_mask[active_rows],
                            [(row_srcs[r_idx], tgt) for r_idx in active_rows],
                            max_toks,
                        )
                        for r_idx, sub_tr in zip(active_rows, sub_outs):
                            outs[r_idx] = sub_tr
                else:
                    raw_outs = model.recognize(  # type: ignore[union-attr]
                        [w for _, w in chunk],
                        sample_rate=16000,
                        language=c_src,
                        target_language=tgt,
                    )
                    outs = [str(x).strip() for x in (raw_outs if isinstance(raw_outs, list) else [raw_outs])]
                for (orig_i, _w), raw_tr in zip(chunk, outs):
                    clean_tr = sanitize_subtitle_translation(raw_tr, target_lang=tgt)
                    if clean_tr:
                        results[orig_i] = (clean_tr, tgt)
        return results

    def refine_audio(self, pcm_16k: np.ndarray, *, deadline: float | None = None) -> str:
        if self._model is None:
            self.load()
        audio = pcm_16k.astype(np.float32, copy=False)
        src = (self.source_language or "en").strip().lower()
        eff_deadline = (time.perf_counter() + self.refine_timeout_s) if deadline is None else deadline
        if self.active_model == "canary-1b":
            asr_txt, _ast, _tgt = self._refine_and_optional_canary_ast(audio, want_ast=False)
            return asr_txt
        with self._infer_lock:
            model = self._model
            active_m = self.active_model
            if model is None:
                return ""
            if active_m in ("cohere-2b", "cohere-nano"):
                if isinstance(model, CohereTranscribeOnnx):
                    text = model.recognize(audio, sample_rate=16000, language=src, deadline=eff_deadline)
                else:
                    text = model.recognize(audio, sample_rate=16000, language=src)  # type: ignore[union-attr]
            else:
                text = model.recognize(audio, sample_rate=16000)  # type: ignore[union-attr]
        return str(text).strip()

    def _can_try_canary_ast(self, pcm_16k: np.ndarray, hint_text: str = "") -> bool:
        if not self.dual_subtitles_enabled:
            return False
        mode = (self.dual_translator or "auto").strip().lower()
        if mode not in ("auto", "canary_ast"):
            return False
        if (
            mode == "auto"
            and self.translation_mode == "bilingual"
            and self.llm_bilingual_fn is not None
        ):
            # In auto bilingual 2-target mode, route to 1-shot bilingual LLM so ANY incoming
            # language (even a 3rd language) cleanly emits both Language 1 and Language 2.
            return False
        if self.active_model != "canary-1b" or self._model is None or pcm_16k.size < 16000:
            return False
        src = (self.source_language or "en").strip().lower()
        tgt = (self.target_language or "en").strip().lower()
        return self._canary_supports_ast_pair(src, tgt, hint_text=hint_text)

    def _run_canary_ast(
        self,
        pcm_16k: np.ndarray,
        polished_text: str,
        *,
        same_lang_out: list[bool] | None = None,
    ) -> tuple[str, str]:
        src = (self.source_language or "en").strip().lower()
        tgt = (self.target_language or "en").strip().lower()
        c_src = "unklang" if src == "auto" else src
        audio = pcm_16k.astype(np.float32, copy=False).reshape(-1)
        dur_s = float(audio.size) / 16000.0
        max_toks = min(256, max(48, int(dur_s * 12) + 32))
        with self._infer_lock:
            model = self._model
            if model is None or self.active_model != "canary-1b":
                return "", ""
            if self._has_native_canary_sessions():
                try:
                    inner = getattr(model, "asr", model)
                    feats, feat_lens = inner._preprocessor(
                        audio[None, :],
                        np.array([audio.size], dtype=np.int64),
                    )
                    enc_emb, enc_mask = inner._encode(feats, feat_lens)
                    eff_src = (
                        self._detect_canary_langs_locked(enc_emb, enc_mask)[0]
                        if src == "auto"
                        else c_src
                    )
                    if eff_src == tgt:
                        if same_lang_out is not None:
                            same_lang_out.append(True)
                        return "", ""
                    if not self._canary_supports_ast_pair(eff_src, tgt):
                        return "", ""
                    outs = self._decode_canary_encoded_locked(enc_emb, enc_mask, [(eff_src, tgt)], max_toks)
                    ast_raw = outs[0] if outs else ""
                except Exception:
                    ast_raw = str(
                        model.recognize(  # type: ignore[union-attr]
                            audio,
                            sample_rate=16000,
                            language=c_src,
                            target_language=tgt,
                        )
                    ).strip()
            else:
                ast_raw = str(
                    model.recognize(  # type: ignore[union-attr]
                        audio,
                        sample_rate=16000,
                        language=c_src,
                        target_language=tgt,
                    )
                ).strip()
        ast_out = sanitize_subtitle_translation(ast_raw, source_text=polished_text, target_lang=tgt)
        if ast_out:
            return ast_out, tgt
        return "", ""

    def _resolve_llm_fn_call_mode(self, fn: Callable[..., str]) -> tuple[int, bool]:
        """Cache inspect.signature dispatch mode ((2=context_lines, 1=4-arg cancel_evt, 0=3-arg), has_allow_same)."""
        cached = self._llm_fn_sig_cache
        if cached is not None and cached[0] is fn:
            return cached[1], cached[2]
        mode = 0
        has_allow_same = False
        try:
            params = inspect.signature(fn).parameters
            has_allow_same = "allow_same_language" in params
            if "context_lines" in params:
                mode = 2
            elif len(params) >= 4:
                mode = 1
        except (ValueError, TypeError):
            mode = 0
            has_allow_same = False
        self._llm_fn_sig_cache = (fn, mode, has_allow_same)
        return mode, has_allow_same

    def _resolve_llm_bi_call_mode(self, fn: Callable[..., tuple[str, str]]) -> int:
        cached = self._llm_bi_sig_cache
        if cached is not None and cached[0] is fn:
            return cached[1]
        mode = 0
        try:
            params = inspect.signature(fn).parameters
            if "context_lines" in params:
                mode = 2
            elif len(params) >= 4:
                mode = 1
        except (ValueError, TypeError):
            mode = 0
        self._llm_bi_sig_cache = (fn, mode)
        return mode

    def _invoke_llm_translate(
        self,
        text: str,
        src: str,
        tgt: str,
        cancel_evt: threading.Event | None = None,
        *,
        allow_same_as_source: bool = False,
    ) -> str:
        fn = self.llm_translate_fn
        if fn is None or not text.strip():
            return ""
        ctx_lines = self._snapshot_tr_context(exclude_text=text)
        call_mode, has_allow_same = self._resolve_llm_fn_call_mode(fn)
        kw: dict[str, Any] = {}
        if call_mode == 2:
            kw["context_lines"] = ctx_lines
        if has_allow_same:
            kw["allow_same_language"] = allow_same_as_source
        try:
            if call_mode >= 1:
                out = fn(text, src, tgt, cancel_evt, **kw)  # type: ignore[call-arg]
            else:
                out = fn(text, src, tgt, **kw)  # type: ignore[call-arg]
        except TypeError:
            self._llm_fn_sig_cache = (fn, 0, False)
            out = fn(text, src, tgt)
        cleaned = sanitize_subtitle_translation(
            out or "",
            source_text=text,
            target_lang=tgt,
            allow_same_as_source=allow_same_as_source,
        )
        if cleaned:
            self._record_tr_context(text)
            return cleaned
        return ""

    def _invoke_llm_bilingual(
        self,
        text: str,
        tgt1: str,
        tgt2: str,
        cancel_evt: threading.Event | None = None,
    ) -> tuple[str, str]:
        fn = self.llm_bilingual_fn
        if fn is None or not text.strip():
            return "", ""
        ctx_lines = self._snapshot_tr_context(exclude_text=text)
        call_mode = self._resolve_llm_bi_call_mode(fn)
        try:
            if call_mode == 2:
                raw_pair = fn(text, tgt1, tgt2, cancel_evt, context_lines=ctx_lines)  # type: ignore[call-arg]
            elif call_mode == 1:
                raw_pair = fn(text, tgt1, tgt2, cancel_evt)  # type: ignore[call-arg]
            else:
                raw_pair = fn(text, tgt1, tgt2)
        except TypeError:
            self._llm_bi_sig_cache = (fn, 0)
            raw_pair = fn(text, tgt1, tgt2)
        if not isinstance(raw_pair, (tuple, list)) or len(raw_pair) < 2:
            return "", ""
        l1 = sanitize_subtitle_translation(
            str(raw_pair[0] or ""),
            source_text=text,
            target_lang=tgt1,
            allow_same_as_source=True,
        )
        l2 = sanitize_subtitle_translation(
            str(raw_pair[1] or ""),
            source_text=text,
            target_lang=tgt2,
            allow_same_as_source=True,
        )
        if l1 or l2:
            self._record_tr_context(text)
        return l1, l2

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

    def _ensure_tr_worker(self) -> bool:
        with self._lock:
            if not self.dual_subtitles_enabled:
                return False
            if (
                self._tr_thread is not None
                and self._tr_thread.is_alive()
                and not self._tr_stop_evt.is_set()
            ):
                return True
            worker_stop = threading.Event()
            self._tr_stop_evt = worker_stop
            if self._tr_cancel_evt.is_set():
                self._tr_cancel_evt = threading.Event()
            th = threading.Thread(
                target=self._tr_loop,
                args=(worker_stop,),
                daemon=True,
                name="rhythm-llm-translator",
            )
            self._tr_thread = th
            th.start()
        return True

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
        with self._lock:
            # Cancel ONLY in-flight translation requests and immediately swap in fresh events
            # so toggling Translate OFF never poisons Pass 2 ONNX _epoch_cancel_evt or strands
            # future toggle-ON jobs even if the old worker is still unwinding a slow HTTP call.
            old_th = self._tr_thread
            old_stop = self._tr_stop_evt
            old_stop.set()
            self._tr_stop_evt = threading.Event()
            self._tr_cancel_evt.set()
            self._tr_cancel_evt = threading.Event()
            self._translated_src_norm.clear()
            self._tr_thread = None
        while True:
            try:
                self._tr_q.get_nowait()
            except queue.Empty:
                break
        if old_th is not None and old_th.is_alive():
            try:
                self._tr_q.put_nowait(None)
            except queue.Full:
                pass
            old_th.join(timeout=1.5)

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

    def _emit_translated(
        self,
        entry_idx: int,
        translated: str,
        lang_code: str,
        job_epoch: int,
        *,
        primary_text: str = "",
        primary_lang: str = "",
        tr_mode: str = "",
    ) -> None:
        cb = self.on_translated
        if cb is None:
            return
        if self._accepts_extra_arg(cb, 7):
            eff_mode = (tr_mode or self.translation_mode or "bilingual").strip().lower()
            cb(
                entry_idx,
                primary_text,
                primary_lang,
                translated,
                lang_code,
                eff_mode,
                job_epoch,
            )  # type: ignore[call-arg]
        elif self._accepts_extra_arg(cb, 4):
            cb(entry_idx, translated or primary_text, lang_code or primary_lang, job_epoch)  # type: ignore[call-arg]
        else:
            cb(entry_idx, translated or primary_text, lang_code or primary_lang)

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
            self._q.put_nowait((-1, None, 0.0, "", ep, ce, None))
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
        vocab_rules: Any = None,
    ) -> bool:
        if pcm_16k.size < 16000:
            return False
        if not (self._thread and self._thread.is_alive()):
            self.start()
        with self._lock:
            ep = self._turn_epoch
            ce = self._epoch_cancel_evt
        try:
            self._q.put_nowait(
                (entry_index, pcm_16k.copy(), float(raw_s), str(pass1_text), ep, ce, vocab_rules)
            )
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
        if not clean or cancel_evt.is_set():
            return False
        with self._lock:
            if (
                not self.dual_subtitles_enabled
                or cancel_evt.is_set()
                or int(job_epoch) != self._turn_epoch
            ):
                return False
            tr_mode = (self.translation_mode or "bilingual").strip().lower()
            use_bilingual = tr_mode == "bilingual" and self.llm_bilingual_fn is not None
            if not use_bilingual and self.llm_translate_fn is None:
                return False
            mode = (self.dual_translator or "auto").strip().lower()
            if mode not in ("auto", "local_llm"):
                return False
            src = (self.source_language or "en").strip().lower()
            tgt1 = (self.target_language or "en").strip().lower()
            tgt2 = (self.target_language_secondary or "es").strip().lower()
            if not use_bilingual and tr_mode != "single":
                if src != "auto" and src == tgt1:
                    return False
            eff_src = "auto" if (use_bilingual or tr_mode == "single") else src
            if not self._mark_translated_source_locked(int(entry_index), clean):
                return False
            tr_ce = self._tr_cancel_evt
            tr_gen = self._tr_cfg_gen
        if not self._ensure_tr_worker():
            return False
        payload = (
            int(entry_index),
            clean,
            eff_src,
            tgt1,
            tgt2,
            tr_mode,
            bool(use_bilingual),
            int(job_epoch),
            int(tr_gen),
            tr_ce,
        )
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
            ce = self._tr_cancel_evt
        return self._enqueue_llm_translation(int(entry_index), text, ep, ce)

    def submit_draft_translation(self, entry_index: int, pass1_text: str) -> bool:
        """Speculatively start LLM translation on Pass 1 text when translator queue is idle.

        If Pass 2 later produces identical normalized source text, _mark_translated_source()
        suppresses duplicate re-translation, avoiding Line-2 flicker and hiding Pass 2 lag.
        """
        if not self.dual_subtitles_enabled or self._tr_q.qsize() > 0:
            return False
        mode = (self.dual_translator or "auto").strip().lower()
        if mode == "canary_ast":
            return False
        if (
            mode == "auto"
            and self.requested_model == "canary-1b"
            and not (self.translation_mode == "bilingual" and self.llm_bilingual_fn is not None)
        ):
            src = (self.source_language or "en").strip().lower()
            tgt = (self.target_language or "en").strip().lower()
            if self._canary_supports_ast_pair(src, tgt, hint_text=pass1_text):
                return False
        return self.submit_text_translation(entry_index, pass1_text)

    def _tr_loop(self, stop_evt: threading.Event | None = None) -> None:
        my_stop = stop_evt if stop_evt is not None else self._tr_stop_evt
        while not my_stop.is_set():
            try:
                item = self._tr_q.get(timeout=0.5)
            except queue.Empty:
                continue
            if item is None:
                if my_stop.is_set():
                    break
                continue
            (
                entry_idx,
                src_text,
                src_lang,
                tgt_lang,
                tgt_lang_2,
                tr_mode,
                use_bilingual,
                job_epoch,
                tr_gen,
                cancel_evt,
            ) = item
            if (
                my_stop.is_set()
                or cancel_evt.is_set()
                or not self.dual_subtitles_enabled
                or job_epoch != self.current_epoch()
                or tr_gen != self.current_tr_gen()
            ):
                if self.debug_attribution_trace and self.on_telemetry is not None:
                    try:
                        self.on_telemetry(
                            "translation_trace",
                            {
                                "entry_idx": int(entry_idx),
                                "epoch": int(job_epoch),
                                "stage": "dropped_stale_epoch",
                                "mode": tr_mode,
                                "src_lang": src_lang,
                                "tgt_lang": tgt_lang,
                            },
                        )
                    except Exception:
                        pass
                continue
            try:
                t_tr0 = time.perf_counter()
                pri_txt = ""
                pri_lg = ""
                sec_txt = ""
                sec_lg = ""
                emit_mode = tr_mode
                if use_bilingual:
                    l1, l2 = self._invoke_llm_bilingual(
                        src_text,
                        tgt_lang,
                        tgt_lang_2,
                        cancel_evt=cancel_evt,
                    )
                    pri_txt, pri_lg = l1, tgt_lang
                    if tgt_lang == tgt_lang_2:
                        emit_mode = "single"
                    else:
                        sec_txt, sec_lg = l2, tgt_lang_2
                elif tr_mode == "single":
                    pri_txt = self._invoke_llm_translate(
                        src_text,
                        src_lang,
                        tgt_lang,
                        cancel_evt=cancel_evt,
                        allow_same_as_source=True,
                    )
                    pri_lg = tgt_lang
                else:
                    sec_txt = self._invoke_llm_translate(
                        src_text,
                        src_lang,
                        tgt_lang,
                        cancel_evt=cancel_evt,
                    )
                    sec_lg = tgt_lang
                tr_ms = (time.perf_counter() - t_tr0) * 1000.0
                has_output = bool(pri_txt or sec_txt)
                if (
                    has_output
                    and not my_stop.is_set()
                    and not cancel_evt.is_set()
                    and self.dual_subtitles_enabled
                    and job_epoch == self.current_epoch()
                    and tr_gen == self.current_tr_gen()
                    and self.on_translated is not None
                ):
                    if self.debug_attribution_trace and self.on_telemetry is not None:
                        try:
                            self.on_telemetry(
                                "translation_trace",
                                {
                                    "entry_idx": int(entry_idx),
                                    "epoch": int(job_epoch),
                                    "stage": "local_llm",
                                    "mode": emit_mode,
                                    "src_lang": src_lang,
                                    "tgt_lang": tgt_lang,
                                    "tgt_lang_2": sec_lg,
                                    "latency_ms": round(tr_ms, 1),
                                    "source_text": src_text,
                                    "primary_text": pri_txt,
                                    "translated_text": sec_txt or pri_txt,
                                },
                            )
                        except Exception:
                            pass
                    self._emit_translated(
                        entry_idx,
                        sec_txt,
                        sec_lg,
                        job_epoch,
                        primary_text=pri_txt,
                        primary_lang=pri_lg,
                        tr_mode=emit_mode,
                    )
                elif has_output and self.debug_attribution_trace and self.on_telemetry is not None:
                    try:
                        self.on_telemetry(
                            "translation_trace",
                            {
                                "entry_idx": int(entry_idx),
                                "epoch": int(job_epoch),
                                "stage": "dropped_stale_epoch",
                                "mode": emit_mode,
                                "src_lang": src_lang,
                                "tgt_lang": tgt_lang,
                                "latency_ms": round(tr_ms, 1),
                            },
                        )
                    except Exception:
                        pass
            except InterruptedError:
                pass
            except Exception as tr_exc:
                logger.warning("LLM subtitle translation skipped for entry %d: %s", entry_idx, tr_exc)

    def _loop(self) -> None:
        while not self._stop_evt.is_set():
            try:
                item = self._q.get(timeout=0.5)
            except queue.Empty:
                continue
            if item is None:
                break
            if len(item) == 7:
                entry_idx, pcm_16k, raw_s, pass1_text, job_epoch, cancel_evt, vocab_rules = item
            else:
                entry_idx, pcm_16k, raw_s, pass1_text, job_epoch, cancel_evt = item
                vocab_rules = None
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
                precomputed_ast = ""
                precomputed_tgt = ""
                joint_same_lang: list[bool] = []
                timed_out = False
                want_joint_canary_ast = (
                    self.active_model == "canary-1b"
                    and self.dual_subtitles_enabled
                    and self.on_translated is not None
                    and self._can_try_canary_ast(pcm_16k, hint_text=pass1_text)
                )
                try:
                    if want_joint_canary_ast:
                        polished, precomputed_ast, precomputed_tgt = self._refine_and_optional_canary_ast(
                            pcm_16k,
                            want_ast=True,
                            same_lang_out=joint_same_lang,
                        )
                    else:
                        polished = self.refine_audio(pcm_16k)
                except TimeoutError as to_exc:
                    timed_out = True
                    polished = ""
                    precomputed_ast = ""
                    logger.warning(
                        "2nd-pass refine timed out for entry %d (limit=%.1fs); keeping Pass 1: %s",
                        entry_idx,
                        self.refine_timeout_s,
                        to_exc,
                    )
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
                if not timed_out and infer_ms > (self.refine_timeout_s * 1000.0):
                    timed_out = True
                    polished = ""
                    precomputed_ast = ""
                    logger.warning(
                        "2nd-pass refine exceeded timeout budget for entry %d (%.0f ms > %.0f ms); keeping Pass 1",
                        entry_idx,
                        infer_ms,
                        self.refine_timeout_s * 1000.0,
                    )
                if timed_out and self.on_telemetry is not None:
                    try:
                        self.on_telemetry(
                            "refiner_timeout",
                            {
                                "entry_idx": int(entry_idx),
                                "infer_ms": round(infer_ms, 1),
                                "timeout_s": round(self.refine_timeout_s, 2),
                            },
                        )
                    except Exception:
                        pass
                if self._stop_evt.is_set() or cancel_evt.is_set() or job_epoch != self.current_epoch():
                    continue
                # Guard against severe Pass 2 truncation or runaway hallucination vs. Pass 1
                if polished and pass1_text:
                    p1_words = len(pass1_text.split())
                    p2_words = len(polished.split())
                    is_en = (self.source_language or "en").strip().lower() == "en"
                    outlier = False
                    if p1_words >= 6 and (p2_words < int(p1_words * 0.35) or p2_words > int(p1_words * 3.5)):
                        outlier = True
                    elif is_en and 1 <= p1_words < 6 and p2_words > max(p1_words * 3 + 4, 12):
                        outlier = True
                    elif is_en and p1_words >= 4 and p2_words < 2:
                        outlier = True
                    if outlier:
                        logger.warning(
                            "Rejected Pass 2 outlier for entry %d (pass1=%d words, pass2=%d words); keeping Pass 1",
                            entry_idx,
                            p1_words,
                            p2_words,
                        )
                        polished = ""
                    elif not passes_refiner_diff_guard(
                        pass1_text,
                        polished,
                        min_retention=self.min_word_retention,
                        source_language=self.source_language,
                        rules=vocab_rules,
                    ):
                        logger.warning(
                            "Rejected Pass 2 over-rewrite for entry %d (below min_word_retention=%.2f); keeping Pass 1",
                            entry_idx,
                            self.min_word_retention,
                        )
                        polished = ""
                if polished and self.on_refined:
                    self._emit_refined(entry_idx, polished, job_epoch)
                tr_source_text = polished or pass1_text
                if tr_source_text and self.dual_subtitles_enabled and self.on_translated is not None:
                    mode = (self.dual_translator or "auto").strip().lower()
                    handled_ast = bool(joint_same_lang and not timed_out)
                    if handled_ast:
                        self._record_tr_context(tr_source_text)
                    if precomputed_ast and precomputed_tgt:
                        if (
                            not self._stop_evt.is_set()
                            and not cancel_evt.is_set()
                            and job_epoch == self.current_epoch()
                        ):
                            self._mark_translated_source(entry_idx, tr_source_text)
                            self._record_tr_context(tr_source_text)
                            if self.debug_attribution_trace and self.on_telemetry is not None:
                                try:
                                    self.on_telemetry(
                                        "translation_trace",
                                        {
                                            "entry_idx": int(entry_idx),
                                            "epoch": int(job_epoch),
                                            "stage": "joint_canary_ast",
                                            "mode": "canary_ast",
                                            "src_lang": self.source_language,
                                            "tgt_lang": precomputed_tgt,
                                            "latency_ms": round(infer_ms, 1),
                                            "source_text": tr_source_text,
                                            "translated_text": precomputed_ast,
                                        },
                                    )
                                except Exception:
                                    pass
                            if self.translation_mode == "single":
                                self._emit_translated(
                                    entry_idx,
                                    "",
                                    "",
                                    job_epoch,
                                    primary_text=precomputed_ast,
                                    primary_lang=precomputed_tgt,
                                    tr_mode="single",
                                )
                            else:
                                self._emit_translated(entry_idx, precomputed_ast, precomputed_tgt, job_epoch)
                            handled_ast = True
                    elif not handled_ast and mode in ("auto", "canary_ast") and self._can_try_canary_ast(
                        pcm_16k, hint_text=tr_source_text
                    ):
                        try:
                            t_ast0 = time.perf_counter()
                            ast_same_lang: list[bool] = []
                            ast_out, tgt_code = self._run_canary_ast(
                                pcm_16k,
                                tr_source_text,
                                same_lang_out=ast_same_lang,
                            )
                            ast_ms = (time.perf_counter() - t_ast0) * 1000.0
                            if ast_same_lang:
                                self._record_tr_context(tr_source_text)
                                handled_ast = True
                            elif (
                                ast_out
                                and tgt_code
                                and not self._stop_evt.is_set()
                                and not cancel_evt.is_set()
                                and job_epoch == self.current_epoch()
                            ):
                                self._mark_translated_source(entry_idx, tr_source_text)
                                self._record_tr_context(tr_source_text)
                                if self.debug_attribution_trace and self.on_telemetry is not None:
                                    try:
                                        self.on_telemetry(
                                            "translation_trace",
                                            {
                                                "entry_idx": int(entry_idx),
                                                "epoch": int(job_epoch),
                                                "stage": "canary_ast",
                                                "mode": "canary_ast",
                                                "src_lang": self.source_language,
                                                "tgt_lang": tgt_code,
                                                "latency_ms": round(ast_ms, 1),
                                                "source_text": tr_source_text,
                                                "translated_text": ast_out,
                                            },
                                        )
                                    except Exception:
                                        pass
                                if self.translation_mode == "single":
                                    self._emit_translated(
                                        entry_idx,
                                        "",
                                        "",
                                        job_epoch,
                                        primary_text=ast_out,
                                        primary_lang=tgt_code,
                                        tr_mode="single",
                                    )
                                else:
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
