"""Rhythm-ASR OLED Overlay (Low-Latency Streaming, Speaker ID + VAD, 2nd-Pass Refiner).

Launch:
  pythonw.exe overlay_app.py             # quiet tray start (ideal for Windows Startup)
  pythonw.exe overlay_app.py --settings  # opens Settings panel visibly (Start Menu)

Hotkeys:
  Ctrl+Alt+S : Pause / Resume live captions
  Ctrl+Alt+L : Lock / Unlock click-through overlay (flashes box frame on unlock)
  Ctrl+Alt+H : Hide / Show overlay
  Ctrl+Alt+C : Copy recent transcript lines to clipboard
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import ctypes
import gc
import logging
import math
import queue
import subprocess
import sys
import threading
import time
from collections import OrderedDict, deque
from dataclasses import asdict, replace as dc_replace
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from urllib.parse import quote

import numpy as np
import soxr
from PySide6.QtCore import (
    QAbstractNativeEventFilter,
    QEasingCurve,
    QObject,
    QPoint,
    QPointF,
    QRect,
    QRectF,
    Qt,
    QThread,
    QTimer,
    QUrl,
    QVariantAnimation,
    Signal,
)
from PySide6.QtGui import (
    QAction,
    QColor,
    QCursor,
    QDesktopServices,
    QFont,
    QFontMetricsF,
    QGuiApplication,
    QIcon,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtWidgets import (
    QApplication,
    QMenu,
    QSystemTrayIcon,
    QWidget,
)

from engine import SAMPLE_RATE, ParakeetUnifiedEngine
from gui_config import (
    OverlayConfig,
    apply_look_preset,
    apply_model_preset,
    detect_gpu_vram_mb,
    load_config,
    save_config,
)
from idle_watchdog import SustainedAudioTracker, should_auto_stop_idle
from pass3_refiner import Pass3ApplyResult, Pass3JobResult, Pass3Refiner, copyedit_pass3_block_llm
from pass3a_acoustic import Pass3AAcousticRedecoder, Pass3AJobResult, effective_pass3a_min_retention
from pass3b_speaker import Pass3BSpeakerReclusterer, Pass3BSweepResult
from refiner import DEFAULT_REFINER_DIR, TranscriptRefiner
from replay_clip import AudioRingBuffer, RollingAudioSlotRing, save_replay_clip_files
from settings_window import (
    CatchMeUpDialog,
    PairApprovalDialog,
    SaveTranscriptDialog,
    SettingsWindow,
    TranscriptAnalyzerDialog,
)
from speaker_id import SpeakerDiarizer, speaker_color
from telemetry import TelemetryLogger
from text_format import (
    CaptionBuffer,
    DisplayLine,
    KeywordAlertTracker,
    KeywordWatchMatcher,
    TranscriptLogger,
    apply_custom_vocab,
    compile_keyword_watch,
    extract_log_speaker,
    format_polished_words,
)
from transcript_analyzer import (
    DEFAULT_OLLAMA_URL,
    AnalysisOptions,
    ensure_local_ollama_running,
    run_catch_me_up,
    translate_utterance_llm,
    validate_catch_me_up_lines,
)
from ui_theme import UI_THEMES, build_stylesheet
from web_bridge import DEFAULT_HOSTED_ORIGINS, LocalWebBridge

APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "models" / "parakeet-unified-en-0.6b-streaming-240ms"
TRANSCRIPTS_DIR = APP_DIR / "transcripts"
LOG_FILE = APP_DIR / "rhythm-asr.log"
INSTANCE_KEY = "RhythmASR-Overlay-v1"
ERROR_ALREADY_EXISTS = 183
_INSTANCE_MUTEX = None

STATE_COLORS = {
    "off": "#7A818A",
    "loading": "#E0A526",
    "live": "#2EB872",
    "error": "#E0483E",
}

WM_HOTKEY = 0x0312
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_NOREPEAT = 0x4000
HK_TOGGLE = 1
HK_LOCK = 2
HK_VISIBLE = 3
HK_COPY = 4
HK_REPLAY = 5
HK_RECAP = 6

logger = logging.getLogger("parakeet_overlay")


def _setup_logging() -> None:
    handlers: list[logging.Handler] = [
        RotatingFileHandler(LOG_FILE, maxBytes=1_000_000, backupCount=2, encoding="utf-8")
    ]
    if sys.stderr is not None:
        handlers.append(logging.StreamHandler())
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=handlers,
    )

    def _log_uncaught(exc_type, exc_value, exc_tb) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_tb)
            return
        logger.error("Uncaught exception", exc_info=(exc_type, exc_value, exc_tb))

    def _log_thread_exc(args) -> None:
        logger.error(
            "Uncaught thread exception in %s",
            getattr(args.thread, "name", "unknown"),
            exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
        )

    sys.excepthook = _log_uncaught
    threading.excepthook = _log_thread_exc


def _make_font(cfg: OverlayConfig, scale: float = 1.0) -> QFont:
    font = QFont(cfg.font_family)
    px = max(11, int(round(int(cfg.font_size) * float(scale))))
    font.setPixelSize(px)
    font.setBold(cfg.bold)
    font.setItalic(cfg.italic)
    font.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    font.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
    return font


def _effect_margin(cfg: OverlayConfig) -> float:
    return cfg.outline_width + max(0.0, cfg.shadow_offset) + cfg.shadow_softness * 1.5 + 4.0


def _gaussian_blur_alpha(alpha_2d: np.ndarray, sigma_px: float) -> np.ndarray:
    """Fast separable 1D Gaussian blur over a float32 HxW alpha mask (zero extra deps)."""
    if sigma_px <= 0.25:
        return alpha_2d
    radius = max(1, min(18, int(math.ceil(sigma_px * 2.5))))
    xs = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (xs / float(sigma_px)) ** 2)
    kernel /= float(kernel.sum())

    h, w = alpha_2d.shape
    pad_x = np.pad(alpha_2d, ((0, 0), (radius, radius)), mode="constant")
    tmp = np.zeros((h, w), dtype=np.float32)
    for idx, weight in enumerate(kernel):
        tmp += float(weight) * pad_x[:, idx : idx + w]

    pad_y = np.pad(tmp, ((radius, radius), (0, 0)), mode="constant")
    out = np.zeros((h, w), dtype=np.float32)
    for idx, weight in enumerate(kernel):
        out += float(weight) * pad_y[idx : idx + h, :]
    return out


def _block_height(cfg: OverlayConfig) -> int:
    fm = QFontMetricsF(_make_font(cfg))
    tr_view = str(getattr(cfg, "translation_view", "per_turn") or "per_turn").strip().lower()
    min_lines = (
        2
        if (getattr(cfg, "dual_subtitles_enabled", False) and tr_view in ("per_turn", "split_docs"))
        else 1
    )
    lines = max(min_lines, int(cfg.max_lines))
    return int(
        fm.height()
        + (lines - 1) * fm.height() * cfg.line_spacing
        + 2 * cfg.padding_y
        + 2 * _effect_margin(cfg)
        + 16
    )


def _make_anim(parent: QObject, duration: int, on_val) -> QVariantAnimation:
    anim = QVariantAnimation(parent)
    anim.setDuration(max(1, duration))
    anim.setEasingCurve(QEasingCurve.Type.OutCubic)
    anim.valueChanged.connect(on_val)
    return anim


def _make_tray_icon(state: str) -> QIcon:
    icon = QIcon()
    color = QColor(STATE_COLORS.get(state, STATE_COLORS["off"]))
    for size in (16, 20, 24, 32, 48):
        pm = QPixmap(size, size)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(color)
        rect = QRectF(0.5, size * 0.14, size - 1, size * 0.72)
        p.drawRoundedRect(rect, size * 0.18, size * 0.18)
        f = QFont("Segoe UI")
        f.setPixelSize(max(7, int(size * 0.42)))
        f.setBold(True)
        p.setFont(f)
        p.setPen(QColor("white"))
        p.drawText(rect, Qt.AlignmentFlag.AlignCenter, "CC")
        p.end()
        icon.addPixmap(pm)
    return icon


def _bring_window_front(widget: QWidget) -> None:
    widget.showNormal()
    widget.show()
    widget.raise_()
    widget.activateWindow()
    if sys.platform == "win32":
        try:
            hwnd = int(widget.winId())
            user32 = ctypes.windll.user32
            SWP_NOMOVE = 0x0002
            SWP_NOSIZE = 0x0001
            HWND_TOPMOST = -1
            HWND_NOTOPMOST = -2
            user32.SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE)
            if not bool(widget.windowFlags() & Qt.WindowType.WindowStaysOnTopHint):
                user32.SetWindowPos(hwnd, HWND_NOTOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE)
        except Exception:
            pass


# PortAudio (pyaudiowpatch) Pa_Initialize/Pa_Terminate/Pa_OpenStream are not thread-safe on Windows WASAPI.
# Serialize all PortAudio lifecycle & enumeration calls under this lock; never hold during blocking stream.read().
_PORTAUDIO_LOCK = threading.Lock()


@contextlib.contextmanager
def _portaudio_session():
    """Serialize PortAudio Pa_Initialize() and Pa_Terminate() under _PORTAUDIO_LOCK."""
    import pyaudiowpatch as pyaudio

    with _PORTAUDIO_LOCK:
        p = pyaudio.PyAudio()
    try:
        yield p
    finally:
        with _PORTAUDIO_LOCK:
            try:
                p.terminate()
            except Exception:
                pass


def list_loopback_names() -> list[str]:
    names: list[str] = []
    try:
        import pyaudiowpatch as pyaudio

        with _PORTAUDIO_LOCK:
            p = pyaudio.PyAudio()
            try:
                for dev in p.get_loopback_device_info_generator():
                    names.append(str(dev["name"]))
            finally:
                p.terminate()
    except Exception as exc:
        logger.warning("Could not enumerate loopback devices: %s", exc)
    return names


def _select_loopback_device(p, wanted_device: str) -> dict | None:
    """Resolve requested loopback device by substring, falling back to Windows default output."""
    import pyaudiowpatch as pyaudio

    wasapi = p.get_host_api_info_by_type(pyaudio.paWASAPI)
    default_idx = int(wasapi.get("defaultOutputDevice", -1))
    default_out = (
        p.get_device_info_by_index(default_idx)
        if default_idx >= 0
        else {"name": ""}
    )
    target = None
    default_loopback = None
    wanted = (wanted_device or "").strip().lower()
    default_name_l = str(default_out.get("name", "")).lower()
    for dev in p.get_loopback_device_info_generator():
        name_l = str(dev["name"]).lower()
        if default_loopback is None and default_name_l and default_name_l in name_l:
            default_loopback = dev
        if wanted and wanted in name_l:
            target = dev
            break
    return target if target is not None else default_loopback


class IdleSilenceGate:
    """Gates ASR GPU steps during prolonged silence while retaining a 0.35s pre-roll buffer."""

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        rms_thresh: float = 0.0025,
        sleep_after_s: float = 1.0,
        preroll_s: float = 0.35,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.rms_thresh = float(rms_thresh)
        self.sleep_after_s = float(sleep_after_s)
        self.max_preroll_samples = max(1, int(round(preroll_s * sample_rate)))
        self._preroll: deque[np.ndarray] = deque()
        self._preroll_len: int = 0
        self.silent_s: float = 0.0
        self.sleeping: bool = False

    def reset(self) -> None:
        self._preroll.clear()
        self._preroll_len = 0
        self.silent_s = 0.0
        self.sleeping = False

    def _push_preroll(self, pcm: np.ndarray) -> None:
        self._preroll.append(pcm)
        self._preroll_len += pcm.size
        while self._preroll_len > self.max_preroll_samples and len(self._preroll) > 1:
            dropped = self._preroll.popleft()
            self._preroll_len -= dropped.size

    def process(self, pcm_16k: np.ndarray) -> tuple[str, np.ndarray]:
        """Return (action, audio): 'feed' (active/woke), 'flush' (enter sleep), or 'skip' (asleep)."""
        if pcm_16k.size == 0:
            return ("skip", pcm_16k)
        flat = pcm_16k if pcm_16k.ndim == 1 else pcm_16k.reshape(-1)
        rms = math.sqrt(float(np.dot(flat, flat)) / float(flat.size))
        if rms >= self.rms_thresh:
            self.silent_s = 0.0
            if self.sleeping:
                self.sleeping = False
                if self._preroll:
                    parts = list(self._preroll)
                    parts.append(pcm_16k)
                    self._preroll.clear()
                    self._preroll_len = 0
                    return ("feed", np.concatenate(parts))
                return ("feed", pcm_16k)
            return ("feed", pcm_16k)

        self.silent_s += pcm_16k.size / float(self.sample_rate)
        if self.sleeping:
            self._push_preroll(pcm_16k)
            return ("skip", pcm_16k)
        if self.silent_s >= self.sleep_after_s:
            self.sleeping = True
            self._preroll.clear()
            self._preroll_len = 0
            self._push_preroll(pcm_16k)
            return ("flush", pcm_16k)
        return ("feed", pcm_16k)


class StandbyAudioWatchdog(QObject):
    """0-VRAM WASAPI loopback RMS monitor that reminds the user when sustained audio resumes."""

    audio_reminder = Signal(str, float)  # device_label, sustained_s

    def __init__(self, cfg: OverlayConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self._stop_evt: threading.Event | None = None
        self._thread: threading.Thread | None = None
        self._active_device: str = ""
        self.running: bool = False
        self._tracker_lock = threading.Lock()
        self._tracker = SustainedAudioTracker(
            remind_s=float(cfg.standby_audio_remind_s),
            cooldown_s=float(cfg.standby_audio_cooldown_min) * 60.0,
        )

    def start(self, *, clear_cooldown: bool = True) -> None:
        if self.running or not self.cfg.standby_audio_remind_enabled:
            return
        with self._tracker_lock:
            self._tracker.configure(
                remind_s=float(self.cfg.standby_audio_remind_s),
                cooldown_s=float(self.cfg.standby_audio_cooldown_min) * 60.0,
            )
            self._tracker.reset(clear_cooldown=clear_cooldown)
        self._active_device = self.cfg.device or ""
        stop_evt = threading.Event()
        self._stop_evt = stop_evt
        self.running = True
        self._thread = threading.Thread(
            target=self._run,
            args=(stop_evt,),
            daemon=True,
            name="rhythm-standby-watchdog",
        )
        self._thread.start()

    def stop(self) -> None:
        self.running = False
        stop_evt = self._stop_evt
        self._stop_evt = None
        if stop_evt is not None:
            stop_evt.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None
        with self._tracker_lock:
            self._tracker.reset(clear_cooldown=False)

    def configure_live(self) -> None:
        with self._tracker_lock:
            self._tracker.configure(
                remind_s=float(self.cfg.standby_audio_remind_s),
                cooldown_s=float(self.cfg.standby_audio_cooldown_min) * 60.0,
            )
        if self.running and (self.cfg.device or "") != self._active_device:
            self.stop()
            self.start(clear_cooldown=False)

    def _run(self, stop_evt: threading.Event) -> None:
        import pyaudiowpatch as pyaudio

        while not stop_evt.is_set():
            try:
                with _portaudio_session() as p:
                    stream = None
                    try:
                        with _PORTAUDIO_LOCK:
                            target = _select_loopback_device(p, self.cfg.device)
                            if target is None:
                                raise OSError("Standby loopback audio device unavailable.")
                            sr = max(8000, int(target["defaultSampleRate"]))
                            ch = max(1, int(target["maxInputChannels"]))
                            frames = max(1, int(round(0.05 * sr)))  # ~50 ms blocks, ~0.1% CPU, 0 VRAM
                            dt_s = float(frames) / float(sr)
                            label = str(target["name"])
                            stream = p.open(
                                format=pyaudio.paFloat32,
                                channels=ch,
                                rate=sr,
                                input=True,
                                input_device_index=int(target["index"]),
                                frames_per_buffer=frames,
                            )
                        while not stop_evt.is_set():
                            raw = stream.read(frames, exception_on_overflow=False)
                            pcm = np.frombuffer(raw, dtype=np.float32)
                            if pcm.size == 0:
                                continue
                            rms = math.sqrt(float(np.dot(pcm, pcm)) / float(pcm.size))
                            with self._tracker_lock:
                                triggered = self._tracker.update(rms, dt_s, time.monotonic())
                                remind_s = float(self._tracker.remind_s)
                            if triggered and not stop_evt.is_set():
                                self.audio_reminder.emit(label, remind_s)
                    finally:
                        if stream is not None:
                            with _PORTAUDIO_LOCK:
                                try:
                                    stream.stop_stream()
                                except Exception:
                                    pass
                                try:
                                    stream.close()
                                except Exception:
                                    pass
            except (OSError, RuntimeError, LookupError):
                if stop_evt.is_set():
                    break
                with self._tracker_lock:
                    self._tracker.reset(clear_cooldown=False)
                if stop_evt.wait(2.5):
                    break
            except Exception as exc:
                logger.warning("Standby audio watchdog error: %s", exc)
                if stop_evt.wait(5.0):
                    break
        if self._stop_evt is stop_evt:
            self.running = False


class CaptureWorker(QObject):
    """Runs low-latency WASAPI loopback capture (5/10/25 ms) + ParakeetUnifiedEngine + SpeakerDiarizer."""

    caption_update = Signal(list, str, str)  # committed words, pending word, speaker_id
    speakers_changed = Signal()
    state_changed = Signal(str, str)         # off | loading | live | error, detail
    idle_auto_stopped = Signal(float, int)   # continuous silent seconds reached timeout, session_gen

    MAX_UTTERANCE_SAMPLES = 18 * SAMPLE_RATE
    PRE_ROLL_S = 0.22
    MID_STREAM_TRIM_TAIL_S = 0.14

    @staticmethod
    def trim_refiner_silence(
        pcm_16k: np.ndarray,
        margin_s: float = 0.15,
        rms_thresh: float = 0.004,
        expected_words: int = 0,
    ) -> np.ndarray:
        """Trim excess leading/trailing dead air while preserving quiet speech and safety margins."""
        wav = pcm_16k.astype(np.float32, copy=False).reshape(-1)
        frame = 320  # 20 ms at 16 kHz
        min_keep = SAMPLE_RATE  # match TranscriptRefiner.submit() >= 1.0 s floor
        if wav.size <= min_keep + 2 * frame:
            return wav
        n_frames = wav.size // frame
        if n_frames <= 4:
            return wav
        framed = wav[: n_frames * frame].reshape(n_frames, frame)
        rms = np.sqrt(np.mean(framed * framed, axis=1))
        # Adaptive floor protects quiet speakers (-43 to -60 dBFS) from over-trimming
        # while staying identical to rms_thresh on normal/loud audio.
        peak_rms = float(np.percentile(rms, 95))
        eff_thresh = min(float(rms_thresh), max(0.0006, 0.18 * peak_rms))
        active = np.flatnonzero(rms >= eff_thresh)
        if active.size == 0:
            return wav
        margin = int(round(margin_s * SAMPLE_RATE))
        start = max(0, int(active[0]) * frame - margin)
        end = min(wav.size, (int(active[-1]) + 1) * frame + margin)
        if (end - start) < min_keep:
            return wav
        if expected_words >= 6 and (end - start) < int(wav.size * 0.50):
            return wav
        return wav[start:end]

    def __init__(self, cfg: OverlayConfig, diarizer: SpeakerDiarizer) -> None:
        super().__init__()
        self.cfg = cfg
        self.diarizer = diarizer
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._sp_load_thread: threading.Thread | None = None
        self._engine: ParakeetUnifiedEngine | None = None
        self._loaded_provider: str = ""
        self._engine_cfg_lock = threading.Lock()
        self._pending_engine_cfg: tuple[int, int, bool] | None = None
        self._utt_lock = threading.Lock()
        self._utt_chunks: deque[np.ndarray] = deque()
        self._utt_len: int = 0
        self.replay_buf = AudioRingBuffer(
            enabled=bool(cfg.replay_buffer_enabled),
            seconds=int(cfg.replay_buffer_seconds),
            sample_rate=SAMPLE_RATE,
        )
        self.pass3_audio_ring = RollingAudioSlotRing(
            enabled=bool(
                cfg.pass3_refiner_enabled
                or (cfg.pass3_speaker_recluster_enabled and cfg.speaker_id_enabled)
                or (cfg.pass3_acoustic_redecode_enabled and cfg.refiner_enabled)
            ),
            sample_rate=SAMPLE_RATE,
        )
        self._active_label: str = ""
        self._active_sp_tag: str = ""
        self._active_block_ms: int = 10
        self.session_gen: int = 0
        self.running = False

    def take_utterance_audio(
        self,
        keep_tail_s: float = PRE_ROLL_S,
        trim_tail_s: float = 0.0,
    ) -> np.ndarray:
        """Pop accumulated 16 kHz mono audio, keeping a short pre-roll for the next turn.

        On mid-stream flushes, `trim_tail_s` holds back the trailing Pass 1 emit-lag slice
        from the outgoing chunk (keeping >= 1.0 s intact) so adjacent Pass 2 jobs don't repeat
        the same 2-word boundary.
        """
        with self._utt_lock:
            if not self._utt_chunks:
                return np.zeros(0, dtype=np.float32)
            audio = np.concatenate(self._utt_chunks)
            self._utt_chunks.clear()
            self._utt_len = 0
            tail_n = int(round(max(0.0, float(keep_tail_s)) * SAMPLE_RATE))
            if tail_n > 0 and audio.size > 0:
                keep_n = min(audio.size, tail_n)
                tail = audio[-keep_n:].copy()
                self._utt_chunks.append(tail)
                self._utt_len = tail.size
            trim_n = int(round(max(0.0, float(trim_tail_s)) * SAMPLE_RATE))
            if trim_n > 0 and (audio.size - trim_n) >= SAMPLE_RATE:
                audio = audio[:-trim_n]
            return audio

    def clear_utterance_audio(self) -> None:
        """Discard all buffered utterance audio including any pre-roll tail."""
        self.take_utterance_audio(keep_tail_s=0.0)

    def _push_utterance_audio(self, pcm_16k: np.ndarray) -> None:
        if pcm_16k.size == 0:
            return
        with self._utt_lock:
            self._utt_chunks.append(pcm_16k)
            self._utt_len += pcm_16k.size
            while self._utt_len > self.MAX_UTTERANCE_SAMPLES and len(self._utt_chunks) > 1:
                dropped = self._utt_chunks.popleft()
                self._utt_len -= dropped.size

    def start(self) -> None:
        if self.running:
            return
        self.session_gen += 1
        gen = self.session_gen
        self.running = True
        self._stop_evt.clear()
        self.state_changed.emit("loading", "Loading Parakeet-unified + Speaker ID on GPU...")
        self._thread = threading.Thread(
            target=self._run,
            args=(gen,),
            daemon=True,
            name="parakeet-worker",
        )
        self._thread.start()

    def stop(self, emit_state: bool = True) -> None:
        self.running = False
        self._active_label = ""
        self._stop_evt.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None
        sp_th = self._sp_load_thread
        if sp_th is not None and sp_th.is_alive():
            sp_th.join(timeout=2.0)
        self._sp_load_thread = None
        self._active_label = ""
        self.clear_utterance_audio()
        self.replay_buf.clear()
        self.pass3_audio_ring.clear()
        if emit_state:
            self.state_changed.emit("off", "Paused (Ctrl+Alt+S to resume)")

    def restart(self) -> None:
        was_running = self.running
        self.stop()
        if was_running:
            self.start()

    def unload_engine(self) -> None:
        if self._engine is not None:
            self._engine.unload()
            self._engine = None
            self._loaded_provider = ""

    def apply_live_engine_params(self) -> None:
        step_chunks = int(self.cfg.step_chunks)
        right_frames = int(self.cfg.right_frames)
        use_agc = bool(self.cfg.use_agc)
        if self.running and self._thread is not None and self._thread.is_alive():
            with self._engine_cfg_lock:
                self._pending_engine_cfg = (step_chunks, right_frames, use_agc)
        elif self._engine is not None:
            self._engine.configure(
                min_chunks=step_chunks,
                right_frames=right_frames,
                use_agc=use_agc,
            )
        if self._engine is not None and self.running and self._active_label:
            ep_short = "GPU" if self._engine.active_provider == "CUDAExecutionProvider" else "CPU"
            step_ms = step_chunks * 80
            look_ms = right_frames * 10
            self.state_changed.emit(
                "live",
                f"Listening: {self._active_label} ({ep_short} {step_ms}ms+{look_ms}ms, {self._active_block_ms}ms block{self._active_sp_tag})",
            )

    def _ensure_engine(self) -> ParakeetUnifiedEngine:
        if self._engine is not None and self._loaded_provider == self.cfg.provider:
            self._engine.configure(
                min_chunks=self.cfg.step_chunks,
                right_frames=self.cfg.right_frames,
                use_agc=self.cfg.use_agc,
            )
            self._engine.reset()
            return self._engine
        engine = ParakeetUnifiedEngine(
            MODEL_DIR,
            provider=self.cfg.provider,
            right_frames=self.cfg.right_frames,
            min_chunks=self.cfg.step_chunks,
            use_agc=self.cfg.use_agc,
        )
        load_s = engine.load()
        logger.info("Loaded %s in %.2fs", engine.active_provider, load_s)
        self._engine = engine
        self._loaded_provider = self.cfg.provider
        return engine

    def _ensure_diarizer(self) -> bool:
        if not self.cfg.speaker_id_enabled:
            return False
        if not self.diarizer.is_available():
            logger.warning("Speaker embedding model missing; Speaker ID disabled")
            return False
        try:
            self.diarizer.configure(
                self.cfg.speaker_threshold,
                self.cfg.speaker_max_count,
                model_choice=self.cfg.speaker_model,
                provider=self.cfg.provider,
                use_vad=self.cfg.speaker_use_vad,
                collar_ms=self.cfg.speaker_collar_ms,
                min_turn_s=self.cfg.speaker_min_turn_s,
                ambiguity_margin=self.cfg.speaker_ambiguity_margin,
                enroll_min_quality=self.cfg.speaker_enroll_min_quality,
                asnorm_enabled=self.cfg.speaker_asnorm_enabled,
                strict_cuda=self.cfg.speaker_strict_cuda,
            )
            self.diarizer.load()
            return True
        except Exception as exc:
            logger.warning("Could not load speaker model: %s", exc)
            return False

    def _run(self, session_gen: int = 0) -> None:
        import pyaudiowpatch as pyaudio
        from cuda_env import configure_cuda_dlls

        try:
            configure_cuda_dlls()
            if self.cfg.provider == "cuda":
                import onnxruntime as ort
                ort.preload_dlls()
            sp_ready = False
            sp_load_failed = False
            sp_load_done = threading.Event()
            sp_load_ok: list[bool] = [False]
            sp_load_thread: threading.Thread | None = None
            if self.cfg.speaker_id_enabled:
                if self.diarizer.is_loaded:
                    sp_ready = self._ensure_diarizer()
                    sp_load_ok[0] = sp_ready
                    sp_load_failed = not sp_ready
                    sp_load_done.set()
                else:
                    def _bg_load_sp() -> None:
                        try:
                            if not self._stop_evt.is_set():
                                sp_load_ok[0] = self._ensure_diarizer()
                        finally:
                            sp_load_done.set()

                    sp_load_thread = threading.Thread(
                        target=_bg_load_sp,
                        daemon=True,
                        name="parakeet-speaker-loader",
                    )
                    self._sp_load_thread = sp_load_thread
                    sp_load_thread.start()
            else:
                sp_load_done.set()

            engine = self._ensure_engine()
            if self._stop_evt.is_set():
                return
            if sp_load_thread is not None and sp_load_done.is_set():
                sp_ready = sp_load_ok[0]
                sp_load_failed = not sp_ready
                sp_load_thread = None

            telem = getattr(self, "telemetry", None)
            reconnect_notified = False
            while not self._stop_evt.is_set():
                try:
                    with _portaudio_session() as p:
                        stream = None
                        try:
                            with _PORTAUDIO_LOCK:
                                target = _select_loopback_device(p, self.cfg.device)
                                if target is None:
                                    raise OSError(
                                        f"Loopback audio device unavailable ({self.cfg.device or 'Windows default'})."
                                    )

                                sr = int(target["defaultSampleRate"])
                                ch = max(1, int(target["maxInputChannels"]))
                                raw_block_ms = int(self.cfg.capture_block_ms)
                                block_ms = raw_block_ms if raw_block_ms in (5, 10, 25) else 10
                                frames = max(1, int(round((block_ms / 1000.0) * sr)))
                                rs_qual = "QQ" if block_ms <= 10 else "LQ"
                                resampler = (
                                    soxr.ResampleStream(sr, SAMPLE_RATE, 1, dtype="float32", quality=rs_qual)
                                    if sr != SAMPLE_RATE
                                    else None
                                )
                                label = str(target["name"])
                                ep_short = "GPU" if engine.active_provider == "CUDAExecutionProvider" else "CPU"
                                step_ms = int(engine.min_chunks) * 80
                                look_ms = int(engine.right_frames) * 10
                                sp_tag = ""
                                if sp_ready:
                                    sp_short = SpeakerDiarizer.short_model_tag(self.diarizer.active_model_name)
                                    sp_tag = f" + {sp_short}"

                                # Open the WASAPI stream with a non-blocking callback queue BEFORE marking live
                                # so 20-35 ms CUDA inference steps never overflow PortAudio's 10 ms buffer and
                                # a sleeping monitor whose endpoint still enumerates never flickers live->loading.
                                pcm_q: queue.Queue[tuple[bytes, float]] = queue.Queue(maxsize=256)

                                def _audio_cb(in_data, _frame_count, _time_info, _status_flags):
                                    try:
                                        if self._stop_evt.is_set():
                                            return (None, pyaudio.paComplete)
                                        if in_data:
                                            t_cb = time.monotonic()
                                            try:
                                                pcm_q.put_nowait((in_data, t_cb))
                                            except queue.Full:
                                                try:
                                                    pcm_q.get_nowait()
                                                except queue.Empty:
                                                    pass
                                                try:
                                                    pcm_q.put_nowait((in_data, t_cb))
                                                except queue.Full:
                                                    pass
                                        return (None, pyaudio.paContinue)
                                    except Exception:
                                        return (
                                            None,
                                            pyaudio.paComplete if self._stop_evt.is_set() else pyaudio.paContinue,
                                        )

                                stream = p.open(
                                    format=pyaudio.paFloat32,
                                    channels=ch,
                                    rate=sr,
                                    input=True,
                                    input_device_index=int(target["index"]),
                                    frames_per_buffer=frames,
                                    stream_callback=_audio_cb,
                                )

                            self._active_label = label
                            self._active_sp_tag = sp_tag
                            self._active_block_ms = block_ms
                            reconnect_notified = False
                            logger.info(
                                "Capturing %s (%d ch @ %d Hz, %dms block) [%s %dms+%dms%s]",
                                label, ch, sr, block_ms, ep_short, step_ms, look_ms, sp_tag,
                            )
                            self.state_changed.emit(
                                "live",
                                f"Listening: {label} ({ep_short} {step_ms}ms+{look_ms}ms, {block_ms}ms block{sp_tag})",
                            )

                            last_sp_ver = getattr(self.diarizer, "speakers_version", -1)
                            last_sp_ids = tuple(sid for sid, _ in self.diarizer.list_speakers())
                            self.speakers_changed.emit()
                            silence_gate = IdleSilenceGate(sample_rate=SAMPLE_RATE)
                            silent_idle_chunk = np.zeros(int(round(0.25 * SAMPLE_RATE)), dtype=np.float32)
                            rollup_t0 = time.monotonic()
                            r_step_ms: list[float] = []
                            r_active_s = 0.0
                            r_silent_s = 0.0
                            r_rms_sum = 0.0
                            r_rms_cnt = 0
                            r_rms_peak = -96.0
                            r_clips = 0
                            while not self._stop_evt.is_set():
                                pending_cfg = None
                                with self._engine_cfg_lock:
                                    if self._pending_engine_cfg is not None:
                                        pending_cfg = self._pending_engine_cfg
                                        self._pending_engine_cfg = None
                                if pending_cfg is not None:
                                    engine.configure(
                                        min_chunks=pending_cfg[0],
                                        right_frames=pending_cfg[1],
                                        use_agc=pending_cfg[2],
                                    )
                                from_live_audio = True
                                try:
                                    raw, t_cap = pcm_q.get(timeout=0.25)
                                except queue.Empty:
                                    if self._stop_evt.is_set():
                                        break
                                    if not stream.is_active():
                                        raise OSError("WASAPI loopback stream stopped unexpectedly")
                                    # When Windows desktop playback stops completely, WASAPI pauses callbacks
                                    # while stream.is_active() stays True. Advance IdleSilenceGate / engine.flush()
                                    # / auto-stop with synthetic silence without overwriting the speech audio rings.
                                    from_live_audio = False
                                    t_cap = time.monotonic()
                                    pcm_16k = silent_idle_chunk
                                if from_live_audio:
                                    pcm = np.frombuffer(raw, dtype=np.float32)
                                    if ch > 1:
                                        pcm = pcm.reshape(-1, ch).mean(axis=1)
                                    if resampler is not None and pcm.size > 0:
                                        pcm_16k = resampler.resample_chunk(pcm).astype(np.float32, copy=False)
                                    else:
                                        pcm_16k = pcm.astype(np.float32, copy=False)
                                    if pcm_16k.size == 0:
                                        continue

                                    if self.cfg.replay_buffer_enabled:
                                        self.replay_buf.push(pcm_16k)
                                    if (
                                        self.cfg.pass3_refiner_enabled
                                        or (self.cfg.pass3_speaker_recluster_enabled and self.cfg.speaker_id_enabled)
                                        or (self.cfg.pass3_acoustic_redecode_enabled and self.cfg.refiner_enabled)
                                    ):
                                        self.pass3_audio_ring.push(pcm_16k, mono_t=t_cap)

                                telem_on = telem is not None and telem.enabled
                                chunk_s = float(pcm_16k.size) / float(SAMPLE_RATE)
                                if telem_on:
                                    peak_amp = float(np.max(np.abs(pcm_16k)))
                                    if peak_amp >= 0.995:
                                        r_clips += 1
                                    rms_val = float(np.sqrt(np.mean(pcm_16k * pcm_16k)))
                                    rms_db = 20.0 * math.log10(max(rms_val, 1e-5))
                                    r_rms_sum += rms_db
                                    r_rms_cnt += 1
                                    if rms_db > r_rms_peak:
                                        r_rms_peak = rms_db

                                action, feed_pcm = silence_gate.process(pcm_16k)

                                speaker_id = ""
                                if self.cfg.speaker_id_enabled:
                                    if not sp_ready and not sp_load_failed:
                                        if sp_load_thread is not None:
                                            if sp_load_done.is_set():
                                                sp_ready = sp_load_ok[0]
                                                sp_load_failed = not sp_ready
                                                sp_load_thread = None
                                                if sp_ready:
                                                    sp_short = SpeakerDiarizer.short_model_tag(self.diarizer.active_model_name)
                                                    self._active_sp_tag = f" + {sp_short}"
                                                    self.speakers_changed.emit()
                                                    self.state_changed.emit(
                                                        "live",
                                                        f"Listening: {label} ({ep_short} {step_ms}ms+{look_ms}ms, {block_ms}ms block{self._active_sp_tag})",
                                                    )
                                        else:
                                            sp_ready = self._ensure_diarizer()
                                            sp_load_failed = not sp_ready
                                    if sp_ready:
                                        speaker_id = self.diarizer.feed_audio(pcm_16k, t_cap)
                                        cur_sp_ver = getattr(self.diarizer, "speakers_version", -1)
                                        if cur_sp_ver < 0 or cur_sp_ver != last_sp_ver:
                                            last_sp_ver = cur_sp_ver
                                            cur_sp_ids = tuple(sid for sid, _ in self.diarizer.list_speakers())
                                            if cur_sp_ids != last_sp_ids:
                                                last_sp_ids = cur_sp_ids
                                                self.speakers_changed.emit()
                                else:
                                    sp_load_failed = False

                                if action == "skip":
                                    if telem_on:
                                        r_silent_s += chunk_s
                                    # Clear any lingering pre-roll once prolonged silence exceeds PARAGRAPH_GAP_S (3.0 s)
                                    if silence_gate.silent_s >= 3.5 and self._utt_len > 0:
                                        self.clear_utterance_audio()
                                    if should_auto_stop_idle(
                                        silence_gate.silent_s,
                                        self.cfg.auto_stop_idle_enabled,
                                        self.cfg.auto_stop_idle_min,
                                    ):
                                        self._stop_evt.set()
                                        self.running = False
                                        self.idle_auto_stopped.emit(float(silence_gate.silent_s), session_gen)
                                        break
                                elif action == "flush":
                                    if telem_on:
                                        r_active_s += chunk_s
                                    res = engine.flush()
                                    if res.committed or res.pending:
                                        self.caption_update.emit(res.committed, res.pending, speaker_id)
                                else:
                                    if telem_on:
                                        r_active_s += chunk_s
                                    if self.cfg.refiner_enabled or self.cfg.speaker_id_enabled:
                                        self._push_utterance_audio(feed_pcm)

                                    t_step = time.perf_counter() if telem_on else 0.0
                                    res = engine.feed(feed_pcm, sample_rate=SAMPLE_RATE)
                                    if telem_on:
                                        dt_step = (time.perf_counter() - t_step) * 1000.0
                                        if dt_step >= 0.25 or res.committed or res.pending:
                                            r_step_ms.append(dt_step)
                                    if res.committed or res.pending:
                                        self.caption_update.emit(res.committed, res.pending, speaker_id)

                                if telem_on:
                                    now_r = time.monotonic()
                                    if (now_r - rollup_t0) >= 10.0:
                                        rollup_t0 = now_r
                                        s_ms = sorted(r_step_ms)
                                        p50 = s_ms[int(round((len(s_ms) - 1) * 0.5))] if s_ms else 0.0
                                        p95 = s_ms[int(round((len(s_ms) - 1) * 0.95))] if s_ms else 0.0
                                        mx = s_ms[-1] if s_ms else 0.0
                                        telem.emit(
                                            "audio_rollup",
                                            active_s=round(r_active_s, 2),
                                            silent_s=round(r_silent_s, 2),
                                            step_count=len(s_ms),
                                            step_p50_ms=round(p50, 2),
                                            step_p95_ms=round(p95, 2),
                                            step_max_ms=round(mx, 2),
                                            rms_db_avg=round(r_rms_sum / max(1, r_rms_cnt), 1),
                                            rms_db_peak=round(r_rms_peak, 1),
                                            clip_frames=r_clips,
                                        )
                                        r_step_ms.clear()
                                        r_active_s = 0.0
                                        r_silent_s = 0.0
                                        r_rms_sum = 0.0
                                        r_rms_cnt = 0
                                        r_rms_peak = -96.0
                                        r_clips = 0
                        finally:
                            if stream is not None:
                                with _PORTAUDIO_LOCK:
                                    try:
                                        stream.stop_stream()
                                    except Exception:
                                        pass
                                    try:
                                        stream.close()
                                    except Exception:
                                        pass
                except (OSError, RuntimeError, LookupError) as exc:
                    if self._stop_evt.is_set():
                        break
                    if not reconnect_notified:
                        reconnect_notified = True
                        logger.warning(
                            "WASAPI loopback interrupted (%s); waiting to auto-reconnect...",
                            exc,
                        )
                        self.state_changed.emit(
                            "loading",
                            "Audio endpoint disconnected (monitor sleep?); auto-reconnecting...",
                        )
                    self.clear_utterance_audio()
                    try:
                        engine.reset()
                    except Exception:
                        pass
                    if self._stop_evt.wait(2.0):
                        break
        except Exception as exc:
            logger.exception("Capture worker failed")
            self.running = False
            self.state_changed.emit("error", str(exc))


class CaptionOverlay(QWidget):
    """Frameless, transparent OLED-friendly overlay with smooth fade, roll-up, and speaker colors."""

    geometry_changed = Signal(int, int, int)
    font_size_changed = Signal(int)
    settings_requested = Signal()
    lock_toggled = Signal(bool)

    EDGE = 14
    MIN_WIDTH = 240
    FADE_IN_MS = 110
    SCROLL_MS = 160

    def __init__(self, cfg: OverlayConfig) -> None:
        super().__init__(None)
        self.cfg = cfg
        self.lines: list[DisplayLine] = []
        self._outgoing: DisplayLine | None = None
        self._opacity: float = 1.0
        self._scroll: float = 0.0
        self.guide_text: str = ""
        self._hover = False
        self._flash_guide = False
        self._drag: tuple[str, QPoint, QRect] | None = None
        self._line_cache: OrderedDict[tuple, tuple[QPixmap, float, float]] = OrderedDict()
        self._line_cache_max = 48
        self._cached_font: QFont | None = None
        self._cached_fm: QFontMetricsF | None = None

        self.setWindowTitle("Rhythm-ASR Overlay")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.NoDropShadowWindowHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setMouseTracking(True)

        self._fade_anim = _make_anim(self, 180, self._on_fade_val)
        self._fade_anim.finished.connect(self._on_fade_done)
        self._scroll_anim = _make_anim(self, self.SCROLL_MS, self._on_scroll_val)
        self._scroll_anim.finished.connect(self._on_scroll_done)

        self._flash_timer = QTimer(self, singleShot=True, timeout=self._end_flash)
        self._hover_poll = QTimer(self, interval=150, timeout=self._poll_hover)
        self._topmost_timer = QTimer(self, interval=2000, timeout=self._keep_topmost)

        self.apply_config(initial=True)

    def stop_timers(self) -> None:
        self._hover_poll.stop()
        self._topmost_timer.stop()
        self._flash_timer.stop()
        self._fade_anim.stop()
        self._scroll_anim.stop()

    def make_fits_fn(self, *, scale: float = 1.0):
        if scale < 0.99:
            fm = getattr(self, "_cached_tr_fm", None) or QFontMetricsF(_make_font(self.cfg, scale=scale))
        else:
            fm = self._cached_fm or QFontMetricsF(_make_font(self.cfg))
        avail = max(120.0, float(self.width()) - 2.0 * (_effect_margin(self.cfg) + self.cfg.padding_x))
        upper = self.cfg.uppercase
        return lambda text: fm.horizontalAdvance(text.upper() if upper else text) <= avail

    def set_lines(self, lines: list[DisplayLine]) -> None:
        fading_out = (
            self._fade_anim.state() == QVariantAnimation.State.Running
            and self._fade_anim.endValue() == 0.0
        )
        if not lines:
            if self.lines and self.cfg.fade_ms > 0:
                if not fading_out:
                    self._start_fade(self._opacity, 0.0, self.cfg.fade_ms)
                return
            self.lines = []
            self._outgoing = None
            self.update()
            return

        if lines == self.lines and not fading_out:
            return

        appearing = (not self.lines) or fading_out
        old = self.lines
        self.lines = list(lines)

        if appearing:
            self._outgoing = None
            self._scroll_anim.stop()
            self._scroll = 0.0
            self._start_fade(0.0 if not old else self._opacity, 1.0, self.FADE_IN_MS)
        else:
            self._fade_anim.stop()
            self._opacity = 1.0
            if self.cfg.animate_rollup and self.cfg.flow_mode == "rollup" and self._did_roll(old, self.lines):
                self._outgoing = old[0]
                self._scroll_anim.stop()
                self._scroll_anim.setStartValue(1.0)
                self._scroll_anim.setEndValue(0.0)
                self._scroll_anim.start()
        self.update()

    @staticmethod
    def _did_roll(old: list[DisplayLine], new: list[DisplayLine]) -> bool:
        if not old or not new or old[0].full_text == new[0].full_text:
            return False
        if len(old) >= 2:
            return new[0].full_text == old[1].full_text
        return not new[0].full_text.startswith(old[0].full_text)

    def _start_fade(self, start: float, end: float, ms: int) -> None:
        self._fade_anim.stop()
        self._fade_anim.setDuration(max(1, int(ms)))
        self._fade_anim.setStartValue(float(start))
        self._fade_anim.setEndValue(float(end))
        self._opacity = float(start)
        self._fade_anim.start()

    def _on_fade_val(self, val) -> None:
        self._opacity = float(val)
        self.update()

    def _on_fade_done(self) -> None:
        if self._opacity <= 0.0:
            self.lines = []
            self._outgoing = None
            self._opacity = 1.0
            self.update()

    def _on_scroll_val(self, val) -> None:
        self._scroll = float(val)
        self.update()

    def _on_scroll_done(self) -> None:
        self._outgoing = None
        self._scroll = 0.0
        self.update()

    def flash_guide(self, text: str = "Rhythm-ASR: drag to move, drag edges to resize", ms: int = 5000) -> None:
        self.guide_text = text
        self._flash_guide = True
        self._flash_timer.start(ms)
        self.update()

    def _end_flash(self) -> None:
        self._flash_guide = False
        self.update()

    def snap_bottom_center(self) -> None:
        self.cfg.x = None
        self.cfg.y = None
        self.apply_config(initial=True)
        self.geometry_changed.emit(self.x(), self.y(), self.width())

    def apply_config(self, initial: bool = False) -> None:
        self._line_cache.clear()
        self._cached_font = _make_font(self.cfg)
        self._cached_fm = QFontMetricsF(self._cached_font)
        self._cached_tr_font = _make_font(self.cfg, scale=0.86)
        self._cached_tr_fm = QFontMetricsF(self._cached_tr_font)
        w = max(self.MIN_WIDTH, int(self.cfg.width))
        h = _block_height(self.cfg)
        if self.cfg.x is None or self.cfg.y is None or not self._on_any_screen(self.cfg.x, self.cfg.y, w, h):
            screen = QGuiApplication.primaryScreen().availableGeometry()
            x = screen.center().x() - w // 2
            y = screen.bottom() - h - int(screen.height() * 0.06)
        elif initial:
            x, y = int(self.cfg.x), int(self.cfg.y)
        else:
            x = self.x()
            y = self.geometry().bottom() + 1 - h
        self.setGeometry(x, y, w, h)
        self.setVisible(self.cfg.visible)
        self._apply_lock()
        if self.cfg.visible:
            if not self._topmost_timer.isActive():
                self._topmost_timer.start()
        else:
            self._topmost_timer.stop()
            self._hover_poll.stop()
            self._hover = False
        self.update()

    @staticmethod
    def _on_any_screen(x: int, y: int, w: int, h: int) -> bool:
        target = QRect(x, y, w, h)
        return any(s.geometry().intersects(target) for s in QGuiApplication.screens())

    def _apply_lock(self) -> None:
        was_visible = self.isVisible()
        self.setWindowFlag(Qt.WindowType.WindowTransparentForInput, self.cfg.locked)
        if was_visible:
            self.show()
        if self.cfg.locked or not self.cfg.visible:
            self._hover_poll.stop()
            if self._hover:
                self._hover = False
                self.update()
        elif not self._hover_poll.isActive():
            self._hover_poll.start()
        if sys.platform == "win32":
            try:
                hwnd = int(self.winId())
                GWL_EXSTYLE = -20
                WS_EX_TRANSPARENT = 0x00000020
                WS_EX_LAYERED = 0x00080000
                user32 = ctypes.windll.user32
                style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
                if self.cfg.locked:
                    style |= WS_EX_TRANSPARENT | WS_EX_LAYERED
                else:
                    style &= ~WS_EX_TRANSPARENT
                user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style)
            except Exception:
                pass

    def _keep_topmost(self) -> None:
        if not self.isVisible() or sys.platform != "win32":
            return
        try:
            hwnd = int(self.winId())
            HWND_TOPMOST = -1
            FLAGS = 0x0001 | 0x0002 | 0x0010
            ctypes.windll.user32.SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, 0, 0, FLAGS)
        except Exception:
            pass

    def _poll_hover(self) -> None:
        if not self.isVisible() or self._drag is not None:
            return
        hover = (not self.cfg.locked) and self.frameGeometry().contains(QCursor.pos())
        if hover != self._hover:
            self._hover = hover
            self.update()

    def _hit_mode(self, pos: QPoint) -> str:
        if pos.x() <= self.EDGE:
            return "left"
        if pos.x() >= self.width() - self.EDGE:
            return "right"
        return "move"

    def mousePressEvent(self, event) -> None:
        if self.cfg.locked:
            return
        if event.button() == Qt.MouseButton.LeftButton:
            mode = self._hit_mode(event.position().toPoint())
            self._drag = (mode, event.globalPosition().toPoint(), self.geometry())
            event.accept()
        elif event.button() == Qt.MouseButton.RightButton:
            menu = QMenu(self)
            menu.addAction("Open Settings...", self.settings_requested.emit)
            menu.addAction("Lock click-through (Ctrl+Alt+L)", lambda: self.lock_toggled.emit(True))
            menu.addAction("Snap to bottom center", self.snap_bottom_center)
            menu.exec(event.globalPosition().toPoint())

    def mouseDoubleClickEvent(self, event) -> None:
        if not self.cfg.locked and event.button() == Qt.MouseButton.LeftButton:
            self.snap_bottom_center()

    def mouseMoveEvent(self, event) -> None:
        if self.cfg.locked:
            return
        if self._drag is None:
            mode = self._hit_mode(event.position().toPoint())
            self.setCursor(
                Qt.CursorShape.SizeHorCursor if mode in ("left", "right") else Qt.CursorShape.SizeAllCursor
            )
            return
        mode, origin, start_geo = self._drag
        delta = event.globalPosition().toPoint() - origin
        if mode == "move":
            self.move(start_geo.x() + delta.x(), start_geo.y() + delta.y())
        elif mode == "right":
            new_w = max(self.MIN_WIDTH, start_geo.width() + delta.x())
            self.setGeometry(start_geo.x(), start_geo.y(), new_w, start_geo.height())
        elif mode == "left":
            new_w = max(self.MIN_WIDTH, start_geo.width() - delta.x())
            new_x = start_geo.right() + 1 - new_w
            self.setGeometry(new_x, start_geo.y(), new_w, start_geo.height())
        self.update()

    def mouseReleaseEvent(self, event) -> None:
        if self._drag is not None:
            self._drag = None
            self.cfg.x, self.cfg.y, self.cfg.width = self.x(), self.y(), self.width()
            self.geometry_changed.emit(self.x(), self.y(), self.width())

    def wheelEvent(self, event) -> None:
        if self.cfg.locked:
            return
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            step = 2 if event.angleDelta().y() > 0 else -2
            new_size = max(16, min(96, int(self.cfg.font_size) + step))
            if new_size != self.cfg.font_size:
                self.cfg.font_size = new_size
                self.apply_config()
                self.font_size_changed.emit(new_size)
            event.accept()

    def paintEvent(self, _event) -> None:
        show_frame = self._flash_guide or (self._hover and not self.cfg.locked)
        if not self.lines and not show_frame:
            return

        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        rect = QRectF(self.rect())

        if show_frame:
            pen = QPen(QColor("#B0EAEAEA"), 1.5, Qt.PenStyle.DashLine)
            p.setPen(pen)
            p.setBrush(QColor("#24000000"))
            p.drawRoundedRect(rect.adjusted(2, 2, -2, -2), 8, 8)
            if not self.lines:
                p.setFont(QFont("Segoe UI", 13))
                p.setPen(QColor("#D0EAEAEA"))
                msg = self.guide_text or "Rhythm-ASR (drag to move, drag edges to resize, Ctrl+Wheel font)"
                p.drawText(rect, Qt.AlignmentFlag.AlignCenter, msg)
                p.end()
                return

        if not self.lines:
            p.end()
            return

        base_opacity = self._opacity * max(0.3, min(1.0, self.cfg.text_opacity / 100.0))
        if self._outgoing and self._scroll > 0.0:
            p.save()
            p.setClipRect(rect)
            self._paint_lines(
                p,
                rect,
                [self._outgoing],
                base_opacity * self._scroll * self._scroll,
                (self._scroll - 1.0) - (len(self.lines) - 1),
            )
            p.restore()
        self._paint_lines(p, rect, self.lines, base_opacity, self._scroll)
        p.end()

    def _style_cache_key(self, dpr: float) -> tuple:
        c = self.cfg
        return (
            c.font_family,
            int(c.font_size),
            bool(c.bold),
            bool(c.italic),
            bool(c.uppercase),
            c.text_color,
            c.outline_color,
            round(float(c.outline_width), 2),
            c.shadow_color,
            round(float(c.shadow_offset), 2),
            round(float(c.shadow_softness), 2),
            round(dpr, 2),
        )

    def _get_line_pixmap(
        self,
        prefix: str,
        body: str,
        sp_hex: str,
        font: QFont,
        fm: QFontMetricsF,
        margin: float,
        dpr: float,
        *,
        is_translation: bool = False,
    ) -> tuple[QPixmap, float, float]:
        key = (prefix, body, sp_hex, is_translation, self._style_cache_key(dpr))
        cached = self._line_cache.get(key)
        if cached is not None:
            self._line_cache.move_to_end(key)
            return cached

        full = f"{prefix}{body}"
        text_w = fm.horizontalAdvance(full)
        text_h = fm.height()
        pad_x = margin + (max(10.0, float(self.cfg.font_size) * 0.24) if self.cfg.italic else 0.0)
        img_w = max(1, int(math.ceil((text_w + 2.0 * pad_x) * dpr)))
        img_h = max(1, int(math.ceil((text_h + 2.0 * margin) * dpr)))

        img = QImage(img_w, img_h, QImage.Format.Format_ARGB32_Premultiplied)
        img.fill(Qt.GlobalColor.transparent)
        img.setDevicePixelRatio(dpr)

        baseline = margin + fm.ascent()

        # Build vector glyph paths once so outline, shadow, and fill align with zero scalloping
        has_colored_prefix = bool(prefix and sp_hex)
        if has_colored_prefix:
            prefix_path = QPainterPath()
            prefix_path.addText(QPointF(pad_x, baseline), font, prefix)
            body_path = QPainterPath()
            if body:
                body_path.addText(QPointF(pad_x + fm.horizontalAdvance(prefix), baseline), font, body)
            combined_path = QPainterPath(prefix_path)
            combined_path.addPath(body_path)
        else:
            prefix_path = None
            body_path = None
            combined_path = QPainterPath()
            combined_path.addText(QPointF(pad_x, baseline), font, full)

        ow = float(self.cfg.outline_width)
        outline_pen = (
            QPen(
                QColor(self.cfg.outline_color),
                ow * 2.0,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin,
            )
            if ow > 0.0
            else None
        )
        if outline_pen is not None:
            outline_pen.setMiterLimit(2.0)

        p = QPainter(img)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        # Single-pass broadcast-grade vector outline behind crisp vector foreground fill
        if outline_pen is not None:
            p.strokePath(combined_path, outline_pen)

        fill_color = QColor("#FFFFD580") if is_translation else QColor(self.cfg.text_color)
        if has_colored_prefix and prefix_path is not None and body_path is not None:
            p.fillPath(prefix_path, QColor(sp_hex))
            if body:
                p.fillPath(body_path, fill_color)
        else:
            p.fillPath(combined_path, fill_color)

        # True separable Gaussian drop shadow composited BEHIND the foreground using its exact alpha silhouette
        shadow = QColor(self.cfg.shadow_color)
        if shadow.alpha() > 0 and (self.cfg.shadow_offset or self.cfg.shadow_softness):
            soft = max(0.0, float(self.cfg.shadow_softness))
            off = float(self.cfg.shadow_offset)
            sigma_px = soft * 0.55 * dpr
            p.save()
            p.setCompositionMode(QPainter.CompositionMode.CompositionMode_DestinationOver)
            # Extract alpha directly from the already-rasterized foreground (zero duplicate strokePath!)
            bpl = img.bytesPerLine()
            raw = np.frombuffer(img.constBits(), dtype=np.uint8, count=img_h * bpl).reshape(img_h, bpl)
            alpha_full = raw[:, 3 : img_w * 4 : 4]
            if sigma_px > 0.3:
                # Downsample 2x for 4x faster Gaussian blur when sigma >= 1.2 px (visually identical)
                if sigma_px >= 1.2 and img_w >= 8 and img_h >= 8:
                    ds = 2
                    ah = img_h // ds
                    aw = img_w // ds
                    alpha_ds = (
                        alpha_full[: ah * ds, : aw * ds]
                        .reshape(ah, ds, aw, ds)
                        .mean(axis=(1, 3), dtype=np.float32)
                        * (1.0 / 255.0)
                    )
                    blurred = _gaussian_blur_alpha(alpha_ds, sigma_px / ds)
                    sh_h, sh_w = ah, aw
                    draw_w, draw_h = (aw * ds) / dpr, (ah * ds) / dpr
                else:
                    blurred = _gaussian_blur_alpha(alpha_full.astype(np.float32) * (1.0 / 255.0), sigma_px)
                    sh_h, sh_w = img_h, img_w
                    draw_w, draw_h = img_w / dpr, img_h / dpr
                smooth_shadow = True
            else:
                # Crisp hard shadow reusing foreground alpha directly (zero double-composite seam)
                blurred = alpha_full.astype(np.float32) * (1.0 / 255.0)
                sh_h, sh_w = img_h, img_w
                draw_w, draw_h = img_w / dpr, img_h / dpr
                smooth_shadow = False

            scaled_a = np.clip(blurred * shadow.alphaF(), 0.0, 1.0)
            bgra = np.empty((sh_h, sh_w, 4), dtype=np.uint8)
            bgra[:, :, 0] = np.round(scaled_a * shadow.blue()).astype(np.uint8)
            bgra[:, :, 1] = np.round(scaled_a * shadow.green()).astype(np.uint8)
            bgra[:, :, 2] = np.round(scaled_a * shadow.red()).astype(np.uint8)
            bgra[:, :, 3] = np.round(scaled_a * 255.0).astype(np.uint8)
            sh_img = QImage(
                bgra.data,
                sh_w,
                sh_h,
                sh_w * 4,
                QImage.Format.Format_ARGB32_Premultiplied,
            )
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, smooth_shadow)
            p.drawImage(QRectF(off, off, draw_w, draw_h), sh_img)
            p.restore()
        p.end()

        pm = QPixmap.fromImage(img)
        pm.setDevicePixelRatio(dpr)
        res = (pm, text_w, pad_x)
        self._line_cache[key] = res
        while len(self._line_cache) > self._line_cache_max:
            self._line_cache.popitem(last=False)
        return res

    def _paint_lines(
        self,
        p: QPainter,
        rect: QRectF,
        lines: list[DisplayLine],
        opacity: float,
        shift_lines: float,
    ) -> None:
        p.save()
        p.setOpacity(opacity)
        font = self._cached_font or _make_font(self.cfg)
        fm = self._cached_fm or QFontMetricsF(font)
        tr_font = getattr(self, "_cached_tr_font", None) or _make_font(self.cfg, scale=0.86)
        tr_fm = getattr(self, "_cached_tr_fm", None) or QFontMetricsF(tr_font)
        step = fm.height() * self.cfg.line_spacing
        margin = _effect_margin(self.cfg)
        dpr = max(1.0, float(self.devicePixelRatioF()))

        left = rect.left() + margin + self.cfg.padding_x
        right = rect.right() - margin - self.cfg.padding_x
        last_baseline = rect.bottom() - margin - self.cfg.padding_y - 6.0 - fm.descent() + shift_lines * step

        draw_items: list[tuple[QPixmap, float, float]] = []
        boxes: list[QRectF] = []

        for i, dl in enumerate(lines):
            prefix = dl.speaker_prefix.upper() if self.cfg.uppercase else dl.speaker_prefix
            body = dl.text.upper() if self.cfg.uppercase else dl.text
            if not (prefix or body):
                continue
            is_tr = bool(dl.is_translation)
            line_font = tr_font if is_tr else font
            line_fm = tr_fm if is_tr else fm
            sp_hex = (
                speaker_color(dl.speaker_id)
                if (prefix and not is_tr and self.cfg.speaker_colors_enabled and dl.speaker_id)
                else ""
            )
            pm, w, pad_x = self._get_line_pixmap(
                prefix,
                body,
                sp_hex,
                line_font,
                line_fm,
                margin,
                dpr,
                is_translation=is_tr,
            )

            baseline = last_baseline - (len(lines) - 1 - i) * step
            if self.cfg.align == "left":
                x = left
            elif self.cfg.align == "right":
                x = right - w
            else:
                x = (left + right - w) / 2.0

            top = baseline - line_fm.ascent()
            draw_items.append((pm, x - pad_x, top - margin))
            if self.cfg.background in ("line", "block"):
                boxes.append(
                    QRectF(
                        x - self.cfg.padding_x,
                        top - self.cfg.padding_y,
                        w + 2 * self.cfg.padding_x,
                        line_fm.height() + 2 * self.cfg.padding_y,
                    )
                )

        if self.cfg.background in ("line", "block") and boxes:
            bg_path = QPainterPath()
            r = float(self.cfg.corner_radius)
            if self.cfg.background == "block":
                union = boxes[0]
                for b in boxes[1:]:
                    union = union.united(b)
                bg_path.addRoundedRect(union, r, r)
            else:
                for b in boxes:
                    bg_path.addRoundedRect(b, r, r)
                bg_path = bg_path.simplified()
            bg_col = QColor(self.cfg.background_color)
            bg_col.setAlphaF(max(0.0, min(1.0, self.cfg.bg_opacity / 100.0)))
            p.fillPath(bg_path, bg_col)

        # Snap to exact device pixels (including during roll-up) and keep SmoothPixmapTransform off
        # so 6-line translucent UpdateLayeredWindow frames skip costly 7-pixmap bilinear resampling.
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        for pm, dx, dy in draw_items:
            dx = round(dx * dpr) / dpr
            dy = round(dy * dpr) / dpr
            p.drawPixmap(QPointF(dx, dy), pm)
        p.restore()


class _WIN_MSG(ctypes.Structure):
    _fields_ = [
        ("hwnd", ctypes.c_void_p),
        ("message", ctypes.c_uint),
        ("wParam", ctypes.c_size_t),
        ("lParam", ctypes.c_ssize_t),
        ("time", ctypes.c_uint),
        ("pt_x", ctypes.c_long),
        ("pt_y", ctypes.c_long),
    ]


_WIN_MSG_PTR = ctypes.POINTER(_WIN_MSG)


class HotkeyFilter(QAbstractNativeEventFilter):
    def __init__(self, callbacks: dict[int, callable]) -> None:
        super().__init__()
        self.callbacks = callbacks
        self._registered: list[int] = []
        if sys.platform == "win32":
            user32 = ctypes.windll.user32
            mods = MOD_CONTROL | MOD_ALT | MOD_NOREPEAT
            bindings = (
                (HK_TOGGLE, ord("S")),
                (HK_LOCK, ord("L")),
                (HK_VISIBLE, ord("H")),
                (HK_COPY, ord("C")),
                (HK_REPLAY, ord("K")),
                (HK_RECAP, ord("R")),
            )
            for hid, vk in bindings:
                if user32.RegisterHotKey(None, hid, mods, vk):
                    self._registered.append(hid)
                else:
                    logger.warning("Could not register hotkey id=%d", hid)

    def unregister(self) -> None:
        if sys.platform == "win32":
            user32 = ctypes.windll.user32
            for hid in self._registered:
                user32.UnregisterHotKey(None, hid)
            self._registered.clear()

    def nativeEventFilter(self, event_type, message):
        if sys.platform == "win32" and event_type in (b"windows_generic_MSG", b"windows_dispatcher_MSG"):
            msg = ctypes.cast(int(message), _WIN_MSG_PTR).contents
            if msg.message == WM_HOTKEY and msg.wParam in self.callbacks:
                self.callbacks[msg.wParam]()
                return True, 0
        return False, 0


def _qt_argb_to_css_hex(color_hex: str) -> str:
    """Convert Qt #AARRGGBB hex (e.g. #FF8ECAE6) to CSS #RRGGBB (#8ECAE6) for web/OBS clients."""
    s = (color_hex or "").strip()
    if len(s) == 9 and s.startswith("#"):
        return f"#{s[3:]}"
    return s


class QtBridgeAdapter(QObject):
    """Thread-safe adapter marshaling LocalWebBridge HTTP/WS requests onto the Qt GUI main thread."""

    _invoke_req = Signal(object, object)  # (callable, concurrent.futures.Future)

    def __init__(self, ctrl: "OverlayApp") -> None:
        super().__init__(ctrl)
        self.ctrl = ctrl
        self._lock = threading.Lock()
        self._closing = False
        self._pending_futures: set[concurrent.futures.Future] = set()
        self._cached_vram_mb: int | None = None
        self._devices_cache: tuple[float, list[str]] = (0.0, [])
        self._invoke_req.connect(self._on_invoke_req, Qt.ConnectionType.QueuedConnection)

    def begin_shutdown(self) -> None:
        with self._lock:
            self._closing = True
            pending = list(self._pending_futures)
            self._pending_futures.clear()
        for fut in pending:
            if not fut.done():
                try:
                    fut.set_exception(RuntimeError("app_shutting_down"))
                except concurrent.futures.InvalidStateError:
                    pass

    def _on_invoke_req(self, fn, fut: concurrent.futures.Future) -> None:
        if self._closing:
            if not fut.done():
                try:
                    fut.set_exception(RuntimeError("app_shutting_down"))
                except concurrent.futures.InvalidStateError:
                    pass
            return
        if not fut.set_running_or_notify_cancel():
            return
        try:
            res = fn()
        except Exception as exc:
            fut.set_exception(exc)
        else:
            fut.set_result(res)

    def _call_on_qt(self, fn, timeout: float = 5.0):
        if QThread.currentThread() == self.thread():
            if self._closing:
                raise RuntimeError("app_shutting_down")
            return fn()
        fut: concurrent.futures.Future = concurrent.futures.Future()
        with self._lock:
            if self._closing:
                raise RuntimeError("app_shutting_down")
            self._pending_futures.add(fut)
        try:
            self._invoke_req.emit(fn, fut)
            return fut.result(timeout=timeout)
        finally:
            with self._lock:
                self._pending_futures.discard(fut)

    def get_allowed_origins(self) -> tuple[str, ...]:
        return tuple(self.ctrl.cfg.web_bridge_allowed_origins)

    def get_config(self) -> OverlayConfig:
        c = self.ctrl.cfg
        return dc_replace(
            c,
            summary_modules=dict(c.summary_modules),
            enabled_vocab_packs=list(c.enabled_vocab_packs),
            web_bridge_allowed_origins=list(c.web_bridge_allowed_origins),
        )

    def get_vram_mb(self) -> int:
        if self._cached_vram_mb is None:
            self._cached_vram_mb = detect_gpu_vram_mb()
        return self._cached_vram_mb

    def _list_devices_cached(self) -> list[str]:
        now = time.monotonic()
        ts, names = self._devices_cache
        if (now - ts) > 5.0 or not names:
            names = list_loopback_names()
            self._devices_cache = (now, names)
        return list(names)

    def get_caption_snapshot(self) -> list[dict]:
        def _do() -> list[dict]:
            return self.ctrl._serialize_caption_lines()
        return self._call_on_qt(_do)

    def get_transcript_entries(self) -> list[str]:
        # TranscriptLogger.entries is protected by _records_lock; avoid blocking the Qt GUI thread.
        return self.ctrl.transcript.entries

    def get_transcript_entries_slice(self, offset: int, limit: int) -> tuple[list[str], int]:
        # Lock-scoped pagination slice avoids full-list copies and Qt event-loop round-trips.
        return self.ctrl.transcript.get_entries_slice(offset, limit)

    def get_recent_transcript_entries(self, seconds: float) -> list[str]:
        sec = max(1.0, float(seconds))
        return self._call_on_qt(
            lambda: self.ctrl.transcript.entries_since(time.monotonic() - sec, include_pending=True)
        )

    def cancel_recap(self) -> bool:
        return bool(self._call_on_qt(self.ctrl._cancel_desktop_recap))

    def get_state_snapshot(self) -> dict:
        devices = self._list_devices_cached()

        def _do() -> dict:
            c = self.ctrl
            sp_list = c._serialize_speakers()
            return {
                "state": c.last_state,
                "status": c.last_status,
                "running": bool(c.worker.running),
                "has_loaded_gpu_models": c.has_loaded_gpu_models(),
                "config": asdict(c.cfg),
                "speakers": sp_list,
                "saved_voiceprints": c.diarizer.list_saved_voiceprints(),
                "saved_voiceprints_meta": c.diarizer.list_saved_voiceprints_detail(),
                "devices": devices,
                "transcript_count": c.transcript.record_count,
                "transcript_tail": c.transcript.tail_entries(100),
                "pending_transcript_line": c.transcript.format_pending_line(c.cfg),
                "caption_blocks": c._serialize_caption_blocks(),
                "bound_filename": c.transcript.bound_filename,
                "has_unsaved": c.transcript.has_unsaved,
                "logging_enabled": bool(c.cfg.transcript_logging_enabled),
            }

        return self._call_on_qt(_do)

    def patch_config(self, updates: dict) -> dict:
        def _do() -> dict:
            c = self.ctrl
            cfg = c.cfg
            need_switch = False
            need_restart = False
            need_live_params = False
            need_theme = False
            need_speaker_cfg = False

            for k, v in updates.items():
                if not hasattr(cfg, k):
                    continue
                old = getattr(cfg, k)
                if old == v:
                    continue
                if k == "transcript_logging_enabled":
                    flushed = c.transcript.force_flush(cfg, logging_enabled=bool(old))
                    if not v:
                        c.transcript.flush_disk_sync()
                    if old and flushed is not None:
                        idx, line = flushed
                        if idx >= 0 and line:
                            if c.settings_win and c.settings_win.isVisible():
                                c.settings_win.sync_transcript_view()
                            c._publish_transcript_event("append")
                            c._check_keyword_watch_turn(idx, line, body_only=True)
                setattr(cfg, k, v)
                if k in ("device", "provider", "speaker_model", "refiner_model", "refiner_precision", "refiner_enabled", "speaker_id_enabled"):
                    need_switch = True
                elif k == "capture_block_ms":
                    need_restart = True
                elif k in ("step_chunks", "right_frames", "use_agc"):
                    need_live_params = True
                elif k == "ui_theme":
                    need_theme = True
                elif k in (
                    "speaker_threshold",
                    "speaker_max_count",
                    "speaker_use_vad",
                    "speaker_collar_ms",
                    "speaker_min_turn_s",
                    "speaker_ambiguity_margin",
                    "speaker_enroll_min_quality",
                    "speaker_asnorm_enabled",
                    "speaker_strict_cuda",
                ):
                    need_speaker_cfg = True

            if need_theme:
                c.apply_ui_theme(cfg.ui_theme, persist=False)
            if need_speaker_cfg and not need_switch:
                c.diarizer.configure(
                    cfg.speaker_threshold,
                    cfg.speaker_max_count,
                    model_choice=cfg.speaker_model,
                    provider=cfg.provider,
                    use_vad=cfg.speaker_use_vad,
                    collar_ms=cfg.speaker_collar_ms,
                    min_turn_s=cfg.speaker_min_turn_s,
                    ambiguity_margin=cfg.speaker_ambiguity_margin,
                    enroll_min_quality=cfg.speaker_enroll_min_quality,
                    asnorm_enabled=cfg.speaker_asnorm_enabled,
                    strict_cuda=cfg.speaker_strict_cuda,
                )
            if need_switch:
                c.switch_models(reason="web bridge config patch", notify_bridge=False)
            elif need_restart:
                save_config(cfg)
                c.worker.restart()
            elif need_live_params:
                save_config(cfg)
                c.worker.apply_live_engine_params()

            c.apply_overlay_settings(notify_bridge=False)
            if need_speaker_cfg or need_switch:
                c._publish_speakers()
            return asdict(cfg)

        return self._call_on_qt(_do)

    def unload_gpu_models(self) -> None:
        self._call_on_qt(self.ctrl.unload_gpu_models)

    def request_pairing(self, request_id: str, origin: str, ttl_s: int, on_decision) -> bool:
        return bool(
            self._call_on_qt(
                lambda: self.ctrl.show_pair_approval(request_id, origin, ttl_s, on_decision)
            )
        )

    def cancel_pairing(self, request_id: str) -> None:
        self._call_on_qt(lambda: self.ctrl.dismiss_pair_approval(request_id))

    def run_action(self, action: str, params: dict) -> dict:
        def _do() -> dict:
            c = self.ctrl
            if action == "toggle_live":
                c.toggle_live()
                return {"ok": True, "running": bool(c.worker.running)}
            if action == "start_live":
                if not c.worker.running:
                    c.toggle_live()
                return {"ok": True, "running": bool(c.worker.running)}
            if action == "pause_live":
                if c.worker.running:
                    c.toggle_live()
                return {"ok": True, "running": bool(c.worker.running)}
            if action == "unload_gpu":
                c.unload_gpu_models()
                return {"ok": True, "has_loaded_gpu_models": c.has_loaded_gpu_models()}
            if action == "toggle_lock":
                c.toggle_lock()
                return {"ok": True, "locked": bool(c.cfg.locked)}
            if action == "toggle_visible":
                c.toggle_visible()
                return {"ok": True, "visible": bool(c.cfg.visible)}
            if action == "locate_box":
                c.locate_box()
                return {"ok": True}
            if action == "test_caption":
                c.show_test_caption()
                return {"ok": True}
            if action == "snap_bottom_center":
                c.overlay.snap_bottom_center()
                return {"ok": True}
            if action == "rename_speaker":
                sid = str(params.get("speaker_id") or "").strip()
                new_name = str(params.get("new_name") or "").strip()
                if not sid:
                    raise ValueError("speaker_id is required")
                canon = c.rename_speaker(sid, new_name)
                return {"ok": True, "speaker_id": canon}
            if action == "merge_speakers":
                src = str(params.get("source_id") or "").strip()
                tgt = str(params.get("target_id") or "").strip()
                if not src or not tgt or src == tgt:
                    raise ValueError("distinct source_id and target_id are required")
                ok = c.merge_speakers(src, tgt)
                if not ok:
                    return {"ok": False, "status": 400, "error": "Could not merge selected speakers."}
                return {"ok": True}
            if action == "save_voiceprint":
                sid = str(params.get("speaker_id") or "").strip()
                if not sid:
                    raise ValueError("speaker_id is required")
                ok = c.save_speaker_voiceprint(sid)
                if not ok:
                    return {"ok": False, "status": 400, "error": "Could not save voiceprint yet (needs speech or voiceprints.json error)."}
                return {"ok": True}
            if action == "delete_voiceprint":
                name = str(params.get("name") or "").strip()
                if not name:
                    raise ValueError("name is required")
                ok = c.delete_speaker_voiceprint(name)
                if not ok:
                    return {"ok": False, "status": 400, "error": f"Saved voiceprint {name!r} was not found."}
                return {"ok": True}
            if action == "reset_speakers":
                c.reset_speakers()
                return {"ok": True}
            if action == "toggle_logging":
                c.toggle_logging()
                return {"ok": True, "logging_enabled": bool(c.cfg.transcript_logging_enabled)}
            if action == "clear_transcript":
                c.clear_transcript()
                return {"ok": True}
            if action == "save_transcript":
                raw_name = str(params.get("filename") or "").strip()
                clean_name = c.transcript.sanitize_filename(raw_name or c.transcript.bound_filename or c.transcript.default_filename())
                target = c.transcript.target_dir(c.cfg) / clean_name
                saved = c.transcript.save_to_file(
                    target,
                    c.cfg,
                    bind_session=bool(params.get("bind", True)),
                    include_pending=bool(c.cfg.transcript_logging_enabled),
                )
                c.last_saved_transcript_path = saved
                c._sync_menus()
                out_res: dict[str, Any] = {"ok": True, "filename": saved.name}
                if c.transcript.last_translation_file is not None:
                    out_res["translation_filename"] = c.transcript.last_translation_file.name
                return out_res
            if action == "save_replay_clip":
                raw_sec = params.get("seconds")
                sec_arg = int(raw_sec) if isinstance(raw_sec, (int, float)) and not isinstance(raw_sec, bool) else None
                res = c.save_replay_clip(seconds=sec_arg)
                if isinstance(res, dict):
                    res = {k: v for k, v in res.items() if k not in ("wav_path", "txt_path")}
                return res
            if action == "apply_look_preset":
                name = str(params.get("name") or "").strip()
                if not apply_look_preset(c.cfg, name):
                    raise ValueError(f"unknown look preset: {name!r}")
                c.apply_overlay_settings()
                return {"ok": True, "config": asdict(c.cfg)}
            if action == "apply_model_preset":
                name = str(params.get("name") or "").strip()
                if not apply_model_preset(c.cfg, name):
                    raise ValueError(f"unknown model preset: {name!r}")
                c.switch_models(reason=f"web preset '{name}'")
                return {"ok": True, "config": asdict(c.cfg)}
            raise ValueError(f"unknown action: {action!r}")

        return self._call_on_qt(_do)


class OverlayApp(QObject):
    transcript_refined = Signal(int, str, int)
    transcript_refine_done = Signal(int, int)
    transcript_translated = Signal(int, str, str, int)
    transcript_translate_ready = Signal(int, str, int)
    pass3_block_ready = Signal(object)
    pass3a_job_ready = Signal(object)
    pass3b_sweep_ready = Signal(object)
    speaker_polished = Signal(int, str, int)
    speaker_merged = Signal(str, str)
    speaker_boundary = Signal(str, str, float, int)

    def __init__(
        self,
        qapp: QApplication,
        *,
        cli_telemetry: bool = False,
        cli_debug_attribution: bool = False,
        cli_soak: bool = False,
    ) -> None:
        super().__init__()
        self.qapp = qapp
        self._cli_telemetry: bool = bool(cli_telemetry)
        self._cli_debug_attribution: bool = bool(cli_debug_attribution)
        self._cli_soak: bool = bool(cli_soak)
        self.cfg = load_config()
        self.buffer = CaptionBuffer()
        self.transcript = TranscriptLogger(TRANSCRIPTS_DIR)
        self._kw_enabled_cached: bool = bool(self.cfg.keyword_watch_enabled)
        self._kw_raw_cached: str = self.cfg.keyword_watch_terms
        self._kw_matcher: KeywordWatchMatcher = compile_keyword_watch(self._kw_raw_cached)
        self._kw_tracker = KeywordAlertTracker()
        self.diarizer = SpeakerDiarizer(
            threshold=self.cfg.speaker_threshold,
            max_speakers=self.cfg.speaker_max_count,
            model_choice=self.cfg.speaker_model,
            provider=self.cfg.provider,
            use_vad=self.cfg.speaker_use_vad,
            collar_ms=self.cfg.speaker_collar_ms,
            min_turn_s=self.cfg.speaker_min_turn_s,
            ambiguity_margin=self.cfg.speaker_ambiguity_margin,
            enroll_min_quality=self.cfg.speaker_enroll_min_quality,
            asnorm_enabled=self.cfg.speaker_asnorm_enabled,
            strict_cuda=self.cfg.speaker_strict_cuda,
            on_utterance_speaker=lambda idx, sp, gen: self.speaker_polished.emit(idx, sp, gen),
            on_speaker_merged=self.speaker_merged.emit,
            on_turn_boundary=self.speaker_boundary.emit,
        )
        self.refiner = TranscriptRefiner(
            DEFAULT_REFINER_DIR,
            provider=self.cfg.provider,
            model_kind=self.cfg.refiner_model,
            precision=self.cfg.refiner_precision,
            source_language=self.cfg.source_language,
            dual_subtitles_enabled=self.cfg.dual_subtitles_enabled,
            target_language=self.cfg.target_language,
            dual_translator=self.cfg.dual_translator,
            dual_context_lines=self.cfg.dual_context_lines,
            refine_timeout_s=self.cfg.refiner_timeout_s,
            min_word_retention=self.cfg.refiner_min_word_retention,
            on_refined=lambda idx, txt, ep: self.transcript_refined.emit(idx, txt, ep),
            on_refine_done=lambda idx, ep: self.transcript_refine_done.emit(idx, ep),
            on_translated=lambda idx, txt, lg, ep: self.transcript_translated.emit(idx, txt, lg, ep),
            on_llm_translate_ready=lambda idx, txt, ep: self.transcript_translate_ready.emit(idx, txt, ep),
            llm_translate_fn=self._translate_via_llm,
        )
        self._turn_start_seq: int = self.buffer.current_seq()
        self._turn_spans: dict[int, tuple[int, int, str]] = {}
        self._logical_caption_lines: list[DisplayLine] = []
        self._last_published_pending_line: str = ""
        self._last_published_caption_blocks: dict | None = None
        self._pending_group_tr_spans: dict[int, deque[tuple[int, int]]] = {}
        self._refined_changed_indices: set[int] = set()
        self._last_published_speakers_ver: int = -1
        self.telemetry = TelemetryLogger(
            APP_DIR / "telemetry",
            enabled=self._effective_telemetry_enabled(),
            soak_metrics=self._effective_soak_metrics(),
        )
        self.overlay = CaptionOverlay(self.cfg)
        self.worker = CaptureWorker(self.cfg, self.diarizer)
        self.worker.telemetry = self.telemetry
        self.standby_watchdog = StandbyAudioWatchdog(self.cfg)
        self.bridge_adapter = QtBridgeAdapter(self)
        self.web_bridge = LocalWebBridge(
            self.bridge_adapter,
            host=self.cfg.web_bridge_host,
            port=self.cfg.web_bridge_port,
            allowed_origins=self.cfg.web_bridge_allowed_origins,
        )
        self.pass3_refiner = Pass3Refiner(
            transcript=self.transcript,
            get_config=lambda: self.bridge_adapter.get_config(),
            get_vocab_rules=lambda cfg_snap: self.transcript._get_vocab(cfg_snap),
            is_refiner_active=lambda: bool(self.cfg.refiner_enabled and self.refiner.is_available()),
            is_live_llm_busy=self.refiner.is_translation_inflight,
            llm_edit_fn=self._copyedit_pass3_via_llm,
            on_block_ready=lambda res: self.pass3_block_ready.emit(res),
            enabled=bool(self.cfg.pass3_refiner_enabled),
            window_s=int(self.cfg.pass3_window_s),
            min_token_retention=float(self.cfg.pass3_min_token_retention),
        )
        self.pass3b_reclusterer = Pass3BSpeakerReclusterer(
            transcript=self.transcript,
            audio_ring=self.worker.pass3_audio_ring,
            diarizer=self.diarizer,
            get_config=lambda: self.bridge_adapter.get_config(),
            on_sweep_ready=lambda res: self.pass3b_sweep_ready.emit(res),
            enabled=bool(self.cfg.pass3_speaker_recluster_enabled and self.cfg.speaker_id_enabled),
            ensemble_enabled=bool(self.cfg.pass3_speaker_ensemble_enabled),
        )
        self.pass3a_redecoder = Pass3AAcousticRedecoder(
            transcript=self.transcript,
            audio_ring=self.worker.pass3_audio_ring,
            refiner=self.refiner,
            get_config=lambda: self.bridge_adapter.get_config(),
            get_vocab_rules=lambda cfg_snap: self.transcript._get_vocab(cfg_snap),
            on_job_ready=lambda res: self.pass3a_job_ready.emit(res),
            enabled=bool(self.cfg.pass3_acoustic_redecode_enabled and self.cfg.refiner_enabled),
            beam_size=int(self.cfg.pass3_beam_size),
        )
        self._sync_telemetry_callbacks()
        self._reminder_pending: bool = False
        self._reminder_ts: float = 0.0
        self.settings_win: SettingsWindow | None = None
        self._save_dialog: SaveTranscriptDialog | None = None
        self._analyzer_dialog: TranscriptAnalyzerDialog | None = None
        self._pair_dialog: PairApprovalDialog | None = None
        self._recap_dialog: CatchMeUpDialog | None = None
        self._recap_cancel: threading.Event | None = None
        self._recap_thread: threading.Thread | None = None
        self._recap_job_id: int = 0
        self._shutdown_evt = threading.Event()
        self._ollama_autostart_thread: threading.Thread | None = None
        self._tools_menu: QMenu | None = None
        self._restart_requested: bool = False
        self.last_saved_transcript_path: Path | None = None
        self.last_state: str = "loading"
        self.last_status: str = "Starting..."

        self.overlay.geometry_changed.connect(self._on_overlay_geometry)
        self.overlay.font_size_changed.connect(self._on_overlay_font)
        self.overlay.settings_requested.connect(self.show_settings)
        self.overlay.lock_toggled.connect(self.set_locked)

        self.worker.caption_update.connect(self._on_caption)
        self.worker.speakers_changed.connect(self._on_speakers_changed)
        self.worker.state_changed.connect(self._on_state)
        self.worker.idle_auto_stopped.connect(self._on_idle_auto_stopped)
        self.standby_watchdog.audio_reminder.connect(self._on_standby_audio_reminder)
        self.transcript_refined.connect(self._on_transcript_refined)
        self.transcript_refine_done.connect(self._on_transcript_refine_done)
        self.transcript_translated.connect(self._on_transcript_translated)
        self.transcript_translate_ready.connect(self._on_llm_translate_ready)
        self.pass3_block_ready.connect(self._on_pass3_block_ready)
        self.pass3a_job_ready.connect(self._on_pass3a_job_ready)
        self.pass3b_sweep_ready.connect(self._on_pass3b_sweep_ready)
        self.speaker_polished.connect(self._on_speaker_polished)
        self.speaker_merged.connect(self._on_speaker_merged)
        self.speaker_boundary.connect(self._on_speaker_boundary)

        self._icons = {s: _make_tray_icon(s) for s in STATE_COLORS}
        self.qapp.setWindowIcon(self._icons["live"])
        self.tray = QSystemTrayIcon(self._icons["live"], self.qapp)
        self.tray.setToolTip("Rhythm-ASR")
        self.tray.activated.connect(self._on_tray_click)
        self.tray.messageClicked.connect(self._on_tray_message_clicked)
        self._build_tray_menu()
        self.tray.show()
        self.apply_ui_theme(self.cfg.ui_theme, persist=False)

        self._tick_timer = QTimer(self, interval=80, timeout=self._on_tick)
        self._tick_timer.start()

        self.hotkeys = HotkeyFilter({
            HK_TOGGLE: self.toggle_live,
            HK_LOCK: self.toggle_lock,
            HK_VISIBLE: self.toggle_visible,
            HK_COPY: self.copy_recent_transcript,
            HK_REPLAY: self.save_replay_clip,
            HK_RECAP: self.trigger_catch_me_up,
        })
        self.qapp.installNativeEventFilter(self.hotkeys)
        self.qapp.aboutToQuit.connect(self._cleanup)

    @staticmethod
    def list_loopback_names() -> list[str]:
        return list_loopback_names()

    def _build_tray_menu(self) -> None:
        menu = QMenu()
        menu.addAction("Open Web UI", self.open_web_ui)
        menu.addAction("Desktop Settings...", self.show_settings)
        menu.addSeparator()

        self.act_toggle = menu.addAction("Pause captions (Ctrl+Alt+S)", self.toggle_live)
        self.act_visible = QAction("Show overlay (Ctrl+Alt+H)", menu, checkable=True)
        self.act_visible.setChecked(self.cfg.visible)
        self.act_visible.triggered.connect(lambda checked: self.set_visible(checked))
        menu.addAction(self.act_visible)
        menu.addSeparator()

        tools = QMenu("More Tools", menu)
        self._tools_menu = tools
        self.act_logging = tools.addAction("Stop logging", self.toggle_logging)
        self.act_save_as = tools.addAction("Save transcript as...", lambda: self.prompt_save_transcript("save_as"))
        tools.addAction("Catch Me Up (Ctrl+Alt+R)", self.trigger_catch_me_up)
        tools.addAction("Save replay clip (Ctrl+Alt+K)", self.save_replay_clip)
        tools.addAction("Copy recent transcript (Ctrl+Alt+C)", self.copy_recent_transcript)
        self.act_analyze = tools.addAction(
            "Analyze transcript...",
            lambda: self.open_transcript_analyzer("tray"),
        )
        tools.addSeparator()
        self.act_lock = QAction("Lock click-through (Ctrl+Alt+L)", tools, checkable=True)
        self.act_lock.setChecked(self.cfg.locked)
        self.act_lock.triggered.connect(lambda checked: self.set_locked(checked))
        tools.addAction(self.act_lock)
        tools.addAction("Locate box (5s)", self.locate_box)
        tools.addAction("Snap to bottom center", self.overlay.snap_bottom_center)
        tools.addSeparator()
        tools.addAction("Reset session speakers", self.reset_speakers)
        self.act_unload_gpu = tools.addAction("Unload GPU models", self.unload_gpu_models)
        self.act_unload_gpu.setEnabled(False)
        tools.addAction("Copy OBS URL", self.copy_obs_url)
        tools.addAction("Copy pairing key", self.copy_web_pairing_token)
        menu.addMenu(tools)

        menu.addSeparator()
        menu.addAction("Restart Rhythm-ASR", self.restart_app)
        menu.addAction("Quit", self.qapp.quit)
        self.tray.setContextMenu(menu)

    def restart_app(self) -> None:
        """Cleanly shut down audio/GPU/bridge/mutex and relaunch a fresh Rhythm-ASR process."""
        self._restart_requested = True
        self.qapp.quit()

    def _serialize_caption_lines(self) -> list[dict]:
        out: list[dict] = []
        use_colors = bool(self.cfg.speaker_colors_enabled)
        for dl in self._logical_caption_lines:
            sid = dl.speaker_id
            raw_sp_color = _qt_argb_to_css_hex(speaker_color(sid)) if sid else ""
            sp_label = self.diarizer.display_name(sid) if sid else ""
            out.append(
                {
                    "text": dl.text,
                    "speaker_id": sid,
                    "speaker_label": sp_label,
                    "speaker_prefix": dl.speaker_prefix,
                    "color": raw_sp_color if use_colors else "",
                    "speaker_color": raw_sp_color,
                    "is_translation": bool(dl.is_translation),
                }
            )
        return out

    def _serialize_caption_blocks(self) -> dict:
        if not self.cfg.dual_subtitles_enabled:
            return {"turns": [], "translated": [], "native": [], "live": None}
        raw = self.buffer.translation_blocks(
            self.cfg,
            resolve_name=self.diarizer.display_name,
            finalized_before_seq=self._turn_start_seq,
        )
        use_colors = bool(self.cfg.speaker_colors_enabled)

        def _enrich(item: dict | None) -> dict | None:
            if not item:
                return None
            sid = str(item.get("speaker_id", "") or "")
            raw_sp_color = _qt_argb_to_css_hex(speaker_color(sid)) if sid else ""
            sp_label = self.diarizer.display_name(sid) if sid else ""
            out_d: dict[str, Any] = {
                "speaker_id": sid,
                "speaker_label": sp_label,
                "speaker_prefix": str(item.get("speaker_prefix", "")),
                "color": raw_sp_color if use_colors else "",
                "speaker_color": raw_sp_color,
            }
            if "text" in item:
                out_d["text"] = str(item.get("text", ""))
            if "is_passthrough" in item:
                out_d["is_passthrough"] = bool(item.get("is_passthrough", False))
            if "native" in item or "translated" in item:
                out_d["native"] = str(item.get("native", ""))
                out_d["translated"] = str(item.get("translated", ""))
            return out_d

        return {
            "turns": [x for x in (_enrich(it) for it in raw.get("turns", [])) if x],
            "translated": [x for x in (_enrich(it) for it in raw.get("translated", [])) if x],
            "native": [x for x in (_enrich(it) for it in raw.get("native", [])) if x],
            "live": _enrich(raw.get("live")),
        }

    def _set_overlay_lines(self, dlines: list[DisplayLine], *, force_publish: bool = False) -> None:
        new_lines = list(dlines)
        unchanged = (not force_publish) and (new_lines == self._logical_caption_lines)
        self._logical_caption_lines = new_lines
        self.overlay.set_lines(dlines)
        has_ws = self.web_bridge._ws_clients_count > 0
        pending_ln = self.transcript.format_pending_line(self.cfg) if has_ws else ""
        blocks_now = self._serialize_caption_blocks() if has_ws else None
        blocks_changed = has_ws and (blocks_now != self._last_published_caption_blocks)
        if not unchanged or blocks_changed or (has_ws and pending_ln != self._last_published_pending_line):
            self._publish_captions(pending_line=pending_ln, caption_blocks=blocks_now)

    def _publish_captions(
        self,
        *,
        pending_line: str | None = None,
        caption_blocks: dict | None = None,
    ) -> None:
        if self.web_bridge._ws_clients_count <= 0:
            return
        pend = (
            self.transcript.format_pending_line(self.cfg)
            if pending_line is None
            else pending_line
        )
        blocks = self._serialize_caption_blocks() if caption_blocks is None else caption_blocks
        self._last_published_pending_line = pend
        self._last_published_caption_blocks = blocks
        self.web_bridge.publish(
            "caption",
            {
                "lines": self._serialize_caption_lines(),
                "pending_line": pend,
                "caption_blocks": blocks,
            },
        )
        if self.telemetry.enabled and self._effective_attribution_trace():
            lines_now = self._logical_caption_lines
            self.telemetry.emit(
                "caption_emit",
                surface="ws_caption",
                line_count=len(lines_now),
                translation_lines=sum(1 for dl in lines_now if dl.is_translation),
                speakers=[dl.speaker_id for dl in lines_now if dl.speaker_id],
                has_pending=bool(pend),
                ws_clients=int(self.web_bridge._ws_clients_count),
            )

    def _publish_config(self) -> None:
        if self.web_bridge._ws_clients_count <= 0:
            return
        self.web_bridge.publish("config_updated", {"config": asdict(self.cfg)})

    def _publish_transcript_event(self, action: str = "update") -> None:
        if self.web_bridge._ws_clients_count <= 0:
            return
        total_cnt, tail_off, tail_lns = self.transcript.tail_delta(8)
        pend = self.transcript.format_pending_line(self.cfg)
        self._last_published_pending_line = pend
        self.web_bridge.publish(
            "transcript_line",
            {
                "action": action,
                "count": total_cnt,
                "tail_line": tail_lns[-1] if tail_lns else "",
                "tail_offset": tail_off,
                "tail_lines": tail_lns,
                "pending_line": pend,
                "bound_filename": self.transcript.bound_filename,
                "has_unsaved": self.transcript.has_unsaved,
            },
        )
        if self.telemetry.enabled and self._effective_attribution_trace():
            self.telemetry.emit(
                "caption_emit",
                surface="ws_transcript",
                action=action,
                count=int(total_cnt),
                tail_offset=int(tail_off),
                tail_count=len(tail_lns),
                has_pending=bool(pend),
                ws_clients=int(self.web_bridge._ws_clients_count),
            )

    def _serialize_speakers(self) -> list[dict]:
        out: list[dict] = []
        rank_all_fn = getattr(self.diarizer, "rank_all_merge_targets", None)
        all_ranked: dict[str, list[tuple[str, str, float, bool]]] | None = (
            rank_all_fn() if callable(rank_all_fn) else None
        )
        has_rank = callable(getattr(self.diarizer, "rank_merge_targets", None))
        for sid, lbl in self.diarizer.list_speakers():
            candidates: list[dict] = []
            raw_cands = (
                all_ranked.get(sid, [])
                if all_ranked is not None
                else (self.diarizer.rank_merge_targets(sid) if has_rank else [])
            )
            for tgt_id, tgt_lbl, sim, is_unseen_saved in raw_cands:
                sim_val = float(sim)
                if not math.isfinite(sim_val):
                    sim_val = 0.0
                candidates.append(
                    {
                        "id": tgt_id,
                        "label": tgt_lbl,
                        "similarity": round(max(0.0, min(1.0, sim_val)), 3),
                        "is_saved": bool(is_unseen_saved),
                    }
                )
            out.append(
                {
                    "id": sid,
                    "label": lbl,
                    "color": _qt_argb_to_css_hex(speaker_color(sid)),
                    "merge_candidates": candidates,
                }
            )
        return out

    def _publish_speakers(self, *, transcript_changed: bool = False) -> None:
        self._last_published_speakers_ver = self.diarizer.speakers_version
        if self.web_bridge._ws_clients_count <= 0:
            return
        self.web_bridge.publish(
            "speaker_update",
            {
                "speakers": self._serialize_speakers(),
                "saved_voiceprints": self.diarizer.list_saved_voiceprints(),
                "saved_voiceprints_meta": self.diarizer.list_saved_voiceprints_detail(),
                "transcript_changed": bool(transcript_changed),
            },
        )

    def _render_buffer(self, *, force_publish: bool = False) -> None:
        dlines = self.buffer.display_lines(
            self.cfg,
            fits_px=self.overlay.make_fits_fn(),
            resolve_name=self.diarizer.display_name,
            fits_tr_px=self.overlay.make_fits_fn(scale=0.86),
        )
        self._set_overlay_lines(dlines, force_publish=force_publish)

    def _notify_tray(
        self,
        text: str,
        icon: QSystemTrayIcon.MessageIcon = QSystemTrayIcon.MessageIcon.Information,
        ms: int = 2500,
        *,
        is_reminder: bool = False,
    ) -> None:
        """Show a tray notification while keeping clickable reminder state strictly scoped."""
        self._reminder_pending = bool(is_reminder)
        self._reminder_ts = time.monotonic() if is_reminder else 0.0
        self.tray.showMessage("Rhythm-ASR", text, icon, ms)

    def _start_live_capture(self) -> None:
        self._reminder_pending = False
        self._reminder_ts = 0.0
        self.standby_watchdog.stop()
        self.worker.start()
        if self.cfg.pass3_refiner_enabled:
            self.pass3_refiner.start()
        if self.cfg.pass3_speaker_recluster_enabled and self.cfg.speaker_id_enabled:
            self.pass3b_reclusterer.start()
        if self.cfg.pass3_acoustic_redecode_enabled and self.cfg.refiner_enabled:
            self.pass3a_redecoder.start()
        needs_local_ollama = (
            self.cfg.summary_provider == "ollama"
            and (
                self.cfg.pass3_refiner_enabled
                or (self.cfg.dual_subtitles_enabled and self.cfg.dual_translator != "canary_ast")
            )
        )
        if needs_local_ollama and (
            self._ollama_autostart_thread is None or not self._ollama_autostart_thread.is_alive()
        ):
            th_oll = threading.Thread(
                target=ensure_local_ollama_running,
                args=(DEFAULT_OLLAMA_URL,),
                kwargs={"cancel_evt": self._shutdown_evt},
                name="rhythm-ollama-autostart",
                daemon=True,
            )
            self._ollama_autostart_thread = th_oll
            th_oll.start()

    def _sync_standby_watchdog(self, *, clear_cooldown: bool = False) -> None:
        if self.worker.running or not self.cfg.standby_audio_remind_enabled:
            self._reminder_pending = False
            self._reminder_ts = 0.0
            self.standby_watchdog.stop()
        elif self.standby_watchdog.running:
            self.standby_watchdog.configure_live()
        else:
            self.standby_watchdog.start(clear_cooldown=clear_cooldown)

    def start(self, open_settings: bool) -> None:
        if self.cfg.visible:
            self.overlay.show()
            if not self.cfg.locked:
                self.overlay.flash_guide("Rhythm-ASR ready (drag to move, edges to resize)", ms=3500)
        if not self.cfg.autostart_live:
            self._on_state("off", "Paused · Standby (Ctrl+Alt+S to start)")
        if self.cfg.web_bridge_enabled:
            self.web_bridge.start()
        if open_settings:
            self.open_preferred_ui()
        if self.cfg.autostart_live:
            self._start_live_capture()
        else:
            self._sync_standby_watchdog(clear_cooldown=True)

    def _local_bridge_origin(self) -> str:
        port = self.web_bridge.bound_port or int(self.cfg.web_bridge_port)
        host = (self.cfg.web_bridge_host or "127.0.0.1").strip()
        local_host = "127.0.0.1" if host in ("", "127.0.0.1", "localhost", "0.0.0.0", "::", "::1") else host
        if ":" in local_host and not local_host.startswith("["):
            local_host = f"[{local_host}]"
        return f"http://{local_host}:{port}"

    def build_web_ui_url(self, *, mode: str | None = None, include_pair_hash: bool = True) -> str:
        local_origin = self._local_bridge_origin()
        target_mode = (mode or self.cfg.ui_mode or "local_web").strip()
        if target_mode == "hosted_pwa" and DEFAULT_HOSTED_ORIGINS:
            base = DEFAULT_HOSTED_ORIGINS[0].rstrip("/")
            if not include_pair_hash:
                return f"{base}/"
            # Always include explicit bridge origin so a stale Tailscale/custom URL in localStorage
            # can never receive the local desktop bearer token.
            frag = (
                f"#pair={quote(self.web_bridge.token, safe='')}"
                f"&bridge={quote(local_origin, safe='')}"
            )
            return f"{base}/{frag}"
        if not include_pair_hash:
            return f"{local_origin}/"
        return f"{local_origin}/#pair={quote(self.web_bridge.token, safe='')}"

    def build_obs_url(self, *, include_token_hash: bool = True) -> str:
        local_origin = self._local_bridge_origin()
        if not include_token_hash:
            return f"{local_origin}/obs"
        return f"{local_origin}/obs#token={quote(self.web_bridge.token, safe='')}"

    def copy_obs_url(self) -> None:
        """Start local bridge if needed and copy the transparent OBS Browser Source URL to clipboard."""
        if not self.web_bridge.running and not self.web_bridge.start():
            err = self.web_bridge.start_error or "port unavailable"
            self._notify_tray(
                f"Could not start local Web UI bridge ({err}).",
                QSystemTrayIcon.MessageIcon.Warning,
                3500,
            )
            return
        self.qapp.clipboard().setText(self.build_obs_url(include_token_hash=True))
        self._notify_tray(
            "Copied OBS Browser Source URL (recommended size: 1200 x 240).",
            ms=3000,
        )

    def open_web_ui(self, *, mode: str | None = None) -> bool:
        """Open Local Web or Hosted PWA in the default browser with 1-click hash pairing."""
        if not self.web_bridge.running and not self.web_bridge.start():
            err = self.web_bridge.start_error or "port unavailable"
            self._notify_tray(
                f"Could not start local Web UI bridge ({err}).",
                QSystemTrayIcon.MessageIcon.Warning,
                3500,
            )
            return False
        target_mode = mode if mode in ("local_web", "hosted_pwa") else (
            "hosted_pwa" if self.cfg.ui_mode == "hosted_pwa" else "local_web"
        )
        url = self.build_web_ui_url(mode=target_mode, include_pair_hash=True)
        opened = bool(QDesktopServices.openUrl(QUrl(url)))
        if not opened:
            self._notify_tray(
                "Could not open default web browser; falling back to native Settings.",
                QSystemTrayIcon.MessageIcon.Warning,
                3500,
            )
            return False
        return True

    def copy_web_pairing_token(self) -> None:
        """Copy the local 256-bit bearer token to clipboard without logging it."""
        self.qapp.clipboard().setText(self.web_bridge.token)
        self._notify_tray("Copied Web UI pairing token to clipboard.", ms=2500)

    def show_pair_approval(self, request_id: str, origin: str, ttl_s: int, on_decision) -> bool:
        """Show a non-blocking themed Allow/Deny dialog on the Qt main thread for 1-click Web pairing."""
        if self._pair_dialog is not None:
            try:
                self._pair_dialog.dismiss_silently()
            except RuntimeError:
                pass
            self._pair_dialog = None
        dlg = PairApprovalDialog(
            request_id=request_id,
            origin=origin,
            ttl_s=ttl_s,
            on_decision=on_decision,
        )
        dlg.setStyleSheet(build_stylesheet(self.cfg.ui_theme))
        self._apply_win_titlebar_theme(dlg, dark=(self.cfg.ui_theme != "Light"))
        self._pair_dialog = dlg

        def _clear_ref(_obj=None, target=dlg) -> None:
            if self._pair_dialog is target:
                self._pair_dialog = None

        dlg.destroyed.connect(_clear_ref)
        _bring_window_front(dlg)
        return True

    def dismiss_pair_approval(self, request_id: str) -> None:
        dlg = self._pair_dialog
        if dlg is None:
            return
        try:
            if dlg.request_id == str(request_id):
                dlg.dismiss_silently()
                self._pair_dialog = None
        except RuntimeError:
            self._pair_dialog = None

    def open_preferred_ui(self) -> None:
        """Honor cfg.ui_mode while keeping Native GUI always available as fallback and in tray."""
        if self.cfg.web_bridge_enabled and self.cfg.ui_mode in ("local_web", "hosted_pwa"):
            if self.open_web_ui(mode=self.cfg.ui_mode):
                return
        self.show_settings()

    def apply_ui_theme(self, theme: str, persist: bool = True) -> None:
        self.cfg.ui_theme = theme if theme in UI_THEMES else "Dark"
        qss = build_stylesheet(self.cfg.ui_theme)
        if self.settings_win is not None:
            self.settings_win.setStyleSheet(qss)
            self.settings_win.apply_theme(self.cfg.ui_theme)
            self._apply_win_titlebar_theme(self.settings_win, dark=(self.cfg.ui_theme != "Light"))
        if self._save_dialog is not None:
            self._save_dialog.setStyleSheet(qss)
            self._apply_win_titlebar_theme(self._save_dialog, dark=(self.cfg.ui_theme != "Light"))
        if self._analyzer_dialog is not None:
            self._analyzer_dialog.apply_theme(self.cfg.ui_theme)
            self._apply_win_titlebar_theme(self._analyzer_dialog, dark=(self.cfg.ui_theme != "Light"))
        if self._recap_dialog is not None:
            self._recap_dialog.apply_theme(self.cfg.ui_theme)
            self._apply_win_titlebar_theme(self._recap_dialog, dark=(self.cfg.ui_theme != "Light"))
        if self._pair_dialog is not None:
            try:
                self._pair_dialog.setStyleSheet(qss)
                self._apply_win_titlebar_theme(self._pair_dialog, dark=(self.cfg.ui_theme != "Light"))
            except RuntimeError:
                self._pair_dialog = None
        if self.tray.contextMenu() is not None:
            self.tray.contextMenu().setStyleSheet(qss)
        if self._tools_menu is not None:
            self._tools_menu.setStyleSheet(qss)
        if persist:
            save_config(self.cfg)
            self._publish_config()

    @staticmethod
    def _apply_win_titlebar_theme(widget: QWidget, dark: bool) -> None:
        if sys.platform != "win32":
            return
        try:
            hwnd = int(widget.winId())
            val = ctypes.c_int(1 if dark else 0)
            ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(val), ctypes.sizeof(val))
        except Exception:
            pass

    def show_settings(self) -> None:
        if self.settings_win is None:
            self.settings_win = SettingsWindow(self)
            self.settings_win.setStyleSheet(build_stylesheet(self.cfg.ui_theme))
        self.settings_win.sync_transcript_view()
        self.settings_win.refresh()
        self._apply_win_titlebar_theme(self.settings_win, dark=(self.cfg.ui_theme != "Light"))
        _bring_window_front(self.settings_win)

    def locate_box(self) -> None:
        if not self.cfg.visible:
            self.set_visible(True)
        if self.cfg.locked:
            self.set_locked(False)
        self.overlay.flash_guide("Rhythm-ASR: drag to move, drag edges to resize", ms=5000)

    def show_test_caption(self) -> None:
        if not self.cfg.visible:
            self.set_visible(True)
        now = time.monotonic()
        self.buffer.clear()
        self.buffer.add(
            ["Welcome", "to", "the", "5K2K", "OLED", "Pro", "overlay", "preview."],
            "",
            self.cfg,
            now=now,
            speaker_id="Speaker 1",
        )
        sp_tag = SpeakerDiarizer.short_model_tag(self.cfg.speaker_model)
        self.buffer.add(
            [sp_tag, "GPU", "Speaker", "ID", "and", "Silero", "VAD", "are", "active!"],
            "",
            self.cfg,
            now=now,
            speaker_id="Speaker 2",
        )
        self._render_buffer()

    def rename_speaker(self, speaker_id: str, new_name: str) -> str:
        clean = new_name.strip()
        if clean:
            existing_id = self.diarizer.find_speaker_by_name(clean, exclude_id=speaker_id)
            if existing_id is not None:
                if self.merge_speakers(speaker_id, existing_id):
                    return existing_id
        old_label = self.diarizer.display_name(speaker_id)
        self.diarizer.rename(speaker_id, clean)
        new_label = self.diarizer.display_name(speaker_id)
        self._render_buffer(force_publish=True)
        tx_changed = self.transcript.remap_speaker(old_label, new_label, self.cfg)
        if self.settings_win and self.settings_win.isVisible():
            if tx_changed:
                self.settings_win.sync_transcript_view()
            self.settings_win.refresh_speakers()
        if tx_changed:
            self._publish_transcript_event("remap")
        self._publish_speakers(transcript_changed=bool(tx_changed))
        return speaker_id

    def merge_speakers(self, source_id: str, target_id: str) -> bool:
        try:
            src_id, src_label, tgt_id, tgt_label, persisted = self.diarizer.merge_speakers(
                source_id,
                target_id,
                persist_saved=True,
            )
        except Exception as exc:
            self._notify_tray(str(exc), QSystemTrayIcon.MessageIcon.Warning, 2500)
            return False

        for idx, (s_seq, e_seq, sp_id) in list(self._turn_spans.items()):
            if sp_id == src_id:
                self._turn_spans[idx] = (s_seq, e_seq, tgt_id)
        if self.buffer.remap_speaker(src_id, tgt_id):
            self._render_buffer()
        tx_changed = self.transcript.remap_speaker(src_label, tgt_label, self.cfg)
        if src_id != src_label:
            tx_changed = self.transcript.remap_speaker(src_id, tgt_label, self.cfg) or tx_changed
        if self.settings_win and self.settings_win.isVisible():
            self.settings_win.refresh_speakers()
            if tx_changed:
                self.settings_win.sync_transcript_view()

        vp_note = " (saved voiceprint updated)" if persisted else ""
        self._notify_tray(f"Merged '{src_label}' into '{tgt_label}'{vp_note}.", ms=2500)
        if tx_changed:
            self._publish_transcript_event("remap")
        self._publish_speakers(transcript_changed=bool(tx_changed))
        return True

    def save_speaker_voiceprint(self, speaker_id: str) -> bool:
        try:
            saved_name = self.diarizer.save_voiceprint(speaker_id)
            self._notify_tray(
                f"Saved voiceprint for '{saved_name}' across future sessions.",
                ms=2500,
            )
            self._publish_speakers()
            return True
        except Exception as exc:
            self._notify_tray(str(exc), QSystemTrayIcon.MessageIcon.Warning, 2500)
            return False

    def delete_speaker_voiceprint(self, name: str) -> bool:
        if self.diarizer.delete_voiceprint(name):
            self._notify_tray(f"Deleted saved voiceprint '{name}'.", ms=2000)
            self._publish_speakers()
            return True
        return False

    def reset_speakers(self) -> None:
        self.pass3a_redecoder.bump_epoch()
        self.pass3b_reclusterer.bump_epoch()
        self.diarizer.clear_pending_utterances()
        self.diarizer.reset(keep_saved=True)
        self._turn_spans.clear()
        self.buffer.clear()
        self._set_overlay_lines([])
        if self.settings_win and self.settings_win.isVisible():
            self.settings_win.refresh_speakers()
        self._publish_speakers()

    def copy_recent_transcript(self) -> None:
        text = self.transcript.recent_text(self.cfg.copy_lines_count)
        if not text:
            self._notify_tray("No transcript lines captured yet.", ms=2000)
            return
        self.qapp.clipboard().setText(text)
        count = len(text.splitlines())
        self._notify_tray(f"Copied last {count} transcript line(s) to clipboard.", ms=2000)

    def save_replay_clip(self, seconds: int | None = None) -> dict:
        """Save the last N seconds of rolling RAM audio + matching transcript window without pausing."""
        if not self.cfg.replay_buffer_enabled:
            msg = "ShadowPlay Replay Buffer is off. Enable it in Settings first."
            self._notify_tray(msg, QSystemTrayIcon.MessageIcon.Information, 3000)
            return {"ok": False, "status": 400, "error": msg}
        req_s = int(seconds) if seconds is not None else int(self.cfg.replay_buffer_seconds)
        pcm_bytes, duration_s = self.worker.replay_buf.snapshot_pcm16(seconds=req_s)
        if not pcm_bytes or duration_s < 0.25:
            msg = "No live audio captured in the replay buffer yet."
            self._notify_tray(msg, QSystemTrayIcon.MessageIcon.Information, 2500)
            return {"ok": False, "status": 400, "error": msg}
        cutoff_t = time.monotonic() - max(1.0, duration_s + 1.5)
        lines = self.transcript.entries_since(cutoff_t, include_pending=True)
        clips_dir = self.transcript.target_dir(self.cfg) / "clips"
        try:
            res = save_replay_clip_files(clips_dir, pcm_bytes, lines, sample_rate=SAMPLE_RATE)
        except Exception as exc:
            logger.exception("Failed to save replay clip")
            self._notify_tray(f"Replay clip save failed: {exc}", QSystemTrayIcon.MessageIcon.Warning, 3000)
            return {"ok": False, "status": 500, "error": str(exc)}
        self._notify_tray(
            f"Saved {res['duration_s']:.1f}s replay clip to {res['wav_file']} ({res['transcript_lines']} transcript line(s)).",
            ms=3500,
        )
        return res

    def _cancel_desktop_recap(self) -> bool:
        if self._recap_cancel is not None and not self._recap_cancel.is_set():
            self._recap_cancel.set()
            return True
        return False

    def trigger_catch_me_up(self, window_min: int | None = None) -> None:
        """Open compact native Catch Me Up popup and mirror live recap stream to Web PWA without pausing."""
        w_min = max(1, min(30, int(window_min if window_min is not None else self.cfg.recap_window_min)))
        self._cancel_desktop_recap()
        self.web_bridge._cancel_recap_job()

        if self._recap_dialog is None:
            self._recap_dialog = CatchMeUpDialog(
                on_refresh=self.trigger_catch_me_up,
                on_cancel=self._cancel_desktop_recap,
                parent=None,
            )
            self._recap_dialog.apply_theme(self.cfg.ui_theme)
            self._apply_win_titlebar_theme(self._recap_dialog, dark=(self.cfg.ui_theme != "Light"))
            screen = QGuiApplication.primaryScreen()
            if screen is not None:
                geo = screen.availableGeometry()
                self._recap_dialog.move(
                    max(geo.left() + 24, geo.right() - self._recap_dialog.width() - 28),
                    geo.top() + 28,
                )
        else:
            self._recap_dialog.apply_theme(self.cfg.ui_theme)
            self._apply_win_titlebar_theme(self._recap_dialog, dark=(self.cfg.ui_theme != "Light"))

        self._recap_dialog.show()
        _bring_window_front(self._recap_dialog)

        lines = self.transcript.entries_since(time.monotonic() - (w_min * 60.0), include_pending=True)
        opts = AnalysisOptions(
            provider=self.cfg.summary_provider,
            model=self.cfg.summary_model,
            base_url=self.cfg.summary_base_url,
            api_key_env=self.cfg.summary_api_key_env,
            fast_no_think=bool(self.cfg.summary_fast_no_think),
        )
        try:
            turns, first_ts, last_ts, _wc = validate_catch_me_up_lines(lines, opts, window_min=w_min)
        except Exception as exc:
            err_msg = str(exc)
            self._recap_dialog.show_message(w_min, err_msg)
            self.web_bridge.publish(
                "recap_error",
                {"job_id": 0, "window_min": w_min, "error": err_msg, "cancelled": False},
            )
            return

        self._recap_job_id += 1
        job_id = self._recap_job_id
        ws_job_id = -job_id
        cancel_evt = threading.Event()
        self._recap_cancel = cancel_evt
        span = f"{first_ts} - {last_ts}"
        turn_count = len(turns)
        init_msg = f"Recapping last {w_min} min ({turn_count} turns, {span}) via {opts.model}..."
        dlg = self._recap_dialog
        dlg.begin_job(job_id, w_min, init_msg)
        self.web_bridge.publish(
            "recap_status",
            {
                "job_id": ws_job_id,
                "window_min": w_min,
                "turn_count": turn_count,
                "span": span,
                "message": init_msg,
            },
        )

        def _worker() -> None:
            def _on_status(msg: str) -> None:
                dlg.signals.status_text.emit(job_id, msg)
                self.web_bridge.publish(
                    "recap_status",
                    {
                        "job_id": ws_job_id,
                        "window_min": w_min,
                        "turn_count": turn_count,
                        "span": span,
                        "message": msg,
                    },
                )

            def _on_token(tok: str) -> None:
                dlg.signals.token_arrived.emit(job_id, tok)
                self.web_bridge.publish("recap_chunk", {"job_id": ws_job_id, "token": tok})

            try:
                cfg_recap = self.bridge_adapter.get_config()
                vram_recap = self.bridge_adapter.get_vram_mb()
                live_llm_active = bool(
                    getattr(cfg_recap, "pass3_refiner_enabled", False)
                    or getattr(cfg_recap, "dual_subtitles_enabled", False)
                )
                heavy_canary_recap = (
                    cfg_recap.provider == "cuda"
                    and cfg_recap.refiner_enabled
                    and cfg_recap.refiner_model == "canary-1b"
                )
                if live_llm_active and not heavy_canary_recap and not (0 < vram_recap < 11500):
                    win_s_recap = max(30, min(60, int(getattr(cfg_recap, "pass3_window_s", 45) or 45)))
                    recap_ka: int | str = (
                        f"{max(120, win_s_recap * 2 + 30)}s"
                        if getattr(cfg_recap, "pass3_refiner_enabled", False)
                        else "45s"
                    )
                    recap_pref_ctx = 8192 if getattr(cfg_recap, "pass3_refiner_enabled", False) else 0
                else:
                    recap_ka = 0
                    recap_pref_ctx = 0
                md = run_catch_me_up(
                    lines,
                    opts,
                    window_min=w_min,
                    keep_alive=recap_ka,
                    preferred_num_ctx=recap_pref_ctx,
                    cancel_evt=cancel_evt,
                    on_status=_on_status,
                    on_token=_on_token,
                )
                dlg.signals.run_done.emit(job_id, md)
                self.web_bridge.publish(
                    "recap_done",
                    {
                        "job_id": ws_job_id,
                        "window_min": w_min,
                        "turn_count": turn_count,
                        "span": span,
                        "markdown": md,
                    },
                )
            except InterruptedError:
                dlg.signals.run_error.emit(job_id, "cancelled", True)
                self.web_bridge.publish(
                    "recap_error",
                    {"job_id": ws_job_id, "error": "cancelled", "cancelled": True},
                )
            except Exception as exc:
                err = str(exc)
                dlg.signals.run_error.emit(job_id, err, False)
                self.web_bridge.publish(
                    "recap_error",
                    {"job_id": ws_job_id, "error": err, "cancelled": False},
                )

        th = threading.Thread(target=_worker, daemon=True, name=f"rhythm-desktop-recap-{job_id}")
        self._recap_thread = th
        th.start()

    def clear_transcript(self) -> None:
        self.refiner.bump_epoch()
        self.pass3_refiner.bump_epoch()
        self.pass3a_redecoder.bump_epoch()
        self.pass3b_reclusterer.bump_epoch()
        self.diarizer.clear_pending_utterances()
        self.transcript.clear()
        self._kw_tracker.reset()
        self._turn_spans.clear()
        self._pending_group_tr_spans.clear()
        self._refined_changed_indices.clear()
        self._turn_start_seq = self.buffer.current_seq()
        if self.settings_win:
            self.settings_win.sync_transcript_view()
        self._publish_transcript_event("clear")

    def has_loaded_gpu_models(self) -> bool:
        return bool(
            self.worker._engine is not None
            or self.refiner._model is not None
            or self.diarizer.is_loaded
            or self.pass3b_reclusterer.ensemble_loaded
        )

    def _flush_trailing_before_stop(self) -> None:
        """Flush any unfinalized tail utterance and evaluate Keyword Watch before clearing buffer."""
        prev_start_seq = self._turn_start_seq
        end_seq = self.buffer.current_seq()
        if self.cfg.transcript_logging_enabled:
            flushed = self.transcript.force_flush(self.cfg, logging_enabled=True)
            self.transcript.flush_disk_sync()
            if flushed is not None:
                idx, line = flushed
                self._turn_start_seq = end_seq
                if idx >= 0 and line:
                    if self.settings_win and self.settings_win.isVisible():
                        self.settings_win.sync_transcript_view()
                    self._publish_transcript_event("append")
                    self._check_keyword_watch_turn(idx, line, body_only=True)
        else:
            flushed = self.transcript.force_flush(self.cfg, logging_enabled=False)
            if flushed is not None:
                idx, _ = flushed
                self._turn_start_seq = end_seq
                if self.cfg.keyword_watch_enabled:
                    eph_txt = self.buffer.span_text(prev_start_seq, end_seq, self.cfg)
                    if eph_txt:
                        sp_lbl = (
                            self.diarizer.display_name(self.diarizer.current_speaker_id)
                            if self.diarizer.current_speaker_id
                            else ""
                        )
                        self._check_keyword_watch_turn(
                            idx,
                            eph_txt,
                            fallback_speaker=sp_lbl,
                            body_only=False,
                        )

    def unload_gpu_models(self) -> None:
        """Release all loaded ONNX models from GPU VRAM while paused."""
        self.pass3_refiner.stop()
        self.pass3a_redecoder.stop()
        self.pass3b_reclusterer.stop()
        if self.worker.running:
            self._flush_trailing_before_stop()
            self.worker.stop()
            self.buffer.clear()
            self._set_overlay_lines([])
        self.worker.unload_engine()
        self.refiner.unload()
        self.diarizer.unload()
        gc.collect()
        self._on_state("off", "GPU Unloaded · Standby (Ctrl+Alt+S to load)")
        self._sync_standby_watchdog(clear_cooldown=False)

    def toggle_logging(self) -> None:
        self.set_logging_enabled(not self.cfg.transcript_logging_enabled)

    def set_logging_enabled(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if enabled == self.cfg.transcript_logging_enabled:
            return
        if not enabled:
            flushed = self.transcript.force_flush(self.cfg, logging_enabled=True)
            self.transcript.flush_disk_sync()
            if flushed is not None:
                self._turn_start_seq = self.buffer.current_seq()
                idx, line = flushed
                if idx >= 0 and line:
                    if self.settings_win and self.settings_win.isVisible():
                        self.settings_win.sync_transcript_view()
                    self._publish_transcript_event("append")
                    self._check_keyword_watch_turn(idx, line, body_only=True)
            self.cfg.transcript_logging_enabled = False
            save_config(self.cfg)
            self._publish_config()
            last_path = self.transcript.session_file
            need_save_prompt = self.transcript.has_unsaved
            if not need_save_prompt and self.transcript.bound_filename:
                saved_name = self.transcript.bound_filename
                self.last_saved_transcript_path = last_path
                self.transcript.unbind_session()
                self._notify_tray(f"Transcript saved to {saved_name}.", ms=2200)
            self._sync_menus()
            if need_save_prompt:
                self.prompt_save_transcript(reason="stop_logging")
            if self.cfg.summary_auto_open_on_stop and self.transcript.record_count > 0:
                self.open_transcript_analyzer(reason="stop_logging", source_path=last_path)
            return
        else:
            # Discard any unlogged mid-sentence fragments before starting a new log session
            self.transcript.force_flush(self.cfg, logging_enabled=False)
            self._turn_start_seq = self.buffer.current_seq()
            self.cfg.transcript_logging_enabled = True
            save_config(self.cfg)
            self._publish_config()
            self._sync_menus()

    def prompt_save_transcript(self, reason: str = "save_as") -> None:
        """Open a non-blocking themed filename dialog without pausing live captions or logging."""
        if self._save_dialog is not None and self._save_dialog.isVisible():
            _bring_window_front(self._save_dialog)
            return
        suggested = self.transcript.bound_filename or self.transcript.default_filename()
        folder = self.transcript.target_dir(self.cfg)
        parent = self.settings_win if (self.settings_win and self.settings_win.isVisible()) else None
        dlg = SaveTranscriptDialog(
            folder=folder,
            suggested_name=suggested,
            line_count=self.transcript.record_count,
            reason=reason,
            parent=parent,
        )
        dlg.setStyleSheet(build_stylesheet(self.cfg.ui_theme))
        dlg.saved.connect(lambda dst_dir, raw_name, r=reason: self._finish_save_transcript(dst_dir, raw_name, r))
        dlg.finished.connect(self._on_save_dialog_closed)
        dlg.destroyed.connect(lambda _obj=None: self._on_save_dialog_closed())
        self._save_dialog = dlg
        dlg.show()
        self._apply_win_titlebar_theme(dlg, dark=(self.cfg.ui_theme != "Light"))
        _bring_window_front(dlg)

    def _on_save_dialog_closed(self, _code: int = 0) -> None:
        self._save_dialog = None

    def open_transcript_analyzer(
        self,
        reason: str = "manual",
        source_path: Path | None = None,
    ) -> None:
        """Open or focus the non-blocking toggle-able End-of-Recording Analyzer dialog."""
        eff_path = source_path or self.transcript.session_file or self.last_saved_transcript_path
        if self._analyzer_dialog is not None and self._analyzer_dialog.isVisible():
            self._analyzer_dialog.reload_active_session(fallback_path=eff_path, force=False)
            _bring_window_front(self._analyzer_dialog)
            return
        parent = self.settings_win if (self.settings_win and self.settings_win.isVisible()) else None
        dlg = TranscriptAnalyzerDialog(self, source_path=eff_path, parent=parent)
        dlg.apply_theme(self.cfg.ui_theme)
        dlg.finished.connect(self._on_analyzer_dialog_closed)
        dlg.destroyed.connect(lambda _obj=None: self._on_analyzer_dialog_closed())
        self._analyzer_dialog = dlg
        dlg.show()
        self._apply_win_titlebar_theme(dlg, dark=(self.cfg.ui_theme != "Light"))
        _bring_window_front(dlg)

    def _on_analyzer_dialog_closed(self, _code: int = 0) -> None:
        self._analyzer_dialog = None

    def _finish_save_transcript(self, folder: Path, raw_name: str, reason: str) -> None:
        clean_name = self.transcript.sanitize_filename(raw_name)
        target = Path(folder) / clean_name
        bind = (reason == "save_as") or (reason == "pause" and self.cfg.transcript_logging_enabled)
        try:
            saved = self.transcript.save_to_file(
                target,
                self.cfg,
                bind_session=bind,
                include_pending=bool(self.cfg.transcript_logging_enabled),
            )
            self.last_saved_transcript_path = saved
            tr_saved = self.transcript.last_translation_file
            if tr_saved is not None:
                self._notify_tray(
                    f"Saved {saved.name} + {tr_saved.name}.",
                    ms=2500,
                )
            else:
                self._notify_tray(f"Saved transcript to {saved.name}.", ms=2500)
        except Exception as exc:
            logger.exception("Failed to save transcript")
            self._notify_tray(f"Save failed: {exc}", QSystemTrayIcon.MessageIcon.Warning, 3000)
        self._sync_menus()

    def open_transcripts_folder(self) -> None:
        folder = self.transcript.target_dir(self.cfg)
        folder.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def _on_idle_auto_stopped(self, silent_s: float, session_gen: int = 0) -> None:
        """Pause cleanly after prolonged continuous silence, optionally releasing GPU VRAM."""
        if self.worker.running or (session_gen and session_gen != self.worker.session_gen):
            return
        self.pass3_refiner.stop()
        self.pass3a_redecoder.stop()
        self.pass3b_reclusterer.stop()
        self._flush_trailing_before_stop()
        self.worker.stop(emit_state=False)
        self.buffer.clear()
        self._set_overlay_lines([])
        unloaded = False
        if self.cfg.auto_stop_unload_gpu and self.has_loaded_gpu_models():
            self.worker.unload_engine()
            self.refiner.unload()
            self.diarizer.unload()
            gc.collect()
            unloaded = True
        mins = max(1, int(round(silent_s / 60.0)))
        if unloaded:
            detail = f"GPU Unloaded · Auto-paused after {mins}m silence (Ctrl+Alt+S to resume)"
        else:
            detail = f"Auto-paused after {mins}m silence (Ctrl+Alt+S to resume)"
        self._on_state("off", detail, reason="auto_idle_stop")
        vram_note = " (GPU VRAM released)." if unloaded else "."
        self._notify_tray(f"Auto-paused after {mins} min of silence{vram_note}", ms=4500)
        self._sync_standby_watchdog(clear_cooldown=True)

    def _on_standby_audio_reminder(self, device_label: str, sustained_s: float) -> None:
        if self.worker.running or not self.cfg.standby_audio_remind_enabled:
            return
        secs = max(1, int(round(sustained_s)))
        short_dev = device_label if len(device_label) <= 36 else f"{device_label[:33]}..."
        if self.telemetry.enabled:
            self.telemetry.emit(
                "state_change",
                state=self.last_state,
                detail=f"Sustained audio detected on {device_label} ({secs}s)",
                reason="standby_audio_reminder",
            )
        self._notify_tray(
            f"Sustained audio on {short_dev} ({secs}s) - click or press Ctrl+Alt+S to start captions.",
            ms=8000,
            is_reminder=True,
        )

    def _on_tray_message_clicked(self) -> None:
        if (
            self._reminder_pending
            and not self.worker.running
            and (time.monotonic() - self._reminder_ts) <= 30.0
        ):
            self._reminder_pending = False
            self._start_live_capture()
            self._sync_menus()

    def toggle_live(self) -> None:
        if self.worker.running:
            self.pass3_refiner.stop()
            self.pass3a_redecoder.stop()
            self.pass3b_reclusterer.stop()
            self._flush_trailing_before_stop()
            self.worker.stop()
            self.buffer.clear()
            self._set_overlay_lines([])
            self._sync_standby_watchdog(clear_cooldown=True)
            self._sync_menus()
            if self.transcript.has_unsaved:
                self.prompt_save_transcript(reason="pause")
            if self.cfg.summary_auto_open_on_stop and self.transcript.record_count > 0:
                self.open_transcript_analyzer(reason="pause")
        else:
            self._start_live_capture()
            self._sync_menus()

    def switch_models(self, reason: str = "model switch", *, notify_bridge: bool = True) -> None:
        """Cleanly stop active pipelines, unload superseded ONNX sessions, GC VRAM, and reload."""
        cfg = self.cfg
        save_config(cfg)
        was_running = self.worker.running
        logger.info("Switching models (%s): stopping active workers and releasing old sessions", reason)
        self.pass3_refiner.stop()
        self.pass3a_redecoder.stop()
        self.pass3b_reclusterer.stop()
        self.worker.stop()

        # Always drain & release refiner if disabled or provider/model/precision changed
        if (
            not cfg.refiner_enabled
            or cfg.provider != self.refiner.requested_provider
            or cfg.refiner_model != self.refiner.requested_model
            or cfg.refiner_precision != self.refiner.requested_precision
        ):
            self.refiner.unload()
        self.refiner.configure(
            provider=cfg.provider,
            model_kind=cfg.refiner_model,
            precision=cfg.refiner_precision,
            source_language=cfg.source_language,
            dual_subtitles_enabled=cfg.dual_subtitles_enabled,
            target_language=cfg.target_language,
            dual_translator=cfg.dual_translator,
            dual_context_lines=cfg.dual_context_lines,
            refine_timeout_s=cfg.refiner_timeout_s,
            min_word_retention=cfg.refiner_min_word_retention,
        )

        # Unload speaker model if disabled, model changed, or provider changed
        want_sp_file = SpeakerDiarizer.expected_model_token(cfg.speaker_model)
        cur_sp_name = (self.diarizer.active_model_name or "").lower()
        if (
            not cfg.speaker_id_enabled
            or (cur_sp_name and want_sp_file not in cur_sp_name)
            or (self.diarizer.requested_provider != cfg.provider)
        ):
            self.diarizer.unload()
        self.diarizer.configure(
            cfg.speaker_threshold,
            cfg.speaker_max_count,
            model_choice=cfg.speaker_model,
            provider=cfg.provider,
            use_vad=cfg.speaker_use_vad,
            collar_ms=cfg.speaker_collar_ms,
            min_turn_s=cfg.speaker_min_turn_s,
            ambiguity_margin=cfg.speaker_ambiguity_margin,
            enroll_min_quality=cfg.speaker_enroll_min_quality,
            asnorm_enabled=cfg.speaker_asnorm_enabled,
            strict_cuda=cfg.speaker_strict_cuda,
        )

        # Unload primary streaming ASR engine if provider changed
        if self.worker._loaded_provider and self.worker._loaded_provider != cfg.provider:
            self.worker.unload_engine()
        else:
            self.worker.apply_live_engine_params()

        # Sync Pass 3 ring, Pass 3A, & Pass 3B state before resuming live capture
        p3b_active = bool(cfg.pass3_speaker_recluster_enabled and cfg.speaker_id_enabled)
        p3a_active = bool(cfg.pass3_acoustic_redecode_enabled and cfg.refiner_enabled)
        self.worker.pass3_audio_ring.configure(
            enabled=bool(cfg.pass3_refiner_enabled or p3b_active or p3a_active)
        )
        self.pass3b_reclusterer.configure(
            enabled=p3b_active,
            ensemble_enabled=bool(cfg.pass3_speaker_ensemble_enabled),
        )
        self.pass3a_redecoder.configure(
            enabled=p3a_active,
            beam_size=int(cfg.pass3_beam_size),
        )

        gc.collect()
        if was_running:
            self._start_live_capture()
        else:
            self._sync_standby_watchdog(clear_cooldown=False)
        self._sync_menus()
        if notify_bridge:
            self._publish_config()

    def toggle_lock(self) -> None:
        self.set_locked(not self.cfg.locked)

    def set_locked(self, locked: bool) -> None:
        self.cfg.locked = bool(locked)
        save_config(self.cfg)
        self.overlay.apply_config()
        if not locked and self.cfg.visible:
            self.overlay.flash_guide("Unlocked: drag to move, Ctrl+Alt+L to lock", ms=3000)
        self._sync_menus()
        self._publish_config()

    def toggle_visible(self) -> None:
        self.set_visible(not self.cfg.visible)

    def set_visible(self, visible: bool) -> None:
        self.cfg.visible = bool(visible)
        save_config(self.cfg)
        self.overlay.apply_config()
        self._sync_menus()
        self._publish_config()

    def _effective_attribution_trace(self) -> bool:
        return bool(self._cli_debug_attribution or self.cfg.debug_attribution_trace)

    def _effective_soak_metrics(self) -> bool:
        return bool(self._cli_soak or self.cfg.debug_soak_metrics)

    def _effective_telemetry_enabled(self) -> bool:
        return bool(
            self._cli_telemetry
            or self.cfg.telemetry_enabled
            or self._effective_attribution_trace()
            or self._effective_soak_metrics()
        )

    def _collect_soak_metrics(self) -> dict:
        out: dict = {
            "ws_clients": int(self.web_bridge._ws_clients_count),
            "ws_dropped_frames": int(self.web_bridge.ws_dropped_frames),
            "refiner_queue_depth": int(self.refiner._q.qsize()),
            "translator_queue_depth": int(self.refiner._tr_q.qsize()),
            "turn_spans": len(self._turn_spans),
            "pass3_running": bool(self.pass3_refiner.is_running),
            "pass3a_running": bool(self.pass3a_redecoder.is_running),
            "pass3b_running": bool(self.pass3b_reclusterer.is_running),
            "pass3b_ensemble_loaded": bool(self.pass3b_reclusterer.ensemble_loaded),
            "pass3_ring_slots": int(self.worker.pass3_audio_ring.slot_count),
            "pass3_ring_evicted": int(self.worker.pass3_audio_ring.evicted_slots),
            "pass3_ring_bytes": int(self.worker.pass3_audio_ring.allocated_bytes),
        }
        try:
            out["speaker_count"] = len(self.diarizer.list_speakers())
        except Exception:
            pass
        return out

    def _sync_telemetry_callbacks(self) -> None:
        cb = self._emit_telemetry if self.telemetry.enabled else None
        self.diarizer.on_telemetry = cb
        self.refiner.on_telemetry = cb
        self.pass3_refiner.on_telemetry = cb
        self.pass3a_redecoder.on_telemetry = cb
        self.pass3b_reclusterer.on_telemetry = cb
        attr_on = bool(self.telemetry.enabled and self._effective_attribution_trace())
        self.diarizer.debug_attribution_trace = attr_on
        self.refiner.debug_attribution_trace = attr_on
        soak_on = bool(self.telemetry.enabled and self._effective_soak_metrics())
        self.telemetry.set_soak_metrics(soak_on)
        self.telemetry.set_soak_provider(self._collect_soak_metrics if soak_on else None)

    def _emit_telemetry(self, event_type: str, fields: dict) -> None:
        if self.telemetry.enabled:
            self.telemetry.emit(event_type, **fields)

    def _emit_telemetry_session_start(self) -> None:
        if not self.telemetry.enabled:
            return
        self.telemetry.emit(
            "session_start",
            model_preset=self.cfg.model_preset,
            provider=self.cfg.provider,
            step_chunks=int(self.cfg.step_chunks),
            right_frames=int(self.cfg.right_frames),
            capture_block_ms=int(self.cfg.capture_block_ms),
            use_agc=bool(self.cfg.use_agc),
            refiner_enabled=bool(self.cfg.refiner_enabled),
            refiner_model=self.cfg.refiner_model,
            refiner_precision=self.cfg.refiner_precision,
            pass3_refiner_enabled=bool(self.cfg.pass3_refiner_enabled),
            pass3_window_s=int(self.cfg.pass3_window_s),
            pass3_min_token_retention=float(self.cfg.pass3_min_token_retention),
            pass3_speaker_recluster_enabled=bool(self.cfg.pass3_speaker_recluster_enabled),
            pass3_speaker_ensemble_enabled=bool(self.cfg.pass3_speaker_ensemble_enabled),
            pass3_acoustic_redecode_enabled=bool(self.cfg.pass3_acoustic_redecode_enabled),
            pass3_beam_size=int(self.cfg.pass3_beam_size),
            speaker_id_enabled=bool(self.cfg.speaker_id_enabled),
            speaker_model=self.cfg.speaker_model,
            speaker_threshold=float(self.cfg.speaker_threshold),
            speaker_max_count=int(self.cfg.speaker_max_count),
            debug_attribution_trace=self._effective_attribution_trace(),
            debug_soak_metrics=self._effective_soak_metrics(),
        )

    def apply_overlay_settings(self, *, notify_bridge: bool = True) -> None:
        save_config(self.cfg)
        was_telem = self.telemetry.enabled
        self.telemetry.set_enabled(self._effective_telemetry_enabled())
        self._sync_telemetry_callbacks()
        if self.telemetry.enabled and not was_telem:
            self.telemetry.set_resource_sampling(self.last_state == "live")
            self._emit_telemetry_session_start()
        self._sync_standby_watchdog(clear_cooldown=False)
        self.worker.replay_buf.configure(
            enabled=bool(self.cfg.replay_buffer_enabled),
            seconds=int(self.cfg.replay_buffer_seconds),
        )
        p3b_active = bool(self.cfg.pass3_speaker_recluster_enabled and self.cfg.speaker_id_enabled)
        p3a_active = bool(self.cfg.pass3_acoustic_redecode_enabled and self.cfg.refiner_enabled)
        self.worker.pass3_audio_ring.configure(
            enabled=bool(self.cfg.pass3_refiner_enabled or p3b_active or p3a_active)
        )
        self.pass3_refiner.configure(
            enabled=bool(self.cfg.pass3_refiner_enabled),
            window_s=int(self.cfg.pass3_window_s),
            min_token_retention=float(self.cfg.pass3_min_token_retention),
        )
        if self.cfg.pass3_refiner_enabled and self.worker.running:
            self.pass3_refiner.start()
        self.pass3b_reclusterer.configure(
            enabled=p3b_active,
            ensemble_enabled=bool(self.cfg.pass3_speaker_ensemble_enabled),
        )
        if p3b_active and self.worker.running:
            self.pass3b_reclusterer.start()
        self.pass3a_redecoder.configure(
            enabled=p3a_active,
            beam_size=int(self.cfg.pass3_beam_size),
        )
        if p3a_active and self.worker.running:
            self.pass3a_redecoder.start()
        prev_dual = bool(self.refiner.dual_subtitles_enabled)
        prev_tgt = self.refiner.target_language
        prev_src = self.refiner.source_language
        prev_translator = self.refiner.dual_translator
        self.refiner.configure(
            source_language=self.cfg.source_language,
            dual_subtitles_enabled=bool(self.cfg.dual_subtitles_enabled),
            target_language=self.cfg.target_language,
            dual_translator=self.cfg.dual_translator,
            dual_context_lines=int(self.cfg.dual_context_lines),
            refine_timeout_s=float(self.cfg.refiner_timeout_s),
            min_word_retention=float(self.cfg.refiner_min_word_retention),
        )
        tr_params_changed = (
            self.refiner.target_language != prev_tgt
            or self.refiner.source_language != prev_src
            or self.refiner.dual_translator != prev_translator
        )
        if tr_params_changed:
            self.buffer.clear_translations()
            self._pending_group_tr_spans.clear()
            self._refined_changed_indices.clear()
        elif not bool(self.cfg.dual_subtitles_enabled):
            self._pending_group_tr_spans.clear()
            self._refined_changed_indices.clear()
        if bool(self.cfg.dual_subtitles_enabled) and (not prev_dual or tr_params_changed):
            self._translate_latest_finalized_turn()
        self._sync_keyword_watch()
        self.overlay.apply_config()
        self._render_buffer(force_publish=True)
        self._sync_menus()
        if notify_bridge:
            self._publish_config()

    def _on_overlay_geometry(self, x: int, y: int, width: int) -> None:
        self.cfg.x, self.cfg.y, self.cfg.width = x, y, width
        save_config(self.cfg)
        self._render_buffer()
        if self.settings_win and self.settings_win.isVisible():
            self.settings_win.refresh()
        if self._analyzer_dialog is not None:
            try:
                if self._analyzer_dialog.isVisible():
                    self._analyzer_dialog.refresh_resume_state()
            except RuntimeError:
                self._analyzer_dialog = None
        self._publish_config()

    def _on_overlay_font(self, size: int) -> None:
        self.cfg.font_size = size
        save_config(self.cfg)
        self._render_buffer()
        if self.settings_win and self.settings_win.isVisible():
            self.settings_win.refresh()
        if self._analyzer_dialog is not None:
            try:
                if self._analyzer_dialog.isVisible():
                    self._analyzer_dialog.refresh_resume_state()
            except RuntimeError:
                self._analyzer_dialog = None
        self._publish_config()

    def _llm_translation_runtime_opts(self, text: str) -> tuple[OverlayConfig, int | str, tuple[str, ...]]:
        cfg_snap = self.bridge_adapter.get_config()
        vram_mb = self.bridge_adapter.get_vram_mb()
        # Adaptive VRAM coexistence: release Ollama VRAM immediately if Canary-1B (~12.8 GB) is
        # active on CUDA or total GPU VRAM < 11.5 GB. When Pass 3C is active, keep the lease
        # longer than 2 * pass3_window_s + settle so Ollama does not evict between blocks.
        heavy_canary = (
            cfg_snap.provider == "cuda"
            and cfg_snap.refiner_enabled
            and cfg_snap.refiner_model == "canary-1b"
        )
        if heavy_canary or (0 < vram_mb < 11500):
            keep_alive: int | str = 0
        elif bool(getattr(cfg_snap, "pass3_refiner_enabled", False)):
            win_s = max(30, min(60, int(getattr(cfg_snap, "pass3_window_s", 45) or 45)))
            keep_alive = f"{max(120, win_s * 2 + 30)}s"
        else:
            keep_alive = "45s"
        vocab_terms: tuple[str, ...] = ()
        if cfg_snap.dual_vocab_hints_enabled:
            rules = self.buffer._get_vocab(cfg_snap)
            vocab_terms = rules.extract_canonical_terms(text, max_terms=8)
        return cfg_snap, keep_alive, vocab_terms

    def _translate_via_llm(
        self,
        text: str,
        src_lang: str,
        tgt_lang: str,
        cancel_evt: threading.Event | None = None,
        *,
        context_lines: tuple[str, ...] = (),
        allow_same_language: bool = False,
    ) -> str:
        cfg_snap, keep_alive, vocab_terms = self._llm_translation_runtime_opts(text)
        # Always pass source_lang="auto" so any incoming spoken language (even a 3rd language
        # or non-English speech while source_language defaults to "en") translates to tgt_lang.
        # Unify num_ctx=8192 with Pass 3C (and Catch Me Up) when Pass 3C is active to
        # eliminate Ollama runner reload thrashing (3.6-10.0 s per ctx-switch vs ~2 ms warm)
        # while preserving full 5-min multilingual/Hebrew context (only +68 MiB vs 4096 on qwen35).
        _ = src_lang
        unified_ctx = 8192 if bool(getattr(cfg_snap, "pass3_refiner_enabled", False)) else 2048
        return translate_utterance_llm(
            text,
            source_lang="auto",
            target_lang=tgt_lang,
            provider=cfg_snap.summary_provider,
            model=cfg_snap.summary_model,
            base_url=cfg_snap.summary_base_url,
            api_key_env=cfg_snap.summary_api_key_env,
            keep_alive=keep_alive,
            timeout=12.0,
            num_ctx=unified_ctx,
            context_lines=context_lines,
            vocab_terms=vocab_terms,
            cancel_evt=cancel_evt,
            allow_same_language=allow_same_language,
        )

    def _copyedit_pass3_via_llm(
        self,
        block_text: str,
        *,
        speaker: str = "",
        context_lines: tuple[str, ...] = (),
        vocab_terms: tuple[str, ...] = (),
        cancel_evt: threading.Event | None = None,
    ) -> str:
        cfg_snap, keep_alive, _ = self._llm_translation_runtime_opts(block_text)
        return copyedit_pass3_block_llm(
            block_text,
            speaker=speaker,
            context_lines=context_lines,
            vocab_terms=vocab_terms,
            provider=cfg_snap.summary_provider,
            model=cfg_snap.summary_model,
            base_url=cfg_snap.summary_base_url,
            api_key_env=cfg_snap.summary_api_key_env,
            keep_alive=keep_alive,
            num_ctx=8192,
            cancel_evt=cancel_evt,
        )

    def _get_turn_pass1_text(self, entry_idx: int) -> str:
        if 0 <= entry_idx < len(self.transcript._records):
            return self.transcript._records[entry_idx].text
        if entry_idx in self._turn_spans:
            s_seq, e_seq, _ = self._turn_spans[entry_idx]
            return self.buffer.span_text(s_seq, e_seq, self.cfg)
        return ""

    def _submit_grouped_or_entry_translation(
        self,
        entry_idx: int,
        fallback_text: str = "",
        *,
        force_tail: bool = False,
        force_retranslate: bool = False,
    ) -> None:
        """Queue LLM translation on the refined grouped paragraph when logging is active, else on entry_idx."""
        if not self.cfg.dual_subtitles_enabled:
            return
        if entry_idx >= 0 and self.cfg.transcript_logging_enabled:
            span = self.transcript.get_group_span_and_text(entry_idx)
            if span is not None:
                g_start, g_end, group_text = span
                target_idx = entry_idx
                if entry_idx < g_end:
                    if not force_tail:
                        # A newer chunk already joined this group and will translate the full group
                        return
                    target_idx = g_end
                if group_text:
                    if self.refiner.submit_text_translation(
                        target_idx,
                        group_text,
                        force=force_retranslate,
                    ):
                        q_spans = self._pending_group_tr_spans.get(target_idx)
                        if q_spans is None:
                            q_spans = deque(maxlen=4)
                            self._pending_group_tr_spans[target_idx] = q_spans
                        q_spans.append((g_start, g_end))
                        while len(self._pending_group_tr_spans) > 64:
                            self._pending_group_tr_spans.pop(next(iter(self._pending_group_tr_spans)), None)
                    return
        txt = (fallback_text or self._get_turn_pass1_text(entry_idx)).strip()
        if txt:
            self.refiner.submit_text_translation(entry_idx, txt, force=force_retranslate)

    def _on_llm_translate_ready(self, entry_idx: int, fallback_text: str, job_epoch: int) -> None:
        was_refined_change = entry_idx in self._refined_changed_indices
        self._refined_changed_indices.discard(entry_idx)
        if job_epoch != self.refiner.current_epoch() or not self.cfg.dual_subtitles_enabled:
            return
        self._submit_grouped_or_entry_translation(
            entry_idx,
            fallback_text,
            force_tail=was_refined_change,
        )

    def _translate_latest_finalized_turn(self) -> None:
        """Immediately translate the most recent finalized grouped paragraph on toggle-ON or language change."""
        if not self.cfg.dual_subtitles_enabled:
            return
        last_idx: int | None = None
        last_text = ""
        with self.transcript._records_lock:
            if self.transcript._records:
                last_idx = len(self.transcript._records) - 1
                last_text = (self.transcript._records[last_idx].text or "").strip()
        if (last_idx is None or not last_text) and self._turn_spans:
            last_idx = next(reversed(self._turn_spans))
            s_seq, e_seq, _ = self._turn_spans[last_idx]
            last_text = self.buffer.span_text(s_seq, e_seq, self.cfg).strip()
        if last_idx is not None:
            self._submit_grouped_or_entry_translation(last_idx, last_text)

    def _record_flushed_turn_spans(
        self,
        finalized: list[tuple[int, str]],
        speaker_id: str,
    ) -> list[tuple[int, int, int]]:
        """Assign exact disjoint CaptionBuffer [start_seq, end_seq) ranges per flushed turn."""
        if not finalized:
            return []
        end_flushed_seq = max(
            self._turn_start_seq,
            self.buffer.current_seq() - self.transcript.pending_word_count,
        )
        counts = self.transcript.last_flush_word_counts
        spans_out: list[tuple[int, int, int]] = []
        if len(counts) == len(finalized) and sum(counts) > 0:
            cur_s = max(self._turn_start_seq, end_flushed_seq - sum(counts))
            for (f_idx, _f_line), w_cnt in zip(finalized, counts):
                nxt_s = min(end_flushed_seq, cur_s + max(0, int(w_cnt)))
                self._turn_spans[f_idx] = (cur_s, nxt_s, speaker_id)
                spans_out.append((f_idx, cur_s, nxt_s))
                cur_s = nxt_s
        else:
            last_idx = finalized[-1][0]
            self._turn_spans[last_idx] = (self._turn_start_seq, end_flushed_seq, speaker_id)
            spans_out.append((last_idx, self._turn_start_seq, end_flushed_seq))
        while len(self._turn_spans) > 12:
            oldest = next(iter(self._turn_spans))
            self._turn_spans.pop(oldest, None)
        self._turn_start_seq = end_flushed_seq
        return spans_out

    def _submit_flushed_turns_refine(
        self,
        turn_spans: list[tuple[int, int, int]],
        keep_tail_s: float = CaptureWorker.PRE_ROLL_S,
    ) -> None:
        if not turn_spans:
            return
        if len(turn_spans) == 1:
            self._maybe_submit_refine(turn_spans[0][0], keep_tail_s=keep_tail_s)
            return
        need_ref = self.cfg.refiner_enabled and self.refiner.is_available()
        need_sp = self.cfg.speaker_id_enabled and self.diarizer.is_loaded
        need_dual = bool(self.cfg.dual_subtitles_enabled)
        if not need_ref and not need_sp and not need_dual:
            return
        if not need_ref and not need_sp:
            if need_dual:
                for f_idx, _s, _e in turn_spans:
                    p1_t = self._get_turn_pass1_text(f_idx)
                    if p1_t:
                        self._submit_grouped_or_entry_translation(f_idx, p1_t)
            return
        trim_s = CaptureWorker.MID_STREAM_TRIM_TAIL_S if keep_tail_s > 0.0 else 0.0
        audio = self.worker.take_utterance_audio(keep_tail_s=keep_tail_s, trim_tail_s=trim_s)
        weights = [max(1, e_seq - s_seq) for (_idx, s_seq, e_seq) in turn_spans]
        total_w = sum(weights)
        pad = int(0.18 * SAMPLE_RATE)
        cur_sample = 0
        for pos, ((f_idx, _s_seq, _e_seq), w_cnt) in enumerate(zip(turn_spans, weights)):
            if pos == len(turn_spans) - 1:
                nxt_sample = audio.size
            else:
                nxt_sample = min(audio.size, cur_sample + int(round(audio.size * (w_cnt / float(total_w)))))
            lo = max(0, cur_sample - (pad if pos > 0 else 0))
            hi = min(audio.size, nxt_sample + (pad if pos < len(turn_spans) - 1 else 0))
            sub_audio = audio[lo:hi]
            cur_sample = nxt_sample
            p1_t = self._get_turn_pass1_text(f_idx)
            if sub_audio.size >= SAMPLE_RATE:
                if need_ref:
                    ref_sub = CaptureWorker.trim_refiner_silence(
                        sub_audio,
                        expected_words=len(p1_t.split()),
                    )
                    submitted = self.refiner.submit(
                        f_idx,
                        ref_sub,
                        raw_s=float(sub_audio.size) / float(SAMPLE_RATE),
                        pass1_text=p1_t,
                        vocab_rules=self.transcript._get_vocab(self.cfg),
                    )
                    if not submitted:
                        if f_idx >= 0:
                            self.transcript.mark_pass2_settled(f_idx)
                        if need_dual and p1_t:
                            self._submit_grouped_or_entry_translation(f_idx, p1_t)
                else:
                    if f_idx >= 0:
                        self.transcript.mark_pass2_settled(f_idx)
                    if need_dual and p1_t:
                        self._submit_grouped_or_entry_translation(f_idx, p1_t)
                if need_sp:
                    self.diarizer.submit_utterance(f_idx, sub_audio)
            else:
                if f_idx >= 0:
                    self.transcript.mark_pass2_settled(f_idx)
                if need_dual and p1_t:
                    self._submit_grouped_or_entry_translation(f_idx, p1_t)
        if not need_ref and self.cfg.pass3_refiner_enabled:
            self.pass3_refiner.notify()
    def _maybe_submit_refine(self, entry_idx: int, keep_tail_s: float = CaptureWorker.PRE_ROLL_S) -> None:
        need_ref = self.cfg.refiner_enabled and self.refiner.is_available()
        need_sp = self.cfg.speaker_id_enabled and self.diarizer.is_loaded
        need_dual = bool(self.cfg.dual_subtitles_enabled)
        if not need_ref and not need_sp and not need_dual:
            if entry_idx >= 0:
                self.transcript.mark_pass2_settled(entry_idx)
                if self.cfg.pass3_refiner_enabled:
                    self.pass3_refiner.notify()
            return
        p1_text = self._get_turn_pass1_text(entry_idx)
        if not need_ref and not need_sp:
            if entry_idx >= 0:
                self.transcript.mark_pass2_settled(entry_idx)
                if self.cfg.pass3_refiner_enabled:
                    self.pass3_refiner.notify()
            if need_dual and p1_text:
                self._submit_grouped_or_entry_translation(entry_idx, p1_text)
            return
        trim_s = CaptureWorker.MID_STREAM_TRIM_TAIL_S if keep_tail_s > 0.0 else 0.0
        audio = self.worker.take_utterance_audio(keep_tail_s=keep_tail_s, trim_tail_s=trim_s)
        if audio.size >= SAMPLE_RATE:
            if need_ref:
                ref_audio = CaptureWorker.trim_refiner_silence(
                    audio,
                    expected_words=len(p1_text.split()),
                )
                submitted = self.refiner.submit(
                    entry_idx,
                    ref_audio,
                    raw_s=float(audio.size) / float(SAMPLE_RATE),
                    pass1_text=p1_text,
                    vocab_rules=self.transcript._get_vocab(self.cfg),
                )
                if not submitted:
                    if entry_idx >= 0:
                        self.transcript.mark_pass2_settled(entry_idx)
                        if self.cfg.pass3_refiner_enabled:
                            self.pass3_refiner.notify()
                    if need_dual and p1_text:
                        self._submit_grouped_or_entry_translation(entry_idx, p1_text)
            else:
                if entry_idx >= 0:
                    self.transcript.mark_pass2_settled(entry_idx)
                    if self.cfg.pass3_refiner_enabled:
                        self.pass3_refiner.notify()
                if need_dual and p1_text:
                    self._submit_grouped_or_entry_translation(entry_idx, p1_text)
            if need_sp:
                self.diarizer.submit_utterance(entry_idx, audio)
        else:
            if entry_idx >= 0:
                self.transcript.mark_pass2_settled(entry_idx)
                if self.cfg.pass3_refiner_enabled:
                    self.pass3_refiner.notify()
            if need_dual and p1_text:
                self._submit_grouped_or_entry_translation(entry_idx, p1_text)

    def get_keyword_matcher(self) -> KeywordWatchMatcher:
        if not self.cfg.keyword_watch_enabled:
            return compile_keyword_watch("")
        if self.cfg.keyword_watch_terms != self._kw_raw_cached:
            self._kw_raw_cached = self.cfg.keyword_watch_terms
            self._kw_matcher = compile_keyword_watch(self._kw_raw_cached)
        return self._kw_matcher

    def _sync_keyword_watch(self) -> None:
        changed = False
        cur_en = bool(self.cfg.keyword_watch_enabled)
        if cur_en != self._kw_enabled_cached:
            self._kw_enabled_cached = cur_en
            changed = True
        if self.cfg.keyword_watch_terms != self._kw_raw_cached:
            self._kw_raw_cached = self.cfg.keyword_watch_terms
            self._kw_matcher = compile_keyword_watch(self._kw_raw_cached)
            changed = True
        if changed and self.settings_win and self.settings_win.isVisible():
            self.settings_win.schedule_transcript_sync()

    def _check_keyword_watch_turn(
        self,
        entry_idx: int,
        line: str,
        *,
        now: float | None = None,
        fallback_speaker: str = "",
        body_only: bool = True,
    ) -> None:
        if not self.cfg.keyword_watch_enabled or not line:
            return
        matcher = self.get_keyword_matcher()
        if not matcher:
            return
        t_now = time.monotonic() if now is None else float(now)
        hits = self._kw_tracker.check_turn(
            entry_idx,
            line,
            matcher=matcher,
            cooldown_s=float(self.cfg.keyword_watch_cooldown_s),
            now=t_now,
            body_only=body_only,
        )
        if not hits:
            return
        if body_only:
            full_line = line
            stamp = line[1:9] if (len(line) >= 10 and line[0] == "[" and line[9] == "]") else ""
            sp_name = extract_log_speaker(line) or fallback_speaker
        else:
            stamp = datetime.now().strftime("%H:%M:%S")
            sp_name = fallback_speaker
            prefix = f"{sp_name}: " if sp_name else ""
            full_line = f"[{stamp}] {prefix}{line}"
        if self.cfg.keyword_watch_notify_tray:
            short_line = full_line if len(full_line) <= 160 else (full_line[:157] + "...")
            self._notify_tray(f"Keyword match ({', '.join(hits)}): {short_line}", ms=4000)
        self.web_bridge.publish(
            "keyword_alert",
            {
                "entry_index": int(entry_idx),
                "keywords": hits,
                "line": full_line,
                "stamp": stamp,
                "speaker": sp_name,
            },
        )

    def _on_caption(self, committed: list[str], pending: str, speaker_id: str) -> None:
        now = time.monotonic()
        accepted = self.buffer.add(committed, pending, self.cfg, now=now, speaker_id=speaker_id)
        if not accepted:
            self._render_buffer()
            return

        sp_label = self.diarizer.display_name(speaker_id) if speaker_id else ""
        logging_on = bool(self.cfg.transcript_logging_enabled)
        finalized = self.transcript.add_words(
            accepted,
            now=now,
            cfg=self.cfg,
            speaker_label=sp_label,
            logging_enabled=logging_on,
        )
        self._render_buffer()
        if finalized:
            turn_spans = self._record_flushed_turn_spans(finalized, speaker_id)
            logged_lines = [line for idx, line in finalized if idx >= 0 and line]
            if logged_lines:
                if self.settings_win and self.settings_win.isVisible():
                    self.settings_win.schedule_transcript_sync()
                self._publish_transcript_event("append")
                for f_idx, f_line in finalized:
                    if f_idx >= 0 and f_line:
                        self._check_keyword_watch_turn(
                            f_idx,
                            f_line,
                            now=now,
                            fallback_speaker=sp_label,
                            body_only=True,
                        )
            elif self.cfg.keyword_watch_enabled:
                for f_idx, s_seq, e_seq in turn_spans:
                    if f_idx < 0:
                        eph_txt = self.buffer.span_text(s_seq, e_seq, self.cfg)
                        if eph_txt:
                            self._check_keyword_watch_turn(
                                f_idx,
                                eph_txt,
                                now=now,
                                fallback_speaker=sp_label,
                                body_only=False,
                            )
            self._submit_flushed_turns_refine(turn_spans)

    def _on_transcript_refined(self, entry_idx: int, polished_text: str, job_epoch: int) -> None:
        if job_epoch != self.refiner.current_epoch():
            return
        updated = self.transcript.replace_entry_text(
            entry_idx,
            polished_text,
            self.cfg,
            diff_already_checked=True,
        )
        if updated:
            if entry_idx >= 0:
                self._refined_changed_indices.add(entry_idx)
                if len(self._refined_changed_indices) > 64:
                    self._refined_changed_indices.clear()
                    self._refined_changed_indices.add(entry_idx)
            if self.settings_win and self.settings_win.isVisible():
                self.settings_win.schedule_transcript_sync()
            self._publish_transcript_event("update")
            self._check_keyword_watch_turn(entry_idx, updated, body_only=True)
        elif entry_idx < 0 and self.cfg.keyword_watch_enabled and polished_text:
            sp_lbl = ""
            if entry_idx in self._turn_spans and self._turn_spans[entry_idx][2]:
                sp_lbl = self.diarizer.display_name(self._turn_spans[entry_idx][2])
            words_fmt = format_polished_words(polished_text, self.cfg)
            norm_txt = (
                apply_custom_vocab(" ".join(words_fmt), self.transcript._get_vocab(self.cfg))
                if words_fmt
                else ""
            )
            if norm_txt:
                self._check_keyword_watch_turn(
                    entry_idx,
                    norm_txt,
                    fallback_speaker=sp_lbl,
                    body_only=False,
                )
        if self.cfg.overlay_polish_enabled and entry_idx in self._turn_spans:
            start_seq, end_seq, sp_id = self._turn_spans[entry_idx]
            if self.buffer.replace_span(start_seq, end_seq, polished_text, sp_id, self.cfg):
                self._render_buffer()
        if entry_idx >= 0:
            self.transcript.mark_pass2_settled(entry_idx)
            if self.cfg.pass3_acoustic_redecode_enabled and self.cfg.refiner_enabled:
                self.pass3a_redecoder.notify()
            if self.cfg.pass3_refiner_enabled:
                self.pass3_refiner.notify()

    def _on_transcript_refine_done(self, entry_idx: int, job_epoch: int) -> None:
        if job_epoch != self.refiner.current_epoch() or entry_idx < 0:
            return
        self.transcript.mark_pass2_settled(entry_idx)
        if self.cfg.pass3_acoustic_redecode_enabled and self.cfg.refiner_enabled:
            self.pass3a_redecoder.notify()
        if self.cfg.pass3_refiner_enabled:
            self.pass3_refiner.notify()

    def _on_pass3a_job_ready(self, job: object) -> None:
        if not isinstance(job, Pass3AJobResult):
            return
        try:
            if job.epoch != self.pass3a_redecoder.current_epoch():
                return
            if not (self.cfg.pass3_acoustic_redecode_enabled and self.cfg.refiner_enabled):
                return
            if job.status in ("busy", "yielded", "error", "stale"):
                return
            tr_mode = str(getattr(self.cfg, "dual_translator", "auto") or "auto").strip().lower()
            ref_obj = getattr(self, "refiner", None)
            has_llm_tr = (ref_obj is None) or (getattr(ref_obj, "llm_translate_fn", None) is not None)
            can_retranslate = (
                bool(self.cfg.dual_subtitles_enabled)
                and tr_mode in ("auto", "local_llm")
                and has_llm_tr
            )
            should_clear_tr = can_retranslate and bool(getattr(self.cfg, "dual_log_translations", True))
            if job.status == "rejected":
                marked = self.transcript.mark_pass3a_done(
                    job.start_idx,
                    job.end_idx,
                    expected_speaker=job.speaker,
                    expected_texts=job.orig_texts,
                )
                res = Pass3ApplyResult(
                    applied=False,
                    changed=False,
                    rejected_reason=job.reason or ("concurrent_change" if marked == 0 else "rejected"),
                    start_idx=job.start_idx,
                    end_idx=job.end_idx,
                )
            else:
                eff_min_ret = effective_pass3a_min_retention(self.cfg.pass3_min_token_retention)
                res = self.transcript.apply_pass3_block(
                    job.start_idx,
                    job.end_idx,
                    job.candidate_text,
                    self.cfg,
                    expected_speaker=job.speaker,
                    expected_texts=job.orig_texts,
                    clear_translations=should_clear_tr,
                    stage="pass3a",
                    min_retention_override=eff_min_ret,
                )
            if res.changed:
                if self.settings_win and self.settings_win.isVisible():
                    self.settings_win.schedule_transcript_sync()
                self._publish_transcript_event(res.ws_action or "remap")
                if can_retranslate:
                    for tail_idx in res.affected_group_tails:
                        self._submit_grouped_or_entry_translation(
                            tail_idx,
                            force_tail=True,
                            force_retranslate=True,
                        )
                if self.cfg.keyword_watch_enabled and res.updated_text:
                    self._check_keyword_watch_turn(
                        res.start_idx,
                        res.updated_text,
                        fallback_speaker=job.speaker,
                        body_only=False,
                    )
            if self.cfg.pass3_refiner_enabled:
                self.pass3_refiner.notify()
            if self.telemetry.enabled:
                final_status = (
                    "applied"
                    if res.changed
                    else ("unchanged" if res.applied else "rejected")
                )
                metrics_map = dict(res.metrics) if res.metrics else (job.metrics or {})
                self.telemetry.emit_pass3a_job(
                    start_idx=int(job.start_idx),
                    end_idx=int(job.end_idx),
                    entry_count=int(job.end_idx - job.start_idx + 1),
                    epoch=int(job.epoch),
                    status=final_status,
                    reason=str(res.rejected_reason or job.reason),
                    changed=bool(res.changed),
                    infer_ms=float(job.infer_ms),
                    audio_dur_s=float(job.audio_dur_s),
                    beam_size=int(job.beam_size),
                    orig_words=len(job.combined_orig.split()),
                    cand_words=len(job.candidate_text.split()),
                    token_retention=float(metrics_map.get("token_retention", 0.0)),
                    word_delta_pct=float(metrics_map.get("word_delta_pct", 0.0)),
                    ws_action=str(res.ws_action),
                    model=str(job.model),
                )
        finally:
            self.pass3a_redecoder.release_dispatched(job.start_idx, job.end_idx, job.epoch)

    def _on_pass3_block_ready(self, job: object) -> None:
        if not isinstance(job, Pass3JobResult):
            return
        try:
            if job.epoch != self.pass3_refiner.current_epoch():
                return
            if not self.cfg.pass3_refiner_enabled or job.status in ("error", "stale"):
                return
            tr_mode = str(getattr(self.cfg, "dual_translator", "auto") or "auto").strip().lower()
            ref_obj = getattr(self, "refiner", None)
            has_llm_tr = (ref_obj is None) or (getattr(ref_obj, "llm_translate_fn", None) is not None)
            can_retranslate = (
                bool(self.cfg.dual_subtitles_enabled)
                and tr_mode in ("auto", "local_llm")
                and has_llm_tr
            )
            should_clear_tr = can_retranslate and bool(getattr(self.cfg, "dual_log_translations", True))
            if job.status == "rejected":
                marked = self.transcript.mark_pass3_done(
                    job.start_idx,
                    job.end_idx,
                    expected_speaker=job.speaker,
                    expected_texts=job.orig_texts,
                )
                res = Pass3ApplyResult(
                    applied=False,
                    changed=False,
                    rejected_reason=job.reason or ("concurrent_change" if marked == 0 else "rejected"),
                    start_idx=job.start_idx,
                    end_idx=job.end_idx,
                )
            else:
                res = self.transcript.apply_pass3_block(
                    job.start_idx,
                    job.end_idx,
                    job.candidate_text,
                    self.cfg,
                    expected_speaker=job.speaker,
                    expected_texts=job.orig_texts,
                    clear_translations=should_clear_tr,
                )
            if res.changed:
                if self.settings_win and self.settings_win.isVisible():
                    self.settings_win.schedule_transcript_sync()
                self._publish_transcript_event(res.ws_action or "remap")
                if can_retranslate:
                    for tail_idx in res.affected_group_tails:
                        self._submit_grouped_or_entry_translation(
                            tail_idx,
                            force_tail=True,
                            force_retranslate=True,
                        )
                if self.cfg.keyword_watch_enabled and res.updated_text:
                    self._check_keyword_watch_turn(
                        res.start_idx,
                        res.updated_text,
                        fallback_speaker=job.speaker,
                        body_only=False,
                    )
            if self.telemetry.enabled:
                final_status = (
                    "applied"
                    if res.changed
                    else ("unchanged" if res.applied else "rejected")
                )
                metrics_map = dict(res.metrics) if res.metrics else (job.metrics or {})
                self.telemetry.emit_pass3_job(
                    start_idx=int(job.start_idx),
                    end_idx=int(job.end_idx),
                    entry_count=int(job.end_idx - job.start_idx + 1),
                    epoch=int(job.epoch),
                    status=final_status,
                    reason=str(res.rejected_reason or job.reason),
                    changed=bool(res.changed),
                    infer_ms=float(job.infer_ms),
                    orig_words=len(job.combined_orig.split()),
                    cand_words=len(job.candidate_text.split()),
                    token_retention=float(metrics_map.get("token_retention", 0.0)),
                    word_delta_pct=float(metrics_map.get("word_delta_pct", 0.0)),
                    context_lines=int(job.context_line_count),
                    ws_action=str(res.ws_action),
                    ring_slots=int(self.worker.pass3_audio_ring.slot_count),
                    ring_evicted=int(self.worker.pass3_audio_ring.evicted_slots),
                    model=str(job.model),
                )
        finally:
            self.pass3_refiner.release_dispatched(job.start_idx, job.end_idx, job.epoch)

    def _on_transcript_translated(
        self,
        entry_idx: int,
        translated_text: str,
        lang_code: str,
        job_epoch: int,
    ) -> None:
        if job_epoch != self.refiner.current_epoch():
            return
        if not self.cfg.dual_subtitles_enabled or not translated_text:
            return
        # Guard against QueuedConnection stale translation signals after a live target-language switch
        cfg_tgt = (self.cfg.target_language or "en").strip().lower()
        if (lang_code or "").strip().lower() != cfg_tgt:
            return
        updated: str | None = None
        group_span: tuple[int, int] | None = None
        q_spans = self._pending_group_tr_spans.get(entry_idx)
        if q_spans:
            group_span = q_spans.popleft()
            if not q_spans:
                self._pending_group_tr_spans.pop(entry_idx, None)
        if group_span is not None and entry_idx >= 0:
            cur_span = self.transcript.get_group_span_and_text(entry_idx)
            if cur_span is None or cur_span[0] != group_span[0]:
                # Group membership changed (e.g., speaker split) while this translation was in flight; drop stale result.
                return
        if self.cfg.dual_log_translations:
            if group_span is not None and entry_idx >= 0:
                updated, g_start, g_end = self.transcript.set_group_translation(
                    entry_idx,
                    translated_text,
                    lang_code,
                    self.cfg,
                )
                if g_start >= 0 and g_end >= g_start:
                    group_span = (g_start, g_end)
            else:
                updated = self.transcript.set_entry_translation(
                    entry_idx,
                    translated_text,
                    lang_code,
                    self.cfg,
                )
            if updated:
                if self.settings_win and self.settings_win.isVisible():
                    self.settings_win.schedule_transcript_sync()
                tr_ws_action = (
                    self.transcript.ws_action_for_entry(entry_idx, tail_size=8)
                    if entry_idx >= 0
                    else "update"
                )
                self._publish_transcript_event(tr_ws_action)
        if self.cfg.keyword_watch_enabled:
            if updated:
                self._check_keyword_watch_turn(entry_idx, updated, body_only=True)
            else:
                sp_lbl = ""
                if entry_idx in self._turn_spans and self._turn_spans[entry_idx][2]:
                    sp_lbl = self.diarizer.display_name(self._turn_spans[entry_idx][2])
                self._check_keyword_watch_turn(
                    entry_idx,
                    translated_text,
                    fallback_speaker=sp_lbl,
                    body_only=False,
                )
        overlay_updated = False
        sp_id_at_apply = ""
        if group_span is not None and entry_idx in self._turn_spans:
            g_start, g_end = group_span
            _cur_s, end_seq, sp_id_at_apply = self._turn_spans[entry_idx]
            start_seq = _cur_s
            for idx_k in range(g_start, min(g_end, entry_idx) + 1):
                if idx_k in self._turn_spans:
                    start_seq = min(start_seq, self._turn_spans[idx_k][0])
                    break
            if self.buffer.set_span_translation(
                start_seq, end_seq, translated_text, lang_code, replace_inner=True
            ):
                overlay_updated = True
                self._render_buffer()
        elif entry_idx in self._turn_spans:
            start_seq, end_seq, sp_id_at_apply = self._turn_spans[entry_idx]
            if self.buffer.set_span_translation(start_seq, end_seq, translated_text, lang_code):
                overlay_updated = True
                self._render_buffer()
        if self.telemetry.enabled and self._effective_attribution_trace():
            self.telemetry.emit(
                "caption_emit",
                surface="translation_apply",
                entry_idx=int(entry_idx),
                speaker_id=sp_id_at_apply,
                lang_code=lang_code,
                translated_len=len(translated_text),
                logged_to_transcript=bool(updated),
                overlay_updated=overlay_updated,
                ws_clients=int(self.web_bridge._ws_clients_count),
            )

    def _on_pass3b_sweep_ready(self, sweep: object) -> None:
        if not isinstance(sweep, Pass3BSweepResult):
            return
        if sweep.epoch != self.pass3b_reclusterer.current_epoch():
            return
        if not self.cfg.pass3_speaker_recluster_enabled or not self.cfg.speaker_id_enabled:
            return
        any_changed = False
        needs_remap = False
        tr_mode = str(getattr(self.cfg, "dual_translator", "auto") or "auto").strip().lower()
        ref_obj = getattr(self, "refiner", None)
        has_llm_tr = (ref_obj is None) or (getattr(ref_obj, "llm_translate_fn", None) is not None)
        can_retranslate = (
            bool(self.cfg.dual_subtitles_enabled)
            and tr_mode in ("auto", "local_llm")
            and has_llm_tr
        )

        # 1. Apply cluster-level ghost merges atomically through diarizer + existing merge sync
        for m in sweep.merges:
            applied = self.diarizer.apply_pass3b_merge(
                m.drop_id,
                m.keep_id,
                avg_sim=m.avg_linkage_sim,
                top2_sim=m.top2_sim,
            )
            if applied is not None:
                actual_drop_id, _drop_lbl, actual_keep_id, _keep_lbl = applied
                self._on_speaker_merged(actual_drop_id, actual_keep_id)
                any_changed = True

        # 2. Apply high-margin single-turn re-attributions (optimistic-locked by expected_speaker)
        live_sp_ids = {sp_id for sp_id, _ in self.diarizer.list_speakers(include_unseen_saved=True)}
        flipped_any = False
        retranslate_tails: set[int] = set()
        for fl in sweep.flips:
            if fl.new_speaker_id not in live_sp_ids:
                continue
            new_label = self.diarizer.display_name(fl.new_speaker_id)
            old_group_span = self.transcript.get_group_span_and_text(fl.entry_idx) if fl.entry_idx >= 0 else None
            updated = self.transcript.replace_entry_speaker(
                fl.entry_idx,
                new_label,
                self.cfg,
                expected_speaker=fl.old_speaker_label,
            )
            if not updated:
                continue
            self.pass3b_reclusterer.mark_flipped(fl.entry_idx, sweep.epoch)
            flipped_any = True
            any_changed = True
            if fl.entry_idx in self._turn_spans:
                s_seq, e_seq, _prev = self._turn_spans[fl.entry_idx]
                self._turn_spans[fl.entry_idx] = (s_seq, e_seq, fl.new_speaker_id)
                if self.buffer.relabel_span(s_seq, e_seq, fl.new_speaker_id, self.cfg):
                    self._render_buffer()
            if self.transcript.ws_action_for_entry(fl.entry_idx) == "remap":
                needs_remap = True
            if can_retranslate:
                new_span = self.transcript.get_group_span_and_text(fl.entry_idx)
                if new_span is not None:
                    retranslate_tails.add(new_span[1])
                else:
                    retranslate_tails.add(fl.entry_idx)
                if old_group_span is not None:
                    old_s, old_e, _ = old_group_span
                    if fl.entry_idx > old_s:
                        prev_span = self.transcript.get_group_span_and_text(fl.entry_idx - 1)
                        if prev_span is not None and prev_span[1] == fl.entry_idx - 1:
                            retranslate_tails.add(fl.entry_idx - 1)
                    if old_e > fl.entry_idx:
                        tail_span = self.transcript.get_group_span_and_text(old_e)
                        if tail_span is not None and tail_span[0] > fl.entry_idx:
                            retranslate_tails.add(old_e)

        if flipped_any:
            if self.settings_win and self.settings_win.isVisible():
                self.settings_win.schedule_transcript_sync()
                self.settings_win.refresh_speakers()
            self._publish_transcript_event("remap" if needs_remap else "update")
            self._publish_speakers(transcript_changed=False)
            for t_idx in sorted(retranslate_tails):
                self._submit_grouped_or_entry_translation(
                    t_idx,
                    force_tail=True,
                    force_retranslate=True,
                )
        if any_changed and self.cfg.pass3_refiner_enabled:
            self.pass3_refiner.notify()

    def _on_speaker_polished(self, entry_idx: int, speaker_id: str, job_gen: int) -> None:
        if job_gen != self.diarizer.eval_gen:
            return
        if not self.cfg.speaker_id_enabled or not speaker_id:
            return
        prev_sp = ""
        if entry_idx in self._turn_spans:
            start_seq, end_seq, prev_sp = self._turn_spans[entry_idx]
            self._turn_spans[entry_idx] = (start_seq, end_seq, speaker_id)
            if self.buffer.relabel_span(start_seq, end_seq, speaker_id, self.cfg):
                self._render_buffer()
        sp_label = self.diarizer.display_name(speaker_id)
        old_group_span = self.transcript.get_group_span_and_text(entry_idx) if entry_idx >= 0 else None
        updated = self.transcript.replace_entry_speaker(entry_idx, sp_label, self.cfg)
        if updated and self.cfg.dual_subtitles_enabled:
            self._submit_grouped_or_entry_translation(entry_idx, force_tail=True)
            if old_group_span is not None:
                old_s, old_e, _ = old_group_span
                if entry_idx > old_s:
                    prev_span = self.transcript.get_group_span_and_text(entry_idx - 1)
                    if prev_span is not None and prev_span[1] == entry_idx - 1:
                        self._submit_grouped_or_entry_translation(entry_idx - 1)
                if old_e > entry_idx:
                    tail_span = self.transcript.get_group_span_and_text(old_e)
                    if tail_span is not None and tail_span[0] > entry_idx:
                        self._submit_grouped_or_entry_translation(old_e)
        if self.telemetry.enabled and self._effective_attribution_trace():
            self.telemetry.emit(
                "turn_boundary",
                event="speaker_polished",
                entry_idx=int(entry_idx),
                prev_speaker_id=prev_sp,
                speaker_id=speaker_id,
                speaker_changed=bool(prev_sp and prev_sp != speaker_id),
                speaker_label=sp_label,
                transcript_updated=bool(updated),
            )
        sp_ver_changed = self.diarizer.speakers_version != self._last_published_speakers_ver
        if self.settings_win and self.settings_win.isVisible():
            if updated:
                self.settings_win.schedule_transcript_sync()
            if updated or sp_ver_changed:
                self.settings_win.refresh_speakers()
        if updated:
            self._publish_transcript_event("update")
        if updated or sp_ver_changed:
            # Tail delta was already published above when updated; keep transcript_changed=False
            # so speaker_update does not trigger a redundant full HTTP /api/transcript refetch.
            self._publish_speakers(transcript_changed=False)

    def _on_speaker_boundary(
        self,
        old_id: str,
        new_id: str,
        boundary_t: float,
        job_gen: int,
    ) -> None:
        if job_gen != self.diarizer.eval_gen or not self.cfg.speaker_id_enabled:
            return
        if not old_id or not new_id or old_id == new_id:
            return
        old_lbl = self.diarizer.display_name(old_id)
        new_lbl = self.diarizer.display_name(new_id)
        flushed = self.transcript.split_pending_at_speaker_change(
            old_lbl,
            new_lbl,
            boundary_t,
            self.cfg,
            logging_enabled=bool(self.cfg.transcript_logging_enabled),
        )
        if self.buffer.relabel_tail_since(old_id, new_id, boundary_t, self.cfg):
            self._render_buffer()
        elif self.web_bridge._ws_clients_count > 0:
            pend = self.transcript.format_pending_line(self.cfg)
            if pend != self._last_published_pending_line:
                self._publish_captions(pending_line=pend)
        if flushed is not None:
            f_idx, f_line = flushed
            self._record_flushed_turn_spans([flushed], old_id)
            if f_idx >= 0 and f_line:
                if self.settings_win and self.settings_win.isVisible():
                    self.settings_win.schedule_transcript_sync()
                self._publish_transcript_event("append")
                self._check_keyword_watch_turn(f_idx, f_line, body_only=True)
            if self.cfg.dual_subtitles_enabled:
                p1_split = self._get_turn_pass1_text(f_idx)
                if p1_split:
                    self._submit_grouped_or_entry_translation(f_idx, p1_split)
        if self.telemetry.enabled and self._effective_attribution_trace():
            self.telemetry.emit(
                "turn_boundary",
                event="speaker_boundary",
                old_speaker_id=old_id,
                new_speaker_id=new_id,
                boundary_t=round(float(boundary_t), 3),
                flushed_entry_idx=int(flushed[0]) if flushed is not None else -1,
                interruption=True,
            )
        self._publish_speakers()

    def _on_speaker_merged(self, old_id: str, canonical_id: str) -> None:
        if not old_id or not canonical_id or old_id == canonical_id:
            return
        for idx, (s_seq, e_seq, sp_id) in list(self._turn_spans.items()):
            if sp_id == old_id:
                self._turn_spans[idx] = (s_seq, e_seq, canonical_id)
        if self.buffer.remap_speaker(old_id, canonical_id):
            self._render_buffer()
        canonical_label = self.diarizer.display_name(canonical_id)
        tx_changed = self.transcript.remap_speaker(old_id, canonical_label, self.cfg)
        if self.settings_win and self.settings_win.isVisible():
            self.settings_win.refresh_speakers()
            if tx_changed:
                self.settings_win.sync_transcript_view()
        if tx_changed:
            self._publish_transcript_event("remap")
        self._publish_speakers(transcript_changed=bool(tx_changed))

    def _on_speakers_changed(self) -> None:
        if self.settings_win and self.settings_win.isVisible():
            self.settings_win.refresh_speakers()
        self._publish_speakers()

    def _on_tick(self) -> None:
        now = time.monotonic()
        flushed = self.transcript.flush_if_quiet(
            now=now,
            cfg=self.cfg,
            logging_enabled=bool(self.cfg.transcript_logging_enabled),
        )
        if flushed is not None:
            idx, line = flushed
            turn_spans = self._record_flushed_turn_spans([flushed], self.diarizer.current_speaker_id)
            prev_start_seq, end_seq = turn_spans[0][1], turn_spans[0][2]
            if idx >= 0 and line:
                if self.settings_win and self.settings_win.isVisible():
                    self.settings_win.schedule_transcript_sync()
                self._publish_transcript_event("append")
                self._check_keyword_watch_turn(idx, line, now=now, body_only=True)
            elif idx < 0 and self.cfg.keyword_watch_enabled:
                eph_txt = self.buffer.span_text(prev_start_seq, end_seq, self.cfg)
                if eph_txt:
                    sp_lbl = (
                        self.diarizer.display_name(self.diarizer.current_speaker_id)
                        if self.diarizer.current_speaker_id
                        else ""
                    )
                    self._check_keyword_watch_turn(
                        idx,
                        eph_txt,
                        now=now,
                        fallback_speaker=sp_lbl,
                        body_only=False,
                    )
            self._maybe_submit_refine(idx, keep_tail_s=0.0)
        if (self.buffer.items or self.buffer.pending) and (
            now - self.buffer.last_activity > self.cfg.clear_after_s
        ):
            self.buffer.clear()
            self._set_overlay_lines([])

    def _on_state(self, state: str, detail: str, reason: str = "") -> None:
        self.last_state = state
        self.last_status = detail
        self.tray.setIcon(self._icons.get(state, self._icons["off"]))
        self.tray.setToolTip(f"Rhythm-ASR: {detail}")
        if self.settings_win and self.settings_win.isVisible():
            self.settings_win.set_status(state, detail)
        if self._analyzer_dialog is not None:
            try:
                if self._analyzer_dialog.isVisible():
                    self._analyzer_dialog.refresh_resume_state()
            except RuntimeError:
                self._analyzer_dialog = None
        self.telemetry.set_resource_sampling(state == "live")
        if self.telemetry.enabled:
            fields = {"state": state, "detail": detail}
            if reason:
                fields["reason"] = reason
            self.telemetry.emit("state_change", **fields)
        if state == "live":
            self._emit_telemetry_session_start()
        if state == "live" and self.cfg.refiner_enabled and self.refiner.is_available():
            self.refiner.prewarm_async()
        self._sync_menus()
        if self.web_bridge._ws_clients_count > 0:
            self.web_bridge.publish(
                "status",
                {
                    "state": state,
                    "detail": detail,
                    "reason": reason,
                    "running": bool(self.worker.running),
                    "has_loaded_gpu_models": self.has_loaded_gpu_models(),
                },
            )
        logger.info("State %s: %s", state, detail)

    def _on_tray_click(self, reason) -> None:
        if reason == QSystemTrayIcon.ActivationReason.DoubleClick:
            self.show_settings()
        elif reason == QSystemTrayIcon.ActivationReason.Trigger:
            self.toggle_live()

    def _sync_menus(self) -> None:
        self.act_toggle.setText(
            "Pause captions (Ctrl+Alt+S)" if self.worker.running else "Start captions (Ctrl+Alt+S)"
        )
        self.act_unload_gpu.setEnabled((not self.worker.running) and self.has_loaded_gpu_models())
        self.act_logging.setText(
            "Stop logging" if self.cfg.transcript_logging_enabled else "Start logging"
        )
        self.act_visible.setChecked(self.cfg.visible)
        self.act_lock.setChecked(self.cfg.locked)
        if self.settings_win and self.settings_win.isVisible():
            self.settings_win.refresh()
        if self._analyzer_dialog is not None:
            try:
                if self._analyzer_dialog.isVisible():
                    self._analyzer_dialog.refresh_resume_state()
            except RuntimeError:
                self._analyzer_dialog = None

    def _cleanup(self) -> None:
        self._shutdown_evt.set()
        self._tick_timer.stop()
        self.overlay.stop_timers()
        self.hotkeys.unregister()
        self.telemetry.close()
        if self.settings_win is not None:
            try:
                self.settings_win.close()
            except Exception:
                pass
            self.settings_win = None
        if self._save_dialog is not None:
            self._save_dialog.close()
            self._save_dialog = None
        if self._analyzer_dialog is not None:
            self._analyzer_dialog.close()
            self._analyzer_dialog = None
        if self._pair_dialog is not None:
            try:
                self._pair_dialog.dismiss_silently()
            except RuntimeError:
                pass
            self._pair_dialog = None
        self._cancel_desktop_recap()
        if self._recap_dialog is not None:
            try:
                self._recap_dialog.close()
            except Exception:
                pass
            self._recap_dialog = None
        if self._recap_thread is not None and self._recap_thread.is_alive():
            self._recap_thread.join(timeout=1.5)
        self.bridge_adapter.begin_shutdown()
        self.web_bridge.stop()
        self.standby_watchdog.stop()
        self.pass3_refiner.stop()
        self.pass3a_redecoder.stop()
        self.pass3b_reclusterer.stop()
        self.worker.stop()
        self.worker.replay_buf.clear()
        self.worker.pass3_audio_ring.configure(enabled=False)
        self.worker.unload_engine()
        self.diarizer.unload()
        self.refiner.stop()
        self.refiner.unload()
        self.transcript.force_flush(self.cfg, logging_enabled=bool(self.cfg.transcript_logging_enabled))
        self.transcript.close()
        gc.collect()
        self.tray.hide()


def main() -> int:
    parser = argparse.ArgumentParser(description="Rhythm-ASR OLED Overlay")
    parser.add_argument("--settings", action="store_true", help="Open Settings panel on startup.")
    parser.add_argument(
        "--telemetry",
        action="store_true",
        help="Enable session-only JSONL diagnostic telemetry without changing config.json.",
    )
    parser.add_argument(
        "--debug-attribution",
        action="store_true",
        help="Enable session-only speaker/translation/caption attribution trace events.",
    )
    parser.add_argument(
        "--soak",
        action="store_true",
        help="Enable session-only 1h+ soak metrics (5-min digest + 50 MB JSONL rotation).",
    )
    args = parser.parse_args()

    _setup_logging()
    qapp = QApplication(sys.argv)
    qapp.setApplicationName("Rhythm-ASR")
    qapp.setQuitOnLastWindowClosed(False)

    if sys.platform == "win32":
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateMutexW.restype = ctypes.c_void_p
        global _INSTANCE_MUTEX
        _INSTANCE_MUTEX = kernel32.CreateMutexW(None, False, f"Local\\{INSTANCE_KEY}")
        if ctypes.get_last_error() == ERROR_ALREADY_EXISTS:
            sock = QLocalSocket()
            for _ in range(15):
                sock.connectToServer(INSTANCE_KEY)
                if sock.waitForConnected(250):
                    sock.write(b"settings")
                    sock.waitForBytesWritten(300)
                    sock.disconnectFromServer()
                    break
                time.sleep(0.2)
            return 0

    QLocalServer.removeServer(INSTANCE_KEY)
    server = QLocalServer()
    server.listen(INSTANCE_KEY)

    logger.info(
        "Rhythm-ASR Overlay starting (open_settings=%s, telemetry=%s, debug_attribution=%s, soak=%s)",
        args.settings,
        args.telemetry,
        args.debug_attribution,
        args.soak,
    )
    ctrl = OverlayApp(
        qapp,
        cli_telemetry=bool(args.telemetry),
        cli_debug_attribution=bool(args.debug_attribution),
        cli_soak=bool(args.soak),
    )
    server.newConnection.connect(lambda: (server.nextPendingConnection(), ctrl.open_preferred_ui()))
    ctrl.start(open_settings=args.settings)
    rc = qapp.exec()
    server.close()
    QLocalServer.removeServer(INSTANCE_KEY)
    if sys.platform == "win32" and _INSTANCE_MUTEX:
        try:
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.CloseHandle.argtypes = [ctypes.c_void_p]
            k32.CloseHandle(_INSTANCE_MUTEX)
        except Exception:
            pass
        _INSTANCE_MUTEX = None
    if ctrl._restart_requested:
        relaunch_argv = [sys.executable, str(Path(__file__).resolve())]
        if args.settings:
            relaunch_argv.append("--settings")
        if args.telemetry:
            relaunch_argv.append("--telemetry")
        if args.debug_attribution:
            relaunch_argv.append("--debug-attribution")
        if args.soak:
            relaunch_argv.append("--soak")
        creationflags = (
            getattr(subprocess, "DETACHED_PROCESS", 0)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        )
        try:
            subprocess.Popen(
                relaunch_argv,
                cwd=str(APP_DIR),
                close_fds=True,
                creationflags=creationflags,
            )
        except Exception as exc:
            logger.error("Failed to relaunch Rhythm-ASR: %s", exc)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
