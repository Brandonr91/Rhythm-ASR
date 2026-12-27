"""WASAPI loopback capture, IdleSilenceGate, StandbyAudioWatchdog, and CaptureWorker."""

from __future__ import annotations

import contextlib
import math
import queue
import threading
import time
from collections import deque

import numpy as np
import soxr
from PySide6.QtCore import QObject, Signal

from rhythm_asr.engine import SAMPLE_RATE, ParakeetUnifiedEngine
from rhythm_asr.gui_config import OverlayConfig
from rhythm_asr.idle_watchdog import SustainedAudioTracker, should_auto_stop_idle
from rhythm_asr.replay_clip import AudioRingBuffer, RollingAudioSlotRing
from rhythm_asr.speaker_id import SpeakerDiarizer
from rhythm_asr.app.constants import MODEL_DIR, logger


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
        from rhythm_asr.cuda_env import configure_cuda_dlls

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
