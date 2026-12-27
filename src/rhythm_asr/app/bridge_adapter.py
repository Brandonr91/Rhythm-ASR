"""Thread-safe QtBridgeAdapter marshaling LocalWebBridge requests onto the Qt GUI main thread."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import concurrent.futures
import threading
import time
from dataclasses import asdict, replace as dc_replace

from PySide6.QtCore import (
    QObject,
    Qt,
    QThread,
    Signal,
)

from rhythm_asr.gui_config import (
    OverlayConfig,
    apply_look_preset,
    apply_model_preset,
    detect_gpu_vram_mb,
    save_config,
)
from rhythm_asr.app.capture import list_loopback_names

if TYPE_CHECKING:
    from rhythm_asr.app.controller import OverlayApp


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
