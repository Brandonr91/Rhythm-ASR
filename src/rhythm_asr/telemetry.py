"""Opt-in, zero-dependency JSONL diagnostic telemetry logger for Rhythm-ASR.

When disabled (`enabled=False`), all emit calls short-circuit immediately with
negligible overhead. When enabled, events are serialized on a background writer
thread into `telemetry/telemetry-YYYYMMDD-HHMMSS.jsonl` (UTF-8 without BOM, LF)
using a bounded queue so live audio capture and Qt UI rendering never block.
"""

from __future__ import annotations

import ctypes
import gc
import json
import logging
import os
import queue
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger("parakeet_telemetry")


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def sample_process_memory_mb() -> tuple[float | None, float | None]:
    """Return `(rss_mb, peak_rss_mb)` in MiB on Windows via ctypes."""
    if sys.platform != "win32":
        return None, None
    try:
        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        pmc = _PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
        handle = kernel32.GetCurrentProcess()
        ok = psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb)
        if ok:
            return (
                round(pmc.WorkingSetSize / (1024.0 * 1024.0), 1),
                round(pmc.PeakWorkingSetSize / (1024.0 * 1024.0), 1),
            )
    except Exception:
        pass
    return None, None


def sample_process_rss_mb() -> float | None:
    """Return current process RSS (WorkingSetSize) in MiB on Windows via ctypes."""
    rss, _peak = sample_process_memory_mb()
    return rss


def sample_gpu_vram() -> dict[str, float] | None:
    """Query GPU VRAM used/total (MiB) and utilization (%) via nvidia-smi without a console flash."""
    try:
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=1.5,
            creationflags=creationflags,
            text=True,
        )
        first = out.strip().splitlines()[0]
        parts = [p.strip() for p in first.split(",")]
        if len(parts) >= 4:
            return {
                "vram_used_mb": round(float(parts[0]), 1),
                "vram_total_mb": round(float(parts[1]), 1),
                "gpu_util_pct": round(float(parts[2]), 1),
                "gpu_temp_c": round(float(parts[3]), 1),
            }
    except Exception:
        return None
    return None


class TelemetryLogger:
    """Non-blocking background JSONL diagnostic logger with optional 30 s resource sampling."""

    RESOURCE_INTERVAL_S = 30.0
    SOAK_DIGEST_INTERVAL_S = 300.0
    ROTATE_MAX_BYTES = 50 * 1024 * 1024
    MAX_QUEUE = 512

    def __init__(
        self,
        out_dir: Path,
        enabled: bool = False,
        *,
        soak_metrics: bool = False,
    ) -> None:
        self.out_dir = Path(out_dir)
        self._lock = threading.Lock()
        self._enabled: bool = False
        self._soak_metrics: bool = bool(soak_metrics)
        self._soak_provider: Callable[[], dict[str, Any]] | None = None
        self._q: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=self.MAX_QUEUE)
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._session_path: Path | None = None
        self._base_stem: str = ""
        self._part_index: int = 0
        self._bytes_written: int = 0
        self._dropped_events: int = 0
        self._queue_high_water: int = 0
        self._session_start_mono: float = 0.0
        self._sample_resources_active: bool = False
        if enabled:
            self.set_enabled(True)

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def session_path(self) -> Path | None:
        return self._session_path

    @property
    def dropped_events(self) -> int:
        return self._dropped_events

    @property
    def queue_high_water(self) -> int:
        return self._queue_high_water

    @property
    def soak_metrics(self) -> bool:
        return self._soak_metrics

    def set_soak_metrics(self, enabled: bool) -> None:
        """Enable extended 1h+ soak digest emission and 50 MB JSONL rotation."""
        self._soak_metrics = bool(enabled)

    def set_soak_provider(self, provider: Callable[[], dict[str, Any]] | None) -> None:
        """Register an optional callback returning extra soak metrics (WS drops, queue depths)."""
        self._soak_provider = provider

    def set_resource_sampling(self, active: bool) -> None:
        """Enable periodic 30 s RSS + GPU VRAM snapshots while captions are live."""
        self._sample_resources_active = bool(active)

    def set_enabled(self, enabled: bool) -> None:
        want = bool(enabled)
        with self._lock:
            if want == self._enabled:
                return
            self._enabled = want
            if want:
                self._start_locked()
            else:
                self._stop_locked()

    def _start_locked(self) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self._base_stem = f"telemetry-{stamp}"
        self._part_index = 0
        self._bytes_written = 0
        self._session_path = self.out_dir / f"{self._base_stem}.jsonl"
        self._session_start_mono = time.monotonic()
        self._dropped_events = 0
        self._queue_high_water = 0
        q: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=self.MAX_QUEUE)
        stop_evt = threading.Event()
        self._q = q
        self._stop_evt = stop_evt
        self._thread = threading.Thread(
            target=self._writer_loop,
            args=(self._session_path, q, stop_evt),
            daemon=True,
            name="parakeet-telemetry",
        )
        self._thread.start()
        logger.info("Diagnostic telemetry enabled -> %s", self._session_path.name)

    def _stop_locked(self) -> None:
        stop_evt = self._stop_evt
        q = self._q
        stop_evt.set()
        try:
            q.put_nowait(None)
        except queue.Full:
            pass
        th = self._thread
        self._thread = None
        if th is not None and th.is_alive():
            th.join(timeout=1.5)
        self._sample_resources_active = False

    def close(self) -> None:
        with self._lock:
            self._enabled = False
            self._stop_locked()

    def emit(self, event_type: str, **fields: Any) -> None:
        """Enqueue a compact telemetry record without ever blocking the caller."""
        if not self._enabled:
            return
        now_mono = time.monotonic()
        rec: dict[str, Any] = {
            "ts": datetime.now().isoformat(timespec="milliseconds"),
            "t_s": round(max(0.0, now_mono - self._session_start_mono), 3),
            "ev": event_type,
        }
        rec.update(fields)
        try:
            self._q.put_nowait(rec)
            if self._soak_metrics:
                qs = self._q.qsize()
                if qs > self._queue_high_water:
                    self._queue_high_water = qs
        except queue.Full:
            self._dropped_events += 1

    def emit_pass3_job(self, **fields: Any) -> None:
        """Enqueue a structured `pass3_job` telemetry event when telemetry is enabled."""
        self.emit("pass3_job", **fields)

    def emit_pass3a_job(self, **fields: Any) -> None:
        """Enqueue a structured `pass3a_job` telemetry event when telemetry is enabled."""
        self.emit("pass3a_job", **fields)

    def _collect_resource_record(self) -> dict[str, Any]:
        rec: dict[str, Any] = {
            "ts": datetime.now().isoformat(timespec="milliseconds"),
            "t_s": round(max(0.0, time.monotonic() - self._session_start_mono), 3),
            "ev": "resource_sample",
            "threads": threading.active_count(),
            "gc_objects": len(gc.get_objects()),
            "telemetry_dropped": self._dropped_events,
        }
        rss, peak_rss = sample_process_memory_mb()
        if rss is not None:
            rec["rss_mb"] = rss
        if peak_rss is not None:
            rec["peak_rss_mb"] = peak_rss
        gpu = sample_gpu_vram()
        if gpu:
            rec.update(gpu)
        return rec

    def _collect_soak_digest(self) -> dict[str, Any]:
        rec: dict[str, Any] = {
            "ts": datetime.now().isoformat(timespec="milliseconds"),
            "t_s": round(max(0.0, time.monotonic() - self._session_start_mono), 3),
            "ev": "soak_digest",
            "telemetry_dropped": self._dropped_events,
            "queue_high_water": self._queue_high_water,
            "part_index": self._part_index,
            "bytes_written": self._bytes_written,
        }
        provider = self._soak_provider
        if provider is not None:
            try:
                extra = provider()
                if isinstance(extra, dict):
                    rec.update(extra)
            except Exception:
                pass
        return rec

    def _writer_loop(
        self,
        target_path: Path,
        q: queue.Queue[dict[str, Any] | None],
        stop_evt: threading.Event,
    ) -> None:
        last_res_t = 0.0
        last_soak_t = time.monotonic()
        fp = None
        try:
            fp = target_path.open("a", encoding="utf-8", newline="\n")

            def _write_rec(obj: dict[str, Any]) -> None:
                nonlocal fp
                line = json.dumps(obj, ensure_ascii=False) + "\n"
                raw_len = len(line.encode("utf-8"))
                if (
                    self._soak_metrics
                    and self.ROTATE_MAX_BYTES > 0
                    and self._bytes_written > 0
                    and (self._bytes_written + raw_len) > self.ROTATE_MAX_BYTES
                ):
                    try:
                        fp.flush()
                        fp.close()
                    except Exception:
                        pass
                    self._part_index += 1
                    next_path = self.out_dir / f"{self._base_stem}.part{self._part_index}.jsonl"
                    self._session_path = next_path
                    self._bytes_written = 0
                    fp = next_path.open("a", encoding="utf-8", newline="\n")
                fp.write(line)
                fp.flush()
                self._bytes_written += raw_len

            while True:
                try:
                    item = q.get(timeout=0.5)
                except queue.Empty:
                    if stop_evt.is_set():
                        break
                    item = "__tick__"  # type: ignore[assignment]

                if item is None:
                    while True:
                        try:
                            tail = q.get_nowait()
                        except queue.Empty:
                            break
                        if isinstance(tail, dict):
                            _write_rec(tail)
                    break

                if isinstance(item, dict):
                    _write_rec(item)

                if stop_evt.is_set():
                    while True:
                        try:
                            tail = q.get_nowait()
                        except queue.Empty:
                            break
                        if isinstance(tail, dict):
                            _write_rec(tail)
                    break

                now_m = time.monotonic()
                if self._sample_resources_active and (now_m - last_res_t) >= self.RESOURCE_INTERVAL_S:
                    last_res_t = now_m
                    _write_rec(self._collect_resource_record())
                if (
                    self._soak_metrics
                    and self._sample_resources_active
                    and (now_m - last_soak_t) >= self.SOAK_DIGEST_INTERVAL_S
                ):
                    last_soak_t = now_m
                    _write_rec(self._collect_soak_digest())
        except Exception as exc:
            logger.warning("Telemetry writer stopped: %s", exc)
        finally:
            if fp is not None:
                try:
                    fp.close()
                except Exception:
                    pass
