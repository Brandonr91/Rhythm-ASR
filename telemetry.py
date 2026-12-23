"""Opt-in, zero-dependency JSONL diagnostic telemetry logger for Parakeet ASR.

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
from typing import Any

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
    MAX_QUEUE = 512

    def __init__(self, out_dir: Path, enabled: bool = False) -> None:
        self.out_dir = Path(out_dir)
        self._lock = threading.Lock()
        self._enabled: bool = False
        self._q: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=self.MAX_QUEUE)
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._session_path: Path | None = None
        self._dropped_events: int = 0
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
        self._session_path = self.out_dir / f"telemetry-{stamp}.jsonl"
        self._session_start_mono = time.monotonic()
        self._dropped_events = 0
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
        except queue.Full:
            self._dropped_events += 1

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

    def _writer_loop(
        self,
        target_path: Path,
        q: queue.Queue[dict[str, Any] | None],
        stop_evt: threading.Event,
    ) -> None:
        last_res_t = 0.0
        try:
            with target_path.open("a", encoding="utf-8", newline="\n") as fp:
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
                                fp.write(json.dumps(tail, ensure_ascii=False) + "\n")
                        fp.flush()
                        break

                    if isinstance(item, dict):
                        fp.write(json.dumps(item, ensure_ascii=False) + "\n")
                        fp.flush()

                    if stop_evt.is_set():
                        while True:
                            try:
                                tail = q.get_nowait()
                            except queue.Empty:
                                break
                            if isinstance(tail, dict):
                                fp.write(json.dumps(tail, ensure_ascii=False) + "\n")
                        fp.flush()
                        break

                    now_m = time.monotonic()
                    if self._sample_resources_active and (now_m - last_res_t) >= self.RESOURCE_INTERVAL_S:
                        last_res_t = now_m
                        fp.write(json.dumps(self._collect_resource_record(), ensure_ascii=False) + "\n")
                        fp.flush()
        except Exception as exc:
            logger.warning("Telemetry writer stopped: %s", exc)
