"""Pure-Python inactivity auto-stop logic and 0-VRAM standby audio activity tracker."""

from __future__ import annotations

import math


def should_auto_stop_idle(silent_s: float, enabled: bool, timeout_min: int) -> bool:
    """Return True when continuous silence has reached the configured auto-stop timeout."""
    if not enabled:
        return False
    mins = max(1, min(60, int(timeout_min)))
    return float(silent_s) >= float(mins) * 60.0


class SustainedAudioTracker:
    """Tracks sustained loopback audio activity while paused with breath grace and cooldown.

    Pure stdlib state machine (zero Qt, PyAudio, or GPU dependencies) so both the live
    0-VRAM StandbyAudioWatchdog and headless CI tests share identical logic.
    """

    def __init__(
        self,
        remind_s: float = 15.0,
        cooldown_s: float = 600.0,
        rms_thresh: float = 0.003,
        grace_gap_s: float = 1.5,
    ) -> None:
        self.remind_s = max(1.0, float(remind_s))
        self.cooldown_s = max(10.0, float(cooldown_s))
        self.rms_thresh = max(1e-5, float(rms_thresh))
        self.grace_gap_s = max(0.0, float(grace_gap_s))
        self.sustained_s: float = 0.0
        self.quiet_gap_s: float = 0.0
        self.last_notified_t: float | None = None

    def configure(self, remind_s: float, cooldown_s: float) -> None:
        self.remind_s = max(1.0, float(remind_s))
        self.cooldown_s = max(10.0, float(cooldown_s))

    def reset(self, *, clear_cooldown: bool = False) -> None:
        self.sustained_s = 0.0
        self.quiet_gap_s = 0.0
        if clear_cooldown:
            self.last_notified_t = None

    def update(self, rms: float, dt_s: float, now: float) -> bool:
        """Advance tracker by one audio block; returns True when a start reminder should fire."""
        dt = float(dt_s)
        now_f = float(now)
        if not math.isfinite(dt) or dt <= 0.0 or not math.isfinite(now_f):
            return False
        rms_f = float(rms)
        if not math.isfinite(rms_f):
            rms_f = 0.0
        if rms_f >= self.rms_thresh:
            self.quiet_gap_s = 0.0
            self.sustained_s += dt
            if self.sustained_s >= self.remind_s:
                if self.last_notified_t is None or (now_f - self.last_notified_t) >= self.cooldown_s:
                    self.last_notified_t = now_f
                    self.sustained_s = 0.0
                    self.quiet_gap_s = 0.0
                    return True
                # Clamp while in cooldown so leaving audio playing does not drift unbounded
                self.sustained_s = self.remind_s
            return False

        if self.sustained_s > 0.0:
            self.quiet_gap_s += dt
            if self.quiet_gap_s > self.grace_gap_s:
                self.sustained_s = 0.0
                self.quiet_gap_s = 0.0
        return False
