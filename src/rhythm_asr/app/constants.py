"""Shared paths, Win32 hotkey IDs, state colors, and logger for `rhythm_asr.app`."""

from __future__ import annotations

import logging

from rhythm_asr.paths import APP_ROOT

APP_DIR = APP_ROOT
MODEL_DIR = APP_DIR / "models" / "parakeet-unified-en-0.6b-streaming-240ms"
TRANSCRIPTS_DIR = APP_DIR / "transcripts"
LOG_FILE = APP_DIR / "rhythm-asr.log"
INSTANCE_KEY = "RhythmASR-Overlay-v1"
ERROR_ALREADY_EXISTS = 183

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
