"""Backward-compatible root CLI shim for `rhythm_asr.app` (`overlay_app`)."""

from __future__ import annotations

from pathlib import Path as _Path
import sys as _sys

_SRC_DIR = str(_Path(__file__).resolve().parent / "src")
if _SRC_DIR not in _sys.path:
    _sys.path.insert(0, _SRC_DIR)

from rhythm_asr.app import *  # noqa: F401,F403,E402
from rhythm_asr.app import __all__  # noqa: F401,E402

if __name__ == "__main__":
    raise SystemExit(main())
