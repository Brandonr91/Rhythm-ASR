"""Backward-compatible root alias shim for `rhythm_asr.pass3a_acoustic`."""

from __future__ import annotations

from pathlib import Path as _Path
import sys as _sys

_SRC_DIR = str(_Path(__file__).resolve().parent / "src")
if _SRC_DIR not in _sys.path:
    _sys.path.insert(0, _SRC_DIR)

import rhythm_asr.pass3a_acoustic as _impl  # noqa: E402

_sys.modules[__name__] = _impl
