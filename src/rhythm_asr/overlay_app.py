"""Compatibility facade forwarding all `rhythm_asr.app` (`overlay_app`) symbols."""

from __future__ import annotations

from rhythm_asr.app import *  # noqa: F401,F403
from rhythm_asr.app import __all__  # noqa: F401

if __name__ == "__main__":
    raise SystemExit(main())
