"""Canonical install/repository root resolution for the `rhythm_asr` package.

All runtime asset directories (`models/`, `vocab_packs/`, `web/dist/`, `transcripts/`,
`telemetry/`, `config.json`, `voiceprints.json`) live at `APP_ROOT` regardless of
how deeply nested a submodule sits under `src/rhythm_asr/`.
"""

from __future__ import annotations

import os
from pathlib import Path


def _resolve_app_root() -> Path:
    env_home = os.environ.get("RHYTHM_ASR_HOME", "").strip()
    if env_home:
        return Path(env_home).expanduser().resolve()
    here = Path(__file__).resolve()
    # Editable/repo layout: <APP_ROOT>/src/rhythm_asr/paths.py
    cand = here.parent.parent.parent
    if (cand / "vocab_packs").is_dir() or (cand / "config.example.json").is_file():
        return cand
    # Fallback: current working directory
    return Path.cwd().resolve()


APP_ROOT: Path = _resolve_app_root()
MODELS_DIR: Path = APP_ROOT / "models"
VOCAB_PACKS_DIR: Path = APP_ROOT / "vocab_packs"
