#!/usr/bin/env python3
"""Print deterministic Gate C baseline snapshot for docs/spine/LEDGER.md."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import fields
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


def _git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=REPO_ROOT, text=True).strip()


def main() -> int:
    import gui_config

    sha = _git("rev-parse", "--short", "HEAD")
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    dirty = bool(_git("status", "--short"))
    manifest_p = REPO_ROOT / "docs" / "spine" / "manifest.json"
    spine_str = "missing"
    if manifest_p.is_file():
        m = json.loads(manifest_p.read_text(encoding="utf-8"))
        spine_str = ", ".join(f"{d['doc_id']}@{d['version']}" for d in m.get("documents", []))

    stamps_n = len([ln for ln in (REPO_ROOT / "docs" / "audit-stamps.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()])
    rel_n = len([ln for ln in (REPO_ROOT / "docs" / "release-ledger.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()])
    cfg_fields = len(fields(gui_config.OverlayConfig))

    print(
        f"{branch} @ {sha} (dirty={dirty}) | Spine: {spine_str} | "
        f"OverlayConfig: {cfg_fields} fields | Presets: {len(gui_config.MODEL_PRESETS)} | "
        f"AuditStamps: {stamps_n} | ReleaseEntries: {rel_n} | Python: {sys.version.split()[0]}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
