#!/usr/bin/env python3
"""Rhythm-ASR Unified Fail-Closed Release Verification Pipeline.

Thin orchestrator over the modular `tests/test_*.py` pytest suites.
Runs Stages 1 to 6 fast (< 15 s), deterministically, with zero GPU and zero
pytest runtime dependency (so fresh end-user `.venv` installs can still run
`python scripts/verify_release.py` directly). Developers and CI can also invoke
`pytest -v` directly against `tests/`.

Usage:
  python scripts/verify_release.py
  python scripts/verify_release.py --gpu
  pytest -v
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.test_config_tiers_and_vocab import (
    test_stage_3_contracts_tiers_vocab as stage_3_contracts_tiers_vocab,
)
from tests.test_core_pipeline_and_utilities import (
    test_catch_me_up_v2_1,
    test_core_regressions_and_overlay_guards,
    test_keyword_watch_v2_1,
    test_overlay_word_highlights,
    test_replay_clip_v2_1,
)
from tests.test_refiner_and_pass3 import (
    test_ml_opt_batch4_pass1_cleanup,
    test_ml_opt_batch5_pass2_cohere,
    test_pass3_phase1,
    test_perf_batch_issue29,
)
from tests.test_speaker_diarization import (
    test_ml_opt_batch1_embeddings,
    test_ml_opt_batch2_diarization,
    test_speaker_confidence_automerge_v2,
)
from tests.test_spine_and_hygiene import (
    test_stage_1_spine_manifest as stage_1_spine_manifest,
    test_stage_2_syntax_ps51_hygiene as stage_2_syntax_ps51_hygiene,
    test_stage_5_audit_stamps as stage_5_audit_stamps,
    test_stage_6_privacy_and_deps as stage_6_privacy_and_deps,
)
from tests.test_translation_and_dual_subtitles import (
    test_dual_subtitles_v2_1,
    test_ml_opt_batch3_translator,
    test_translate_stacked_layout_v2_3,
)
from tests.test_web_bridge_pwa_and_installer import (
    test_pwa_static_bundle,
    test_web_bridge_v2_wave0,
    test_web_installer_v2,
)


def stage_4_unit_regressions() -> None:
    """Execute all Stage 4 modular unit and integration suites sequentially."""
    for fn in (
        test_core_regressions_and_overlay_guards,
        test_web_bridge_v2_wave0,
        test_pwa_static_bundle,
        test_web_installer_v2,
        test_replay_clip_v2_1,
        test_catch_me_up_v2_1,
        test_keyword_watch_v2_1,
        test_overlay_word_highlights,
        test_dual_subtitles_v2_1,
        test_translate_stacked_layout_v2_3,
        test_ml_opt_batch1_embeddings,
        test_ml_opt_batch2_diarization,
        test_ml_opt_batch3_translator,
        test_ml_opt_batch4_pass1_cleanup,
        test_ml_opt_batch5_pass2_cohere,
        test_speaker_confidence_automerge_v2,
        test_pass3_phase1,
        test_perf_batch_issue29,
    ):
        fn()
    print("[ok] Stage 4 modular unit & integration suite passed (18/18 sub-suites)")


def stage_7_cuda_smoke() -> None:
    res = subprocess.run(
        [sys.executable, str(REPO_ROOT / "verify_cuda.py")],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "CUDAExecutionProvider" in res.stdout, f"CUDAExecutionProvider missing:\n{res.stdout}"
    print("[ok] verify_cuda.py passed on CUDAExecutionProvider")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Rhythm-ASR Fail-Closed Release Verification Pipeline.")
    parser.add_argument("--gpu", action="store_true", help="Also run Stage 7 local NVIDIA CUDA smoke check.")
    args = parser.parse_args(argv)

    stages = [
        ("1. Spine Manifest Digest Integrity", stage_1_spine_manifest),
        ("2. Syntax, PS 5.1 AST & Hygiene Guard", stage_2_syntax_ps51_hygiene),
        ("3. Config, Hardware Tier & Vocab Contracts", stage_3_contracts_tiers_vocab),
        ("4. Core Regression & Leak Unit Suite", stage_4_unit_regressions),
        ("5. Audit Stamp & Release Ledger Schema", stage_5_audit_stamps),
        ("6. Privacy, Git Index & Deps Parity", stage_6_privacy_and_deps),
    ]
    if args.gpu:
        stages.append(("7. Local NVIDIA CUDA Runtime Smoke", stage_7_cuda_smoke))

    print("=" * 74)
    print("RHYTHM-ASR - FAIL-CLOSED RELEASE VERIFICATION PIPELINE")
    print("=" * 74)

    summary: list[tuple[str, str, float]] = []
    failed = False
    for idx, (name, fn) in enumerate(stages, start=1):
        print(f"\n[Gate {idx}/{len(stages)}] {name} ...")
        t0 = time.monotonic()
        try:
            fn()
            dt = time.monotonic() - t0
            summary.append((name, "PASS", dt))
        except Exception as exc:
            dt = time.monotonic() - t0
            print(f"[FAIL] {name}: {exc}", file=sys.stderr)
            summary.append((name, "FAIL", dt))
            failed = True
            break

    print("\n" + "=" * 74)
    print("VERIFICATION SUMMARY")
    print("=" * 74)
    for name, status, dt in summary:
        print(f"[{status}] {name:<46} ({dt:.2f}s)")
    print("=" * 74)

    if failed:
        print(">>> VERIFICATION BLOCKED: One or more gates failed. <<<", file=sys.stderr)
        return 1
    print(f">>> ALL {len(stages)}/{len(stages)} GATES PASSED <<<")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
