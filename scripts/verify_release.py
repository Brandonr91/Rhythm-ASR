#!/usr/bin/env python3
"""Rhythm-ASR Unified Fail-Closed Release Verification Pipeline.

Stages 1-6 run fast (< 10 s), deterministically, with zero GPU and zero heavy ML downloads
(suitable for both local pre-commit checks and GitHub Actions CI on Windows/Ubuntu).
Pass --gpu on a local NVIDIA CUDA workstation to run Stage 7 (CUDA runtime smoke).

Usage:
  python scripts/verify_release.py
  python scripts/verify_release.py --gpu
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import os
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest.mock
from dataclasses import fields
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


def _git_ls_files() -> list[str]:
    out = subprocess.check_output(["git", "ls-files"], cwd=REPO_ROOT, text=True)
    return [ln.strip() for ln in out.splitlines() if ln.strip()]


def stage_1_spine_manifest() -> None:
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "sync_spine_manifest.py"), "--verify-only"],
        cwd=REPO_ROOT,
        check=True,
    )


def stage_2_syntax_ps51_hygiene() -> None:
    py_files = sorted(
        list(REPO_ROOT.glob("*.py"))
        + list((REPO_ROOT / "scripts").glob("*.py"))
        + list((REPO_ROOT / "tests").glob("*.py"))
    )
    assert py_files, "No Python files found"
    for p in py_files:
        raw = p.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"UTF-8 BOM in {p.relative_to(REPO_ROOT)}"
        assert b"\r\n" not in raw, f"CRLF line ending in {p.relative_to(REPO_ROOT)}"
        text = raw.decode("utf-8")
        assert "\u2014" not in text, f"Em dash (U+2014) in {p.relative_to(REPO_ROOT)}"
        ast.parse(text, filename=str(p))
        py_compile.compile(str(p), doraise=True)

    # Check Markdown, JSON, JSONL, YAML, PS1, BAT, TXT governance/config files
    extra_globs = [
        "AGENTS.md", "AGENT_INSTALL.md", "README.md", "OPTIMIZATION_LOG.md", "LICENSE",
        ".gitignore", ".gitattributes", "config.example.json", "requirements.txt", "requirements-cpu.txt",
        "setup.ps1", "launch.bat",
        "docs/spine/*.md", "docs/spine/*.json", "docs/schemas/*.json",
        "docs/*.jsonl", ".github/*.md", ".github/ISSUE_TEMPLATE/*.yml", ".github/workflows/*.yml",
    ]
    checked_extra = 0
    for pattern in extra_globs:
        for p in sorted(REPO_ROOT.glob(pattern)):
            if not p.is_file():
                continue
            raw = p.read_bytes()
            rel = p.relative_to(REPO_ROOT)
            assert not raw.startswith(b"\xef\xbb\xbf"), f"UTF-8 BOM in {rel}"
            assert b"\r\n" not in raw, f"CRLF line ending in {rel}"
            text = raw.decode("utf-8")
            assert "\u2014" not in text, f"Em dash (U+2014) in {rel}"
            checked_extra += 1

    # Hardware-agnostic & personal-path scrub on live UI / config / setup files
    for rel in ("overlay_app.py", "settings_window.py", "gui_config.py", "setup.ps1", "launch.bat", "config.example.json"):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "5080" not in txt, f"Hardcoded '5080' found in {rel}"
        assert not re.search(r"[A-Za-z]:\\Users\\(?!<)[A-Za-z0-9._-]+", txt, re.IGNORECASE), f"Hardcoded personal user path in {rel}"

    # Windows PowerShell 5.1 AST syntax check on setup.ps1 (when powershell.exe exists)
    ps_exe = shutil.which("powershell.exe") if os.name == "nt" else None
    ps_status = "skipped (non-Windows)"
    if ps_exe:
        ps_path = str(REPO_ROOT / "setup.ps1").replace("'", "''")
        ps_cmd = (
            "$t=$null; $e=$null; "
            f"[void][System.Management.Automation.Language.Parser]::ParseFile('{ps_path}', [ref]$t, [ref]$e); "
            "if ($e.Count -gt 0) { $e | ForEach-Object { Write-Error $_.ToString() }; exit 1 }"
        )
        subprocess.run([ps_exe, "-NoProfile", "-Command", ps_cmd], check=True)
        ps_status = "PS 5.1 AST 0 errors"

    print(f"[ok] Checked {len(py_files)} .py files + {checked_extra} docs/configs ({ps_status})")


def stage_3_contracts_tiers_vocab() -> None:
    import gui_config
    import text_format

    # 1. Exact 1:1 OverlayConfig <-> config.example.json schema parity
    ex_path = REPO_ROOT / "config.example.json"
    ex_raw = json.loads(ex_path.read_text(encoding="utf-8"))
    valid_keys = {f.name for f in fields(gui_config.OverlayConfig)}
    missing = sorted(valid_keys - set(ex_raw.keys()))
    extra = sorted(set(ex_raw.keys()) - valid_keys)
    assert not missing and not extra, f"config.example.json mismatch: missing={missing}, extra={extra}"
    cfg_ex = gui_config.load_config(ex_path)
    assert cfg_ex.summary_modules == gui_config.default_summary_modules()

    # 2. Auto-VRAM hardware tier matrix (6 cases)
    cases = [
        (16000, "Best \u00b7 Cohere 2B (Multi)", "cuda", True),
        (12288, "Best \u00b7 Cohere 2B (Multi)", "cuda", True),
        (8192,  "Balanced \u00b7 TDT v3 INT8 (Multi)", "cuda", True),
        (6144,  "Eco \u00b7 Low VRAM (EN)", "cuda", False),
        (4096,  "Eco \u00b7 Low VRAM (EN)", "cuda", False),
        (0,     "Eco \u00b7 Low VRAM (EN)", "cpu",  False),
    ]
    for vram, exp_preset, exp_prov, exp_ref in cases:
        cfg = gui_config.default_config_for_hardware(vram_mb=vram)
        assert cfg.model_preset == exp_preset, f"vram={vram}: got {cfg.model_preset!r}"
        assert cfg.provider == exp_prov, f"vram={vram}: got {cfg.provider!r}"
        assert cfg.refiner_enabled is exp_ref

    # Non-destructive load_config on missing path
    with tempfile.TemporaryDirectory() as td:
        missing_p = Path(td) / "no_such_config.json"
        _ = gui_config.load_config(missing_p)
        assert not missing_p.exists()

    # 3. setup.ps1 preset_map parity with gui_config.MODEL_PRESETS
    setup_txt = (REPO_ROOT / "setup.ps1").read_text(encoding="utf-8")
    for preset_ascii in (
        "Best \\u00b7 Cohere 2B (Multi)",
        "Fast \\u00b7 Cohere Nano (Multi)",
        "Balanced \\u00b7 TDT v3 INT8 (Multi)",
        "Eco \\u00b7 Low VRAM (EN)",
    ):
        assert preset_ascii in setup_txt, f"Missing preset in setup.ps1: {preset_ascii}"
        decoded = preset_ascii.replace("\\u00b7", "\u00b7")
        assert decoded in gui_config.MODEL_PRESETS

    # 4. download_pro_models.py --tier mocked call graph (fail closed in CI if huggingface_hub missing)
    tier_status = "skipped (huggingface_hub not installed)"
    has_hf = importlib.util.find_spec("huggingface_hub") is not None
    if os.environ.get("CI") and not has_hf:
        raise AssertionError("CI environment must install huggingface-hub for Stage 3 --tier verification")
    if has_hf:
        import download_pro_models
        import download_speaker_model

        expected = {
            "eco": ["vad", "seg", "campplus"],
            "best": ["vad", "seg", "redimnet2", "cohere_2b"],
            "fast": ["vad", "seg", "redimnet2", "cohere_nano"],
            "balanced": ["vad", "seg", "redimnet2", "refiner:int8"],
            "all": ["vad", "seg", "redimnet2", "campplus", "resnet293", "refiner:fp32", "refiner:int8", "tdt_v2", "canary_1b", "cohere_2b", "cohere_nano"],
        }
        for tier, exp in expected.items():
            calls: list[str] = []
            with unittest.mock.patch.object(download_pro_models, "download_silero_vad", side_effect=lambda: calls.append("vad")), \
                 unittest.mock.patch.object(download_pro_models, "download_pyannote_segmentation", side_effect=lambda: calls.append("seg")), \
                 unittest.mock.patch.object(download_speaker_model, "download_speaker_model", side_effect=lambda: calls.append("campplus")), \
                 unittest.mock.patch.object(download_pro_models, "download_redimnet2_b6", side_effect=lambda: calls.append("redimnet2")), \
                 unittest.mock.patch.object(download_pro_models, "download_resnet293", side_effect=lambda: calls.append("resnet293")), \
                 unittest.mock.patch.object(download_pro_models, "download_refiner", side_effect=lambda p="fp32": calls.append(f"refiner:{p}")), \
                 unittest.mock.patch.object(download_pro_models, "download_tdt_v2", side_effect=lambda: calls.append("tdt_v2")), \
                 unittest.mock.patch.object(download_pro_models, "download_canary_1b", side_effect=lambda: calls.append("canary_1b")), \
                 unittest.mock.patch.object(download_pro_models, "download_cohere_2b", side_effect=lambda: calls.append("cohere_2b")), \
                 unittest.mock.patch.object(download_pro_models, "download_cohere_nano", side_effect=lambda: calls.append("cohere_nano")):
                assert download_pro_models.main(["--tier", tier]) == 0
            assert calls == exp, f"--tier {tier}: got {calls}, expected {exp}"
        tier_status = "5/5 --tier graphs OK"

    # 5. CustomVocabRules stress, capitalization, recursion & speed guard
    r_long = text_format.parse_custom_vocab("a" * 2000 + " => LONG_OK")
    assert text_format.apply_custom_vocab("x " + "a" * 2000 + " y", r_long) == "x LONG_OK y"
    r_nested = text_format.parse_custom_vocab("\n".join(f"{'b' * i} => B{i}" for i in range(1, 1501)))
    assert text_format.apply_custom_vocab("bbb " + "b" * 1500, r_nested) == "B3 B1500"
    r_cap = text_format.parse_custom_vocab("gonna => going to\nopen ai => OpenAI\nc++ => C++ \\1\nnoah hyde => Noahide\nseven noah hyde laws => Seven Noahide Laws")
    assert text_format.apply_custom_vocab("Gonna learn open ai, c++, and seven noah hyde laws with noah hyde.", r_cap) == "Going to learn OpenAI, C++ \\1, and Seven Noahide Laws with Noahide."
    # Speed ceiling on 500 synthetic rules (< 0.05 ms/call)
    synth_raw = "\n".join(f"term{i} alpha => Term{i}Alpha" for i in range(500))
    r_500 = text_format.parse_custom_vocab(synth_raw)
    sample = "We discussed term12 alpha and term499 alpha in detail today with zero latency drift."
    t0 = time.perf_counter()
    for _ in range(500):
        text_format.apply_custom_vocab(sample, r_500)
    ms_per_call = (time.perf_counter() - t0) * 1000.0 / 500.0
    assert ms_per_call <= 0.05, f"Vocab matcher too slow: {ms_per_call:.4f} ms/call > 0.05 ms"

    print(f"[ok] Contracts verified ({len(valid_keys)}/{len(valid_keys)} config keys, 6/6 VRAM tiers, {tier_status}, vocab={ms_per_call:.4f} ms/call)")


def stage_4_unit_regressions() -> None:
    import analyze_telemetry
    import gui_config
    import text_format
    import transcript_analyzer

    # 1. Cross-speaker & clipped-word boundary dedupe
    assert text_format.dedupe_boundary_overlap("The poly", "The Polymarket app works", allow_single_word=True) == "Polymarket app works"
    assert text_format.dedupe_boundary_overlap("Welcome to the show.", "the show starts now", allow_single_word=False) == "Starts now"
    assert text_format.dedupe_boundary_overlap("Hello world.", "world is big", allow_single_word=False) == "world is big"

    # 2. Transcript analyzer midnight-safe parsing, $0 stats & vocab extractor
    sample_lines = ["[23:59:50] Alice: hello world polymarket", "[00:00:10] Bob: agreed with alice"]
    turns = transcript_analyzer.parse_transcript_lines(sample_lines)
    assert len(turns) == 2 and turns[0].index == 0 and turns[1].index == 1
    sliced = transcript_analyzer.filter_turns(turns, start_index=0, end_index=1)
    assert len(sliced) == 2
    stats_md = transcript_analyzer.compute_speaker_stats(turns)
    assert "Alice" in stats_md and "Bob" in stats_md
    md_hints = "## Entities & Custom Vocab Suggestions\n- `polymarket => Polymarket`\n- `in video => NVIDIA`\n"
    sugg = transcript_analyzer.extract_vocab_suggestions(md_hints)
    assert ("polymarket", "Polymarket") in sugg and ("in video", "NVIDIA") in sugg
    merged, added = transcript_analyzer.merge_custom_vocab("in video => NVIDIA", sugg)
    assert added == 1 and "polymarket => Polymarket" in merged

    # 3. Telemetry scorecard deterministic math check
    with tempfile.TemporaryDirectory() as td:
        jf = Path(td) / "telemetry-test.jsonl"
        events = [
            {"ts": "2026-12-23T00:00:00Z", "t_s": 0.0, "ev": "session_start", "model_preset": "Fast"},
            {"ts": "2026-12-23T00:00:10Z", "t_s": 10.0, "ev": "audio_rollup", "active_s": 9.0, "silent_s": 1.0, "step_count": 3, "step_p50_ms": 18.0, "step_p95_ms": 22.0, "step_max_ms": 22.0, "rms_db_avg": -24.0, "clip_frames": 0},
            {"ts": "2026-12-23T00:00:20Z", "t_s": 20.0, "ev": "refiner_job", "audio_s": 4.0, "infer_ms": 140.0, "rtf": 0.035, "dropped": False, "changed": True, "pass1_text": "in video", "pass2_text": "NVIDIA"},
            {"ts": "2026-12-23T00:00:50Z", "t_s": 50.0, "ev": "resource_sample", "rss_mb": 600.0, "vram_mb": 4000.0, "gpu_util_pct": 15.0, "gc_objects": 48000},
            {"ts": "2026-12-23T00:01:20Z", "t_s": 80.0, "ev": "resource_sample", "rss_mb": 605.0, "vram_mb": 4010.0, "gpu_util_pct": 16.0, "gc_objects": 48050},
        ]
        jf.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
        rep = analyze_telemetry.analyze_jsonl(jf)
        assert rep["refiner"]["completed"] == 1 and rep["refiner"]["dropped"] == 0
        assert rep["resources"]["rss_steady_start_mb"] == 600.0

    # 4. HotkeyFilter zero-ctypes-leak static + runtime invariant
    overlay_src = (REPO_ROOT / "overlay_app.py").read_text(encoding="utf-8")
    tree = ast.parse(overlay_src)
    top_names = {
        node.name for node in tree.body if isinstance(node, ast.ClassDef)
    } | {
        t.id for node in tree.body if isinstance(node, ast.Assign) for t in node.targets if isinstance(t, ast.Name)
    }
    assert "_WIN_MSG" in top_names and "_WIN_MSG_PTR" in top_names, "HotkeyFilter ctypes types must stay at module scope!"
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "nativeEventFilter":
            inner_classes = [n for n in ast.walk(node) if isinstance(n, ast.ClassDef)]
            assert not inner_classes, "Class definition inside HotkeyFilter.nativeEventFilter() causes ctypes RAM leak!"

    # 5. CaptionBuffer completed-turn caching sanity
    cfg = gui_config.OverlayConfig(custom_vocab="in video => NVIDIA")
    buf = text_format.CaptionBuffer()
    buf.add(["Hello", "in", "video."], "", cfg, now=1.0, speaker_id="Speaker 1")
    lines = buf.display_lines(cfg)
    assert any("NVIDIA" in dl.text for dl in lines)

    print("[ok] Core regression suite passed (boundary dedupe, analyzer, telemetry math, HotkeyFilter leak guard, CaptionBuffer)")


def stage_5_audit_stamps() -> None:
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "verify_audit_stamps.py")],
        cwd=REPO_ROOT,
        check=True,
    )


def stage_6_privacy_and_deps() -> None:
    tracked = set(_git_ls_files())
    forbidden_tracked = [
        "config.json", "voiceprints.json", "rhythm-asr.log", "parakeet-asr.log", ".env",
    ]
    for f in forbidden_tracked:
        assert f not in tracked, f"Private runtime file is tracked in Git: {f}"
    for t in tracked:
        assert not t.startswith(("models/", "transcripts/", "telemetry/", "backups/", ".venv/")), f"Ignored dir tracked: {t}"

    # Verify .gitignore rules work via git check-ignore
    for ignored in ("config.json", "voiceprints.json", "rhythm-asr.log", "models/test.onnx", ".env"):
        res = subprocess.run(["git", "check-ignore", "-q", ignored], cwd=REPO_ROOT, check=False)
        assert res.returncode == 0, f"Expected .gitignore to ignore {ignored}"
    res_ex = subprocess.run(["git", "check-ignore", "-q", "config.example.json"], cwd=REPO_ROOT, check=False)
    assert res_ex.returncode == 1, "config.example.json must NOT be ignored by .gitignore"

    # Verify requirements.txt <-> requirements-cpu.txt exact non-CUDA package parity
    def _parse_reqs(path: Path) -> set[str]:
        pkgs = set()
        for ln in path.read_text(encoding="utf-8").splitlines():
            s = ln.strip()
            if not s or s.startswith("#"):
                continue
            pkgs.add(s)
        return pkgs

    gpu_reqs = _parse_reqs(REPO_ROOT / "requirements.txt")
    cpu_reqs = _parse_reqs(REPO_ROOT / "requirements-cpu.txt")
    gpu_non_cuda = {p for p in gpu_reqs if not p.startswith(("onnxruntime-gpu", "nvidia-"))}
    cpu_non_ort = {p for p in cpu_reqs if not p.startswith("onnxruntime==")}
    assert gpu_non_cuda == cpu_non_ort, f"requirements.txt vs requirements-cpu.txt drift: {gpu_non_cuda ^ cpu_non_ort}"
    assert any(p.startswith("onnxruntime==") for p in cpu_reqs), "requirements-cpu.txt missing onnxruntime"

    print(f"[ok] Privacy, Git index ({len(tracked)} tracked files), and requirements GPU/CPU parity verified")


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
