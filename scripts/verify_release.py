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
        "vocab_packs/*.vocab",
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

    # Non-destructive load_config on missing path + malformed v1.1 fields normalization
    with tempfile.TemporaryDirectory() as td:
        missing_p = Path(td) / "no_such_config.json"
        _ = gui_config.load_config(missing_p)
        assert not missing_p.exists()

        bad_p = Path(td) / "malformed.json"
        bad_p.write_text(
            json.dumps({
                "enabled_vocab_packs": [" tech_ai ", "", "tech_ai", 123, "finance_macro"],
                "auto_stop_idle_min": True,
                "standby_audio_remind_s": 999,
                "standby_audio_cooldown_min": "invalid",
            }),
            encoding="utf-8",
        )
        norm_cfg = gui_config.load_config(bad_p)
        assert norm_cfg.enabled_vocab_packs == ["tech_ai", "finance_macro"]
        assert norm_cfg.auto_stop_idle_min == 5
        assert norm_cfg.standby_audio_remind_s == 120
        assert norm_cfg.standby_audio_cooldown_min == 10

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

    # 6. Community Vocab Packs (#8): hygiene, collision guard, path-traversal guard, override & speed
    packs = text_format.list_vocab_packs()
    pack_ids = {pk.pack_id for pk in packs}
    required_packs = {
        "tech_ai",
        "finance_macro",
        "yeshivish_torah",
        "yiddish_conversational",
        "medical_clinical",
        "legal_policy",
    }
    assert required_packs.issubset(pack_ids), f"Missing required vocab packs: {required_packs - pack_ids}"
    for pk in packs:
        raw_pk = pk.path.read_text(encoding="utf-8")
        errs = text_format.validate_vocab_pack_text(raw_pk)
        assert not errs, f"Vocab pack {pk.pack_id} failed hygiene check: {errs}"
        assert pk.rule_count >= 50, f"Vocab pack {pk.pack_id} unexpectedly small ({pk.rule_count} rules)"
    # Verify validator catches duplicates, lowercase identities, em dashes, and banned homophones
    assert len(text_format.validate_vocab_pack_text("school => Shul\nfoo => foo\nbar => Bar\nbar => Baz\n")) >= 3
    assert text_format.load_vocab_pack_text("../config") == ""
    assert text_format.load_vocab_pack_text("..\\config") == ""
    assert text_format.load_vocab_pack_text("tech\x00ai") == ""
    # Personal custom_vocab must override pack rules (last-wins) and combine fast across all packs
    all_pack_cfg = gui_config.OverlayConfig(
        enabled_vocab_packs=[pk.pack_id for pk in packs],
        custom_vocab="in video => PersonalNVIDIA",
    )
    all_rules = text_format.parse_custom_vocab(text_format.resolve_effective_vocab_text(all_pack_cfg))
    out_all = text_format.apply_custom_vocab(
        "We discussed in video, open ai, s and p 500, baruch hashem, oy vay, mri, and scotus.",
        all_rules,
    )
    assert "PersonalNVIDIA" in out_all and "OpenAI" in out_all and "S&P 500" in out_all
    assert "Baruch Hashem" in out_all and "oy vey" in out_all and "MRI" in out_all and "SCOTUS" in out_all
    t_pk = time.perf_counter()
    for _ in range(500):
        text_format.apply_custom_vocab(sample, all_rules)
    packs_ms = (time.perf_counter() - t_pk) * 1000.0 / 500.0
    assert packs_ms <= 0.05, f"All-packs combined vocab too slow: {packs_ms:.4f} ms/call > 0.05 ms"

    print(
        f"[ok] Contracts verified ({len(valid_keys)}/{len(valid_keys)} config keys, 6/6 VRAM tiers, "
        f"{tier_status}, {len(packs)} vocab packs={packs_ms:.4f} ms/call)"
    )


def stage_4_unit_regressions() -> None:
    import analyze_telemetry
    import gui_config
    import idle_watchdog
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

    # 5. CaptionBuffer & TranscriptLogger completed-turn caching + Vocab Pack toggle reactivity (#8)
    cfg = gui_config.OverlayConfig(enabled_vocab_packs=["tech_ai"], custom_vocab="in video => OverrideGPU")
    buf = text_format.CaptionBuffer()
    buf.add(["Hello", "in", "video", "and", "open", "ai."], "", cfg, now=1.0, speaker_id="Speaker 1")
    lines = buf.display_lines(cfg)
    assert any("OverrideGPU" in dl.text and "OpenAI" in dl.text for dl in lines)
    cfg.enabled_vocab_packs = []
    lines_off = buf.display_lines(cfg)
    assert any("OverrideGPU" in dl.text and "open ai" in dl.text for dl in lines_off)
    with tempfile.TemporaryDirectory() as td_tx:
        tx = text_format.TranscriptLogger(Path(td_tx))
        cfg.enabled_vocab_packs = ["finance_macro"]
        cfg.transcript_autosave = True
        tx.add_words(["We", "watch", "s", "and", "p", "500."], now=1.0, cfg=cfg, speaker_label="Speaker 1")
        tx.force_flush(cfg, logging_enabled=True)
        # Verify O(1) incremental grouped cache matches fresh _group_records() across appends & edits
        assert any("S&P 500" in ln for ln in tx.entries)
        tx.add_words(["Another", "quick", "sentence", "here", "today."], now=3.0, cfg=cfg, speaker_label="Speaker 1")
        tx.force_flush(cfg, logging_enabled=True)
        tx.add_words(["Different", "speaker", "replying", "right", "now."], now=5.0, cfg=cfg, speaker_label="Speaker 2")
        tx.force_flush(cfg, logging_enabled=True)
        assert tx.entries == text_format.TranscriptLogger._group_records(tx._records)
        tx.replace_entry_text(0, "We track s and p 500 closely.", cfg)
        assert tx.entries == text_format.TranscriptLogger._group_records(tx._records)
        assert any("closely" in ln for ln in tx.entries)
        tx.replace_entry_speaker(2, "Host", cfg)
        assert tx.entries == text_format.TranscriptLogger._group_records(tx._records)
        assert any("Host:" in ln for ln in tx.entries)
        # Verify coalesced async disk writer flushes cleanly & atomically with zero stale data
        tx.close()
        assert tx.session_file is not None and tx.session_file.is_file()
        disk_lines = tx.session_file.read_text(encoding="utf-8").splitlines()
        assert disk_lines == tx.entries, f"Disk mismatch: {disk_lines} != {tx.entries}"
        # Verify clear() fences stale pre-clear seqs so an in-flight write cannot resurrect old data
        stale_target = Path(td_tx) / "stale_fenced.txt"
        stale_seq = tx._disk_write_seq
        tx.clear()
        tx._write_payload_atomic(stale_target, "stale payload\n", stale_seq)
        assert not stale_target.exists(), "clear() failed to fence stale pre-clear disk write seq"
        # Verify flush_disk_sync() and close() survive an unwritable target path without raising
        blocker_file = Path(td_tx) / "not_a_dir"
        blocker_file.write_text("file", encoding="utf-8")
        bad_cfg = gui_config.OverlayConfig(transcript_autosave=True, transcript_dir=str(blocker_file))
        tx_bad = text_format.TranscriptLogger(Path(td_tx))
        tx_bad.add_words(["Testing", "unwritable", "folder", "resilience", "today."], now=1.0, cfg=bad_cfg)
        tx_bad.force_flush(bad_cfg, logging_enabled=True)
        assert tx_bad.flush_disk_sync() is False
        tx_bad.close()
        assert tx_bad._disk_thread is None

    # 6. Full-session Live Log search, speaker filter & HTML highlight safety (#1)
    big_entries = [
        f"[00:{i // 60:02d}:{i % 60:02d}] Speaker {(i % 2) + 1}: line {i} content"
        for i in range(600)
    ]
    big_entries[5] = '[00:00:05] Speaker 1: Early Polymarket & <script> check Polymarket.'
    big_entries[300] = '[00:05:00] Speaker 2: Mid-session polymarket update.'
    big_entries[595] = '[00:09:55] Speaker 2: Late Polymarket wrap.'
    hits_all = text_format.search_transcript_entries(big_entries, query="polymarket")
    assert [m.entry_index for m in hits_all] == [5, 300, 595], f"Expected full-session hits [5,300,595], got {hits_all}"
    assert len(hits_all[0].spans) == 2
    hits_sp2 = text_format.search_transcript_entries(big_entries, query="polymarket", speaker_filter="Speaker 2")
    assert [m.entry_index for m in hits_sp2] == [300, 595]
    hl_html = text_format.render_highlighted_log_line_html(
        big_entries[5],
        query="polymarket",
        active_local_occ=1,
        match_bg="#5E4B18",
        active_bg="#F5B82E",
    )
    assert "<script>" not in hl_html and "&lt;script&gt;" in hl_html
    assert "background-color:#5E4B18" in hl_html and "background-color:#F5B82E" in hl_html
    # Cross-boundary query spanning speaker label + body must highlight cleanly without losing speaker span
    cross_html = text_format.render_highlighted_log_line_html(big_entries[300], query="Speaker 2: Mid", active_local_occ=0)
    assert "background-color:#F5B82E" in cross_html

    # 7. Inactivity Auto-Stop & 0-VRAM Standby Audio Watchdog state machine (#2)
    assert idle_watchdog.should_auto_stop_idle(299.9, True, 5) is False
    assert idle_watchdog.should_auto_stop_idle(300.0, True, 5) is True
    assert idle_watchdog.should_auto_stop_idle(600.0, False, 5) is False
    assert idle_watchdog.should_auto_stop_idle(60.0, True, 0) is True   # clamped min=1m
    assert idle_watchdog.should_auto_stop_idle(3599.0, True, 99) is False  # clamped max=60m

    trk = idle_watchdog.SustainedAudioTracker(remind_s=15.0, cooldown_s=600.0, rms_thresh=0.003, grace_gap_s=1.5)
    t_now = 100.0
    # 2 s notification chime + 2 s silence must NOT trigger and must reset sustained_s to 0
    for _ in range(40):
        t_now += 0.05
        assert trk.update(0.05, 0.05, t_now) is False
    for _ in range(40):
        t_now += 0.05
        assert trk.update(0.0005, 0.05, t_now) is False
    assert trk.sustained_s == 0.0
    # 10 s clip + 2 s silence must NOT trigger
    for _ in range(200):
        t_now += 0.05
        assert trk.update(0.04, 0.05, t_now) is False
    for _ in range(40):
        t_now += 0.05
        assert trk.update(0.0005, 0.05, t_now) is False
    assert trk.sustained_s == 0.0
    # 8 s speech + 1.0 s breath pause (<= 1.5 s grace) + 7 s speech => fires once at 15 s
    fired = 0
    for _ in range(160):
        t_now += 0.05
        fired += int(trk.update(0.04, 0.05, t_now))
    for _ in range(20):
        t_now += 0.05
        fired += int(trk.update(0.0005, 0.05, t_now))
    for _ in range(145):
        t_now += 0.05
        fired += int(trk.update(0.04, 0.05, t_now))
    assert fired == 1, f"Expected exactly 1 reminder after 15s sustained audio, got {fired}"
    # 30 s more audio inside 600 s cooldown must NOT double-fire
    for _ in range(600):
        t_now += 0.05
        assert trk.update(0.04, 0.05, t_now) is False
    # Jump past 600 s cooldown -> another 15 s sustained audio fires once more
    t_now += 605.0
    fired2 = 0
    for _ in range(305):
        t_now += 0.05
        fired2 += int(trk.update(0.04, 0.05, t_now))
    assert fired2 == 1, f"Expected 1 reminder after cooldown expired, got {fired2}"
    # Guard NaN / Inf / negative dt and non-finite rms without corrupting state
    trk.reset()
    assert trk.update(0.05, float("nan"), t_now + 1.0) is False
    assert trk.update(0.05, float("inf"), t_now + 1.0) is False
    assert trk.update(0.05, -1.0, t_now + 1.0) is False
    assert trk.update(float("nan"), 0.05, t_now + 1.0) is False
    assert trk.sustained_s == 0.0

    # Static guards: _notify_tray routes all OverlayApp tray toasts, PortAudio is serialized, & Vocab Pack pills escape '&'
    assert overlay_src.count("self.tray.showMessage(") == 1, "All OverlayApp tray notifications must go through _notify_tray()"
    assert "_PORTAUDIO_LOCK" in top_names, "overlay_app.py must serialize PortAudio init/open/close/terminate under _PORTAUDIO_LOCK"
    assert "with pyaudio.PyAudio(" not in overlay_src, "Bare 'with pyaudio.PyAudio()' runs terminate() outside _PORTAUDIO_LOCK"
    settings_src = (REPO_ROOT / "settings_window.py").read_text(encoding="utf-8")
    assert 'pk.title.replace("&", "&&")' in settings_src, "Vocab pack pill titles must escape '&' as '&&'"

    print(
        "[ok] Core regression suite passed (boundary dedupe, analyzer, telemetry math, "
        "HotkeyFilter leak guard, Vocab Packs #8, Live Log search #1, Idle/Standby Watchdog #2)"
    )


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
