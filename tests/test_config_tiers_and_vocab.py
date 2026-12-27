"""Stage 3: OverlayConfig schema parity, VRAM tier matrix, setup/downloader graphs, and vocab packs."""

from __future__ import annotations

import importlib.util
import json
import os
import tempfile
import time
import unittest.mock
from dataclasses import fields
from pathlib import Path

from tests._helpers import REPO_ROOT


def test_stage_3_contracts_tiers_vocab() -> None:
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
                "ui_mode": "invalid_mode",
                "web_bridge_port": True,
                "web_bridge_host": "   ",
                "web_bridge_allowed_origins": [
                    "*",
                    "https://*.evil.com",
                    "HTTPS://App.Example.com/",
                    "http://127.0.0.1:8765/path",
                    "javascript:alert(1)",
                    "http://:8080",
                    "https://bad:99999",
                    "https://user:pass@evil.com",
                ],
            }),
            encoding="utf-8",
        )
        norm_cfg = gui_config.load_config(bad_p)
        assert norm_cfg.enabled_vocab_packs == ["tech_ai", "finance_macro"]
        assert norm_cfg.auto_stop_idle_min == 5
        assert norm_cfg.standby_audio_remind_s == 120
        assert norm_cfg.standby_audio_cooldown_min == 10
        assert norm_cfg.ui_mode == "native_gui"
        assert norm_cfg.web_bridge_port == 8765
        assert norm_cfg.web_bridge_host == "127.0.0.1"
        assert norm_cfg.web_bridge_allowed_origins == ["https://app.example.com"]
        bad_port_p = Path(td) / "low_port.json"
        bad_port_p.write_text(json.dumps({"web_bridge_port": 80}), encoding="utf-8")
        assert gui_config.load_config(bad_port_p).web_bridge_port == 1024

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
            "best": ["vad", "seg", "redimnet2_plus", "cohere_2b"],
            "fast": ["vad", "seg", "redimnet2_plus", "cohere_nano"],
            "balanced": ["vad", "seg", "redimnet2_plus", "refiner:int8"],
            "all": ["vad", "seg", "redimnet2_plus", "redimnet2_b6", "campplus", "resnet293", "refiner:fp32", "refiner:int8", "tdt_v2", "canary_1b", "cohere_2b", "cohere_nano"],
        }
        for tier, exp in expected.items():
            calls: list[str] = []
            with unittest.mock.patch.object(download_pro_models, "download_silero_vad", side_effect=lambda: calls.append("vad")), \
                 unittest.mock.patch.object(download_pro_models, "download_pyannote_segmentation", side_effect=lambda: calls.append("seg")), \
                 unittest.mock.patch.object(download_speaker_model, "download_speaker_model", side_effect=lambda: calls.append("campplus")), \
                 unittest.mock.patch.object(download_pro_models, "download_redimnet2_plus", side_effect=lambda: calls.append("redimnet2_plus")), \
                 unittest.mock.patch.object(download_pro_models, "download_redimnet2_b6", side_effect=lambda: calls.append("redimnet2_b6")), \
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
