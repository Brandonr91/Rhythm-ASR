"""Pass 1 cleanup batch 4, Pass 2 Cohere batch 5, Pass 3A/3B/3C, and Issue #29 perf + Ollama auto-start."""

from __future__ import annotations

import ast
import importlib.util
import json
import tempfile
import time
import unittest.mock
from dataclasses import fields
from pathlib import Path

from tests._helpers import REPO_ROOT


def test_ml_opt_batch4_pass1_cleanup() -> None:
    import gui_config
    import text_format

    # 1. Config normalization for refiner_timeout_s (1.0..20.0, default 6.0)
    with tempfile.TemporaryDirectory() as td:
        p_ok = Path(td) / "cfg_b4.json"
        p_ok.write_text(json.dumps({"refiner_timeout_s": 4.5}), encoding="utf-8")
        assert abs(gui_config.load_config(p_ok).refiner_timeout_s - 4.5) < 1e-6
        p_bad = Path(td) / "cfg_b4_bad.json"
        p_bad.write_text(json.dumps({"refiner_timeout_s": True}), encoding="utf-8")
        assert abs(gui_config.load_config(p_bad).refiner_timeout_s - 6.0) < 1e-6
        p_hi = Path(td) / "cfg_b4_hi.json"
        p_hi.write_text(json.dumps({"refiner_timeout_s": 99.0}), encoding="utf-8")
        assert abs(gui_config.load_config(p_hi).refiner_timeout_s - 20.0) < 1e-6

    # 2. Precompiled surface cleanup, Pass 1 phrase-stutter collapse, and vocab-pack spelling lock
    assert text_format.is_filler("Uhm...") is True and text_format.is_filler("market") is False
    surf = text_format.normalize_surface_text("We raised $ 100 at 50 % margin in the U.S.. Wait...")
    assert surf == "We raised $100 at 50% margin in the U.S. Wait...", f"Unexpected surface text: {surf!r}"

    rules = text_format.parse_custom_vocab(
        "poly market => Polymarket\nredimnet 2 => ReDimNet2\nu s => U.S."
    )
    locked = rules.lock_canonical_terms(
        "We traded on Polymarket using ReDimNet2 in the U.S.",
        "We traded on Polimarket, and Poly-market using Redimnet-2 in the U.S..",
    )
    locked_clean = text_format.normalize_surface_text(locked)
    assert locked_clean == "We traded on Polymarket, and Polymarket using ReDimNet2 in the U.S.", (
        f"Expected locked canonical vocab terms, got {locked_clean!r}"
    )

    # 3. Multi-sentence + trailing-pending flush boundary integrity (zero dropped or duplicated words)
    with tempfile.TemporaryDirectory() as td:
        cfg = gui_config.OverlayConfig(
            smart_formatting=True,
            collapse_stutters=True,
            hide_fillers=True,
            speaker_id_enabled=True,
        )
        buf = text_format.CaptionBuffer()
        tl = text_format.TranscriptLogger(Path(td))
        turn_start_seq = buf.current_seq()

        # Single streaming batch emits 2 complete sentences (with a 2-word phrase stutter) PLUS 3 unfinalized tail words
        raw_batch = [
            "We", "you", "know", "you", "know", "shipped", "version", "two.",
            "Latency", "dropped", "by", "50", "%.",
            "Now", "testing", "live",
        ]
        accepted = buf.add(raw_batch, "", cfg, now=10.0, speaker_id="Speaker 1")
        finalized = tl.add_words(accepted, now=10.0, cfg=cfg, speaker_label="Alice", logging_enabled=True)
        assert len(finalized) == 2, f"Expected 2 finalized sentences, got {finalized}"
        assert "you know you know" not in finalized[0][1] and "you know shipped" in finalized[0][1]
        assert "50%." in finalized[1][1], f"Expected Pass 1 surface percent normalization, got {finalized[1][1]}"
        assert tl.pending_word_count == 3, f"Expected 3 unfinalized tail words, got {tl.pending_word_count}"

        end_flushed_seq = buf.current_seq() - tl.pending_word_count
        counts = tl.last_flush_word_counts
        assert counts == [8, 5] and (turn_start_seq + sum(counts)) == end_flushed_seq
        s0, e0 = turn_start_seq, turn_start_seq + counts[0]
        s1, e1 = e0, e0 + counts[1]

        # Polishing sentence 0 on CaptionBuffer MUST NOT delete sentence 1 or the 3 pending tail words!
        assert buf.replace_span(s0, e0, "We shipped version 2.0.", "Speaker 1", cfg) is True
        rendered = " ".join(buf.lines(cfg))
        assert "We shipped version 2.0." in rendered
        assert "Latency dropped by 50%." in rendered
        assert "Now testing live" in rendered, f"Pending tail words were dropped on replace_span: {rendered!r}"

        # Short-turn hallucination guard rejects 18-word Pass 2 hallucination on 5-word Pass 1 turn
        bloated_p2 = " ".join(["hallucinated"] * 18)
        assert tl.replace_entry_text(finalized[1][0], bloated_p2, cfg) is None
        assert "50%." in tl._records[finalized[1][0]].text
        tl.close()

    # 4. Timeout fallback to raw Pass 1 ASR output in TranscriptRefiner
    if importlib.util.find_spec("numpy") is not None:
        import threading
        import numpy as np
        import refiner as ref_mod

        got_ref: list[tuple[int, str]] = []
        got_tr: list[tuple[int, str, str]] = []
        tr_evt = threading.Event()
        r_to = ref_mod.TranscriptRefiner(
            source_language="en",
            dual_subtitles_enabled=True,
            target_language="es",
            dual_translator="local_llm",
            refine_timeout_s=1.0,
            on_refined=lambda i, t: got_ref.append((i, t)),
            on_translated=lambda i, t, lg: (got_tr.append((i, t, lg)), tr_evt.set()),
            llm_translate_fn=lambda txt, _s, _t: f"ES:{txt}",
        )
        r_to._model = object()
        r_to.active_model = "cohere-2b"

        def _raise_timeout(_pcm):
            raise TimeoutError("simulated Pass 2 stall")

        r_to.refine_audio = _raise_timeout  # type: ignore[method-assign]
        assert r_to.submit(0, np.zeros(16000, dtype=np.float32), raw_s=1.0, pass1_text="Hello from Pass 1.") is True
        assert tr_evt.wait(timeout=2.5)
        assert got_ref == [], "Timed-out Pass 2 job must never overwrite Pass 1"
        assert got_tr == [(0, "ES:Hello from Pass 1.", "es")], f"Expected fallback translation of Pass 1, got {got_tr}"
        r_to.stop()


def test_ml_opt_batch5_pass2_cohere() -> None:
    import ast
    import gui_config
    import text_format

    # 1. Config clamping for refiner_min_word_retention (0.0..0.85, default 0.40)
    with tempfile.TemporaryDirectory() as td:
        p_ok = Path(td) / "cfg_b5.json"
        p_ok.write_text(json.dumps({"refiner_min_word_retention": 0.55}), encoding="utf-8")
        assert abs(gui_config.load_config(p_ok).refiner_min_word_retention - 0.55) < 1e-6
        p_bad = Path(td) / "cfg_b5_bad.json"
        p_bad.write_text(json.dumps({"refiner_min_word_retention": True}), encoding="utf-8")
        assert abs(gui_config.load_config(p_bad).refiner_min_word_retention - 0.40) < 1e-6
        p_hi = Path(td) / "cfg_b5_hi.json"
        p_hi.write_text(json.dumps({"refiner_min_word_retention": 1.5}), encoding="utf-8")
        assert abs(gui_config.load_config(p_hi).refiner_min_word_retention - 0.85) < 1e-6

    # 2. Zero hidden external API / network imports in core ASR, speaker, formatting, and Pass 2 refiner modules
    banned_net_roots = {
        "urllib", "http", "requests", "httpx", "aiohttp", "socket", "ssl", "websocket", "websockets",
        "cohere", "openai", "anthropic", "google",
    }
    net_check_files = (
        [
            REPO_ROOT / rel
            for rel in (
                "cohere_refiner.py",
                "refiner.py",
                "engine.py",
                "speaker_id.py",
                "text_format.py",
                "src/rhythm_asr/__init__.py",
                "src/rhythm_asr/paths.py",
                "src/rhythm_asr/cohere_refiner.py",
                "src/rhythm_asr/refiner.py",
                "src/rhythm_asr/engine.py",
                "src/rhythm_asr/text_format.py",
                "src/rhythm_asr/speaker_id.py",
            )
        ]
        + sorted((REPO_ROOT / "src" / "rhythm_asr" / "text").rglob("*.py"))
        + sorted((REPO_ROOT / "src" / "rhythm_asr" / "speaker").rglob("*.py"))
    )
    for mod_path in net_check_files:
        mod_rel = str(mod_path.relative_to(REPO_ROOT))
        tree = ast.parse(mod_path.read_text(encoding="utf-8"), filename=mod_rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_pkg = alias.name.split(".", 1)[0]
                    assert root_pkg not in banned_net_roots, f"Forbidden network import {alias.name!r} in {mod_rel}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root_pkg = node.module.split(".", 1)[0]
                assert root_pkg not in banned_net_roots, f"Forbidden network import from {node.module!r} in {mod_rel}"

    # 3. Diff guard (edit distance + content-word retention), idempotency, and verbatim speaker/timestamp lock
    rules = text_format.parse_custom_vocab("redimnet too => ReDimNet2\nex spaces => X Spaces")
    # Homophone + compound vocab polish retains high char/word similarity and MUST pass
    assert text_format.passes_refiner_diff_guard(
        "their going two ship redimnet too on ex spaces",
        "They're going to ship ReDimNet2 on X Spaces.",
        min_retention=0.40,
        source_language="en",
        rules=rules,
    ) is True
    # Paraphrased / misaligned rewrite drops >70% of content and MUST be rejected
    assert text_format.passes_refiner_diff_guard(
        "We should wait until tomorrow morning to deploy the patch.",
        "Thanks everyone for joining the space tonight see you next week.",
        min_retention=0.40,
        source_language="en",
        rules=rules,
    ) is False
    # Multilingual Pass 2 (source_language != "en") replaces English-only Pass 1 phonetics unrestricted
    assert text_format.passes_refiner_diff_guard(
        "bone swore two lay mond",
        "Bonsoir tout le monde.",
        min_retention=0.65,
        source_language="fr",
        rules=rules,
    ) is True

    with tempfile.TemporaryDirectory() as td:
        cfg = gui_config.OverlayConfig(
            custom_vocab="redimnet too => ReDimNet2\nex spaces => X Spaces",
            refiner_min_word_retention=0.40,
            source_language="en",
            speaker_id_enabled=True,
        )
        tl = text_format.TranscriptLogger(Path(td))
        tl.add_words(
            ["their", "going", "two", "ship", "redimnet", "too", "on", "ex", "spaces."],
            now=50.0,
            cfg=cfg,
            speaker_label="Host",
            logging_enabled=True,
        )
        orig_stamp = tl._records[0].stamp
        orig_sp = tl._records[0].speaker
        # Reject misaligned rewrite; keep Pass 1 verbatim
        assert tl.replace_entry_text(0, "Completely unrelated hallucinated sentence from another turn.", cfg) is None
        # Accept faithful Pass 2 polish; verify verbatim [HH:MM:SS] + speaker and idempotency on repeat call
        polished_line = tl.replace_entry_text(0, "They're going to ship ReDimNet2 on X Spaces.", cfg)
        assert polished_line == f"[{orig_stamp}] {orig_sp}: They're going to ship ReDimNet2 on X Spaces."
        assert tl.replace_entry_text(0, "They're going to ship ReDimNet2 on X Spaces.", cfg) is None
        tl.close()

    # 4. Cohere vectorized valley chunking, chunk overlap dedupe, period-8 loop prefix salvage & cooperative timeout
    if importlib.util.find_spec("numpy") is not None:
        import numpy as np
        import cohere_refiner as cr

        # Build 40s clip (> 30s fast_limit) with loud tone everywhere except a silent valley at 32.0s..32.3s
        wav_40s = np.full(40 * cr.SAMPLE_RATE, 0.25, dtype=np.float32)
        valley_lo = 32 * cr.SAMPLE_RATE
        wav_40s[valley_lo : valley_lo + 3 * cr.MIN_ENERGY_WIN] = 0.0
        splits = cr._split_long_audio(wav_40s)
        assert len(splits) == 2 and valley_lo <= splits[0].size <= valley_lo + 3 * cr.MIN_ENERGY_WIN
        joined = cr._join_chunk_transcripts(
            ["We optimized the streaming audio pipeline", "audio pipeline for live spaces."]
        )
        assert joined == "We optimized the streaming audio pipeline for live spaces."

        # 6-token phrase loop (period=6 > old max_period=4): pure loop -> trimmed; clean prefix >= 4 -> salvaged
        clean_prefix = [10, 11, 12, 13, 14, 15]
        loop_unit = [21, 22, 23, 24, 25, 26]
        seq_with_prefix = clean_prefix + (loop_unit * 4)
        trim_n = cr.CohereTranscribeOnnx._repetition_loop_trim_len(seq_with_prefix)
        assert trim_n == 24 and (len(seq_with_prefix) - trim_n) == 6
        assert cr.CohereTranscribeOnnx._has_repetition_loop(loop_unit * 4) is True


def test_pass3_phase1() -> None:
    import threading
    import analyze_telemetry
    import gui_config
    import pass3_refiner
    import replay_clip
    import text_format

    try:
        import numpy as np
    except ImportError:
        np = None  # type: ignore[assignment]

    # 1. RollingAudioSlotRing: 0 bytes when OFF, 5 x 60 s (< 10 MiB), O(1) slot #6 eviction, exact slicing
    ring_off = replay_clip.RollingAudioSlotRing(enabled=False)
    assert ring_off.allocated_bytes == 0 and ring_off.slot_count == 0 and ring_off.buffered_seconds == 0.0
    if np is not None:
        ring_off.push(np.full(1600, 0.25, dtype=np.float32), mono_t=10.1)
    else:
        ring_off.push([0.25] * 1600, mono_t=10.1)
    assert ring_off.allocated_bytes == 0 and ring_off.slot_count == 0
    assert len(ring_off.extract_range(0.0, 20.0)) == 0

    ring = pass3_refiner.RollingAudioSlotRing(enabled=True)
    assert ring.max_slots == 5 and ring.slot_seconds == 60 and ring.total_capacity_seconds == 300
    expected_bytes = 5 * 60 * 16_000 * 2
    assert ring.allocated_bytes == expected_bytes, f"Expected {expected_bytes} B, got {ring.allocated_bytes}"
    assert ring.allocated_bytes < 10 * 1024 * 1024, f"5x60s ring must stay < 10 MiB, got {ring.allocated_bytes}"

    # Fill 5 full 60 s slots with distinct amplitudes (0.10 .. 0.50) across t = [100.0, 400.0]
    sr = 16_000
    for slot_i in range(5):
        amp = 0.10 * (slot_i + 1)
        t_end = 100.0 + (slot_i + 1) * 60.0
        chunk = np.full(60 * sr, amp, dtype=np.float32) if np is not None else [amp] * (60 * sr)
        ring.push(chunk, mono_t=t_end)
    assert ring.slot_count == 5 and ring.evicted_slots == 0
    assert abs(ring.buffered_seconds - 300.0) < 1e-6
    assert ring.allocated_bytes == expected_bytes
    tb0, tb1 = ring.time_bounds()
    assert abs(tb0 - 100.0) < 1e-6 and abs(tb1 - 400.0) < 1e-6

    # Seam-straddling extract_range across slot 0 (0.10) and slot 1 (0.20)
    seam = ring.extract_range(159.0, 161.0)
    assert len(seam) == 2 * sr, f"Expected 32000 samples across seam, got {len(seam)}"
    if np is not None:
        assert seam.dtype == np.float32
        assert abs(float(np.mean(seam[:sr])) - 0.10) < 5e-4
        assert abs(float(np.mean(seam[sr:])) - 0.20) < 5e-4
        seam_i16 = ring.extract_range(159.0, 160.0, as_float32=False)
        assert seam_i16.dtype == np.int16 and seam_i16.size == sr

    # Push 6th 60 s slot (t = [400.0, 460.0], amp = 0.60) -> O(1) oldest-slot eviction, constant bytes
    chunk6 = np.full(60 * sr, 0.60, dtype=np.float32) if np is not None else [0.60] * (60 * sr)
    ring.push(chunk6, mono_t=460.0)
    assert ring.slot_count == 5 and ring.evicted_slots == 1
    assert ring.allocated_bytes == expected_bytes
    tb0_after, tb1_after = ring.time_bounds()
    assert abs(tb0_after - 160.0) < 1e-6 and abs(tb1_after - 460.0) < 1e-6
    assert len(ring.extract_range(100.0, 159.5)) == 0, "Evicted slot 0 must not be extractable"
    tail_s6 = ring.extract_range(400.0, 460.0)
    assert len(tail_s6) == 60 * sr
    if np is not None:
        assert abs(float(np.mean(tail_s6)) - 0.60) < 5e-4

    # Edge cases: invalid/reversed/non-finite bounds, gap rollover, clear, and disable -> 0 bytes
    assert len(ring.extract_range(300.0, 200.0)) == 0
    assert len(ring.extract_range(float("nan"), 300.0)) == 0
    assert len(ring.extract_range(200.0, float("inf"))) == 0
    gap_chunk = np.full(sr, 0.70, dtype=np.float32) if np is not None else [0.70] * sr
    ring.push(gap_chunk, mono_t=521.0)  # 60 s discontinuity -> evicts slot 1, opens fresh slot at 520..521
    assert ring.evicted_slots == 2 and ring.slot_count == 5
    gap_out = ring.extract_range(520.0, 521.0)
    assert len(gap_out) == sr
    ring.clear()
    assert ring.slot_count == 0 and ring.buffered_samples == 0 and ring.allocated_bytes == expected_bytes
    ring.configure(enabled=False)
    assert ring.allocated_bytes == 0 and ring.slot_count == 0

    # 2. Config clamping & 115/115 cross-surface parity
    all_cfg_keys = {f.name for f in fields(gui_config.OverlayConfig)}
    assert len(all_cfg_keys) == 120, f"Expected 120 config keys for CONTRACTS@v1.20, got {len(all_cfg_keys)}"
    with tempfile.TemporaryDirectory() as td_cfg:
        p_def = Path(td_cfg) / "p3_def.json"
        p_def.write_text(json.dumps({}), encoding="utf-8")
        c_def = gui_config.load_config(p_def)
        assert c_def.pass3_refiner_enabled is False
        assert c_def.pass3_speaker_recluster_enabled is False
        assert c_def.pass3_speaker_ensemble_enabled is False
        assert c_def.pass3_acoustic_redecode_enabled is False
        assert c_def.pass3_beam_size == 3
        assert c_def.pass3_window_s == 45
        assert abs(c_def.pass3_min_token_retention - 0.78) < 1e-6

        p_clamp = Path(td_cfg) / "p3_clamp.json"
        p_clamp.write_text(
            json.dumps({
                "pass3_refiner_enabled": "yes",
                "pass3_acoustic_redecode_enabled": "yes",
                "pass3_beam_size": 9,
                "pass3_window_s": 120,
                "pass3_min_token_retention": 0.25,
            }),
            encoding="utf-8",
        )
        c_clamp = gui_config.load_config(p_clamp)
        assert c_clamp.pass3_acoustic_redecode_enabled is False
        assert c_clamp.pass3_beam_size == 4
        assert c_clamp.pass3_refiner_enabled is False
        assert c_clamp.pass3_window_s == 60
        assert abs(c_clamp.pass3_min_token_retention - 0.60) < 1e-6

        p_bad = Path(td_cfg) / "p3_bad.json"
        p_bad.write_text(
            json.dumps({
                "pass3_refiner_enabled": True,
                "pass3_window_s": True,
                "pass3_min_token_retention": True,
            }),
            encoding="utf-8",
        )
        c_bad = gui_config.load_config(p_bad)
        assert c_bad.pass3_refiner_enabled is True
        assert c_bad.pass3_window_s == 45
        assert abs(c_bad.pass3_min_token_retention - 0.78) < 1e-6

    sw_src = (REPO_ROOT / "src" / "rhythm_asr" / "ui" / "settings_window.py").read_text(encoding="utf-8")
    st_src = (REPO_ROOT / "web" / "src" / "components" / "SettingsTab.tsx").read_text(encoding="utf-8")
    ts_src = (REPO_ROOT / "web" / "src" / "types.ts").read_text(encoding="utf-8")
    dist_js = "\n".join(p.read_text(encoding="utf-8") for p in (REPO_ROOT / "web" / "dist" / "assets").glob("*.js"))
    for p3_key in ("pass3_refiner_enabled", "pass3_window_s", "pass3_min_token_retention"):
        assert p3_key in sw_src, f"settings_window.py missing {p3_key}"
        assert p3_key in st_src, f"SettingsTab.tsx missing {p3_key}"
        assert p3_key in ts_src, f"web/src/types.ts missing {p3_key}"
        assert p3_key in dist_js, f"Built web/dist/assets/*.js missing {p3_key}"

    # 3. Eligibility settle delay (>= 20 s), refiner gating, 5-min context & speaker boundary
    sample_entries = [
        text_format.TranscriptEntry("12:00:00", "Host", "Old context from six minutes ago about legacy systems.", polished=True, pass3_done=True, started_t=50.0, created_t=60.0),
        text_format.TranscriptEntry("12:04:00", "Host", "Earlier we talked about Kubernetes and NVIDIA Blackwell GPUs.", polished=True, pass3_done=True, started_t=390.0, created_t=400.0),
        text_format.TranscriptEntry("12:06:00", "Alice", "So when we looked at the quarterly.", polished=True, pass3_done=False, started_t=500.0, created_t=510.0),
        text_format.TranscriptEntry("12:06:12", "Alice", "Numbers from open ai they actually", polished=True, pass3_done=False, started_t=511.0, created_t=522.0),
        text_format.TranscriptEntry("12:06:24", "Alice", "actually beat consensus by 12 percent.", polished=True, pass3_done=False, started_t=523.0, created_t=534.0),
        text_format.TranscriptEntry("12:06:36", "Bob", "That matches what our analyst desk saw this morning.", polished=False, pass3_done=False, started_t=535.0, created_t=546.0),
    ]
    # Before 20 s settle delay after Alice's block (now=545 -> entry 4 is only 11 s old; wait: entries 2..3 are >=20s but Alice continues at entry 4!)
    blk_early, _ = pass3_refiner.select_pass3_candidate_block(
        sample_entries, now=545.0, window_s=45, settle_delay_s=20.0, refiner_enabled=True
    )
    assert blk_early is None, f"Expected wait while trailing same-speaker entry settles, got {blk_early}"
    # Single entry < 20 s old must not be selected
    blk_too_fresh, _ = pass3_refiner.select_pass3_candidate_block(
        [sample_entries[2]], now=529.0, window_s=45, settle_delay_s=20.0, refiner_enabled=True
    )
    assert blk_too_fresh is None, "Entry trailing now by 19 s (< 20 s) must not be selected"
    # Unpolished entry must wait when refiner_enabled=True, but is eligible when refiner_enabled=False
    blk_unpol_on, _ = pass3_refiner.select_pass3_candidate_block(
        [sample_entries[5]], now=570.0, window_s=45, settle_delay_s=20.0, refiner_enabled=True
    )
    assert blk_unpol_on is None, "Unpolished entry must wait when Pass 2 refiner is ON"
    blk_unpol_off, _ = pass3_refiner.select_pass3_candidate_block(
        [sample_entries[5]], now=570.0, window_s=45, settle_delay_s=20.0, refiner_enabled=False
    )
    assert blk_unpol_off is not None and blk_unpol_off.start_idx == 0 and blk_unpol_off.speaker == "Bob"

    # At now=556.0, Alice's entries [2..4] are >= 20 s old and bounded by Bob at [5]
    blk_alice, _ = pass3_refiner.select_pass3_candidate_block(
        sample_entries, now=556.0, window_s=45, settle_delay_s=20.0, refiner_enabled=True
    )
    assert blk_alice is not None
    assert blk_alice.start_idx == 2 and blk_alice.end_idx == 4 and blk_alice.speaker == "Alice"
    # 5-min context window excludes entry 0 (440 s prior) and includes entry 1 (100 s prior)
    assert len(blk_alice.context_lines) == 1 and "Blackwell" in blk_alice.context_lines[0]

    # 4. Fail-closed diff guard (passes_pass3_diff_guard)
    vocab_rules = text_format.parse_custom_vocab("open ai => OpenAI\nin video => NVIDIA")
    orig_seam = "So when we looked at the quarterly. Numbers from OpenAI they actually actually beat consensus by 12 percent."
    good_seam = "So when we looked at the quarterly numbers from OpenAI, they actually beat consensus by 12 percent."
    assert pass3_refiner.passes_pass3_diff_guard(orig_seam, good_seam, min_retention=0.78, rules=vocab_rules) is True
    # Summarization / omission (-35% words) -> rejected
    bad_summary = "We looked at quarterly numbers from OpenAI and they beat consensus."
    ok_sum, rsn_sum, _, _ = pass3_refiner.evaluate_pass3_diff_guard(orig_seam, bad_summary, min_retention=0.78, rules=vocab_rules)
    assert not ok_sum and rsn_sum == "word_delta_below_floor"
    # Invention / hallucinated expansion (+30% words) -> rejected
    bad_expand = good_seam + " Investors cheered wildly and bought billions of shares immediately afterward."
    ok_exp, rsn_exp, _, _ = pass3_refiner.evaluate_pass3_diff_guard(orig_seam, bad_expand, min_retention=0.78, rules=vocab_rules)
    assert not ok_exp and rsn_exp == "word_delta_above_ceil"
    # Same-length hallucinated substitution -> rejected by token retention
    bad_subst = "So when we cooked the spicy tacos from OpenAI, penguins swam quickly across Antarctica at 12 noon."
    ok_sub, rsn_sub, _, _ = pass3_refiner.evaluate_pass3_diff_guard(orig_seam, bad_subst, min_retention=0.78, rules=vocab_rules)
    assert not ok_sub and rsn_sub == "token_retention_below_floor"
    # Injected speaker label (upper or lower) / timestamp / meta-commentary / em dash / dropped canonical vocab -> all rejected
    assert pass3_refiner.passes_pass3_diff_guard(orig_seam, f"Alice: {good_seam}", rules=vocab_rules) is False
    assert pass3_refiner.passes_pass3_diff_guard(orig_seam, f"speaker 1: {good_seam}", rules=vocab_rules) is False
    assert pass3_refiner.passes_pass3_diff_guard(orig_seam, f"[12:06:00] {good_seam}", rules=vocab_rules) is False
    assert pass3_refiner.passes_pass3_diff_guard(orig_seam, f"Here is the corrected transcript: {good_seam}", rules=vocab_rules) is False
    assert pass3_refiner.passes_pass3_diff_guard(orig_seam, good_seam.replace(",", "\u2014"), rules=vocab_rules) is False
    ok_vdrop, rsn_vdrop, _, _ = pass3_refiner.evaluate_pass3_diff_guard(
        orig_seam, good_seam.replace("OpenAI", "Anthropic"), rules=vocab_rules
    )
    assert not ok_vdrop and rsn_vdrop == "canonical_vocab_dropped"
    # Short canonical acronym must be checked at word boundaries (e.g. 'AI' cannot match inside 'WAIT')
    ai_rules = text_format.parse_custom_vocab("a i => AI")
    ok_ai_sub, rsn_ai_sub, _, _ = pass3_refiner.evaluate_pass3_diff_guard(
        "We discussed AI models and quarterly infrastructure scaling across cloud clusters today.",
        "We discussed WAIT models and quarterly infrastructure scaling across cloud clusters today.",
        rules=ai_rules,
    )
    assert not ok_ai_sub and rsn_ai_sub == "canonical_vocab_dropped"
    # Canonical .vocab lock restores casing drift deterministically
    ok_vlock, _rsn_vl, locked_out, _ = pass3_refiner.evaluate_pass3_diff_guard(
        orig_seam, good_seam.replace("OpenAI", "openai"), rules=vocab_rules
    )
    assert ok_vlock and "OpenAI" in locked_out
    # Non-Latin Unicode (Hebrew) punctuation polish passes cleanly
    he_orig = "\u05e9\u05dc\u05d5\u05dd \u05dc\u05db\u05d5\u05dc\u05dd \u05d4\u05d9\u05d5\u05dd. \u05d0\u05e0\u05d7\u05e0\u05d5 \u05de\u05d3\u05d1\u05e8\u05d9\u05dd \u05e2\u05dc \u05d4\u05e9\u05d5\u05e7 \u05d4\u05d7\u05d3\u05e9."
    he_good = "\u05e9\u05dc\u05d5\u05dd \u05dc\u05db\u05d5\u05dc\u05dd, \u05d4\u05d9\u05d5\u05dd \u05d0\u05e0\u05d7\u05e0\u05d5 \u05de\u05d3\u05d1\u05e8\u05d9\u05dd \u05e2\u05dc \u05d4\u05e9\u05d5\u05e7 \u05d4\u05d7\u05d3\u05e9."
    assert pass3_refiner.passes_pass3_diff_guard(he_orig, he_good, min_retention=0.78) is True

    # 5. TranscriptLogger.apply_pass3_block: speaker lock, idempotency, dual-doc sync, update vs remap
    with tempfile.TemporaryDirectory() as td_p3:
        cfg_p3 = gui_config.OverlayConfig(
            pass3_refiner_enabled=True,
            pass3_window_s=45,
            pass3_min_token_retention=0.78,
            dual_subtitles_enabled=True,
            target_language="es",
            dual_log_translations=True,
            custom_vocab="open ai => OpenAI",
            transcript_autosave=True,
            transcript_dir=td_p3,
        )
        tx = text_format.TranscriptLogger(Path(td_p3))
        tx._records.extend([
            text_format.TranscriptEntry("12:06:00", "Alice", "So when we looked at the quarterly.", polished=True, started_t=500.0, created_t=510.0),
            text_format.TranscriptEntry("12:06:12", "Alice", "Numbers from OpenAI they actually", polished=True, started_t=511.0, created_t=522.0),
            text_format.TranscriptEntry("12:06:24", "Alice", "actually beat consensus by 12 percent.", polished=True, started_t=523.0, created_t=534.0, group_translation="Traduccion vieja", group_translation_lang="ES", group_translation_start=0),
            text_format.TranscriptEntry("12:06:36", "Bob", "That matches our forecast from last week.", polished=True, started_t=535.0, created_t=546.0, group_translation="Eso coincide con nuestro pronostico.", group_translation_lang="ES", group_translation_start=3),
        ])
        tx._invalidate_grouped_cache()
        sess_file = Path(td_p3) / "session.txt"
        tx.save_to_file(sess_file, cfg_p3, bind_session=True, include_pending=False)

        # Cross-speaker range must fail closed without touching text or pass3_done
        res_xsp = tx.apply_pass3_block(2, 3, "merged across speakers", cfg_p3)
        assert not res_xsp.applied and res_xsp.rejected_reason == "cross_speaker_boundary"
        assert not tx._records[2].pass3_done and not tx._records[3].pass3_done

        # Diff-guard failure preserves Pass 2 untouched AND marks pass3_done=True (never loops)
        res_rej = tx.apply_pass3_block(3, 3, "Short summary.", cfg_p3, expected_speaker="Bob")
        assert not res_rej.applied and not res_rej.changed and res_rej.rejected_reason == "word_delta_below_floor"
        assert tx._records[3].text == "That matches our forecast from last week."
        assert tx._records[3].pass3_done is True

        # Valid 3-entry seam polish updates atomically, clears stale group_translation, syncs dual-doc files
        res_ok = tx.apply_pass3_block(0, 2, good_seam, cfg_p3, expected_speaker="Alice")
        assert res_ok.applied and res_ok.changed
        assert res_ok.ws_action == "update", f"Expected 'update' inside 8-row tail, got {res_ok.ws_action!r}"
        assert res_ok.affected_group_tails == (2,)
        assert all(tx._records[i].pass3_done for i in (0, 1, 2))
        assert all(tx._records[i].speaker == "Alice" for i in (0, 1, 2))
        assert tx._records[2].group_translation == "", "Stale pre-Pass-3 group_translation must be cleared"
        assert tx._records[3].group_translation == "Eso coincide con nuestro pronostico.", "Unrelated Bob translation must stay intact"
        assert tx.entries == text_format.TranscriptLogger._group_records(tx._records)
        assert "quarterly numbers from OpenAI, they actually beat consensus by 12 percent." in tx.entries[0]

        # Re-attach 1 fresh grouped translation and verify atomic dual-doc disk sync
        tx.set_group_translation(2, "Asi que cuando miramos los numeros trimestrales de OpenAI, superaron el consenso en un 12 por ciento.", "es", cfg_p3)
        tx.flush_disk_sync()
        es_file = text_format.TranscriptLogger.derive_translation_path(sess_file, "es")
        assert sess_file.is_file() and es_file.is_file()
        master_txt = sess_file.read_text(encoding="utf-8")
        tr_txt = es_file.read_text(encoding="utf-8")
        assert "quarterly numbers from OpenAI" in master_txt and "[ES:" not in master_txt
        assert "superaron el consenso" in tr_txt
        tx.close()

        # Verify ws_action == 'remap' when editing a block > 8 grouped rows behind the tail
        tx_deep = text_format.TranscriptLogger(Path(td_p3))
        for k in range(12):
            sp_name = f"Speaker {(k % 2) + 1}"
            tx_deep._records.append(
                text_format.TranscriptEntry(
                    f"12:{k:02d}:00",
                    sp_name,
                    f"Sentence number {k} discussing open ai quarterly results and revenue targets.",
                    polished=True,
                    started_t=float(k * 20),
                    created_t=float(k * 20 + 10),
                )
            )
        tx_deep._invalidate_grouped_cache()
        res_deep = tx_deep.apply_pass3_block(
            0,
            0,
            "Sentence number 0 discussing OpenAI quarterly results, and revenue targets.",
            cfg_p3,
            expected_speaker="Speaker 1",
        )
        assert res_deep.applied and res_deep.changed
        assert res_deep.ws_action == "remap", f"Expected 'remap' outside 8-row tail, got {res_deep.ws_action!r}"
        tx_deep.close()

    # 6. Pass3Refiner zero-thread OFF invariant, temperature=0.0, idempotency & epoch isolation
    with tempfile.TemporaryDirectory() as td_w:
        tx_w = text_format.TranscriptLogger(Path(td_w))
        cfg_off = gui_config.OverlayConfig(pass3_refiner_enabled=False)
        p3_off = pass3_refiner.Pass3Refiner(
            transcript=tx_w,
            get_config=lambda: cfg_off,
            enabled=False,
        )
        assert p3_off.start() is False and p3_off.is_running is False
        assert not any(th.name == "rhythm-pass3-refiner" for th in threading.enumerate())

        # Verify copyedit_pass3_block_llm enforces temperature=0.0 and cleans tags/em dashes
        captured_kwargs: dict = {}
        def _fake_chat(**kwargs):
            captured_kwargs.update(kwargs)
            return "<block>So when we looked at the quarterly numbers from OpenAI \u2014 they beat consensus.</block>"

        with unittest.mock.patch.object(pass3_refiner, "_stream_chat_request", side_effect=_fake_chat):
            out_llm = pass3_refiner.copyedit_pass3_block_llm(
                orig_seam,
                speaker="Alice",
                context_lines=("[12:04:00] Host: Earlier we discussed OpenAI.",),
                vocab_terms=("OpenAI",),
                model="qwen3.5:9b",
            )
        assert captured_kwargs.get("temperature") == 0.0
        assert captured_kwargs.get("fast_no_think") is True
        assert "\u2014" not in out_llm and "<block>" not in out_llm and "OpenAI" in out_llm

        # End-to-end headless process_once() + idempotency + pass3_job telemetry + analyze_telemetry
        cfg_on = gui_config.OverlayConfig(pass3_refiner_enabled=True, custom_vocab="open ai => OpenAI")
        tx_w._records.extend([
            text_format.TranscriptEntry("12:06:00", "Alice", "So when we looked at the quarterly.", polished=True, started_t=500.0, created_t=510.0),
            text_format.TranscriptEntry("12:06:12", "Alice", "Numbers from open ai they actually", polished=True, started_t=511.0, created_t=522.0),
            text_format.TranscriptEntry("12:06:24", "Alice", "actually beat consensus by 12 percent.", polished=True, started_t=523.0, created_t=534.0),
        ])
        tx_w._invalidate_grouped_cache()
        telem_events: list[tuple[str, dict]] = []
        p3_on = pass3_refiner.Pass3Refiner(
            transcript=tx_w,
            get_config=lambda: cfg_on,
            get_vocab_rules=lambda c: tx_w._get_vocab(c),
            llm_edit_fn=lambda blk, **_kw: good_seam,
            on_telemetry=lambda ev, fields_d: telem_events.append((ev, fields_d)),
            enabled=True,
        )
        r1 = p3_on.process_once(now=560.0)
        assert r1 is not None and r1.status == "ready"
        assert all(r.pass3_done for r in tx_w._records)
        assert "quarterly numbers from OpenAI, they actually beat consensus by 12 percent." in tx_w.entries[0]
        assert len(telem_events) == 1 and telem_events[0][0] == "pass3_job" and telem_events[0][1]["status"] == "applied"
        # Second process_once() must return None (idempotent, never loops)
        assert p3_on.process_once(now=570.0) is None
        # bump_epoch() cancels isolated _pass3_cancel_evt cleanly
        old_ce = p3_on._pass3_cancel_evt
        ep2 = p3_on.bump_epoch()
        assert ep2 == 1 and old_ce.is_set() and not p3_on._pass3_cancel_evt.is_set()
        tx_w.close()

        # Verify analyze_telemetry parses pass3_job into scorecard
        jf = Path(td_w) / "telemetry-pass3.jsonl"
        p3_jsonl = [
            {"ts": "2026-12-26T00:00:00Z", "t_s": 0.0, "ev": "session_start", "pass3_refiner_enabled": True},
            {"ts": "2026-12-26T00:01:00Z", "t_s": 60.0, "ev": "pass3_job", "status": "applied", "changed": True, "infer_ms": 620.0, "token_retention": 0.94, "ws_action": "update"},
            {"ts": "2026-12-26T00:02:00Z", "t_s": 120.0, "ev": "pass3_job", "status": "rejected", "reason": "word_delta_below_floor", "changed": False, "infer_ms": 580.0, "token_retention": 0.62, "ws_action": ""},
        ]
        jf.write_text("\n".join(json.dumps(x) for x in p3_jsonl) + "\n", encoding="utf-8")
        rep = analyze_telemetry.analyze_jsonl(jf)
        assert rep["pass3"]["total"] == 2 and rep["pass3"]["applied"] == 1 and rep["pass3"]["rejected"] == 1
        assert rep["pass3"]["reject_reasons"].get("word_delta_below_floor") == 1
        card_txt = analyze_telemetry.format_scorecard(rep)
        assert "PASS 3 CONTEXT COPY-EDITOR" in card_txt and "word_delta_below_floor" in card_txt

        # Verify TranscriptRefiner.submit_text_translation(..., force=True) overrides lowercase dedupe
        import refiner as _ref_mod
        tr_calls: list[str] = []
        ref_stub = _ref_mod.TranscriptRefiner(
            dual_subtitles_enabled=True,
            target_language="es",
            dual_translator="local_llm",
            llm_translate_fn=lambda txt, *_a, **_kw: (tr_calls.append(txt), "hola")[1],
        )
        try:
            assert ref_stub.submit_text_translation(2, "apple quarterly update") is True
            assert ref_stub.submit_text_translation(2, "Apple quarterly update") is False
            assert ref_stub.submit_text_translation(2, "Apple quarterly update", force=True) is True
        finally:
            ref_stub.unload()

        # 7. Hardening regressions: jitter seam, NaN safety, mid-block injection, empty rec.text,
        #    group split/merge translation sync, ws_action_for_entry, pass2_settled & release_dispatched
        r_jit = replay_clip.RollingAudioSlotRing(enabled=True, max_slots=5, slot_seconds=1)
        s1 = np.full(sr, 0.10, dtype=np.float32) if np is not None else [0.10] * sr
        s2 = np.full(sr, 0.20, dtype=np.float32) if np is not None else [0.20] * sr
        r_jit.push(s1, mono_t=101.000)
        r_jit.push(s2, mono_t=101.995)  # 5 ms early WASAPI jitter across slot boundary
        ext_jit = r_jit.extract_range(100.5, 101.5)
        assert len(ext_jit) == sr, f"Expected exact {sr} samples across jittered rollover, got {len(ext_jit)}"
        # Non-finite samples sanitize cleanly with zero warnings/exceptions
        if np is not None:
            import warnings as _warn_mod
            with _warn_mod.catch_warnings(record=True) as w_rec:
                _warn_mod.simplefilter("always")
                r_jit.push(np.array([0.0, np.nan, np.inf, -np.inf], dtype=np.float32), mono_t=102.01)
                assert not w_rec, f"Unexpected warning on non-finite audio push: {[str(w.message) for w in w_rec]}"
        else:
            r_jit.push([0.0, float("nan"), float("inf"), -float("inf")], mono_t=102.01)

        # Mid-block speaker & timestamp injection caught even after sanitize_pass3_output collapses newlines
        san_sp = pass3_refiner.sanitize_pass3_output(
            "So when we looked at the quarterly numbers from OpenAI.\nBob: They actually beat consensus by 12 percent.",
            orig_text=orig_seam,
            speaker="Alice",
        )
        ok_msp, rsn_msp, _, _ = text_format.evaluate_pass3_diff_guard(orig_seam, san_sp, speaker="Alice")
        assert not ok_msp and rsn_msp == "speaker_label_injected", f"Mid-block Bob: bypassed guard: {ok_msp} {rsn_msp}"
        san_ts = pass3_refiner.sanitize_pass3_output(
            "So when we looked at the quarterly numbers from OpenAI.\n[12:06:12] They actually beat consensus by 12 percent.",
            orig_text=orig_seam,
            speaker="Alice",
        )
        ok_mts, rsn_mts, _, _ = text_format.evaluate_pass3_diff_guard(orig_seam, san_ts, speaker="Alice")
        assert not ok_mts and rsn_mts == "timestamp_injected", f"Mid-block [ts] bypassed guard: {ok_mts} {rsn_mts}"
        ok_usp, rsn_usp, _, _ = text_format.evaluate_pass3_diff_guard(
            orig_seam, f"Jos\u00e9: {good_seam}", speaker="Jos\u00e9"
        )
        assert not ok_usp and rsn_usp == "speaker_label_injected"
        # Legitimate spoken colon + hyphen normalization stay allowed
        assert pass3_refiner.passes_pass3_diff_guard(
            "Note we built a real time pipeline for quarterly results and beat consensus.",
            "Note: we built a real-time pipeline for quarterly results, and beat consensus.",
            speaker="Alice",
        ) is True

        # Long Hebrew block scales num_predict > 512 and num_ctx >= 8192
        he_long = " ".join(["\u05e9\u05dc\u05d5\u05dd\u05dc\u05db\u05d5\u05dc\u05dd"] * 150)
        cap_he: dict = {}
        with unittest.mock.patch.object(
            pass3_refiner,
            "_stream_chat_request",
            side_effect=lambda **kw: (cap_he.update(kw), he_long)[1],
        ):
            pass3_refiner.copyedit_pass3_block_llm(he_long, speaker="Alice", model="qwen3.5:9b")
        assert int(cap_he.get("num_ctx", 0)) >= 8192 and int(cap_he.get("num_predict", 0)) > 512

        # Empty rec.text after distribution produces 0 ghost blank lines and exact cache == _group_records parity
        tx_emp = text_format.TranscriptLogger(Path(td_w))
        cfg_e = gui_config.OverlayConfig(pass3_refiner_enabled=True, dual_subtitles_enabled=True, target_language="es", dual_log_translations=True)
        w66 = " ".join([f"word{i}" for i in range(66)]) + "."
        tx_emp._records.extend([
            text_format.TranscriptEntry("12:00:00", "Alice", w66, polished=True, started_t=10.0, created_t=30.0),
            text_format.TranscriptEntry("12:00:31", "Alice", "Um", polished=True, started_t=31.0, created_t=32.0),
        ])
        tx_emp._invalidate_grouped_cache()
        res_emp = tx_emp.apply_pass3_block(0, 1, w66.replace("word0", "Word0"), cfg_e, expected_speaker="Alice")
        assert res_emp.applied and res_emp.changed
        assert len(tx_emp.entries) == 1 and tx_emp.entries == text_format.TranscriptLogger._group_records(tx_emp._records)
        tx_emp.close()

        # Group split returns BOTH tails in affected_group_tails; group merge clears stale sibling group_translation
        tx_sp = text_format.TranscriptLogger(Path(td_w))
        w60 = " ".join([f"alpha{i}" for i in range(60)])
        w15 = "Beta " + " ".join([f"beta{i}" for i in range(14)]) + "."
        tx_sp._records.extend([
            text_format.TranscriptEntry("12:00:00", "Alice", w60, polished=True, started_t=10.0, created_t=25.0),
            text_format.TranscriptEntry("12:00:26", "Alice", w15, polished=True, started_t=26.0, created_t=35.0, group_translation="Vieja", group_translation_lang="ES", group_translation_start=0),
        ])
        tx_sp._invalidate_grouped_cache()
        res_sp = tx_sp.apply_pass3_block(0, 0, w60 + ".", cfg_e, expected_speaker="Alice")
        assert res_sp.applied and res_sp.changed and len(tx_sp.entries) == 2
        assert tx_sp._records[1].group_translation == ""
        assert res_sp.affected_group_tails == (0, 1), f"Split must re-translate both groups, got {res_sp.affected_group_tails}"
        tx_sp.close()

        tx_mg = text_format.TranscriptLogger(Path(td_w))
        tx_mg._records.extend([
            text_format.TranscriptEntry("12:00:00", "Alice", w60 + ".", polished=True, started_t=10.0, created_t=25.0, group_translation="Tr0", group_translation_lang="ES", group_translation_start=0),
            text_format.TranscriptEntry("12:00:26", "Alice", w15, polished=True, started_t=26.0, created_t=35.0, group_translation="Tr1", group_translation_lang="ES", group_translation_start=1),
        ])
        tx_mg._invalidate_grouped_cache()
        res_mg = tx_mg.apply_pass3_block(0, 0, w60 + ",", cfg_e, expected_speaker="Alice")
        assert res_mg.applied and res_mg.changed and len(tx_mg.entries) == 1
        assert tx_mg._records[1].group_translation == "", "Merge must clear stale partial sibling translation"
        assert res_mg.affected_group_tails == (1,)
        tx_mg.close()

        # ws_action_for_entry returns 'remap' outside 8-row tail and 'update' inside tail
        tx_tail = text_format.TranscriptLogger(Path(td_w))
        for k in range(12):
            tx_tail._records.append(
                text_format.TranscriptEntry(f"12:{k:02d}:00", f"Speaker {(k % 2) + 1}", f"Turn number {k} with enough text.", polished=True, started_t=float(k * 10), created_t=float(k * 10 + 5))
            )
        tx_tail._invalidate_grouped_cache()
        assert tx_tail.ws_action_for_entry(0, tail_size=8) == "remap"
        assert tx_tail.ws_action_for_entry(11, tail_size=8) == "update"
        tx_tail.close()

        # pass2_settled, is_refiner_active, live cfg retention & release_dispatched after concurrent speaker change
        tx_conc = text_format.TranscriptLogger(Path(td_w))
        cfg_c = gui_config.OverlayConfig(
            pass3_refiner_enabled=True,
            refiner_enabled=True,
            pass3_min_token_retention=0.85,
            custom_vocab="open ai => OpenAI",
        )
        tx_conc._records.append(
            text_format.TranscriptEntry("12:00:00", "Speaker 1", "We reviewed the quarterly numbers from open ai today.", polished=False, started_t=10.0, created_t=15.0)
        )
        tx_conc._invalidate_grouped_cache()
        # Unpolished & unsettled with active Pass 2 -> must wait until mark_pass2_settled
        p3_wait = pass3_refiner.Pass3Refiner(
            transcript=tx_conc,
            get_config=lambda: cfg_c,
            get_vocab_rules=lambda c: tx_conc._get_vocab(c),
            is_refiner_active=lambda: True,
            llm_edit_fn=lambda blk, **_kw: "We reviewed the quarterly numbers from OpenAI today.",
            enabled=True,
        )
        assert p3_wait.process_once(now=60.0) is None, "Unsettled Pass 2 entry must wait when Pass 2 is active"
        # When Pass 2 is unavailable (is_refiner_active=False), entry is eligible immediately
        p3_unavail = pass3_refiner.Pass3Refiner(
            transcript=tx_conc,
            get_config=lambda: cfg_c,
            get_vocab_rules=lambda c: tx_conc._get_vocab(c),
            is_refiner_active=lambda: False,
            llm_edit_fn=lambda blk, **_kw: "We reviewed the quarterly figures from OpenAI today.",
            on_block_ready=lambda _j: None,
            enabled=True,
        )
        # 7/8 = 0.875? Actually 'numbers'->'figures' is 7/8=0.875; test 2-word drift (6/8=0.75 < 0.85) honors live cfg_c.pass3_min_token_retention=0.85
        p3_unavail.llm_edit_fn = lambda blk, **_kw: "We inspected the quarterly figures from OpenAI today."
        j_strict = p3_unavail.process_once(now=60.0)
        assert j_strict is not None and j_strict.status == "rejected", f"Expected live cfg 0.85 floor rejection, got {j_strict}"

        # Now mark_pass2_settled unlocks entry even when Pass 2 IS active
        assert tx_conc.mark_pass2_settled(0) is True
        dispatched_jobs: list = []
        p3_conc = pass3_refiner.Pass3Refiner(
            transcript=tx_conc,
            get_config=lambda: cfg_c,
            get_vocab_rules=lambda c: tx_conc._get_vocab(c),
            is_refiner_active=lambda: True,
            llm_edit_fn=lambda blk, **_kw: "We reviewed the quarterly numbers from OpenAI today.",
            on_block_ready=lambda j: dispatched_jobs.append(j),
            enabled=True,
        )
        j1 = p3_conc.process_once(now=60.0)
        assert j1 is not None and j1.status == "ready"
        # Simulate concurrent rename -> apply_pass3_block fails closed, release_dispatched enables clean re-evaluation
        tx_conc.remap_speaker("Speaker 1", "Alice", cfg_c)
        res_c1 = tx_conc.apply_pass3_block(j1.start_idx, j1.end_idx, j1.candidate_text, cfg_c, expected_speaker=j1.speaker, expected_texts=j1.orig_texts)
        assert not res_c1.applied and res_c1.rejected_reason == "speaker_changed_concurrently"
        p3_conc.release_dispatched(j1.start_idx, j1.end_idx, j1.epoch)
        j2 = p3_conc.process_once(now=65.0)
        assert j2 is not None and j2.speaker == "Alice"
        res_c2 = tx_conc.apply_pass3_block(j2.start_idx, j2.end_idx, j2.candidate_text, cfg_c, expected_speaker=j2.speaker, expected_texts=j2.orig_texts)
        assert res_c2.applied and res_c2.changed
        tx_conc.close()

        # 8. canary_ast translation preservation (text_format + pass3_refiner + overlay_app._on_pass3_block_ready)
        #    and VirtualLog scroll-anchor integration checks
        import types as _types

        # 8a. TranscriptRefiner.submit_text_translation returns False in audio-only canary_ast mode
        ref_canary = _ref_mod.TranscriptRefiner(
            dual_subtitles_enabled=True,
            target_language="es",
            dual_translator="canary_ast",
            llm_translate_fn=lambda *_a, **_kw: "should_not_run",
        )
        try:
            assert ref_canary.submit_text_translation(0, "quarterly update", force=True) is False
        finally:
            ref_canary.unload()

        # 8b. apply_pass3_block(..., clear_translations=False) preserves per-entry & group translations
        #     and folds translations cleanly when leading/trailing segments empty out
        cfg_can = gui_config.OverlayConfig(
            pass3_refiner_enabled=True,
            dual_subtitles_enabled=True,
            target_language="es",
            dual_translator="canary_ast",
            dual_log_translations=True,
            custom_vocab="open ai => OpenAI",
        )
        tx_can = text_format.TranscriptLogger(Path(td_w))
        tx_can._records.extend([
            text_format.TranscriptEntry(
                "12:10:00",
                "Alice",
                "We reviewed the quarterly numbers from open ai today.",
                polished=True,
                started_t=100.0,
                created_t=105.0,
                translation="Revisamos las cifras trimestrales de OpenAI hoy.",
                translation_lang="ES",
                group_translation="Revisamos las cifras trimestrales de OpenAI hoy.",
                group_translation_lang="ES",
                group_translation_start=0,
            ),
        ])
        tx_can._invalidate_grouped_cache()
        res_can_keep = tx_can.apply_pass3_block(
            0,
            0,
            "We reviewed the quarterly numbers from OpenAI today.",
            cfg_can,
            expected_speaker="Alice",
            clear_translations=False,
        )
        assert res_can_keep.applied and res_can_keep.changed
        assert tx_can._records[0].group_translation == "Revisamos las cifras trimestrales de OpenAI hoy."
        assert tx_can._records[0].translation == "Revisamos las cifras trimestrales de OpenAI hoy."
        assert "[ES: Revisamos las cifras trimestrales de OpenAI hoy.]" in tx_can.entries[0]
        assert tx_can.entries == text_format.TranscriptLogger._group_records(tx_can._records)
        tx_can.close()

        # Trailing emptied filler folds group_translation onto surviving record; leading emptied filler advances group_translation_start
        tx_fold = text_format.TranscriptLogger(Path(td_w))
        tx_fold._records.extend([
            text_format.TranscriptEntry(
                "12:11:00",
                "Alice",
                w66,
                polished=True,
                started_t=200.0,
                created_t=220.0,
                translation="Tr0",
                translation_lang="ES",
            ),
            text_format.TranscriptEntry(
                "12:11:21",
                "Alice",
                "Um",
                polished=True,
                started_t=221.0,
                created_t=222.0,
                group_translation="TrGroup01",
                group_translation_lang="ES",
                group_translation_start=0,
            ),
        ])
        tx_fold._invalidate_grouped_cache()
        res_fold_trail = tx_fold.apply_pass3_block(
            0, 1, w66.replace("word0", "Word0"), cfg_can, expected_speaker="Alice", clear_translations=False
        )
        assert res_fold_trail.applied and res_fold_trail.changed
        assert len(tx_fold.entries) == 1
        assert "[ES: TrGroup01]" in tx_fold.entries[0]
        assert tx_fold.entries == text_format.TranscriptLogger._group_records(tx_fold._records)
        tx_fold.close()

        tx_lead = text_format.TranscriptLogger(Path(td_w))
        tx_lead._records.extend([
            text_format.TranscriptEntry(
                "12:12:00",
                "Alice",
                "Um",
                polished=True,
                started_t=300.0,
                created_t=301.0,
            ),
            text_format.TranscriptEntry(
                "12:12:02",
                "Alice",
                "We reviewed the quarterly numbers from open ai today.",
                polished=True,
                started_t=302.0,
                created_t=308.0,
                group_translation="Revisamos las cifras de OpenAI hoy.",
                group_translation_lang="ES",
                group_translation_start=0,
            ),
        ])
        tx_lead._invalidate_grouped_cache()
        res_fold_lead = tx_lead.apply_pass3_block(
            0, 1, "We reviewed the quarterly numbers from OpenAI today.", cfg_can, expected_speaker="Alice", clear_translations=False
        )
        assert res_fold_lead.applied and res_fold_lead.changed
        assert len(tx_lead.entries) == 1 and tx_lead._records[1].group_translation_start == 1
        assert "[ES: Revisamos las cifras de OpenAI hoy.]" in tx_lead.entries[0]
        assert tx_lead.entries == text_format.TranscriptLogger._group_records(tx_lead._records)
        tx_lead.close()

        # Leading emptied fillers preserve chronological translation order & never overwrite fuller group_translation
        tx_chr = text_format.TranscriptLogger(Path(td_w))
        long_body = "We reviewed all fourteen quarterly revenue metrics across every regional engineering division today."
        tx_chr._records.extend([
            text_format.TranscriptEntry("12:12:10", "Alice", "Uh", polished=True, started_t=310.0, created_t=311.0, translation="Eh", translation_lang="ES"),
            text_format.TranscriptEntry("12:12:12", "Alice", "Um", polished=True, started_t=312.0, created_t=313.0, translation="Mm", translation_lang="ES"),
            text_format.TranscriptEntry("12:12:14", "Alice", long_body, polished=True, started_t=314.0, created_t=318.0, translation="Revisamos todas las metricas hoy.", translation_lang="ES"),
        ])
        tx_chr._invalidate_grouped_cache()
        res_chr = tx_chr.apply_pass3_block(0, 2, long_body.replace(".", "!"), cfg_can, expected_speaker="Alice", clear_translations=False)
        assert res_chr.applied and res_chr.changed
        assert tx_chr._records[2].translation == "Eh Mm Revisamos todas las metricas hoy.", tx_chr._records[2].translation
        assert tx_chr.entries == text_format.TranscriptLogger._group_records(tx_chr._records)
        tx_chr.close()

        tx_no_clobber = text_format.TranscriptLogger(Path(td_w))
        tx_no_clobber._records.extend([
            text_format.TranscriptEntry("12:12:20", "Alice", "Uh", polished=True, started_t=320.0, created_t=321.0, group_translation="PARTIAL_OLD", group_translation_lang="ES", group_translation_start=0),
            text_format.TranscriptEntry("12:12:22", "Alice", "We shipped the quarterly release today.", polished=True, started_t=322.0, created_t=325.0, group_translation="FULL_GROUP_TR", group_translation_lang="ES", group_translation_start=0),
        ])
        tx_no_clobber._invalidate_grouped_cache()
        res_nc = tx_no_clobber.apply_pass3_block(0, 1, "We shipped the quarterly release today!", cfg_can, expected_speaker="Alice", clear_translations=False)
        assert res_nc.applied and res_nc.changed
        assert tx_no_clobber._records[1].group_translation == "FULL_GROUP_TR"
        assert tx_no_clobber._records[1].group_translation_start == 1
        assert "[ES: FULL_GROUP_TR]" in tx_no_clobber.entries[0]
        tx_no_clobber.close()

        # Middle emptied record preserves subsequent sub-group group_translation in BOTH grouped log and dual-docs
        tx_mid = text_format.TranscriptLogger(Path(td_w))
        tx_mid._records.extend([
            text_format.TranscriptEntry("12:12:30", "Alice", "First sentence about quarterly numbers.", polished=True, started_t=330.0, created_t=332.0, group_translation="Primera oracion.", group_translation_lang="ES", group_translation_start=0),
            text_format.TranscriptEntry("12:12:33", "Alice", "Um", polished=True, started_t=333.0, created_t=334.0),
            text_format.TranscriptEntry("12:12:35", "Alice", "Second sentence about revenue growth.", polished=True, started_t=335.0, created_t=338.0, group_translation="Segunda oracion.", group_translation_lang="ES", group_translation_start=2),
        ])
        tx_mid._invalidate_grouped_cache()
        res_mid = tx_mid.apply_pass3_block(
            0,
            2,
            "First sentence about quarterly numbers. Second sentence about revenue growth!",
            cfg_can,
            expected_speaker="Alice",
            clear_translations=False,
        )
        assert res_mid.applied and res_mid.changed
        assert "[ES: Primera oracion. Segunda oracion.]" in tx_mid.entries[0], tx_mid.entries
        assert tx_mid.entries == text_format.TranscriptLogger._group_records(tx_mid._records)
        _orig_mid, tr_mid = text_format.TranscriptLogger._group_records_dual_docs(tx_mid._records)
        assert "Primera oracion. Segunda oracion." in tr_mid[0], tr_mid
        tx_mid.close()

        # Cross-group emptied filler never leaks group_translation onto an unrelated paragraph
        tx_xg = text_format.TranscriptLogger(Path(td_w))
        tx_xg._records.extend([
            text_format.TranscriptEntry("12:12:40", "Alice", "Um", polished=True, started_t=340.0, created_t=341.0, group_translation="TrG1_UM", group_translation_lang="ES", group_translation_start=0),
            text_format.TranscriptEntry("12:13:00", "Alice", "We shipped the quarterly release today.", polished=True, started_t=360.0, created_t=365.0, translation="TrG2_REAL", translation_lang="ES"),
        ])
        tx_xg._invalidate_grouped_cache()
        res_xg = tx_xg.apply_pass3_block(0, 1, "We shipped the quarterly release today!", cfg_can, expected_speaker="Alice", clear_translations=False)
        assert res_xg.applied and res_xg.changed
        assert tx_xg._records[1].group_translation == ""
        assert tx_xg._records[1].translation == "TrG2_REAL"
        assert "[ES: TrG2_REAL]" in tx_xg.entries[0]
        tx_xg.close()

        # 8c. Headless Pass3Refiner respects dual_translator == "canary_ast" (preserves group_translation)
        tx_hl_can = text_format.TranscriptLogger(Path(td_w))
        tx_hl_can._records.append(
            text_format.TranscriptEntry(
                "12:13:00",
                "Alice",
                "We reviewed the quarterly numbers from open ai today.",
                polished=True,
                started_t=400.0,
                created_t=405.0,
                group_translation="Revisamos las cifras hoy.",
                group_translation_lang="ES",
                group_translation_start=0,
            )
        )
        tx_hl_can._invalidate_grouped_cache()
        p3_hl_can = pass3_refiner.Pass3Refiner(
            transcript=tx_hl_can,
            get_config=lambda: cfg_can,
            get_vocab_rules=lambda c: tx_hl_can._get_vocab(c),
            llm_edit_fn=lambda blk, **_kw: "We reviewed the quarterly numbers from OpenAI today.",
            enabled=True,
        )
        r_hl_can = p3_hl_can.process_once(now=450.0)
        assert r_hl_can is not None and r_hl_can.status == "ready"
        assert "[ES: Revisamos las cifras hoy.]" in tx_hl_can.entries[0]
        tx_hl_can.close()

        # 8d. Execute real overlay_app.AppController._on_pass3_block_ready via AST (zero Qt import)
        #     comparing canary_ast (preserve translation, 0 LLM submits) vs local_llm (clear + re-submit)
        ov_tree_p3 = ast.parse((REPO_ROOT / "src" / "rhythm_asr" / "app" / "controller.py").read_text(encoding="utf-8"))
        on_p3_fn_node = None
        for node_p3 in ast.walk(ov_tree_p3):
            if isinstance(node_p3, ast.FunctionDef) and node_p3.name == "_on_pass3_block_ready":
                on_p3_fn_node = node_p3
                break
        assert on_p3_fn_node is not None, "overlay_app.py missing _on_pass3_block_ready"
        p3_ns: dict = {
            "Pass3JobResult": pass3_refiner.Pass3JobResult,
            "Pass3ApplyResult": pass3_refiner.Pass3ApplyResult,
        }
        exec(compile(ast.Module(body=[on_p3_fn_node], type_ignores=[]), "overlay_app.py", "exec"), p3_ns)
        on_p3_ready = p3_ns["_on_pass3_block_ready"]

        for mode_name, log_tr_flag, ref_has_llm, expect_cleared, expect_submits in (
            ("canary_ast", True, True, False, 0),
            ("local_llm", True, True, True, 1),
            ("auto", True, False, False, 0),
            ("local_llm", False, True, False, 1),
        ):
            tx_ov = text_format.TranscriptLogger(Path(td_w))
            cfg_ov = gui_config.OverlayConfig(
                pass3_refiner_enabled=True,
                dual_subtitles_enabled=True,
                target_language="es",
                dual_translator=mode_name,
                dual_log_translations=log_tr_flag,
                custom_vocab="open ai => OpenAI",
            )
            tx_ov._records.append(
                text_format.TranscriptEntry(
                    "12:14:00",
                    "Alice",
                    "We reviewed the quarterly numbers from open ai today.",
                    polished=True,
                    started_t=500.0,
                    created_t=505.0,
                    translation="Cifras trimestrales.",
                    translation_lang="ES",
                    group_translation="Revisamos las cifras trimestrales de OpenAI hoy.",
                    group_translation_lang="ES",
                    group_translation_start=0,
                )
            )
            tx_ov._invalidate_grouped_cache()
            p3_ov = pass3_refiner.Pass3Refiner(
                transcript=tx_ov,
                get_config=lambda c=cfg_ov: c,
                enabled=True,
            )
            pub_actions: list[str] = []
            tr_submits: list[int] = []
            stub_ctrl = _types.SimpleNamespace(
                cfg=cfg_ov,
                transcript=tx_ov,
                pass3_refiner=p3_ov,
                refiner=_types.SimpleNamespace(
                    llm_translate_fn=(lambda *_a, **_kw: "ok") if ref_has_llm else None
                ),
                settings_win=None,
                telemetry=_types.SimpleNamespace(enabled=False),
                worker=_types.SimpleNamespace(
                    pass3_audio_ring=_types.SimpleNamespace(slot_count=0, evicted_slots=0)
                ),
                _publish_transcript_event=lambda act: pub_actions.append(act),
                _submit_grouped_or_entry_translation=lambda idx, **_kw: tr_submits.append(idx),
                _check_keyword_watch_turn=lambda *_a, **_kw: None,
            )
            job_ov = pass3_refiner.Pass3JobResult(
                start_idx=0,
                end_idx=0,
                speaker="Alice",
                orig_texts=("We reviewed the quarterly numbers from open ai today.",),
                combined_orig="We reviewed the quarterly numbers from open ai today.",
                candidate_text="We reviewed the quarterly numbers from OpenAI today.",
                epoch=p3_ov.current_epoch(),
                status="ready",
            )
            on_p3_ready(stub_ctrl, job_ov)
            assert len(pub_actions) == 1, f"{mode_name}: expected transcript publish"
            assert len(tr_submits) == expect_submits, (
                f"{mode_name} (log={log_tr_flag}, llm={ref_has_llm}): expected {expect_submits} submits, got {tr_submits}"
            )
            if expect_cleared:
                assert tx_ov._records[0].group_translation == ""
                assert tx_ov._records[0].translation == ""
            else:
                assert tx_ov._records[0].group_translation == "Revisamos las cifras trimestrales de OpenAI hoy."
                assert tx_ov._records[0].translation == "Cifras trimestrales."
                assert "[ES: Revisamos las cifras trimestrales de OpenAI hoy.]" in tx_ov.entries[0]
            tx_ov.close()

        # 8e. Verify VirtualLog historical scroll-anchor module & wiring exist
        anchor_ts_path = REPO_ROOT / "web" / "src" / "lib" / "scrollAnchor.ts"
        assert anchor_ts_path.is_file(), "Missing web/src/lib/scrollAnchor.ts"
        anchor_ts_src = anchor_ts_path.read_text(encoding="utf-8")
        for req_anchor_tok in ("nextTimestamp", "tsOnlyFallbackPos", "resolveScrollAnchor"):
            assert req_anchor_tok in anchor_ts_src, f"scrollAnchor.ts missing {req_anchor_tok}"
        vlog_p3_src = (REPO_ROOT / "web" / "src" / "components" / "VirtualLog.tsx").read_text(encoding="utf-8")
        for req_tok in (
            "buildScrollAnchor",
            "resolveScrollAnchor",
            "pendingScrollAnchorRef",
            "captureVisibleScrollAnchor",
            "applyProgrammaticScrollTop",
            "programmaticScrollTopRef",
            "vp.clientTop",
            "scrollAnchor?: ScrollAnchor | null",
        ):
            assert req_tok in vlog_p3_src, f"VirtualLog.tsx missing scroll-anchor wiring: {req_tok}"


def test_perf_batch_issue29() -> None:
    import asyncio
    import random
    import tempfile
    import types as _types
    import analyze_telemetry
    import gui_config
    import pass3_refiner
    import replay_clip
    import text_format
    import web_bridge

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        cfg = gui_config.OverlayConfig(
            speaker_id_enabled=True,
            dual_subtitles_enabled=True,
            dual_log_translations=True,
            target_language="es",
            pass3_refiner_enabled=True,
        )

        # 1. Checkpoint-resume equivalence vs uncached full scan across 360 varied records (B-02)
        rng = random.Random(2929)
        tx_fast = text_format.TranscriptLogger(td_path)
        tx_ref = text_format.TranscriptLogger(td_path)
        t_cur = 1000.0
        speakers_pool = ["Speaker 1", "Speaker 2", "Speaker 3"]
        cur_sp = speakers_pool[0]
        for idx in range(360):
            if rng.random() < 0.18:
                cur_sp = rng.choice(speakers_pool)
            gap = rng.choice([0.5, 1.2, 2.5, 14.0])
            t_cur += gap
            if idx in (63, 64, 128, 191, 256):
                # Force boundary cases right at 64-record checkpoints
                txt = "" if idx == 191 else f"boundary checkpoint word{idx} continued cleanly."
            elif rng.random() < 0.05:
                txt = ""
            else:
                w_n = rng.randint(4, 18)
                end_p = "." if rng.random() < 0.55 else ""
                lead = "and " if rng.random() < 0.35 else "Now "
                txt = lead + " ".join(f"tok{idx}_{k}" for k in range(w_n)) + end_p
            st = f"12:{(idx // 60) % 60:02d}:{idx % 60:02d}"
            e1 = text_format.TranscriptEntry(st, cur_sp, txt, polished=True, started_t=t_cur - 0.4, created_t=t_cur)
            e2 = text_format.TranscriptEntry(st, cur_sp, txt, polished=True, started_t=t_cur - 0.4, created_t=t_cur)
            tx_fast._records.append(e1)
            tx_ref._records.append(e2)

        _ = tx_fast._get_grouped()  # Populate 64-record checkpoints
        assert len(tx_fast._group_checkpoints) >= 5, "Expected >= 5 checkpoints for 360 records"

        check_indices = sorted(
            {0, 1, 62, 63, 64, 65, 127, 128, 129, 190, 191, 192, 255, 256, 257, 358, 359}
            | {rng.randint(0, 359) for _ in range(45)}
        )
        for q_idx in check_indices:
            # Force tx_ref to run with zero checkpoints (pure full scan from idx=0)
            tx_ref._invalidate_grouped_cache()
            with tx_fast._records_lock:
                span_fast = tx_fast._find_group_span_locked(q_idx)
                ov_fast = tx_fast._group_overlap_info_locked(q_idx, min(359, q_idx + 2))
            with tx_ref._records_lock:
                # Reference full scan without checkpoints: temporarily bypass checkpoint list
                tx_ref._group_checkpoints.clear()
                span_ref = tx_ref._find_group_span_locked(q_idx)
                tx_ref._group_checkpoints.clear()
                ov_ref = tx_ref._group_overlap_info_locked(q_idx, min(359, q_idx + 2), ensure_cache=False)
            assert span_fast == span_ref, f"Checkpoint span mismatch at {q_idx}: {span_fast} != {span_ref}"
            assert ov_fast == ov_ref, f"Checkpoint overlap mismatch at {q_idx}: {ov_fast} != {ov_ref}"
            assert tx_fast.ws_action_for_entry(q_idx) == tx_ref.ws_action_for_entry(q_idx)

        # 2. Verify apply_pass3_block & lock-free _materialize_dual_doc_payloads (B-02, B-06)
        tx_fast._records[256].text = "boundary checkpoint word256 continued cleanly today."
        tx_ref._records[256].text = "boundary checkpoint word256 continued cleanly today."
        tx_fast._invalidate_grouped_from(256)
        tx_ref._invalidate_grouped_cache()
        assert tx_fast.entries == tx_ref.entries, "Checkpoint partial invalidation diverged from full rebuild"
        orig_fast, tr_fast = tx_fast._materialize_dual_doc_payloads()
        orig_ref, tr_ref = tx_ref._materialize_dual_doc_payloads()
        assert orig_fast == orig_ref and tr_fast == tr_ref and len(orig_fast) > 100

        # 3. Tail-bounded snapshot_pass3_records(min_created_t=...) (B-08)
        cutoff_t = t_cur - 40.0
        full_snap = tx_fast.snapshot_pass3_records()
        tail_snap = tx_fast.snapshot_pass3_records(min_created_t=cutoff_t)
        expected_tail = [r for r in full_snap if r[7] >= cutoff_t]
        assert tail_snap and len(tail_snap) < len(full_snap), "Expected tail snapshot to prune old records"
        assert tail_snap[-len(expected_tail):] == expected_tail
        assert pass3_refiner._normalize_record_tuples(tail_snap) is tail_snap

        tx_fast.close()
        tx_ref.close()

        # 4. Chunked RollingAudioSlotRing.extract_range exactness across multiple slots (B-09)
        ring = replay_clip.RollingAudioSlotRing(enabled=True, sample_rate=16000, slot_seconds=2, max_slots=5)
        for sec in range(6):
            # 16000 samples per second with distinct ramp value
            blk = [((sec * 0.1) + 0.05) for _ in range(16000)]
            ring.push(blk, mono_t=100.0 + sec + 1.0)
        sliced = ring.extract_range(101.0, 105.5, as_float32=False)
        assert len(sliced) == int(round(4.5 * 16000)), f"Unexpected chunked extract length: {len(sliced)}"

        # 5. LocalWebBridge._fanout_frame delivers 100% of control frames on full queue (B-10)
        bridge = web_bridge.LocalWebBridge(
            adapter=_types.SimpleNamespace(),
            token_path=td_path / "tok.secret",
            web_dist_dir=td_path,
        )
        q_full: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=web_bridge.WS_CLIENT_QUEUE_MAX)
        for i_c in range(web_bridge.WS_CLIENT_QUEUE_MAX):
            q_full.put_nowait(f"cap-{i_c}".encode("utf-8"))
        bridge._clients["slow-1"] = _types.SimpleNamespace(queue=q_full)  # type: ignore[assignment]
        for i_ctrl in range(32):
            bridge._fanout_frame("config_updated", f"ctrl-{i_ctrl}".encode("utf-8"))
        drained: list[bytes | None] = []
        while not q_full.empty():
            drained.append(q_full.get_nowait())
        ctrl_delivered = [x for x in drained if isinstance(x, bytes) and x.startswith(b"ctrl-")]
        assert len(ctrl_delivered) == 32, f"Expected 32/32 control frames delivered, got {len(ctrl_delivered)}"
        # Ensure shutdown sentinel None is never evicted
        q_closing: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=2)
        q_closing.put_nowait(None)
        q_closing.put_nowait(b"cap-0")
        bridge._clients["closing-1"] = _types.SimpleNamespace(queue=q_closing)  # type: ignore[assignment]
        bridge._fanout_frame("config_updated", b"ctrl-late")
        closing_items = [q_closing.get_nowait(), q_closing.get_nowait()]
        assert None in closing_items, "Shutdown sentinel None must never be evicted by _fanout_frame"

        # 6. suggest_ollama_model live coexistence guard + analyze_telemetry weighted_rtf (B-01, B-03, B-12)
        rec_16_post = web_bridge.suggest_ollama_model(16000)
        rec_16_live = web_bridge.suggest_ollama_model(16000, concurrent_asr_live=True)
        rec_24_live = web_bridge.suggest_ollama_model(24000, concurrent_asr_live=True)
        assert rec_16_post["recommended_model"] == "qwen3.5:9b"
        assert rec_16_post["live_recommended_model"] == "qwen3.5:4b"
        assert rec_16_live["recommended_model"] == "qwen3.5:4b"
        assert rec_24_live["recommended_model"] == "qwen3.5:9b"

        telem_path = td_path / "telemetry-test.jsonl"
        telem_rows = [
            {"ts": "2026-12-26T00:00:01Z", "t_s": 1.0, "ev": "refiner_job", "infer_ms": 380.0, "trimmed_s": 1.2, "rtf": 0.3167, "dropped": False},
            {"ts": "2026-12-26T00:00:10Z", "t_s": 10.0, "ev": "refiner_job", "infer_ms": 500.0, "trimmed_s": 6.0, "rtf": 0.0833, "dropped": False},
        ]
        telem_path.write_text("\n".join(json.dumps(x) for x in telem_rows) + "\n", encoding="utf-8")
        rep = analyze_telemetry.analyze_jsonl(telem_path)
        assert abs(rep["refiner"]["avg_rtf"] - 0.2000) < 0.001
        assert abs(rep["refiner"]["weighted_rtf"] - 0.1222) < 0.002

        # 7. Structural guard for Ollama num_ctx unification & Web PWA performance fixes (B-01, B-04, B-05, B-07, B-11)
        ov_src = (REPO_ROOT / "src" / "rhythm_asr" / "app" / "controller.py").read_text(encoding="utf-8")
        assert "unified_ctx = 8192 if bool(getattr(cfg_snap, \"pass3_refiner_enabled\", False)) else 2048" in ov_src
        vlog_src = (REPO_ROOT / "web" / "src" / "components" / "VirtualLog.tsx").read_text(encoding="utf-8")
        app_src = (REPO_ROOT / "web" / "src" / "App.tsx").read_text(encoding="utf-8")
        css_src = (REPO_ROOT / "web" / "src" / "styles.css").read_text(encoding="utf-8")
        assert "SplitTranslationPane" in vlog_src and "LivePendingDock" in vlog_src and "_itemSplitCache" in vlog_src
        assert "pendingLineStore" in app_src and "handleTranslationViewChange" in app_src and "handleWindowTailSync" in app_src
        assert "contain: layout style;" in css_src

        # 8. Audit #2 performance fixes & cross-surface theme order parity (Light, Dark, OLED)
        import threading
        import numpy as np
        import ui_theme as _ui_theme_mod
        import speaker_id as _sp_mod
        import overlay_app as _ov_mod
        import refiner as _ref_mod2

        assert _ui_theme_mod.UI_THEMES == ("Light", "Dark", "OLED"), f"Bad UI_THEMES order: {_ui_theme_mod.UI_THEMES}"
        assert '(["Light", "Dark", "OLED"] as UiTheme[])' in app_src
        assert "LazyLandingPairView" in app_src
        assert "maxCacheEntries" in vlog_src
        sw_src = (REPO_ROOT / "src" / "rhythm_asr" / "ui" / "settings_window.py").read_text(encoding="utf-8")
        assert "Light / Dark / OLED" in sw_src

        # P1-01: SpeakerProfile.maybe_add_exemplar returns mutated bool + focus_id scoped merge
        e_base = np.zeros(192, dtype=np.float32)
        e_base[0] = 1.0
        e_dup = np.zeros(192, dtype=np.float32)
        e_dup[0] = 0.999
        e_dup[1] = float(np.sqrt(1.0 - 0.999 * 0.999))
        e_other = np.zeros(192, dtype=np.float32)
        e_other[2] = 1.0
        prof_a = _sp_mod.SpeakerProfile(speaker_id="Speaker 1")
        assert prof_a.maybe_add_exemplar(e_base, max_exemplars=8, quality=0.85) is True
        assert prof_a.maybe_add_exemplar(e_dup, max_exemplars=8, quality=0.70) is False, "Identical lower-quality repeat must not mutate"
        assert prof_a.maybe_add_exemplar(e_other, max_exemplars=8, quality=0.85) is True

        diar = _sp_mod.SpeakerDiarizer(threshold=0.49, max_speakers=10, asnorm_enabled=False)
        p1 = _sp_mod.SpeakerProfile(speaker_id="Speaker 1", exemplars=[e_other.copy()], qualities=[0.85], centroid=e_other.copy(), centroid_weight=1.0, count=5, seen_in_session=True)
        p2 = _sp_mod.SpeakerProfile(speaker_id="Speaker 2", exemplars=[e_base.copy()], qualities=[0.85], centroid=e_base.copy(), centroid_weight=1.0, count=5, seen_in_session=True)
        p3 = _sp_mod.SpeakerProfile(speaker_id="Speaker 3", exemplars=[e_dup.copy()], qualities=[0.85], centroid=e_dup.copy(), centroid_weight=1.0, count=2, seen_in_session=True)
        diar._profiles = [p1, p2, p3]
        with diar._lock:
            m_scoped = diar._maybe_merge_duplicates_locked(focus_id="Speaker 1")
            assert m_scoped == [], f"Scoped merge for Speaker 1 must not touch unrelated pair: {m_scoped}"
            m_full = diar._maybe_merge_duplicates_locked(focus_id=None)
            assert m_full == [("Speaker 3", "Speaker 2")], f"Full merge must combine Speaker 3 -> Speaker 2: {m_full}"

        # P1-02 & P1-03: get_entries_slice + parallel dual-doc cache exact parity with _group_records_dual_docs
        tx_d = text_format.TranscriptLogger(td_path / "dual_parity")
        for j in range(135):
            tx_d._records.append(
                text_format.TranscriptEntry(
                    stamp=f"12:{(j // 60) % 60:02d}:{j % 60:02d}",
                    speaker=f"Speaker {(j // 4) % 3 + 1}",
                    text=f"Turn {j} validating cached dual docs and pagination slicing.",
                    polished=True,
                    started_t=100.0 + j * 3.0,
                    created_t=101.0 + j * 3.0,
                    translation=f"Tr {j}" if j % 2 == 0 else "",
                    translation_lang="ES" if j % 2 == 0 else "",
                )
            )
        tx_d._invalidate_grouped_cache()
        tx_d.set_group_translation(130, "Traduccion grupal final", "ES", cfg)
        tx_d.replace_entry_text(120, "Turn 120 refined with new punctuation!", cfg)
        tx_d.remap_speaker("Speaker 3", "Speaker 1", cfg)
        all_e = tx_d.entries
        sl, tot = tx_d.get_entries_slice(10, 15)
        assert tot == len(all_e) and sl == all_e[10:25]
        assert tx_d.get_entries_slice(9999, 10) == ([], len(all_e))
        p_orig, p_tr = tx_d._materialize_dual_doc_payloads()
        ref_orig, ref_tr = text_format.TranscriptLogger._group_records_dual_docs(tx_d._records)
        assert p_orig == ("\n".join(ref_orig) + "\n")
        assert p_tr == ("\n".join(ref_tr) + "\n")
        tx_d.close()

        # P2-02: CaptureWorker.trim_refiner_silence preserves quiet speech & guards >=6w over-trim
        sr = 16000
        loud_wav = np.zeros(sr * 5, dtype=np.float32)
        loud_wav[sr * 2 : sr * 3 + sr // 2] = 0.08
        tr_loud = _ov_mod.CaptureWorker.trim_refiner_silence(loud_wav, expected_words=4)
        assert tr_loud.size < loud_wav.size and tr_loud.size >= sr * 1.5
        quiet_wav = np.zeros(sr * 5, dtype=np.float32)
        quiet_wav[sr * 1 : sr * 4] = 0.0020  # -54 dBFS quiet speech below legacy 0.004 floor
        tr_quiet = _ov_mod.CaptureWorker.trim_refiner_silence(quiet_wav, expected_words=8)
        assert tr_quiet.size >= sr * 3, f"Quiet speech must not be chopped (got {tr_quiet.size})"
        sparse_wav = np.zeros(sr * 5, dtype=np.float32)
        sparse_wav[sr * 2 : sr * 3 + 3200] = 0.05  # 1.2s < 50% of 5.0s
        tr_sparse = _ov_mod.CaptureWorker.trim_refiner_silence(sparse_wav, expected_words=12)
        assert tr_sparse.size == sparse_wav.size, "Expected >=6w ratio guard to keep full raw audio"

        # P2-03: Pass3Refiner cooperatively yields local Ollama when Live Translation is busy
        tx_y = text_format.TranscriptLogger(td_path / "p3_yield")
        cfg_y = gui_config.OverlayConfig(pass3_refiner_enabled=True, summary_provider="ollama")
        tx_y._records.append(
            text_format.TranscriptEntry("12:00:00", "Speaker 1", "This utterance is ready for Pass 3C copy editing.", polished=True, started_t=10.0, created_t=15.0)
        )
        tx_y._invalidate_grouped_cache()
        busy_flag = [True]
        called_llm = [0]
        def _fake_edit(blk: str, **_kw) -> str:
            called_llm[0] += 1
            return blk
        p3_y = pass3_refiner.Pass3Refiner(
            transcript=tx_y,
            get_config=lambda: cfg_y,
            is_refiner_active=lambda: False,
            is_live_llm_busy=lambda: busy_flag[0],
            llm_edit_fn=_fake_edit,
            enabled=True,
        )
        assert p3_y.process_once(now=90.0) is None and called_llm[0] == 0 and p3_y._deferred_live_llm is True
        busy_flag[0] = False
        r_y = p3_y.process_once(now=91.0)
        assert r_y is not None and called_llm[0] == 1 and p3_y._deferred_live_llm is False
        tx_y.close()
        # Verify toggle-OFF during in-flight translation drains wake sentinel and never starves Pass 3C
        started_evt = threading.Event()
        release_evt = threading.Event()
        def _blocking_tr(_txt: str, _src: str, _tgt: str, cancel_evt=None) -> str:
            started_evt.set()
            while not release_evt.is_set() and (cancel_evt is None or not cancel_evt.is_set()):
                time.sleep(0.01)
            if cancel_evt is not None and cancel_evt.is_set():
                raise InterruptedError("cancelled")
            return "ok"
        ref_chk = _ref_mod2.TranscriptRefiner(
            dual_subtitles_enabled=True,
            target_language="es",
            dual_translator="local_llm",
            llm_translate_fn=_blocking_tr,
        )
        try:
            assert ref_chk.is_translation_inflight() is False
            assert ref_chk.submit_text_translation(1, "hello world", force=True) is True
            assert started_evt.wait(timeout=2.0), "In-flight translation did not start"
            assert ref_chk.is_translation_inflight() is True
            ref_chk.configure(dual_subtitles_enabled=False)
            assert ref_chk.is_translation_inflight() is False, "Toggle OFF left stale sentinel starving Pass 3C"
        finally:
            release_evt.set()
            ref_chk.unload()

        # 9. Issue #28 Phase 2: Pass 3B 5-Minute Retroactive Speaker Re-Clustering & B6 Ensemble
        import pass3b_speaker
        import replay_clip as _rc_p3b

        def _uvec(idx_dim: int, noise: float = 0.0) -> np.ndarray:
            v = np.zeros(192, dtype=np.float32)
            v[idx_dim] = 1.0
            if noise:
                v[(idx_dim + 1) % 192] = float(noise)
            v /= float(np.linalg.norm(v))
            return v

        # 9a. Disabled state: 0 threads, 0 bytes, sweep_once returns None
        ring_off_p3b = _rc_p3b.RollingAudioSlotRing(enabled=False, sample_rate=16000)
        assert ring_off_p3b.allocated_bytes == 0
        tx_p3b = text_format.TranscriptLogger(td_path / "p3b_disabled")
        diar_p3b = _sp_mod.SpeakerDiarizer(threshold=0.49, max_speakers=10, asnorm_enabled=False)
        cfg_p3b_off = gui_config.OverlayConfig(pass3_speaker_recluster_enabled=False, speaker_id_enabled=True)
        p3b_off = pass3b_speaker.Pass3BSpeakerReclusterer(
            transcript=tx_p3b,
            audio_ring=ring_off_p3b,
            diarizer=diar_p3b,
            get_config=lambda: cfg_p3b_off,
            enabled=False,
        )
        assert p3b_off.start() is False and p3b_off.is_running is False and p3b_off.ensemble_loaded is False
        assert p3b_off.sweep_once(now=200.0) is None
        tx_p3b.close()

        # 9b. Pure agglomerative planner: ghost merge, overlap veto, protected veto, protected keep swap, B6 agreement veto
        v1 = _uvec(0)
        v1b = _uvec(0, noise=0.05)
        v2 = _uvec(5)
        b6_agree_a = _uvec(10)
        b6_agree_b = _uvec(10, noise=0.04)
        b6_disagree = _uvec(25)

        t_feats = [
            pass3b_speaker.Pass3BTurnFeature(0, "Speaker 1", "Speaker 1", 10.0, 14.0, 4.0, v1, 0.85, 0.0, b6_agree_a, 0.85),
            pass3b_speaker.Pass3BTurnFeature(1, "Speaker 1", "Speaker 1", 15.0, 19.0, 4.0, v1, 0.85, 0.0, b6_agree_a, 0.85),
            pass3b_speaker.Pass3BTurnFeature(2, "Speaker 3", "Speaker 3", 20.0, 24.0, 4.0, v1b, 0.85, 0.0, b6_agree_b, 0.85),
            pass3b_speaker.Pass3BTurnFeature(3, "Speaker 2", "Speaker 2", 25.0, 29.0, 4.0, v2, 0.85, 0.0, b6_disagree, 0.85),
        ]
        profs_base = {
            "Speaker 1": {"saved": False, "named": False, "count": 6, "display_name": "Speaker 1", "seen": True},
            "Speaker 2": {"saved": False, "named": False, "count": 5, "display_name": "Speaker 2", "seen": True},
            "Speaker 3": {"saved": False, "named": False, "count": 2, "display_name": "Speaker 3", "seen": True},
        }
        dot_fn = lambda a, b: float(np.dot(a, b))
        prof_sc_fn = lambda e: {"Speaker 1": float(np.dot(e, v1)), "Speaker 2": float(np.dot(e, v2)), "Speaker 3": float(np.dot(e, v1b))}

        m_ok, _f_ok, v_ok = pass3b_speaker.plan_pass3b_actions(
            t_feats, profiles=profs_base, vetoed_pairs=frozenset(), threshold=0.49,
            score_primary_pair=dot_fn, score_primary_profiles=prof_sc_fn,
        )
        assert len(m_ok) == 1 and m_ok[0].drop_id == "Speaker 3" and m_ok[0].keep_id == "Speaker 1" and v_ok == 0

        # Co-occurrence veto must block merge
        m_veto, _, v_cnt = pass3b_speaker.plan_pass3b_actions(
            t_feats, profiles=profs_base, vetoed_pairs=frozenset({("Speaker 1", "Speaker 3")}), threshold=0.49,
            score_primary_pair=dot_fn, score_primary_profiles=prof_sc_fn,
        )
        assert m_veto == [] and v_cnt >= 1

        # Both protected must block merge; single protected (Speaker 3 saved) must swap keep/drop
        profs_both_prot = {k: dict(v) for k, v in profs_base.items()}
        profs_both_prot["Speaker 1"]["saved"] = True
        profs_both_prot["Speaker 3"]["named"] = True
        m_bp, _, _ = pass3b_speaker.plan_pass3b_actions(
            t_feats, profiles=profs_both_prot, vetoed_pairs=frozenset(), threshold=0.49,
            score_primary_pair=dot_fn, score_primary_profiles=prof_sc_fn,
        )
        assert m_bp == []
        profs_s3_saved = {k: dict(v) for k, v in profs_base.items()}
        profs_s3_saved["Speaker 3"]["saved"] = True
        m_swap, _, _ = pass3b_speaker.plan_pass3b_actions(
            t_feats, profiles=profs_s3_saved, vetoed_pairs=frozenset(), threshold=0.49,
            score_primary_pair=dot_fn, score_primary_profiles=prof_sc_fn,
        )
        assert len(m_swap) == 1 and m_swap[0].keep_id == "Speaker 3" and m_swap[0].drop_id == "Speaker 1"

        # Dual-model B6 ensemble agreement vs disagreement veto
        m_ens_ok, _, _ = pass3b_speaker.plan_pass3b_actions(
            t_feats, profiles=profs_base, vetoed_pairs=frozenset(), threshold=0.49,
            score_primary_pair=dot_fn, score_primary_profiles=prof_sc_fn, score_b6_pair=dot_fn,
        )
        assert len(m_ens_ok) == 1 and m_ens_ok[0].ensemble_used is True
        t_feats_disagree = list(t_feats)
        t_feats_disagree[2] = pass3b_speaker.Pass3BTurnFeature(2, "Speaker 3", "Speaker 3", 20.0, 24.0, 4.0, v1b, 0.85, 0.0, b6_disagree, 0.85)
        m_ens_veto, _, _ = pass3b_speaker.plan_pass3b_actions(
            t_feats_disagree, profiles=profs_base, vetoed_pairs=frozenset(), threshold=0.49,
            score_primary_pair=dot_fn, score_primary_profiles=prof_sc_fn, score_b6_pair=dot_fn,
        )
        assert m_ens_veto == [], "B6 disagreement must veto cluster merge"

        # 9c. High-margin single-turn misattribution flip (including lone 1-turn B6 ensemble flip) + paragraph re-stitching
        t_flip_feats = [
            pass3b_speaker.Pass3BTurnFeature(0, "Speaker 1", "Speaker 1", 10.0, 14.0, 4.0, v1, 0.85, 0.0, b6_agree_a, 0.85),
            pass3b_speaker.Pass3BTurnFeature(1, "Speaker 2", "Speaker 2", 15.0, 19.0, 4.0, v1b, 0.85, 0.0, b6_agree_b, 0.85),
            pass3b_speaker.Pass3BTurnFeature(2, "Speaker 1", "Speaker 1", 20.0, 24.0, 4.0, v1, 0.85, 0.0, b6_agree_a, 0.85),
            pass3b_speaker.Pass3BTurnFeature(3, "Speaker 2", "Speaker 2", 25.0, 29.0, 4.0, v2, 0.85, 0.0, b6_disagree, 0.85),
            pass3b_speaker.Pass3BTurnFeature(4, "Speaker 2", "Speaker 2", 30.0, 34.0, 4.0, v2, 0.85, 0.0, b6_disagree, 0.85),
        ]
        profs_2 = {k: v for k, v in profs_base.items() if k in ("Speaker 1", "Speaker 2")}
        prof_sc_2 = lambda e: {"Speaker 1": float(np.dot(e, v1)), "Speaker 2": float(np.dot(e, v2))}
        m_fl, fl_list, _ = pass3b_speaker.plan_pass3b_actions(
            t_flip_feats, profiles=profs_2, vetoed_pairs=frozenset({("Speaker 1", "Speaker 2")}), threshold=0.49,
            score_primary_pair=dot_fn, score_primary_profiles=prof_sc_2, score_b6_pair=dot_fn,
        )
        assert m_fl == [] and len(fl_list) == 1 and fl_list[0].entry_idx == 1 and fl_list[0].new_speaker_id == "Speaker 1" and fl_list[0].ensemble_used is True

        # Lone 1-turn misattribution must not be suppressed by B6 self-inclusion
        t_lone_flip = t_flip_feats[:3]
        _m_lone, fl_lone, _ = pass3b_speaker.plan_pass3b_actions(
            t_lone_flip, profiles=profs_2, vetoed_pairs=frozenset({("Speaker 1", "Speaker 2")}), threshold=0.49,
            score_primary_pair=dot_fn, score_primary_profiles=prof_sc_2, score_b6_pair=dot_fn,
        )
        assert len(fl_lone) == 1 and fl_lone[0].entry_idx == 1 and fl_lone[0].ensemble_used is True

        tx_stitch = text_format.TranscriptLogger(td_path / "p3b_stitch")
        cfg_st = gui_config.OverlayConfig(speaker_id_enabled=True)
        tx_stitch._records.extend([
            text_format.TranscriptEntry("12:00:01", "Speaker 1", "First part of the argument", polished=True, started_t=10.0, created_t=14.0),
            text_format.TranscriptEntry("12:00:05", "Speaker 2", "continues right here seamlessly", polished=True, started_t=15.0, created_t=19.0),
            text_format.TranscriptEntry("12:00:10", "Speaker 1", "and finishes the point cleanly.", polished=True, started_t=20.0, created_t=24.0),
        ])
        tx_stitch._invalidate_grouped_cache()
        assert len(tx_stitch.entries) == 3
        assert tx_stitch.replace_entry_speaker(1, "Speaker 1", cfg_st, expected_speaker="Wrong") is None
        assert tx_stitch.replace_entry_speaker(1, "Speaker 1", cfg_st, expected_speaker="Speaker 2") is not None
        assert len(tx_stitch.entries) == 1, f"Expected broken cross-speaker lines to re-stitch into 1 paragraph, got {tx_stitch.entries}"
        tx_stitch.close()

        # 9d. Real SpeakerDiarizer.get_pass3b_cluster_context + apply_pass3b_merge + sweep_once cache idempotency
        diar_m = _sp_mod.SpeakerDiarizer(threshold=0.49, max_speakers=10, asnorm_enabled=False)
        diar_m._profiles = [
            _sp_mod.SpeakerProfile("Speaker 1", exemplars=[v1.copy()], qualities=[0.85], centroid=v1.copy(), centroid_weight=1.0, count=5, seen_in_session=True),
            _sp_mod.SpeakerProfile("Speaker 2", exemplars=[v2.copy()], qualities=[0.85], centroid=v2.copy(), centroid_weight=1.0, count=5, seen_in_session=True),
            _sp_mod.SpeakerProfile("Speaker 3", exemplars=[v1b.copy()], qualities=[0.85], centroid=v1b.copy(), centroid_weight=1.0, count=2, seen_in_session=True),
        ]
        diar_m.record_cooccurrence("Speaker 1", "Speaker 2", with_overlap=True)
        real_ctx = diar_m.get_pass3b_cluster_context()
        assert ("Speaker 1", "Speaker 2") in real_ctx["vetoed_pairs"]
        assert real_ctx["active_model"] and real_ctx["active_provider"] in ("cuda", "cpu")
        assert real_ctx["label_to_id"]["Speaker 1"] == "Speaker 1"
        assert diar_m.apply_pass3b_merge("Speaker 2", "Speaker 1") is None, "Co-occurrence veto must block apply_pass3b_merge"
        merged_res = diar_m.apply_pass3b_merge("Speaker 3", "Speaker 1", avg_sim=0.95, top2_sim=0.96)
        assert merged_res == ("Speaker 3", "Speaker 3", "Speaker 1", "Speaker 1")

        ring_live = _rc_p3b.RollingAudioSlotRing(enabled=True, sample_rate=16000, slot_seconds=60, max_slots=5)
        tone = (0.05 * np.sin(np.linspace(0, 200, 16000, dtype=np.float32))).astype(np.float32)
        for sec_i in range(40):
            ring_live.push(tone, mono_t=100.0 + sec_i + 1.0)
        tx_e2e = text_format.TranscriptLogger(td_path / "p3b_e2e")
        tx_e2e._records.extend([
            text_format.TranscriptEntry("12:01:00", "Speaker 1", "Alpha turn one.", polished=True, started_t=105.0, created_t=109.0),
            text_format.TranscriptEntry("12:01:05", "Speaker 1", "Alpha turn two.", polished=True, started_t=110.0, created_t=114.0),
            text_format.TranscriptEntry("12:01:10", "Speaker 3", "Ghost split turn.", polished=True, started_t=115.0, created_t=119.0),
        ])
        tx_e2e._invalidate_grouped_cache()

        class _FakeDiar:
            is_loaded = True
            def get_pass3b_cluster_context(self):
                return {
                    "profiles": profs_base,
                    "label_to_id": {"Speaker 1": "Speaker 1", "Speaker 2": "Speaker 2", "Speaker 3": "Speaker 3"},
                    "vetoed_pairs": frozenset(),
                    "threshold": 0.49,
                    "active_model": "redimnet2_plus",
                    "active_provider": "cpu",
                    "asnorm_enabled": False,
                }
            def extract_turn_embedding_for_pass3b(self, _pcm):
                return v1b, 0.85, 0.0, 1.0
            def score_embeddings_pair(self, a, b):
                return float(np.dot(a, b))
            def score_embedding_against_profiles(self, e):
                return prof_sc_fn(e)

        p3b_telem_events: list[tuple[str, dict]] = []
        cfg_p3b_on = gui_config.OverlayConfig(pass3_speaker_recluster_enabled=True, speaker_id_enabled=True)
        p3b_e2e = pass3b_speaker.Pass3BSpeakerReclusterer(
            transcript=tx_e2e,
            audio_ring=ring_live,
            diarizer=_FakeDiar(),  # type: ignore[arg-type]
            get_config=lambda: cfg_p3b_on,
            on_telemetry=lambda ev, f: p3b_telem_events.append((ev, f)),
            enabled=True,
        )
        r1 = p3b_e2e.sweep_once(now=150.0)
        assert r1 is not None and r1.new_embs == 3 and len(r1.merges) == 1 and r1.merges[0].drop_id == "Speaker 3"
        r2 = p3b_e2e.sweep_once(now=155.0)
        assert r2 is not None and r2.new_embs == 0, f"Expected cached embeddings reuse (0 new_embs), got {r2.new_embs}"
        assert any(ev == "pass3b_sweep" for ev, _ in p3b_telem_events)
        p3b_e2e.bump_epoch()
        assert len(p3b_e2e._emb_cache) == 0
        tx_e2e.close()

        # Telemetry analyze_jsonl parsing for pass3b_sweep + UI parity checks
        telem_p3b_path = td_path / "telemetry-p3b.jsonl"
        telem_p3b_path.write_text(
            json.dumps({"ts": "2026-12-26T00:00:01Z", "t_s": 60.0, "ev": "pass3b_sweep", "turns_evaluated": 8, "new_embs": 4, "merges": 1, "turn_flips": 2, "vetoed_pairs": 1, "ensemble_active": True, "infer_ms": 92.4, "sweep_ms": 98.1}) + "\n",
            encoding="utf-8",
        )
        rep_p3b = analyze_telemetry.analyze_jsonl(telem_p3b_path)
        assert rep_p3b["pass3b"]["sweeps"] == 1 and rep_p3b["pass3b"]["merges"] == 1 and rep_p3b["pass3b"]["turn_flips"] == 2 and rep_p3b["pass3b"]["ensemble_sweeps"] == 1
        stab_src = (REPO_ROOT / "web" / "src" / "components" / "SettingsTab.tsx").read_text(encoding="utf-8")
        assert "pass3_speaker_recluster_enabled" in stab_src and "pass3_speaker_ensemble_enabled" in stab_src
        assert "pass3b_recluster_switch" in sw_src and "pass3b_ensemble_switch" in sw_src

        # 10. Post-warmup CUDA BFC arena shrinkage helper & wiring (engine.py + speaker_id.py)
        import cuda_env as _cuda_env_mod
        class _FakeRO:
            def __init__(self):
                self.entries: dict[str, str] = {}
            def add_run_config_entry(self, k: str, v: str) -> None:
                self.entries[k] = v
        fake_ort = _types.SimpleNamespace(RunOptions=_FakeRO)
        ro_chk = _cuda_env_mod.make_cuda_shrink_run_options(fake_ort)
        assert ro_chk is not None and ro_chk.entries.get("memory.enable_memory_arena_shrinkage") == "gpu:0"
        assert _cuda_env_mod.make_cuda_shrink_run_options(object()) is None
        eng_src = (REPO_ROOT / "src" / "rhythm_asr" / "engine.py").read_text(encoding="utf-8")
        sp_src = (REPO_ROOT / "src" / "rhythm_asr" / "speaker" / "diarizer.py").read_text(encoding="utf-8")
        assert "make_cuda_shrink_run_options" in eng_src and "make_cuda_shrink_run_options" in sp_src

        # 11. Local Ollama auto-start guardrails (loopback-only, single-flight, no-respawn after manual quit, retry)
        import io as _io
        import urllib.error as _urlerr
        import transcript_analyzer
        orig_ta_state = (
            transcript_analyzer._ollama_launching,
            transcript_analyzer._ollama_spawned,
            transcript_analyzer._ollama_spawn_ts,
            transcript_analyzer._ollama_seen_up,
            transcript_analyzer._ollama_auto_attempted,
            transcript_analyzer._ollama_spawned_proc,
            transcript_analyzer._probe_ollama_version,
            transcript_analyzer._find_ollama_launch_cmd,
            transcript_analyzer._spawn_local_ollama,
            transcript_analyzer._HTTP_OPENER,
        )
        try:
            def _reset_ollama_state() -> None:
                transcript_analyzer._ollama_launching = False
                transcript_analyzer._ollama_spawned = False
                transcript_analyzer._ollama_spawn_ts = 0.0
                transcript_analyzer._ollama_seen_up = False
                transcript_analyzer._ollama_auto_attempted = False
                transcript_analyzer._ollama_spawned_proc = None
                transcript_analyzer._OLLAMA_BOOT_EVT.set()

            # 11a. Non-loopback URLs must never trigger auto-start
            _reset_ollama_state()
            spawn_calls: list[tuple[list[str], bool]] = []
            transcript_analyzer._probe_ollama_version = lambda url, timeout=1.0: False
            transcript_analyzer._find_ollama_launch_cmd = lambda: (["ollama", "serve"], False)
            transcript_analyzer._spawn_local_ollama = lambda cmd, is_gui: (spawn_calls.append((cmd, is_gui)), True)[1]
            assert transcript_analyzer.ensure_local_ollama_running("https://example.com:11434", wait_s=1.0) is False
            assert transcript_analyzer.ensure_local_ollama_running("http://192.168.1.50:11434", wait_s=1.0) is False
            assert len(spawn_calls) == 0

            # 11b. Already-running Ollama marks seen_up=True without spawning; subsequent stop does NOT respawn
            _reset_ollama_state()
            server_up = [True]
            transcript_analyzer._probe_ollama_version = lambda url, timeout=1.0: server_up[0]
            assert transcript_analyzer.ensure_local_ollama_running("http://127.0.0.1:11434", wait_s=1.0) is True
            assert len(spawn_calls) == 0 and transcript_analyzer._ollama_seen_up is True
            server_up[0] = False
            assert transcript_analyzer.ensure_local_ollama_running("http://127.0.0.1:11434", wait_s=1.0) is False
            assert len(spawn_calls) == 0, "Must not respawn Ollama after user manually closed it mid-session"

            # 11c. Concurrent cold start spawns once (single-flight); peer still succeeds even if leader cancels early
            _reset_ollama_state()
            server_up[0] = False
            spawn_started = threading.Event()
            leader_cancel = threading.Event()
            def _slow_spawn_peer_test(cmd: list[str], is_gui: bool) -> bool:
                spawn_calls.append((cmd, is_gui))
                spawn_started.set()
                def _delayed_ready() -> None:
                    time.sleep(0.18)
                    server_up[0] = True
                threading.Thread(target=_delayed_ready, daemon=True).start()
                leader_cancel.set()
                return True
            transcript_analyzer._spawn_local_ollama = _slow_spawn_peer_test
            res_leader: list[bool] = []
            res_peer: list[bool] = []
            t_a = threading.Thread(target=lambda: res_leader.append(transcript_analyzer.ensure_local_ollama_running("http://127.0.0.1:11434", cancel_evt=leader_cancel, wait_s=3.0)))
            t_b = threading.Thread(target=lambda: (spawn_started.wait(1.0), res_peer.append(transcript_analyzer.ensure_local_ollama_running("http://127.0.0.1:11434", wait_s=3.0))))
            t_a.start()
            t_b.start()
            t_a.join(5.0)
            t_b.join(5.0)
            assert res_leader == [False] and res_peer == [True] and len(spawn_calls) == 1, f"Unexpected single-flight result: leader={res_leader}, peer={res_peer}, spawns={len(spawn_calls)}"

            # 11d. Missing binary fails softly without raising
            _reset_ollama_state()
            server_up[0] = False
            transcript_analyzer._find_ollama_launch_cmd = lambda: None
            assert transcript_analyzer.ensure_local_ollama_running("http://127.0.0.1:11434", wait_s=1.0) is False

            # 11e. _stream_chat_request and list_backend_models each cold-start and retry independently on URLError
            class _FakeResp:
                def __init__(self, payload_bytes: bytes, *, mid_stream_err: Exception | None = None):
                    self._bio = _io.BytesIO(payload_bytes)
                    self.status = 200
                    self._mid_stream_err = mid_stream_err
                def __enter__(self):
                    return self
                def __exit__(self, *a):
                    return False
                def __iter__(self):
                    for ln in self._bio:
                        yield ln
                    if self._mid_stream_err is not None:
                        raise self._mid_stream_err
                def read(self):
                    return self._bio.read()

            _reset_ollama_state()
            server_up[0] = False
            spawn_calls.clear()
            transcript_analyzer._find_ollama_launch_cmd = lambda: (["ollama", "serve"], False)
            transcript_analyzer._spawn_local_ollama = lambda cmd, is_gui: (spawn_calls.append((cmd, is_gui)), server_up.__setitem__(0, True), True)[2]
            class _FakeOpener:
                def open(self, req, timeout=5.0):
                    if not server_up[0]:
                        raise _urlerr.URLError("Connection refused")
                    if req.full_url.endswith("/api/tags"):
                        return _FakeResp(b'{"models":[{"name":"qwen3.5-text:9b"}]}')
                    return _FakeResp(b'{"message":{"content":"OK"},"done":true}\n')
            transcript_analyzer._HTTP_OPENER = _FakeOpener()
            out_txt = transcript_analyzer._stream_chat_request(
                provider="ollama",
                model="qwen3.5-text:9b",
                base_url="",
                api_key_env="",
                system_prompt="sys",
                user_prompt="hi",
                fast_no_think=True,
                keep_alive=0,
            )
            assert out_txt == "OK" and len(spawn_calls) == 1

            # Reset completely so list_backend_models exercises its own cold-start URLError -> auto-start -> retry
            _reset_ollama_state()
            server_up[0] = False
            spawn_calls.clear()
            assert transcript_analyzer.list_backend_models("ollama") == ["qwen3.5-text:9b"]
            assert len(spawn_calls) == 1, f"Expected list_backend_models cold start to spawn once, got {len(spawn_calls)}"

            # 11f. HTTPError (including failing HTTP 400 think:false fallback) must NEVER trigger auto-start or misreport connection error
            _reset_ollama_state()
            server_up[0] = True
            spawn_calls.clear()
            http400_calls = [0]
            class _Http400Opener:
                def open(self, req, timeout=5.0):
                    http400_calls[0] += 1
                    raise _urlerr.HTTPError(req.full_url, 400, "Bad Request", {}, _io.BytesIO(b'{"error":"bad option"}'))
            transcript_analyzer._HTTP_OPENER = _Http400Opener()
            err_msg = ""
            try:
                transcript_analyzer._stream_chat_request(
                    provider="ollama", model="qwen3.5-text:9b", base_url="", api_key_env="",
                    system_prompt="sys", user_prompt="hi", fast_no_think=True, keep_alive=0,
                )
            except RuntimeError as exc_400:
                err_msg = str(exc_400)
            assert "HTTP 400" in err_msg and "bad option" in err_msg and "Could not connect" not in err_msg, f"Bad 400 error: {err_msg}"
            assert http400_calls[0] == 2 and len(spawn_calls) == 0, f"Expected 2 attempts (payload+fallback) and 0 spawns, got calls={http400_calls[0]}, spawns={len(spawn_calls)}"

            http500_seen = False
            try:
                transcript_analyzer.list_backend_models("ollama")
            except _urlerr.HTTPError:
                http500_seen = True
            assert http500_seen and len(spawn_calls) == 0, "list_backend_models must propagate HTTPError without spawning"

            # 11g. cancel_evt during cold-start retry raises InterruptedError (not connection RuntimeError)
            _reset_ollama_state()
            server_up[0] = False
            cancel_mid = threading.Event()
            transcript_analyzer._HTTP_OPENER = _FakeOpener()
            transcript_analyzer._spawn_local_ollama = lambda cmd, is_gui: (cancel_mid.set(), True)[1]
            got_interrupted = False
            try:
                transcript_analyzer._stream_chat_request(
                    provider="ollama", model="qwen3.5-text:9b", base_url="", api_key_env="",
                    system_prompt="sys", user_prompt="hi", fast_no_think=True, keep_alive=0, cancel_evt=cancel_mid,
                )
            except InterruptedError:
                got_interrupted = True
            assert got_interrupted, "Expected InterruptedError when cancel_evt fires during Ollama cold-start wait"

            # 11h. Already-opened stream that raises mid-stream URLError must NOT retry
            _reset_ollama_state()
            server_up[0] = True
            open_calls = [0]
            class _MidStreamFailOpener:
                def open(self, req, timeout=5.0):
                    open_calls[0] += 1
                    return _FakeResp(b'{"message":{"content":"part"},"done":false}\n', mid_stream_err=_urlerr.URLError("reset"))
            transcript_analyzer._HTTP_OPENER = _MidStreamFailOpener()
            got_mid_err = False
            try:
                transcript_analyzer._stream_chat_request(
                    provider="ollama", model="qwen3.5-text:9b", base_url="", api_key_env="",
                    system_prompt="sys", user_prompt="hi", fast_no_think=True, keep_alive=0,
                )
            except RuntimeError:
                got_mid_err = True
            assert got_mid_err and open_calls[0] == 1, f"Mid-stream URLError must not retry: calls={open_calls[0]}"

            # 11i. overlay_app wires non-blocking shutdown-cancellable startup warm check
            oa_src_oll = (REPO_ROOT / "src" / "rhythm_asr" / "app" / "controller.py").read_text(encoding="utf-8")
            assert "ensure_local_ollama_running" in oa_src_oll and "rhythm-ollama-autostart" in oa_src_oll and "_shutdown_evt" in oa_src_oll
        finally:
            (
                transcript_analyzer._ollama_launching,
                transcript_analyzer._ollama_spawned,
                transcript_analyzer._ollama_spawn_ts,
                transcript_analyzer._ollama_seen_up,
                transcript_analyzer._ollama_auto_attempted,
                transcript_analyzer._ollama_spawned_proc,
                transcript_analyzer._probe_ollama_version,
                transcript_analyzer._find_ollama_launch_cmd,
                transcript_analyzer._spawn_local_ollama,
                transcript_analyzer._HTTP_OPENER,
            ) = orig_ta_state
            transcript_analyzer._OLLAMA_BOOT_EVT.set()

        # 12. Issue #28 Phase 3: Pass 3A 30s Acoustic Beam Re-Decode, Preemption & Pass 3A -> 3C Handoff
        import cohere_refiner as _coh_mod
        import pass3a_acoustic as _p3a_mod
        import pass3_refiner as _p3c_mod
        import refiner as _ref_mod

        # 12a. Beam math helpers: log-softmax normalization, GNMT length norm, O(V) top-k
        lp_test = _coh_mod._log_softmax_1d(np.array([1.0, 2.0, 3.0], dtype=np.float16))
        assert abs(float(np.sum(np.exp(lp_test))) - 1.0) < 1e-4 and int(np.argmax(lp_test)) == 2
        assert _coh_mod._beam_length_norm(-10.0, 10) > _coh_mod._beam_length_norm(-10.0, 2)
        top2 = _coh_mod._select_top_k_indices(np.array([0.1, 5.0, 2.0, 9.0, 3.0], dtype=np.float32), 2)
        assert list(top2) == [3, 1]

        # 12b. Synthetic CPU beam search outperforms greedy on delayed higher-scoring path & honors yield_check
        class _FakeTok:
            eos_id = 0
            nospeech_id = 1
            def decode(self, ids: list[int]) -> str:
                m = {2: "the", 3: "fleet", 4: "ing", 5: "flee", 6: "bad"}
                return " ".join(m.get(i, str(i)) for i in ids)

        class _FakeEnc:
            def run(self, out_names, feeds):
                return [np.zeros((1, 4, 8), dtype=np.float32)]

        class _FakeDec:
            def __init__(self) -> None:
                self.step_calls = 0
            def run(self, out_names, feeds):
                self.step_calls += 1
                ids = feeds["input_ids"]
                logits = np.full((1, ids.shape[1], 8), -20.0, dtype=np.float32)
                if ids.shape[1] > 1:
                    # Prefill: token 5 ("flee") slightly beats token 3 ("fleet") initially
                    logits[0, -1, 5] = 0.0
                    logits[0, -1, 3] = -0.2
                else:
                    last_tok = int(ids[0, 0])
                    if last_tok == 5:
                        # Greedy path collapses into low-prob token 6
                        logits[0, -1, 6] = -3.0
                        logits[0, -1, 0] = -4.0
                    elif last_tok == 3:
                        # Beam #2 path recovers strongly on token 4 ("ing") -> EOS
                        logits[0, -1, 4] = 0.0
                        logits[0, -1, 0] = -5.0
                    elif last_tok in (4, 6):
                        logits[0, -1, 0] = 0.0
                kv_outs = [np.zeros((1, 1, 1, 4), dtype=np.float32) for _ in out_names[1:]]
                return [logits, *kv_outs]

        fake_coh = _coh_mod.CohereTranscribeOnnx(td_path / "fake_coh", provider="cpu")
        fake_coh._enc = _FakeEnc()
        fake_coh._dec = _FakeDec()
        fake_coh._tok = _FakeTok()
        fake_coh._prompt_ids = [2, 2]
        fake_coh._dec_enc_dtype = np.float32
        fake_coh._kv_specs = [
            ("past_key_values.0.decoder.key", "present.0.decoder.key", 1, 4, np.float32),
            ("past_key_values.0.encoder.key", "present.0.encoder.key", 1, 4, np.float32),
        ]
        fake_coh._dec_kv_specs = [fake_coh._kv_specs[0]]
        fake_coh._enc_kv_specs = [fake_coh._kv_specs[1]]
        fake_coh.active_provider = "CPUExecutionProvider"
        feats_dummy = np.zeros((1, 16, 128), dtype=np.float32)
        greedy_txt = fake_coh._recognize_chunk_cpu(feats_dummy, 6, prompt_ids=[2, 2])
        beam_txt = fake_coh._recognize_chunk_cpu_beam(feats_dummy, 6, beam_size=3, prompt_ids=[2, 2])
        assert greedy_txt == "flee bad", f"Unexpected greedy result: {greedy_txt!r}"
        assert beam_txt == "fleet ing", f"Expected beam search to choose higher-scoring path, got {beam_txt!r}"

        yielded_ok = False
        try:
            fake_coh._recognize_chunk_cpu_beam(feats_dummy, 6, beam_size=3, prompt_ids=[2, 2], yield_check=lambda: True)
        except InterruptedError:
            yielded_ok = True
        assert yielded_ok, "Beam search must yield immediately when yield_check returns True"

        # 12b2. Beam early-stopping must NOT truncate longer higher-normalized active hypothesis when low-rank EOS occurs
        class _LongActiveDec:
            def run(self, out_names, feeds):
                ids = feeds["input_ids"]
                logits = np.full((1, ids.shape[1], 8), -20.0, dtype=np.float32)
                if ids.shape[1] > 1:
                    logits[0, -1, 2] = 0.0
                    logits[0, -1, 3] = -0.4
                else:
                    last_tok = int(ids[0, 0])
                    chain = {2: 4, 4: 5, 5: 6, 6: 2}
                    if last_tok in chain:
                        logits[0, -1, chain[last_tok]] = -0.05  # stays strong & grows to max_new_tokens
                        logits[0, -1, 0] = -4.0                 # low-prob premature EOS must NOT beat active path
                    else:
                        logits[0, -1, 0] = -0.1
                kv_outs = [np.zeros((1, 1, 1, 4), dtype=np.float32) for _ in out_names[1:]]
                return [logits, *kv_outs]

        fake_coh_long = _coh_mod.CohereTranscribeOnnx(td_path / "fake_coh_long", provider="cpu")
        fake_coh_long._enc = _FakeEnc()
        fake_coh_long._dec = _LongActiveDec()
        fake_coh_long._tok = _FakeTok()
        fake_coh_long._prompt_ids = [2, 2]
        fake_coh_long._dec_enc_dtype = np.float32
        fake_coh_long._kv_specs = fake_coh._kv_specs
        fake_coh_long._dec_kv_specs = fake_coh._dec_kv_specs
        fake_coh_long._enc_kv_specs = fake_coh._enc_kv_specs
        fake_coh_long.active_provider = "CPUExecutionProvider"
        long_beam_txt = fake_coh_long._recognize_chunk_cpu_beam(feats_dummy, 5, beam_size=2, prompt_ids=[2, 2])
        assert long_beam_txt == "the ing flee bad the", f"Longer active beam was truncated: {long_beam_txt!r}"

        # 12c. TranscriptRefiner.redecode_audio_for_pass3a yields both on _q non-empty AND _pass2_infer_active=True
        ref_p3a = _ref_mod.TranscriptRefiner(td_path / "none", provider="cpu")
        ref_p3a._model = fake_coh
        ref_p3a.active_model = "cohere-2b"
        ref_p3a._q.put_nowait((-1, None, 0.0, "", 0, threading.Event(), None))
        assert ref_p3a.is_pass2_busy() is True
        txt_busy, st_busy = ref_p3a.redecode_audio_for_pass3a(np.zeros(16000, dtype=np.float32), beam_size=3)
        assert txt_busy is None and st_busy == "busy"
        ref_p3a._q.get_nowait()

        # Simulate Pass 2 popping _q and setting _pass2_infer_active=True mid-beam decode -> must yield immediately
        class _MidYieldCoh(_coh_mod.CohereTranscribeOnnx):
            def recognize(self, pcm_16k, sample_rate=16000, *, language=None, deadline=None, beam_size=1, cancel_evt=None, yield_check=None):
                with ref_p3a._lock:
                    ref_p3a._pass2_infer_active = True
                assert yield_check is not None and yield_check() is True, "yield_check must detect _pass2_infer_active=True even when _q is empty"
                raise InterruptedError("yielded")
        ref_p3a._model = _MidYieldCoh(td_path / "my", provider="cpu")
        txt_y, st_y = ref_p3a.redecode_audio_for_pass3a(np.zeros(16000, dtype=np.float32), beam_size=3)
        with ref_p3a._lock:
            ref_p3a._pass2_infer_active = False
        assert txt_y is None and st_y == "yielded"
        ref_p3a._model = fake_coh

        # 12d. select_pass3a_candidate_span + Pass3AAcousticRedecoder (em-dash sanitize) + contiguous Pass 3A -> 3C deferral
        tx_p3a = text_format.TranscriptLogger(td_path / "p3a_tx")
        cfg_p3a = gui_config.OverlayConfig(
            refiner_enabled=True,
            pass3_acoustic_redecode_enabled=True,
            pass3_refiner_enabled=True,
            pass3_beam_size=3,
        )
        tx_p3a._records.extend([
            text_format.TranscriptEntry("12:00:01", "Speaker 1", "This is an unbroken acoustic sentence that gets", polished=True, started_t=10.0, created_t=16.0),
            text_format.TranscriptEntry("12:00:07", "Speaker 1", "clipped right across the chunk boundary here.", polished=True, started_t=16.5, created_t=30.0),
            text_format.TranscriptEntry("12:00:14", "Speaker 2", "Short reply ok.", polished=True, started_t=31.0, created_t=33.0),
        ])
        tx_p3a._invalidate_grouped_cache()

        ring_p3a = replay_clip.RollingAudioSlotRing(enabled=True, sample_rate=16000)
        for sec_k in range(10, 34):
            ring_p3a.push(np.full(16000, 0.05, dtype=np.float32), mono_t=float(sec_k + 1))

        # At t=65.0: entry 0 is 49s old (>45s) while entry 1 in the SAME speaker run is 35s old (<45s)
        # Pass 3C must defer the ENTIRE Speaker 1 run so it does not split the monologue before Pass 3A runs
        p3c_worker = _p3c_mod.Pass3Refiner(
            transcript=tx_p3a,
            get_config=lambda: cfg_p3a,
            is_refiner_active=lambda: True,
            llm_edit_fn=lambda txt, **kw: txt,
            enabled=True,
        )
        assert p3c_worker.process_once(now=65.0) is None, "Pass 3C must defer entire contiguous same-speaker run while Pass 3A is pending"

        # Pass 3A processes Speaker 1 unbroken span (including em-dash sanitization), marks pass3a_done=True while leaving pass3_done=False
        p3a_applied_jobs: list[_p3a_mod.Pass3AJobResult] = []
        p3a_worker = _p3a_mod.Pass3AAcousticRedecoder(
            transcript=tx_p3a,
            audio_ring=ring_p3a,
            refiner=ref_p3a,
            get_config=lambda: cfg_p3a,
            redecode_fn=lambda pcm, **kw: ("This is an unbroken acoustic sentence\u2014that gets cleanly joined across the chunk boundary here.", "ok"),
            on_job_ready=lambda r: p3a_applied_jobs.append(r),
            enabled=True,
            beam_size=3,
        )
        assert p3a_worker.is_running is False
        job_p3a = p3a_worker.process_once(now=65.0)
        assert job_p3a is not None and job_p3a.status == "ready" and len(p3a_applied_jobs) == 1
        assert "\u2014" not in job_p3a.candidate_text
        app_p3a = tx_p3a.apply_pass3_block(
            job_p3a.start_idx,
            job_p3a.end_idx,
            job_p3a.candidate_text,
            cfg_p3a,
            expected_speaker=job_p3a.speaker,
            expected_texts=job_p3a.orig_texts,
            stage="pass3a",
            min_retention_override=_p3a_mod.effective_pass3a_min_retention(cfg_p3a.pass3_min_token_retention),
        )
        assert app_p3a.applied and app_p3a.changed
        assert tx_p3a._records[0].pass3a_done is True and tx_p3a._records[1].pass3a_done is True
        assert tx_p3a._records[0].pass3_done is False and tx_p3a._records[1].pass3_done is False

        # Append a newer same-speaker entry (within 15s, pass3a_done=False, age=36s < 45s at t=76.0)
        # to verify Pass 3C still processes completed Pass 3A entries 0..1 without monologue starvation
        tx_p3a._records.insert(
            2,
            text_format.TranscriptEntry("12:00:32", "Speaker 1", "Continuing the same lecture without pausing.", polished=True, started_t=31.0, created_t=40.0),
        )
        tx_p3a._invalidate_grouped_cache()

        # At t=76.0: entry 0..1 waited >= win_s + settle_s (66s >= 65s) while entry 2 is still < 45s old (36s)
        p3c_job_after = p3c_worker.process_once(now=76.0)
        assert p3c_job_after is not None and p3c_job_after.start_idx == 0 and p3c_job_after.end_idx == 1
        assert "cleanly joined" in p3c_job_after.combined_orig
        tx_p3a.close()
        ring_p3a.configure(enabled=False)
        assert ring_p3a.allocated_bytes == 0

        # 12e. CaptureWorker live push guard includes standalone Pass 3A, telemetry scorecard & cross-surface UI parity
        oa_p3a_src = (
            (REPO_ROOT / "src" / "rhythm_asr" / "app" / "controller.py").read_text(encoding="utf-8")
            + "\n"
            + (REPO_ROOT / "src" / "rhythm_asr" / "app" / "capture.py").read_text(encoding="utf-8")
        )
        assert "or (self.cfg.pass3_acoustic_redecode_enabled and self.cfg.refiner_enabled)" in oa_p3a_src
        telem_p3a_path = td_path / "p3a_telem.jsonl"
        telem_p3a_path.write_text(
            json.dumps({"ts": "2026-12-26T12:00:30", "t_s": 30.0, "ev": "pass3a_job", "status": "applied", "changed": True, "infer_ms": 420.0, "audio_dur_s": 24.5, "beam_size": 3, "token_retention": 0.91, "ws_action": "remap"})
            + "\n"
            + json.dumps({"ts": "2026-12-26T12:00:45", "t_s": 45.0, "ev": "pass3a_job", "status": "yielded", "changed": False, "infer_ms": 14.0, "audio_dur_s": 22.0, "beam_size": 3})
            + "\n",
            encoding="utf-8",
        )
        rep_p3a = analyze_telemetry.analyze_jsonl(telem_p3a_path)
        assert rep_p3a["pass3a"]["total"] == 2 and rep_p3a["pass3a"]["applied"] == 1 and rep_p3a["pass3a"]["yielded"] == 1
        sc_p3a = analyze_telemetry.format_scorecard(rep_p3a)
        assert "2D. PASS 3A 30S ACOUSTIC BEAM RE-DECODE" in sc_p3a
        stab_p3a = (REPO_ROOT / "web" / "src" / "components" / "SettingsTab.tsx").read_text(encoding="utf-8")
        assert "pass3_acoustic_redecode_enabled" in stab_p3a and "pass3_beam_size" in stab_p3a
        assert "pass3a_redecode_switch" in sw_src and "pass3a_beam_btns" in sw_src

        # 12f. Maxed-spec refinement regressions: ring silence-pad (0 premature evictions + burst/seam safety),
        #      Pass 3C post-call backoff clock domain + >= 30s timeout, Pass 3A 34.5s tail preservation & coverage skip, WASAPI callback
        ring_gap = replay_clip.RollingAudioSlotRing(enabled=True, max_slots=5, slot_seconds=60, sample_rate=16000)
        t_cursor = 100.0
        for blk_i in range(180):
            # Inject 0.60 s brief gap every 10 s (including right across 60 s slot seams)
            if blk_i > 0 and (blk_i % 10) == 0:
                t_cursor += 0.60
            t_cursor += 1.0
            ring_gap.push(np.full(16000, 0.10, dtype=np.float32), mono_t=t_cursor)
        assert ring_gap.evicted_slots == 0, f"Brief <= 10s gaps must silence-pad in-place with 0 premature evictions, got {ring_gap.evicted_slots}"
        assert ring_gap.slot_count <= 4
        ext_mid = ring_gap.extract_range(120.0, 145.0)
        assert len(ext_mid) >= int(24.5 * 16000), f"Expected unbroken 25s extract across padded gaps, got {len(ext_mid)/16000.0:.2f}s"
        # Bursty 80ms stall delivering 8x 10ms catch-up packets right across a 60s slot rollover must NOT wipe the ring
        ring_burst = replay_clip.RollingAudioSlotRing(enabled=True, max_slots=5, slot_seconds=60, sample_rate=16000)
        tb = 1000.0
        for i_b in range(6050):
            if i_b == 5990:
                tb += 0.08
                for _ in range(8):
                    ring_burst.push(np.full(160, 0.10, dtype=np.float32), mono_t=tb)
            else:
                tb += 0.01
                ring_burst.push(np.full(160, 0.10, dtype=np.float32), mono_t=tb)
        assert ring_burst.slot_count == 2 and ring_burst.evicted_slots == 0, f"Burst across rollover falsely wiped ring: slots={ring_burst.slot_count}"
        ring_gap.configure(enabled=False)
        ring_burst.configure(enabled=False)

        assert _p3c_mod.PASS3_LLM_TIMEOUT_S >= 30.0
        tx_bo = text_format.TranscriptLogger(td_path / "p3c_bo")
        cfg_bo = gui_config.OverlayConfig(refiner_enabled=False, pass3_refiner_enabled=True, pass3_acoustic_redecode_enabled=False)
        tx_bo._records.append(text_format.TranscriptEntry("12:00:01", "Speaker 1", "One two three four five six words here.", polished=True, started_t=10.0, created_t=15.0))
        tx_bo._invalidate_grouped_cache()
        bo_attempts = [0]
        def _slow_err_then_ok(txt, **kw):
            bo_attempts[0] += 1
            if bo_attempts[0] == 1:
                time.sleep(0.05)
                raise RuntimeError("simulated timeout")
            return txt
        p3c_bo = _p3c_mod.Pass3Refiner(
            transcript=tx_bo,
            get_config=lambda: cfg_bo,
            is_refiner_active=lambda: False,
            llm_edit_fn=_slow_err_then_ok,
            enabled=True,
        )
        err_r = p3c_bo.process_once(now=60.0)
        assert err_r is not None and err_r.status == "error"
        assert p3c_bo.process_once(now=70.0) is None, "Must stay in backoff until 60 + elapsed + 15s"
        ok_r = p3c_bo.process_once(now=76.0)
        assert ok_r is not None and ok_r.status == "unchanged" and bo_attempts[0] == 2
        tx_bo.close()

        # Pass 3A audio coverage pre-check skips GPU beam decode on partial/truncated audio,
        # and 34.5s span preserves full tail without chopping into cand.span_end_t
        assert _p3a_mod.PASS3A_PRE_PAD_S >= 0.50
        tx_cov = text_format.TranscriptLogger(td_path / "p3a_cov")
        cfg_cov = gui_config.OverlayConfig(refiner_enabled=True, pass3_acoustic_redecode_enabled=True, pass3_beam_size=3)
        tx_cov._records.extend([
            text_format.TranscriptEntry("12:00:01", "Speaker 1", "First long part of a twenty five second span here", polished=True, started_t=10.0, created_t=22.0),
            text_format.TranscriptEntry("12:00:13", "Speaker 1", "Second part continuing to thirty five seconds total.", polished=True, started_t=22.5, created_t=35.0),
        ])
        tx_cov._invalidate_grouped_cache()
        ring_short = replay_clip.RollingAudioSlotRing(enabled=True, sample_rate=16000)
        for sec_s in range(30, 36):  # Only 6s out of 25s present (< 72% floor)
            ring_short.push(np.full(16000, 0.05, dtype=np.float32), mono_t=float(sec_s + 1))
        cov_calls = [0]
        p3a_cov = _p3a_mod.Pass3AAcousticRedecoder(
            transcript=tx_cov,
            audio_ring=ring_short,
            refiner=ref_p3a,
            get_config=lambda: cfg_cov,
            redecode_fn=lambda pcm, **kw: (cov_calls.__setitem__(0, cov_calls[0] + 1), ("x", "ok"))[1],
            enabled=True,
        )
        assert p3a_cov.process_once(now=55.0) is None
        assert cov_calls[0] == 0 and tx_cov._records[0].pass3a_done is True and tx_cov._records[1].pass3a_done is True
        tx_cov.close()
        ring_short.configure(enabled=False)

        tx_tail = text_format.TranscriptLogger(td_path / "p3a_tail")
        tx_tail._records.extend([
            text_format.TranscriptEntry("12:00:01", "Speaker 1", "First half of a full thirty four point five second span", polished=True, started_t=10.0, created_t=27.0),
            text_format.TranscriptEntry("12:00:18", "Speaker 1", "Second half finishing right at forty four point five seconds.", polished=True, started_t=27.5, created_t=44.5),
        ])
        tx_tail._invalidate_grouped_cache()
        ring_tail = replay_clip.RollingAudioSlotRing(enabled=True, sample_rate=16000)
        for sec_t in range(9, 46):
            val_t = 0.90 if sec_t >= 44 else 0.10
            ring_tail.push(np.full(16000, val_t, dtype=np.float32), mono_t=float(sec_t + 1))
        tail_max: list[float] = []
        p3a_tail = _p3a_mod.Pass3AAcousticRedecoder(
            transcript=tx_tail,
            audio_ring=ring_tail,
            refiner=ref_p3a,
            get_config=lambda: cfg_cov,
            redecode_fn=lambda pcm, **kw: (tail_max.append(float(np.max(pcm[-4000:]))), ("First half of a full thirty four point five second span Second half finishing right at forty four point five seconds.", "ok"))[1],
            enabled=True,
        )
        res_tail = p3a_tail.process_once(now=65.0)
        assert res_tail is not None and tail_max and tail_max[0] > 0.80, f"34.5s span tail was truncated: tail_max={tail_max}"
        tx_tail.close()
        ring_tail.configure(enabled=False)

        assert "stream_callback=_audio_cb" in oa_p3a_src and "pass3_audio_ring.push(pcm_16k, mono_t=t_cap)" in oa_p3a_src
        assert "silent_idle_chunk" in oa_p3a_src and "from_live_audio = False" in oa_p3a_src
