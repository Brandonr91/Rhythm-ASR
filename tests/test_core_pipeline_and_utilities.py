"""Stage 4 core regressions, overlay guards, Replay Clip, Catch Me Up, and Keyword Watch."""

from __future__ import annotations

import ast
import json
import tempfile
import time
import unittest.mock
from pathlib import Path

from tests._helpers import REPO_ROOT


def test_core_regressions_and_overlay_guards() -> None:
    import analyze_telemetry
    import gui_config
    import idle_watchdog
    import text_format
    import transcript_analyzer

    # 1. Cross-speaker, clipped-word, & chunk-restart boundary dedupe (#23)
    assert text_format.dedupe_boundary_overlap("The poly", "The Polymarket app works", allow_single_word=True) == "Polymarket app works"
    assert text_format.dedupe_boundary_overlap("Welcome to the show.", "the show starts now", allow_single_word=False) == "Starts now"
    assert text_format.dedupe_boundary_overlap("Hello world.", "world is big", allow_single_word=False) == "world is big"
    # Verbatim Issue #23 chunk-boundary stutter patterns (all 8 live audit cases)
    assert text_format.dedupe_boundary_overlap("This bill would.", "Would provide relief", allow_single_word=True) == "Provide relief"
    assert text_format.dedupe_boundary_overlap("we're going to have", "Have to stay strong", allow_single_word=True) == "to stay strong"
    assert text_format.dedupe_boundary_overlap("not just", "Just an economic issue", allow_single_word=True) == "an economic issue"
    assert text_format.dedupe_boundary_overlap("It will also", "Also, have an impact", allow_single_word=True) == "have an impact"
    assert text_format.dedupe_boundary_overlap("companies do?", "Do when markets fall", allow_single_word=True) == "When markets fall"
    assert text_format.dedupe_boundary_overlap("Thank you, Mr. Chairman.", "Chairman.", allow_single_word=True, allow_empty=True) == ""
    assert text_format.dedupe_boundary_overlap("Thank you, Mr. Chairman.", "Chairman.", allow_single_word=True, allow_empty=False) == "Chairman."
    assert text_format.dedupe_boundary_overlap("wouldn't have been.", "Been a blockade", allow_single_word=True) == "A blockade"
    assert text_format.dedupe_boundary_overlap("can't live", "Live in a world", allow_single_word=True) == "in a world"
    # Negative cases: legitimate lowercase English repetitions & emphatic sentence restarts must stay intact
    assert text_format.dedupe_boundary_overlap("I knew that", "that was true", allow_single_word=True) == "that was true"
    assert text_format.dedupe_boundary_overlap("She had", "had enough", allow_single_word=True) == "had enough"
    assert text_format.dedupe_boundary_overlap("The issue is", "is that we wait", allow_single_word=True) == "is that we wait"
    assert text_format.dedupe_boundary_overlap("Yes.", "Yes, I agree.", allow_single_word=True) == "Yes, I agree."
    assert text_format.dedupe_boundary_overlap("No.", "No, never.", allow_single_word=True) == "No, never."
    assert text_format.dedupe_boundary_overlap("Why?", "Why did that happen?", allow_single_word=True) == "Why did that happen?"
    assert text_format.dedupe_boundary_overlap("Please.", "Please, I agree.", allow_single_word=True) == "Please, I agree."
    assert text_format.dedupe_boundary_overlap("Sorry.", "Sorry, let me clarify.", allow_single_word=True) == "Sorry, let me clarify."
    assert text_format.dedupe_boundary_overlap("Listen.", "Listen to this carefully.", allow_single_word=True) == "Listen to this carefully."
    # Grouped TranscriptLogger dedupe (handles out-of-order Pass 2 refinement, translation suffixes, & oracle parity)
    import cohere_refiner
    assert cohere_refiner._join_chunk_transcripts(["we're going to have", "Have to stay"]) == "we're going to have to stay"
    assert cohere_refiner._join_chunk_transcripts(["Thank you, Mr. Chairman.", "Chairman."]) == "Thank you, Mr. Chairman."
    tl_dedupe = text_format.TranscriptLogger(Path(tempfile.gettempdir()))
    tl_dedupe._records.append(text_format.TranscriptEntry("14:00:01", "Speaker 1", "Thank you, Mr. Chairman.", created_t=1.0, started_t=0.5))
    tl_dedupe._records.append(text_format.TranscriptEntry("14:00:02", "Speaker 1", "Chairman.", created_t=2.0, started_t=1.5, translation="gracias [ok]", translation_lang=""))
    tl_dedupe._records.append(text_format.TranscriptEntry("14:00:03", "Speaker 1", "we're going to have", created_t=3.0, started_t=2.5))
    tl_dedupe._records.append(text_format.TranscriptEntry("14:00:04", "Speaker 1", "Have to stay strong.", created_t=4.0, started_t=3.5, translation="mantenernos fuertes", translation_lang="es"))
    tl_dedupe._invalidate_grouped_cache()
    grouped_dedupe = tl_dedupe.entries
    assert grouped_dedupe == text_format.TranscriptLogger._group_records(tl_dedupe._records)
    assert len(grouped_dedupe) == 1
    assert grouped_dedupe[0] == "[14:00:01] Speaker 1: Thank you, Mr. Chairman. [gracias (ok)] we're going to have to stay strong. [ES: mantenernos fuertes]", grouped_dedupe[0]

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
    hotkeys_src = (REPO_ROOT / "src" / "rhythm_asr" / "app" / "hotkeys.py").read_text(encoding="utf-8")
    tree = ast.parse(hotkeys_src)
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
    overlay_src = (REPO_ROOT / "src" / "rhythm_asr" / "app" / "controller.py").read_text(encoding="utf-8")
    capture_src = (REPO_ROOT / "src" / "rhythm_asr" / "app" / "capture.py").read_text(encoding="utf-8")
    cap_tree = ast.parse(capture_src)
    cap_top_names = {
        t.id for node in cap_tree.body if isinstance(node, ast.Assign) for t in node.targets if isinstance(t, ast.Name)
    }
    assert overlay_src.count("self.tray.showMessage(") == 1, "All OverlayApp tray notifications must go through _notify_tray()"
    assert "_PORTAUDIO_LOCK" in cap_top_names, "rhythm_asr/app/capture.py must serialize PortAudio init/open/close/terminate under _PORTAUDIO_LOCK"
    assert "with pyaudio.PyAudio(" not in capture_src and "with pyaudio.PyAudio(" not in overlay_src, "Bare 'with pyaudio.PyAudio()' runs terminate() outside _PORTAUDIO_LOCK"
    settings_src = (REPO_ROOT / "src" / "rhythm_asr" / "ui" / "settings_window.py").read_text(encoding="utf-8")
    assert 'pk.title.replace("&", "&&")' in settings_src, "Vocab pack pill titles must escape '&' as '&&'"


    # 9. v2 Frontend PWA static bundle, OBS /obs Browser Source (#7) & Optional Local GUI parity (#11)
    assert '"Open Web UI"' in overlay_src and '"More Tools"' in overlay_src and '"Copy pairing key"' in overlay_src and '"Copy OBS URL"' in overlay_src and '"Restart Rhythm-ASR"' in overlay_src
    assert '"Copy OBS URL"' in settings_src, "Native Desktop Settings must expose 1-click Copy OBS URL button"
    assert '"speaker_label":' in overlay_src and '"speaker_color":' in overlay_src, "_serialize_caption_lines must expose speaker_label and speaker_color for /obs overrides"
    assert "def build_obs_url(" in overlay_src and "def copy_obs_url(" in overlay_src
    assert '"Desktop Settings..."' in overlay_src, "Optional Local GUI mandate: native Desktop Settings... tray item must remain present"
    assert '"Save replay clip (Ctrl+Alt+K)"' in overlay_src and "HK_REPLAY" in overlay_src

    print(
        "[ok] Core regressions & overlay guards passed (boundary dedupe, analyzer, telemetry math, "
        "HotkeyFilter leak guard, Vocab Packs #8, Live Log search #1, Idle/Standby Watchdog #2, "
        "overlay/tray parity guards)"
    )


def test_replay_clip_v2_1() -> None:
    import datetime
    import struct
    import wave
    import gui_config
    import replay_clip
    import text_format

    # 1. Opt-in disabled buffer allocates 0 bytes and push() is a safe no-op
    rb_off = replay_clip.AudioRingBuffer(enabled=False, seconds=60)
    assert rb_off.allocated_bytes == 0 and rb_off.buffered_samples == 0
    rb_off.push([0.25] * 160)
    assert rb_off.buffered_samples == 0 and rb_off.snapshot_pcm16() == (b"", 0.0)

    # 2. Wrap-around chronological ordering & int16 round-trip fidelity (works with or without numpy)
    rb = replay_clip.AudioRingBuffer(enabled=True, seconds=15, sample_rate=16000)
    assert rb.allocated_bytes == 15 * 16000 * 2
    rb_small = replay_clip.AudioRingBuffer(enabled=True, seconds=15, sample_rate=8000)
    # Use a small synthetic buffer by setting capacity via configure on 15s @ 8kHz = 120,000 samples
    # Push 150,000 samples (wraps around by 30,000 samples)
    half_neg = [-0.5] * 80_000
    half_pos = [0.5] * 70_000
    if replay_clip.np is not None:
        rb_small.push(replay_clip.np.array(half_neg, dtype=replay_clip.np.float32))
        rb_small.push(replay_clip.np.array(half_pos, dtype=replay_clip.np.float32))
    else:
        rb_small.push(half_neg)
        rb_small.push(half_pos)
    pcm_all, dur_all = rb_small.snapshot_pcm16()
    assert abs(dur_all - 15.0) < 0.01 and len(pcm_all) == 120_000 * 2
    first_val = struct.unpack_from("<h", pcm_all, 0)[0]
    last_val = struct.unpack_from("<h", pcm_all, len(pcm_all) - 2)[0]
    assert first_val < -15000 and last_val > 15000, f"Ring wrap-around corrupted order: first={first_val}, last={last_val}"

    # Tail slice of last 2 seconds must be purely +0.5
    pcm_tail, dur_tail = rb_small.snapshot_pcm16(seconds=2)
    assert abs(dur_tail - 2.0) < 0.01 and struct.unpack_from("<h", pcm_tail, 0)[0] > 15000

    # Clear resets cleanly
    rb_small.clear()
    assert rb_small.buffered_samples == 0 and rb_small.snapshot_pcm16() == (b"", 0.0)

    # 3. Capture-thread push() latency guard (< 0.1 ms per 10 ms block when numpy is available)
    if replay_clip.np is not None:
        blk = replay_clip.np.full(160, 0.1, dtype=replay_clip.np.float32)
        rb.push(blk)  # warmup
        t0 = time.perf_counter()
        for _ in range(200):
            rb.push(blk)
        avg_ms = ((time.perf_counter() - t0) * 1000.0) / 200.0
        assert avg_ms < 0.1, f"AudioRingBuffer.push(160) avg {avg_ms:.4f} ms exceeds 0.1 ms ceiling"

    # 4. TranscriptLogger.entries_since() monotonic window slicing & atomic WAV + TXT save
    cfg = gui_config.OverlayConfig(transcript_logging_enabled=True, transcript_autosave=False)
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        tl = text_format.TranscriptLogger(td_path)
        tl.add_words(["Old", "turn."], now=100.0, cfg=cfg, speaker_label="Alice", logging_enabled=True)
        tl.force_flush(cfg, logging_enabled=True)
        tl.add_words(["Recent", "quote."], now=200.0, cfg=cfg, speaker_label="Bob", logging_enabled=True)
        tl.force_flush(cfg, logging_enabled=True)
        tl.add_words(["Live", "pending"], now=205.0, cfg=cfg, speaker_label="Bob", logging_enabled=True)
        recent = tl.entries_since(180.0, include_pending=True)
        assert len(recent) == 2 and "Recent quote." in recent[0] and "Live pending" in recent[1]
        stale_cutoff = tl.entries_since(210.0, include_pending=True)
        assert stale_cutoff == [], f"Expected stale pending words to be excluded: {stale_cutoff}"
        tl.close()

        # Verify load_config() clamps replay_buffer_seconds (bool / under / over)
        for raw_val, expected in ((True, 60), (5, 15), (999, 120), ("bad", 60)):
            cfg_p = td_path / "cfg_replay_test.json"
            cfg_p.write_text(json.dumps({"replay_buffer_seconds": raw_val}), encoding="utf-8")
            loaded = gui_config.load_config(cfg_p)
            assert loaded.replay_buffer_seconds == expected, f"Expected {expected} for {raw_val!r}, got {loaded.replay_buffer_seconds}"

        pcm_wav = struct.pack("<h", 12000) * 16_000  # 1.0 s at 16 kHz
        fixed_dt = datetime.datetime(2026, 12, 24, 10, 15, 30)
        res1 = replay_clip.save_replay_clip_files(td_path / "clips", pcm_wav, recent, now_dt=fixed_dt)
        res2 = replay_clip.save_replay_clip_files(td_path / "clips", pcm_wav, recent, now_dt=fixed_dt)
        assert res1["wav_file"] == "clips/clip-20261224-101530.wav"
        assert res2["wav_file"] == "clips/clip-20261224-101530-1.wav"
        with wave.open(str(res1["wav_path"]), "rb") as wf:
            assert wf.getnchannels() == 1 and wf.getsampwidth() == 2 and wf.getframerate() == 16000 and wf.getnframes() == 16_000
        txt_saved = Path(str(res1["txt_path"])).read_text(encoding="utf-8")
        assert "Recent quote." in txt_saved and "Live pending" in txt_saved

    # 5. Quote Markdown formatter (zero em dashes)
    q_md = replay_clip.format_quote_markdown("[12:34:56] Rachel: Local GPU captions rock.")
    assert q_md == '> "Local GPU captions rock."\n> - Rachel (12:34:56)' and "\u2014" not in q_md


def test_catch_me_up_v2_1() -> None:
    import tempfile
    import unittest.mock
    import gui_config
    import transcript_analyzer as ta

    opts = ta.AnalysisOptions(provider="ollama", model="qwen3.5:9b", fast_no_think=True)

    # 1. Empty / short transcript (< 30 s and < 20 words) fails cleanly with actionable message
    for short_lines in ([], ["[12:00:00] Alice: Hello there."]):
        try:
            ta.validate_catch_me_up_lines(short_lines, opts, window_min=5)
            raise AssertionError(f"Expected ValueError for short_lines={short_lines!r}")
        except ValueError as exc:
            assert "Not enough recent speech" in str(exc)

    # 2. Valid >= 30 s transcript builds crisp 3-bullet prompts with zero em dashes
    sample_lines = [
        "[23:58:10] Alice: We need to decide whether to ship local GPU transcription before Friday.",
        "[23:59:20] Bob: Agreed, latency is already under twenty milliseconds on desktop GPUs.",
        "[00:00:15] Alice: Great, let us keep Ollama keep_alive at zero so VRAM stays free.",
    ]
    turns, first_ts, last_ts, wc = ta.validate_catch_me_up_lines(sample_lines, opts, window_min=5)
    assert len(turns) == 3 and first_ts == "23:58:10" and last_ts == "00:00:15" and wc >= 25
    sys_p, user_p = ta.build_catch_me_up_prompts(turns, window_min=5)
    assert "3 concise Markdown bullet" in sys_p and "\u2014" not in sys_p and "\u2014" not in user_p
    assert "Alice" in user_p and "Bob" in user_p

    # 3. Streaming run_catch_me_up passes keep_alive=0 and num_ctx=8192 without unloading ASR
    seen_tokens: list[str] = []
    seen_statuses: list[str] = []

    def _fake_stream(**kwargs):
        assert kwargs["keep_alive"] == 0 and kwargs["num_ctx"] == 8192
        cb = kwargs.get("on_token")
        if cb:
            cb("- **Topic:** Shipping local GPU captions.\n")
        return "- **Topic:** Shipping local GPU captions.\n"

    with unittest.mock.patch.object(ta, "_stream_chat_request", side_effect=_fake_stream):
        md = ta.run_catch_me_up(
            sample_lines,
            opts,
            window_min=5,
            on_status=seen_statuses.append,
            on_token=seen_tokens.append,
        )
    assert "Shipping local GPU captions" in md and len(seen_tokens) == 1 and len(seen_statuses) >= 2

    # 4. load_config() clamps recap_window_min (bool / under / over / invalid) + high-accuracy preset lookahead
    with tempfile.TemporaryDirectory() as td:
        for raw_val, expected in ((True, 5), (0, 1), (30, 30), (99, 30), ("bad", 5)):
            cfg_p = Path(td) / "cfg_recap_test.json"
            cfg_p.write_text(json.dumps({"recap_window_min": raw_val}), encoding="utf-8")
            loaded = gui_config.load_config(cfg_p)
            assert loaded.recap_window_min == expected, f"Expected {expected} for {raw_val!r}, got {loaded.recap_window_min}"
    for hi_preset in (
        "Best \u00b7 Cohere 2B (Multi)",
        "Verbatim \u00b7 TDT v3 FP32 (Multi)",
        "Alt \u00b7 Canary 1B v2 (Multi)",
    ):
        assert gui_config.MODEL_PRESETS[hi_preset]["right_frames"] == 16, f"Expected 160ms lookahead on {hi_preset}"
    for fast_preset in ("Fast \u00b7 Cohere Nano (Multi)", "Instant \u00b7 Live Only (EN)"):
        assert gui_config.MODEL_PRESETS[fast_preset]["right_frames"] == 8, f"Expected 80ms lookahead on {fast_preset}"


def test_keyword_watch_v2_1() -> None:
    import tempfile
    import gui_config
    import text_format

    # 1. Parsing: comments, commas, newlines, whitespace collapse, case-dedupe preserving canonical casing
    raw_terms = "# Watched terms\n@Brandonr91, $NVDA, NVIDIA\nnvidia, C++, AI, Parakeet ASR\n"
    terms = text_format.parse_keyword_watch_terms(raw_terms)
    assert terms == ["@Brandonr91", "$NVDA", "NVIDIA", "C++", "AI", "Parakeet ASR"], f"Unexpected terms: {terms}"

    # 2. Smart word & symbol boundaries + body_only speaker-prefix exclusion
    matcher = text_format.compile_keyword_watch(raw_terms + "Rachel\n")
    assert len(matcher) == 7
    # Speaker prefix "Rachel:" must NOT self-trigger "Rachel"; "rain" must NOT trigger "AI"; "@Brandonr9123" must NOT trigger "@Brandonr91"
    no_hits, no_spans = matcher.find_matches("[12:00:00] Rachel: Heavy rain outside for @Brandonr9123.", body_only=True)
    assert no_hits == [] and no_spans == [], f"Unexpected false-positive hits: {no_hits}"

    line_hit = "[12:00:05] Bob: Hey @Brandonr91 and Rachel, check $NVDA, C++!, and AI on Parakeet ASR."
    hits, spans = matcher.find_matches(line_hit, body_only=True)
    assert hits == ["@Brandonr91", "Rachel", "$NVDA", "C++", "AI", "Parakeet ASR"], f"Unexpected hits: {hits}"
    assert [line_hit[s:e] for s, e in spans] == ["@Brandonr91", "Rachel", "$NVDA", "C++", "AI", "Parakeet ASR"]

    # Cross-boundary prefix-shadowing regression ("C, C++", "C++, C++20", Unicode Hebrew/accented words)
    shadow_m = text_format.compile_keyword_watch("C, C++, C++20, AI, AI?, AI? Yes, שלום, café")
    sh1, sp1 = shadow_m.find_matches("[12:00:06] LongSpeakerHandleName_38Chars_Test: I write C++20 and C++ and C code, AI? Yes, שלום at café!", body_only=True)
    assert sh1 == ["C++20", "C++", "C", "AI? Yes", "שלום", "café"], f"Prefix shadowing regression: {sh1}"
    assert len(sp1) == 6
    # Verify non-ASCII whole-word boundary ("שלום" does not match inside "שלוםרב", "C" does not match "Cat")
    sh_no, _ = shadow_m.find_matches("[12:00:07] Alice: Saw a Cat and שלוםרב and cafés.", body_only=True)
    assert sh_no == [], f"Expected zero partial-word hits, got {sh_no}"

    # 3. 60-keyword prefix-trie latency benchmark (< 0.05 ms/call CI ceiling; typically < 0.008 ms locally)
    many_raw = "\n".join([f"keyword_topic_{i}" for i in range(55)] + ["@Brandonr91", "$NVDA", "NVIDIA", "Parakeet", "Cohere"])
    many_matcher = text_format.compile_keyword_watch(many_raw)
    assert len(many_matcher) == 60
    bench_line = "[21:15:42] Speaker 1: Yesterday we compared Parakeet latency against other models while watching $NVDA."
    t0 = time.perf_counter()
    for _ in range(400):
        b_hits, _ = many_matcher.find_matches(bench_line, body_only=True)
    avg_ms = ((time.perf_counter() - t0) * 1000.0) / 400.0
    assert b_hits == ["Parakeet", "$NVDA"] and avg_ms < 0.05, f"KeywordWatchMatcher too slow: {avg_ms:.4f} ms/call"

    # 4. Zero-spam Pass 1 -> Pass 2 turn dedupe + per-keyword monotonic cooldown
    tracker = text_format.KeywordAlertTracker()
    # Turn 10 Pass 1 hears "NVIDIA"
    t1 = tracker.check_turn(10, "[12:01:00] Alice: Buying NVIDIA today.", matcher=matcher, cooldown_s=30.0, now=100.0)
    assert t1 == ["NVIDIA"]
    # Turn 10 Pass 2 polishes punctuation -> same keyword "NVIDIA" suppressed, newly refined "$NVDA" fires!
    t1_p2 = tracker.check_turn(
        10,
        "[12:01:00] Alice: Buying NVIDIA ($NVDA) today!",
        matcher=matcher,
        cooldown_s=30.0,
        now=100.2,
    )
    assert t1_p2 == ["$NVDA"], f"Expected only newly uncovered keyword on Pass 2, got {t1_p2}"
    # Turn 11 10s later (< 30s cooldown) repeats "NVIDIA" -> suppressed by cooldown
    t2 = tracker.check_turn(11, "[12:01:10] Bob: NVIDIA looks strong.", matcher=matcher, cooldown_s=30.0, now=110.0)
    assert t2 == []
    # Turn 12 31s after first alert -> fires again
    t3 = tracker.check_turn(12, "[12:01:31] Bob: NVIDIA breaking out.", matcher=matcher, cooldown_s=30.0, now=131.0)
    assert t3 == ["NVIDIA"]
    tracker.reset()
    t4 = tracker.check_turn(10, "[12:02:00] Alice: Buying NVIDIA again.", matcher=matcher, cooldown_s=30.0, now=132.0)
    assert t4 == ["NVIDIA"]

    # 5. Single tray.showMessage call-site invariant in overlay_app.py + load_config() clamping
    ov_src = (REPO_ROOT / "src" / "rhythm_asr" / "app" / "controller.py").read_text(encoding="utf-8")
    assert ov_src.count("self.tray.showMessage(") == 1, "overlay_app.py must route all tray alerts through _notify_tray()"
    with tempfile.TemporaryDirectory() as td:
        for raw_val, expected in ((True, 30), (1, 5), (999, 300), ("bad", 30)):
            cfg_p = Path(td) / "cfg_kw_test.json"
            cfg_p.write_text(json.dumps({"keyword_watch_cooldown_s": raw_val}), encoding="utf-8")
            loaded = gui_config.load_config(cfg_p)
            assert loaded.keyword_watch_cooldown_s == expected, f"Expected {expected} for {raw_val!r}, got {loaded.keyword_watch_cooldown_s}"


def test_overlay_word_highlights() -> None:
    import gui_config
    import text_format
    import web_bridge

    # 1. Zero-cost OFF path
    sample = "The Strait of Hormuz saw 11% traffic from IRGC and Polymarket today."
    assert text_format.compute_overlay_highlights(sample) == ()

    # 2. Entities, proper nouns, acronyms, numbers, & active vocab terms
    vocab_rules = text_format.parse_custom_vocab("poly market => Polymarket")
    vterms = text_format.extract_vocab_highlight_terms(vocab_rules)
    assert "Polymarket" in vterms
    ent_spans = text_format.compute_overlay_highlights(
        sample, entities=True, vocab_terms=vterms
    )
    ent_texts = {sample[s.start : s.end] for s in ent_spans}
    assert all(s.kind == "entity" for s in ent_spans)
    assert "Strait of Hormuz" in ent_texts
    assert "11%" in ent_texts
    assert "IRGC" in ent_texts
    assert "Polymarket" in ent_texts
    assert "The" not in ent_texts

    # 3. Subtle Bionic noun contrast + trailing-word anti-flicker guard
    noun_line = "The company will launch a new rocket"
    noun_spans_live = text_format.compute_overlay_highlights(
        noun_line, nouns=True, skip_trailing_word=True
    )
    noun_live_words = {noun_line[s.start : s.end] for s in noun_spans_live}
    assert "company" in noun_live_words
    assert "rocket" not in noun_live_words, "Trailing unpunctuated word must be skipped to prevent live flicker"
    assert not ({"The", "will", "launch", "a", "new"} & noun_live_words)

    noun_line_done = "The company will launch a new rocket."
    noun_spans_done = text_format.compute_overlay_highlights(
        noun_line_done, nouns=True, skip_trailing_word=True
    )
    noun_done_words = {noun_line_done[s.start : s.end] for s in noun_spans_done}
    assert "company" in noun_done_words and "rocket" in noun_done_words

    # 4. Keyword Watch + all 3 modes stacked simultaneously (priority: keyword > entity > noun)
    kw_m = text_format.compile_keyword_watch("Polymarket\nHormuz")
    stacked = text_format.compute_overlay_highlights(
        sample,
        entities=True,
        nouns=True,
        keywords=True,
        keyword_matcher=kw_m,
        vocab_terms=vterms,
        skip_trailing_word=False,
    )
    # Strictly sorted and non-overlapping
    for a, b in zip(stacked, stacked[1:]):
        assert a.end <= b.start, f"Overlapping highlight spans: {a} vs {b}"
    by_txt = {sample[s.start : s.end]: s.kind for s in stacked}
    assert by_txt.get("Polymarket") == "keyword", f"Expected keyword priority over entity/noun, got {by_txt}"
    assert by_txt.get("Hormuz") == "keyword"
    assert by_txt.get("11%") == "entity"
    assert by_txt.get("IRGC") == "entity"
    assert by_txt.get("traffic") == "noun"

    # 5. Config validation & cross-surface parity (Qt, Web Bridge, Web PWA, OBS)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "hl_cfg.json"
        p.write_text(
            json.dumps(
                {
                    "overlay_highlight_entities": True,
                    "overlay_highlight_nouns": "bad",
                    "overlay_highlight_keywords": True,
                    "overlay_highlight_entity_color": "#7dd3fc",
                    "overlay_highlight_keyword_color": "not-a-color",
                }
            ),
            encoding="utf-8",
        )
        cfg = gui_config.load_config(p)
        assert cfg.overlay_highlight_entities is True
        assert cfg.overlay_highlight_nouns is False
        assert cfg.overlay_highlight_keywords is True
        assert cfg.overlay_highlight_entity_color == "#FF7DD3FC"
        assert cfg.overlay_highlight_keyword_color == "#FFFFB84D"

    clean, errs = web_bridge.sanitize_config_patch(
        {
            "overlay_highlight_entities": True,
            "overlay_highlight_nouns": True,
            "overlay_highlight_keywords": True,
            "overlay_highlight_entity_color": "#38bdf8",
            "overlay_highlight_keyword_color": "bad",
        }
    )
    assert clean["overlay_highlight_entity_color"] == "#FF38BDF8"
    assert any("overlay_highlight_keyword_color" in e for e in errs)

    qt_sw = (REPO_ROOT / "src" / "rhythm_asr" / "ui" / "settings_window.py").read_text(encoding="utf-8")
    web_st = (REPO_ROOT / "web" / "src" / "components" / "SettingsTab.tsx").read_text(encoding="utf-8")
    web_obs = (REPO_ROOT / "web" / "src" / "obs.ts").read_text(encoding="utf-8")
    for k in (
        "overlay_highlight_entities",
        "overlay_highlight_nouns",
        "overlay_highlight_keywords",
        "overlay_highlight_entity_color",
        "overlay_highlight_keyword_color",
    ):
        assert k in qt_sw and k in web_st, f"Missing {k} cross-surface UI parity"
    assert "overlay_highlight_nouns" in web_obs and "overlay_highlight_entity_color" in web_obs

    # 6. Round-1 audit edge cases: trailing commas, case-insensitive units, accented Latin,
    #    sentence-initial multi-word entities, RTL Bidi bypass, and outgoing roll-up stability
    edge_num = "In 2026, 16GB RAM ran at 3.5GHz and cost $200, total."
    num_hits = {edge_num[s.start : s.end] for s in text_format.compute_overlay_highlights(edge_num, entities=True)}
    assert {"2026", "16GB", "3.5GHz", "$200"} <= num_hits, f"Unexpected number entity hits: {num_hits}"
    assert not any(t.endswith(",") for t in num_hits), f"Trailing comma swallowed in {num_hits}"

    edge_acc = "New York City visited Café in München and São Paulo with José."
    acc_hits = {edge_acc[s.start : s.end] for s in text_format.compute_overlay_highlights(edge_acc, entities=True)}
    assert {"New York City", "Café", "München", "São Paulo", "José"} <= acc_hits, f"Unexpected accented/init hits: {acc_hits}"

    ov_widget_src = (REPO_ROOT / "src" / "rhythm_asr" / "app" / "overlay_widget.py").read_text(encoding="utf-8")
    assert "def _has_rtl(" in ov_widget_src and "is_live_block=False" in ov_widget_src
    assert "spSig" not in web_obs, "obs.ts lineSignature must not depend on spans (would break roll-up)"
    print("[ok] Overlay word highlights verified (Entities, Bionic Nouns, Keyword Watch, stacking, parity, edge cases)")
