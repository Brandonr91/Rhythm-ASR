"""Live dual-language subtitles, 4-view stacked translation layout, and translator batch 3 tests."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest.mock
from pathlib import Path

from tests._helpers import REPO_ROOT


def test_dual_subtitles_v2_1() -> None:
    import tempfile
    import threading
    import unittest.mock
    import gui_config
    import text_format
    import transcript_analyzer as ta

    # 1. Dual-line CaptionBuffer rendering + min 2 lines floor when dual_subtitles_enabled=True
    cfg = gui_config.OverlayConfig(
        dual_subtitles_enabled=True,
        source_language="es",
        target_language="en",
        max_lines=1,
        max_chars=60,
        speaker_id_enabled=True,
        speaker_show_on_overlay=True,
    )
    buf = text_format.CaptionBuffer()
    s0 = buf.current_seq()
    buf.add(["Hola", "amigos", "hoy."], "", cfg, now=1.0, speaker_id="Speaker 1")
    e0 = buf.current_seq()
    assert buf.set_span_translation(s0, e0, "Hello friends today.", "en") is True
    dlines = buf.display_lines(cfg, resolve_name=lambda s: "Carlos")
    assert len(dlines) == 2, f"Expected 2 lines (original + translation) even at max_lines=1, got {dlines}"
    assert dlines[0].is_translation is False and "Carlos:" in dlines[0].speaker_prefix and "Hola amigos hoy." in dlines[0].text
    assert dlines[1].is_translation is True and dlines[1].speaker_prefix == "" and dlines[1].text == "Hello friends today."

    # 2. TranscriptLogger set_entry_translation preserves _group_records parity & TranscriptAnalyzer parsing
    with tempfile.TemporaryDirectory() as td:
        tl = text_format.TranscriptLogger(Path(td))
        tl.add_words(["Shalom", "aleichem", "everyone."], now=10.0, cfg=cfg, speaker_label="Rachel", logging_enabled=True)
        fl = tl.force_flush(cfg, logging_enabled=True)
        assert fl is not None
        idx, _ = fl
        updated_line = tl.set_entry_translation(idx, "Peace [upon] you everyone.", "en", cfg)
        assert updated_line is not None and "[EN: Peace (upon) you everyone.]" in updated_line
        assert tl.entries == text_format.TranscriptLogger._group_records(tl._records)
        parsed_turns = ta.parse_transcript_lines(tl.entries)
        assert len(parsed_turns) == 1 and parsed_turns[0].speaker == "Rachel" and "[EN: Peace (upon) you everyone.]" in parsed_turns[0].text

        # Speaker-less entry (`speaker_id_enabled=False`) must NOT misparse `[EN:` as a speaker label
        cfg_nosp = gui_config.OverlayConfig(dual_subtitles_enabled=True, speaker_id_enabled=False)
        tl2 = text_format.TranscriptLogger(Path(td))
        tl2.add_words(["Hola", "amigos", "hoy."], now=20.0, cfg=cfg_nosp, speaker_label="", logging_enabled=True)
        fl2 = tl2.force_flush(cfg_nosp, logging_enabled=True)
        assert fl2 is not None
        idx2, _ = fl2
        nosp_line = tl2.set_entry_translation(idx2, "Hello friends today.", "en", cfg_nosp)
        assert nosp_line == "[12:00:00]" or (nosp_line is not None and "Hola amigos hoy. [EN: Hello friends today.]" in nosp_line)
        assert text_format.extract_log_speaker(nosp_line) == ""
        body_off = text_format.extract_log_body_offset(nosp_line)
        assert nosp_line[body_off:].startswith("Hola amigos hoy.")
        parsed_nosp = ta.parse_transcript_lines([nosp_line])
        assert len(parsed_nosp) == 1 and parsed_nosp[0].speaker == "Unknown" and parsed_nosp[0].text.startswith("Hola amigos hoy.")

        # Keyword Watch ignores `[UK: ` / `[IT: ` / `[AR: ` metadata openers while still matching body & translation content
        kw_uk = text_format.compile_keyword_watch("UK, amigos")
        uk_line = "[12:00:05] Hola amigos hoy. [UK: Привіт друзі сьогодні.]"
        hits_uk, _ = kw_uk.find_matches(uk_line, body_only=True)
        assert hits_uk == ["amigos"], f"Expected only ['amigos'] (no false positive on [UK: opener), got {hits_uk}"
        uk_real = "[12:00:06] Hola hoy. [UK: Велика Британія UK сьогодні.]"
        hits_uk2, _ = kw_uk.find_matches(uk_real, body_only=True)
        assert hits_uk2 == ["UK"], f"Expected real UK mention inside translation to match, got {hits_uk2}"
        tl.close()
        tl2.close()

    # 3. translate_utterance_llm skips same-language pairs, wraps <utterance>, preserves unbalanced inner quotes, strips outer balanced quotes/em dashes/brackets
    assert ta.translate_utterance_llm("Hello world", source_lang="en", target_lang="en") == ""
    captured_prompts: list[str] = []

    def _mock_chat(**kwargs):
        captured_prompts.append(str(kwargs.get("user_prompt", "")))
        return '"Peace \u2014 [upon] you"'

    with unittest.mock.patch.object(ta, "_stream_chat_request", side_effect=_mock_chat):
        tr_out = ta.translate_utterance_llm("Shalom?", source_lang="he", target_lang="en", model="qwen3.5:9b")
        assert tr_out == "Peace - (upon) you" and "\u2014" not in tr_out
        assert captured_prompts and "<utterance>\nShalom?\n</utterance>" in captured_prompts[0]
    with unittest.mock.patch.object(ta, "_stream_chat_request", return_value='He said "hello"'):
        tr_q = ta.translate_utterance_llm("El dijo hola", source_lang="es", target_lang="en", model="qwen3.5:9b")
        assert tr_q == 'He said "hello"', f"Unbalanced trailing quote stripped: {tr_q!r}"

    # 3b. Cohere tokenizer falls back to <|unklang|> for untrained reserved ISO tokens (<|he|>, <|yi|>, <|ru|>, <|uk|>)
    try:
        import cohere_refiner as cr_mod
    except ImportError:
        cr_mod = None
    if cr_mod is not None:
        with tempfile.TemporaryDirectory() as td_coh:
            tok_p = Path(td_coh) / "tokenizer.json"
            tok_p.write_text(
                json.dumps(
                    {
                        "model": {"vocab": {"\u2581": 0}},
                        "added_tokens": [
                            {"id": 1, "content": "<|nospeech|>", "special": True},
                            {"id": 2, "content": "<|startofcontext|>", "special": True},
                            {"id": 3, "content": "<|endoftext|>", "special": True},
                            {"id": 4, "content": "<|startoftranscript|>", "special": True},
                            {"id": 5, "content": "<|pnc|>", "special": True},
                            {"id": 6, "content": "<|clean|>", "special": True},
                            {"id": 7, "content": "<|unklang|>", "special": True},
                            {"id": 8, "content": "<|en|>", "special": True},
                            {"id": 9, "content": "<|es|>", "special": True},
                            {"id": 10, "content": "<|he|>", "special": True},
                            {"id": 11, "content": "<|yi|>", "special": True},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            ctok = cr_mod._CohereTokenizer(tok_p)
            assert ctok.build_prompt_ids("es")[-1] == 9
            assert ctok.build_prompt_ids("he")[-1] == 7, "Untrained <|he|> must fall back to <|unklang|>"
            assert ctok.build_prompt_ids("yi")[-1] == 7, "Untrained <|yi|> must fall back to <|unklang|>"

    # 4. TranscriptRefiner Canary AST (via TextResultsAsrAdapter .asr._tokens) vs Local LLM routing + epoch fencing
    try:
        import numpy as np
        import refiner as ref_mod
    except ImportError:
        np = None
        ref_mod = None
    if np is not None and ref_mod is not None:
        r_test = ref_mod.TranscriptRefiner(
            source_language="es",
            dual_subtitles_enabled=True,
            target_language="en",
            dual_translator="auto",
            llm_translate_fn=lambda txt, s, t: f"LLM({s}->{t}): {txt}",
        )

        # Mirror real onnx_asr TextResultsAsrAdapter where _tokens lives on .asr._tokens and includes reserved <|he|>/<|yi|>
        class _FakeInnerCanary:
            _tokens = {
                "<|es|>": 1,
                "<|fr|>": 2,
                "<|en|>": 3,
                "<|unklang|>": 4,
                "<|he|>": 5,
                "<|yi|>": 6,
            }

        class _FakeCanaryAdapter:
            def __init__(self) -> None:
                self.asr = _FakeInnerCanary()
                self.calls: list[tuple[str | None, str | None]] = []

            def recognize(self, audio, sample_rate=16000, language=None, target_language=None):
                self.calls.append((language, target_language))
                return "Buenos dias" if target_language == "es" else "Good morning"

        fake_c = _FakeCanaryAdapter()
        r_test._model = fake_c
        r_test.active_model = "canary-1b"
        dummy_pcm = np.zeros(16000, dtype=np.float32)
        assert r_test.refine_audio(dummy_pcm) == "Buenos dias"
        tr_ast, tr_code = r_test.translate_turn(dummy_pcm, "Buenos dias")
        assert (tr_ast, tr_code) == ("Good morning", "en")
        assert fake_c.calls == [("es", "es"), ("es", "en")]

        # Non-Canary language (Hebrew "he" -> "en") MUST skip placeholder <|he|> in Canary vocab and route to Local LLM
        r_test.configure(source_language="he", target_language="en", dual_translator="auto")
        tr_llm, tr_code2 = r_test.translate_turn(dummy_pcm, "Shalom")
        assert (tr_llm, tr_code2) == ("LLM(he->en): Shalom", "en")
        assert len(fake_c.calls) == 2, "Canary AST must not be called for untrained language 'he'"

        # Non-English to Non-English ("es" -> "fr") MUST skip Canary AST (trained only on X<->en) and route to Local LLM
        r_test.configure(source_language="es", target_language="fr", dual_translator="auto")
        tr_es_fr, tr_code3 = r_test.translate_turn(dummy_pcm, "Buenos dias")
        assert (tr_es_fr, tr_code3) == ("LLM(es->fr): Buenos dias", "fr")

        # Dedicated async LLM worker & epoch fencing on bump_epoch()
        done_evt = threading.Event()
        got_async: list[tuple[int, str, str]] = []
        r_test.on_translated = lambda idx, txt, lg: (got_async.append((idx, txt, lg)), done_evt.set())
        assert r_test.submit_text_translation(7, "Hola mundo") is True
        assert done_evt.wait(timeout=2.0) and got_async == [(7, "LLM(es->fr): Hola mundo", "fr")]

        # Issue #24 regression: dual ON -> dual OFF -> dual ON must NEVER poison _epoch_cancel_evt
        # or silently drop subsequent translations, and changing target_language must allow re-translating.
        r_test.configure(dual_subtitles_enabled=False)
        assert not r_test._epoch_cancel_evt.is_set(), "_stop_tr_worker must never set Pass 2 _epoch_cancel_evt"
        r_test.configure(dual_subtitles_enabled=True, target_language="ja")
        done_evt.clear()
        got_async.clear()
        # Pre-set cancel_evt must be rejected without poisoning _translated_src_norm
        stale_ce = threading.Event()
        stale_ce.set()
        assert r_test._enqueue_llm_translation(7, "Hola mundo", r_test.current_epoch(), stale_ce) is False
        assert 7 not in r_test._translated_src_norm
        assert r_test.submit_text_translation(7, "Hola mundo") is True
        assert done_evt.wait(timeout=2.0) and got_async == [(7, "LLM(es->ja): Hola mundo", "ja")]

        # Slow unwinding _tr_thread during toggle OFF -> immediate toggle ON must still spawn a fresh worker
        entered_slow = threading.Event()
        release_slow = threading.Event()
        orig_llm_fn = r_test.llm_translate_fn
        def _slow_then_fast(txt: str, s: str, t: str, ce: threading.Event | None = None) -> str:
            if txt == "Slow turn":
                entered_slow.set()
                release_slow.wait(timeout=2.5)
                return ""
            return f"LLM({s}->{t}): {txt}"
        r_test.llm_translate_fn = _slow_then_fast
        r_test._llm_fn_sig_cache = None
        done_evt.clear()
        got_async.clear()
        assert r_test.submit_text_translation(8, "Slow turn") is True
        assert entered_slow.wait(timeout=1.0)
        # Toggle OFF while slow thread is still blocked (outliving join), then toggle ON immediately
        r_test.configure(dual_subtitles_enabled=False)
        r_test.configure(dual_subtitles_enabled=True, target_language="de")
        assert r_test.submit_text_translation(9, "Fast recovery") is True
        assert done_evt.wait(timeout=2.0) and got_async == [(9, "LLM(es->de): Fast recovery", "de")]
        release_slow.set()
        r_test.llm_translate_fn = orig_llm_fn
        r_test._llm_fn_sig_cache = None

        ep_before = r_test.current_epoch()
        assert r_test.bump_epoch() == ep_before + 1
        r_test.stop()

    # Inline live caption target-language picker parity (#24)
    app_src = (REPO_ROOT / "web" / "src" / "App.tsx").read_text(encoding="utf-8")
    assert 'id="caption-target-lang"' in app_src and "SUBTITLE_LANG_OPTIONS" in app_src

    # 5. load_config() normalizes invalid source_language, target_language, dual_translator safely
    with tempfile.TemporaryDirectory() as td:
        cfg_p = Path(td) / "cfg_dual_test.json"
        cfg_p.write_text(
            json.dumps({"source_language": "INVALID", "target_language": "auto", "dual_translator": "bad"}),
            encoding="utf-8",
        )
        loaded = gui_config.load_config(cfg_p)
        assert loaded.source_language == "en" and loaded.target_language == "en" and loaded.dual_translator == "auto"


def test_translate_stacked_layout_v2_3() -> None:
    """Single Translate toggle + 4 translation_view tabs + dual-doc saving + 13px browser caption font."""
    import tempfile
    import threading
    import gui_config
    import text_format
    import web_bridge

    # 1. Config parity: translation_view normalized & fail-closed in web_bridge, zero bilingual fields
    assert not hasattr(gui_config.OverlayConfig(), "translation_mode")
    assert not hasattr(gui_config.OverlayConfig(), "target_language_secondary")
    with tempfile.TemporaryDirectory() as td:
        cfg_p = Path(td) / "cfg_trview.json"
        cfg_p.write_text(json.dumps({"translation_view": "INVALID"}), encoding="utf-8")
        assert gui_config.load_config(cfg_p).translation_view == "per_turn"
        cfg_p.write_text(json.dumps({"translation_view": "SPLIT_DOCS"}), encoding="utf-8")
        assert gui_config.load_config(cfg_p).translation_view == "split_docs"
    clean_v, errs_v = web_bridge.sanitize_config_patch({"translation_view": "translation_only"})
    assert not errs_v and clean_v == {"translation_view": "translation_only"}
    _, errs_vbad = web_bridge.sanitize_config_patch({"translation_view": "bilingual"})
    assert errs_vbad, "Invalid translation_view must fail closed"

    # 2. CaptionBuffer.translation_blocks() + display_lines() across translation_view modes
    cfg = gui_config.OverlayConfig(
        dual_subtitles_enabled=True,
        target_language="es",
        translation_view="per_turn",
        max_lines=1,
        speaker_id_enabled=True,
        speaker_show_on_overlay=True,
    )
    buf = text_format.CaptionBuffer()
    s0 = buf.current_seq()
    buf.add(["Hello", "everyone."], "", cfg, now=1.0, speaker_id="Speaker 1")
    e0 = buf.current_seq()
    assert buf.set_span_translation(s0, e0, "Hola a todos.", "es") is True
    # Finalized same-language turn (no separate translation -> seamless pass-through)
    s1 = buf.current_seq()
    buf.add(["Buenos", "dias."], "", cfg, now=1.5, speaker_id="Speaker 1")
    e1 = buf.current_seq()
    # Active unfinalized live words
    buf.add(["Now", "air"], "brakes", cfg, now=2.0, speaker_id="Speaker 1")
    blocks = buf.translation_blocks(cfg, resolve_name=lambda s: "Alice", finalized_before_seq=e1)
    assert len(blocks["turns"]) == 2
    assert blocks["turns"][0]["native"] == "Hello everyone." and blocks["turns"][0]["translated"] == "Hola a todos."
    assert blocks["turns"][1]["native"] == "Buenos dias." and blocks["turns"][1]["translated"] == ""
    assert len(blocks["translated"]) == 2
    assert blocks["translated"][0]["text"] == "Hola a todos." and blocks["translated"][0]["is_passthrough"] is False
    assert blocks["translated"][1]["text"] == "Buenos dias." and blocks["translated"][1]["is_passthrough"] is True
    assert blocks["live"] is not None and "Now air brakes" in blocks["live"]["text"]
    assert blocks["live"]["speaker_prefix"] == "Alice: "

    # translation_only on Desktop Overlay replaces Line 1 with translated text and relaxes min_lines to 1
    cfg_to = gui_config.OverlayConfig(
        dual_subtitles_enabled=True,
        target_language="es",
        translation_view="translation_only",
        max_lines=1,
        speaker_id_enabled=True,
        speaker_show_on_overlay=True,
    )
    buf_to = text_format.CaptionBuffer()
    ts0 = buf_to.current_seq()
    buf_to.add(["Hello", "everyone."], "", cfg_to, now=1.0, speaker_id="Speaker 1")
    te0 = buf_to.current_seq()
    assert buf_to.set_span_translation(ts0, te0, "Hola a todos.", "es") is True
    dl_to = buf_to.display_lines(cfg_to, resolve_name=lambda s: "Alice")
    assert len(dl_to) == 1 and dl_to[0].text == "Hola a todos." and dl_to[0].speaker_prefix == "Alice: "

    # 3. Dual-document save: session.txt (Original Master) + session.<lang>.txt (Translation Doc w/ pass-through)
    with tempfile.TemporaryDirectory() as td:
        tl = text_format.TranscriptLogger(Path(td))
        tl.add_words(["Shalom", "aleichem."], now=10.0, cfg=cfg, speaker_label="Rachel", logging_enabled=True)
        fl1 = tl.force_flush(cfg, logging_enabled=True)
        assert fl1 is not None
        tl.set_entry_translation(fl1[0], "Peace unto you.", "en", cfg)
        tl.add_words(["Already", "in", "target."], now=30.0, cfg=cfg, speaker_label="Rachel", logging_enabled=True)
        fl2 = tl.force_flush(cfg, logging_enabled=True)
        assert fl2 is not None
        cfg_save = gui_config.OverlayConfig(dual_subtitles_enabled=True, target_language="en", dual_log_translations=True)
        master_p = tl.save_to_file(Path(td) / "meeting.txt", cfg_save, bind_session=True, include_pending=False)
        tr_p = tl.last_translation_file
        assert tr_p is not None and tr_p.name == "meeting.en.txt" and tr_p.is_file()
        master_txt = master_p.read_text(encoding="utf-8")
        tr_txt = tr_p.read_text(encoding="utf-8")
        assert "Shalom aleichem." in master_txt and "[EN:" not in master_txt
        assert "Peace unto you." in tr_txt and "Already in target." in tr_txt and "Shalom" not in tr_txt
        # Filename aliasing guard: saving directly to meeting.en.txt must NEVER overwrite master with translation
        alias_master = tl.save_to_file(Path(td) / "meeting.en.txt", cfg_save, bind_session=False, include_pending=False)
        alias_tr = tl.last_translation_file
        assert alias_tr is not None and alias_tr != alias_master and alias_tr.name == "meeting.en.translated.txt"
        assert "Shalom aleichem." in alias_master.read_text(encoding="utf-8")
        assert "Peace unto you." in alias_tr.read_text(encoding="utf-8")

        # 3b. Unified grouped-paragraph translation: replaces older sub-chunk translations cleanly
        tl_grp = text_format.TranscriptLogger(Path(td))
        fl_g0 = tl_grp.add_words(["The", "hunters", "graze", "now."], now=10.0, cfg=cfg, speaker_label="Speaker 1", logging_enabled=True)
        g0 = fl_g0[0] if fl_g0 else tl_grp.force_flush(cfg, logging_enabled=True)
        assert g0 is not None
        u0, s0_i, e0_i = tl_grp.set_group_translation(g0[0], "הציידים רועים עכשיו.", "he", cfg)
        assert u0 is not None and (s0_i, e0_i) == (0, 0)
        fl_g1 = tl_grp.add_words(["Just", "over", "the", "line."], now=13.0, cfg=cfg, speaker_label="Speaker 1", logging_enabled=True)
        g1 = fl_g1[0] if fl_g1 else tl_grp.force_flush(cfg, logging_enabled=True)
        assert g1 is not None
        span_info = tl_grp.get_group_span_and_text(g1[0])
        assert span_info is not None and span_info[0] == 0 and span_info[1] == 1
        assert "The hunters graze now." in span_info[2] and "Just over the line." in span_info[2]
        u1, s1_i, e1_i = tl_grp.set_group_translation(g1[0], "הציידים רועים עכשיו ממש מעבר לקו.", "he", cfg)
        assert u1 is not None and (s1_i, e1_i) == (0, 1)
        grouped_lines = tl_grp.entries
        assert len(grouped_lines) == 1
        assert grouped_lines[0].count("[HE:") == 1
        assert "[HE: הציידים רועים עכשיו ממש מעבר לקו.]" in grouped_lines[0]
        # Dual-doc translation must emit ONLY the unified group translation (zero English prefix)
        orig_docs, tr_docs = tl_grp._group_records_dual_docs(tl_grp._records)
        assert len(orig_docs) == 1 and len(tr_docs) == 1
        assert "The hunters" not in tr_docs[0] and "הציידים רועים עכשיו ממש מעבר לקו." in tr_docs[0]
        # Speaker split atomically clears group_translation on g1 while preserving g0's original translation
        assert tl_grp.replace_entry_speaker(g1[0], "Speaker 2", cfg) is not None
        assert tl_grp._records[g1[0]].group_translation == "" and tl_grp._records[g1[0]].group_translation_start == -1
        split_lines = tl_grp.entries
        assert len(split_lines) == 2 and "[HE: הציידים רועים עכשיו.]" in split_lines[0]
        # Remap merging a multi-chunk Speaker 2 paragraph into Speaker 1 preserves BOTH group translations
        fl_g2 = tl_grp.add_words(["And", "one", "more", "chunk."], now=15.0, cfg=cfg, speaker_label="Speaker 2", logging_enabled=True)
        g2 = fl_g2[0] if fl_g2 else tl_grp.force_flush(cfg, logging_enabled=True)
        assert g2 is not None
        assert tl_grp.set_group_translation(g2[0], "ממש מעבר לקו ועוד חלק.", "he", cfg)[0] is not None
        assert tl_grp.remap_speaker("Speaker 2", "Speaker 1", cfg) is True
        merged_lines = tl_grp.entries
        assert len(merged_lines) == 1
        assert "הציידים רועים עכשיו." in merged_lines[0] and "ממש מעבר לקו ועוד חלק." in merged_lines[0]
        _, merged_tr_docs = tl_grp._group_records_dual_docs(tl_grp._records)
        assert len(merged_tr_docs) == 1
        assert "הציידים רועים עכשיו." in merged_tr_docs[0] and "ממש מעבר לקו ועוד חלק." in merged_tr_docs[0]
        # set_entry_translation directly overwriting a record must clear any prior group_translation
        assert tl_grp.set_group_translation(g2[0], "תרגום קבוצתי.", "he", cfg)[0] is not None
        assert tl_grp.set_entry_translation(g2[0], "תרגום חדש.", "he", cfg) is not None
        assert tl_grp._records[g2[0]].group_translation == ""

        # 3d. Sentence-aware paragraph grouping: soft 65-word cap at sentence end, 110-word hard cap mid-sentence
        tl_sent = text_format.TranscriptLogger(Path(td))
        w58_mid = " ".join(f"word{i}" for i in range(56)) + " and despite"
        w20_cont = "being a newly formed battalion " + " ".join(f"tail{i}" for i in range(14)) + "."
        w15_next = "Great game and " + " ".join(f"next{i}" for i in range(11)) + "."
        tl_sent._records = [
            text_format.TranscriptEntry(stamp="15:18:15", speaker="Speaker 1", text=w58_mid, created_t=10.0, started_t=1.0),
            text_format.TranscriptEntry(stamp="15:18:43", speaker="Speaker 1", text=w20_cont, created_t=18.0, started_t=12.0),
            text_format.TranscriptEntry(stamp="15:18:55", speaker="Speaker 1", text=w15_next, created_t=25.0, started_t=20.0),
        ]
        sent_grouped = tl_sent.entries
        assert len(sent_grouped) == 2, f"Mid-sentence 58+20=78 words must stay merged; post-period must split: {len(sent_grouped)}"
        assert "and despite being a newly formed battalion" in sent_grouped[0]
        assert "Great game and" in sent_grouped[1]
        assert tl_sent._group_records(tl_sent._records) == sent_grouped
        orig_s, _tr_s = tl_sent._group_records_dual_docs(tl_sent._records)
        assert len(orig_s) == 2 and "and despite being a newly formed battalion" in orig_s[0]
        sp_span = tl_sent.get_group_span_and_text(1)
        assert sp_span is not None and sp_span[0] == 0 and sp_span[1] == 1
        # Hard cap (110 words) still prevents unbounded walls of text when no punctuation appears
        w60_unp = " ".join(f"run{i}" for i in range(60))
        w55_unp = " ".join(f"more{i}" for i in range(55))
        tl_sent._records = [
            text_format.TranscriptEntry(stamp="15:19:00", speaker="Speaker 1", text=w60_unp, created_t=10.0, started_t=1.0),
            text_format.TranscriptEntry(stamp="15:19:20", speaker="Speaker 1", text=w55_unp, created_t=18.0, started_t=12.0),
        ]
        tl_sent._invalidate_grouped_cache()
        assert len(tl_sent.entries) == 2, "Mid-sentence >110 words must still break at GROUP_HARD_MAX_WORDS"
        # Caseless RTL scripts (Hebrew/Yiddish/Arabic) must respect clean 65-word break after '.'
        he_58 = " ".join(["שלום"] * 58) + "."
        he_12 = " ".join(["עולם"] * 12) + "."
        tl_sent._records = [
            text_format.TranscriptEntry(stamp="15:20:00", speaker="Speaker 1", text=he_58, created_t=10.0, started_t=1.0),
            text_format.TranscriptEntry(stamp="15:20:10", speaker="Speaker 1", text=he_12, created_t=15.0, started_t=12.0),
        ]
        tl_sent._invalidate_grouped_cache()
        assert len(tl_sent.entries) == 2, "Caseless RTL script after '.' must break at GROUP_MAX_WORDS"
        tl_sent.close()
        tl_grp.close()
        tl.close()

    # 3c. CaptionBuffer.set_span_translation(replace_inner=True) removes inner & clips outer overlapping spans
    buf_r = text_format.CaptionBuffer()
    rs0 = buf_r.current_seq()
    buf_r.add(["One", "two."], "", cfg, now=1.0, speaker_id="Speaker 1")
    re0 = buf_r.current_seq()
    assert buf_r.set_span_translation(rs0, re0, "Uno dos.", "es") is True
    rs1 = buf_r.current_seq()
    buf_r.add(["Three", "four."], "", cfg, now=2.0, speaker_id="Speaker 1")
    re1 = buf_r.current_seq()
    assert buf_r.set_span_translation(rs1, re1, "Tres cuatro.", "es") is True
    assert buf_r.set_span_translation(rs0, re1, "Uno dos tres cuatro.", "es", replace_inner=True) is True
    assert len(buf_r._translations) == 1 and buf_r._translations[rs0][1] == "Uno dos tres cuatro."
    # Post-split sub-span [rs1, re1) clips outer span [rs0, re1) to [rs0, rs1) so it is never shadowed
    assert buf_r.set_span_translation(rs1, re1, "Tres cuatro split.", "es", replace_inner=True) is True
    assert buf_r._translations[rs0][0] == rs1 and buf_r._translations[rs1] == (re1, "Tres cuatro split.", "ES")

    # 4. TranscriptRefiner never skips when source_language == target_language (routes via "auto")
    try:
        import refiner as ref_mod
    except ImportError:
        ref_mod = None
    if ref_mod is not None:
        got: list[tuple[int, str, str, int]] = []
        done = threading.Event()
        ref_t = ref_mod.TranscriptRefiner(
            source_language="en",
            dual_subtitles_enabled=True,
            target_language="en",
            dual_translator="auto",
            on_translated=lambda idx, txt, lg, ep: (got.append((idx, txt, lg, ep)), done.set()),
            llm_translate_fn=lambda txt, s, t, ce=None: f"TR({s}->{t}): {txt}",
        )
        assert ref_t.submit_text_translation(1, "Bonjour monde") is True
        assert done.wait(timeout=2.0) and len(got) == 1
        assert got[0][:3] == (1, "TR(auto->en): Bonjour monde", "en")
        gen_before = ref_t.current_tr_gen()
        ref_t.configure(target_language="es")
        assert ref_t.current_tr_gen() == gen_before + 1
        assert not ref_t._epoch_cancel_evt.is_set()
        ref_t.stop()

    # 5. Web PWA 4-tab view switcher + dedicated Live Translation window + 14..24px stepper + Qt parity
    app_src = (REPO_ROOT / "web" / "src" / "App.tsx").read_text(encoding="utf-8")
    vlog_src = (REPO_ROOT / "web" / "src" / "components" / "VirtualLog.tsx").read_text(encoding="utf-8")
    set_web_src = (REPO_ROOT / "web" / "src" / "components" / "SettingsTab.tsx").read_text(encoding="utf-8")
    set_qt_src = (REPO_ROOT / "src" / "rhythm_asr" / "ui" / "settings_window.py").read_text(encoding="utf-8")
    assert "caption-stack-tr" in app_src and "data-collapsed=" in app_src and "text-size-stepper" in app_src
    assert "liveTrTailItems" in app_src and "splitTranscriptTranslation" in app_src
    assert 'id="caption-target-lang-2"' not in app_src and "translation_view" in app_src
    assert "log-view-tabs" in vlog_src and "log-per-turn-tr" in vlog_src and "exportActiveView" in vlog_src
    assert "translation_view" in set_web_src and "tr_view_combo" in set_qt_src


def test_ml_opt_batch3_translator() -> None:
    import gui_config
    import text_format
    import transcript_analyzer as ta

    # 1. Tightened silence-gated & clause-gated utterance emission when dual_subtitles_enabled=True
    with tempfile.TemporaryDirectory() as td:
        cfg_dual = gui_config.OverlayConfig(dual_subtitles_enabled=True, dual_flush_gap_s=1.15)
        tl = text_format.TranscriptLogger(Path(td))
        tl.add_words(["Hola", "amigos", "como", "estan"], now=10.0, cfg=cfg_dual, speaker_label="Carlos")
        assert tl.flush_if_quiet(10.8, cfg_dual) is None
        fl_fast = tl.flush_if_quiet(11.20, cfg_dual)
        assert fl_fast is not None and "Hola amigos como estan" in fl_fast[1], "Expected 1.15s fast dual-subtitle flush"
        tl.close()

    # 2. O(text_len) canonical domain vocab extraction & rolling <context> + vocab hints in translate_utterance_llm
    packs = text_format.list_vocab_packs()
    cfg_vocab = gui_config.OverlayConfig(
        enabled_vocab_packs=[p.pack_id for p in packs],
        custom_vocab="polymarket => Polymarket",
    )
    rules = text_format.parse_custom_vocab(text_format.resolve_effective_vocab_text(cfg_vocab))
    matched_terms = rules.extract_canonical_terms("We discussed NVIDIA, S&P 500, and Polymarket today.")
    assert "NVIDIA" in matched_terms and "Polymarket" in matched_terms

    seen_req: dict[str, object] = {}

    def _fake_chat(**kwargs):
        seen_req.update(kwargs)
        return "<context>leaked</context> <utterance>Buenos dias \u2013 NVIDIA NVIDIA NVIDIA NVIDIA</utterance>"

    with unittest.mock.patch.object(ta, "_stream_chat_request", side_effect=_fake_chat):
        tr = ta.translate_utterance_llm(
            "Good morning NVIDIA",
            source_lang="en",
            target_lang="es",
            context_lines=("Welcome everyone to the show.",),
            vocab_terms=matched_terms,
        )
    assert tr == "Buenos dias - NVIDIA", f"Expected loop-trimmed dash-clean translation, got {tr!r}"
    assert "\u2014" not in tr and "\u2013" not in tr
    assert seen_req.get("num_ctx") == 1024 and seen_req.get("num_predict") == 160
    up = str(seen_req.get("user_prompt", ""))
    sp = str(seen_req.get("system_prompt", ""))
    assert up.count("</utterance>") == 1 and "<context>\nWelcome everyone to the show.\n</context>" in up
    assert "NVIDIA" in sp and "Polymarket" in sp

    # Runaway hallucination guard rejects 40-word output for a 3-word source utterance
    bloated = " ".join(f"palabra{i}" for i in range(40))
    assert ta.sanitize_subtitle_translation(bloated, source_text="Hello my friend", target_lang="es") == ""

    if importlib.util.find_spec("numpy") is None:
        return
    import numpy as np
    import refiner as ref_mod

    # 3. Single-encode joint B=2 Canary-1B-v2 ASR + AST & dynamic duration-sorted offline batching
    class _FakeCanaryDecoderSess:
        def get_inputs(self):
            class _Meta:
                def __init__(self, name, shape):
                    self.name = name
                    self.shape = shape
            return [_Meta("decoder_mems", [6, "B", "T", 16])]

        def run(self, _outs, feeds):
            ids = feeds["input_ids"]
            b_sz = ids.shape[0]
            mems = feeds["decoder_mems"]
            step_n = mems.shape[2]
            logits = np.full((b_sz, ids.shape[1], 16), -10.0, dtype=np.float32)
            for r_i in range(b_sz):
                if step_n == 0:
                    # Emit token 10 for target=es (token 1), token 11 for target=en (token 3)
                    tgt_tok = int(ids[r_i, 5]) if ids.shape[1] > 5 else 3
                    logits[r_i, -1, 10 if tgt_tok == 1 else 11] = 10.0
                else:
                    logits[r_i, -1, 9] = 10.0  # EOS=9
            new_mems = np.zeros((6, b_sz, step_n + 1, 16), dtype=np.float32)
            return [logits, new_mems]

    class _FakeNativeCanaryInner:
        def __init__(self) -> None:
            self.encode_calls = 0
            self.encode_batch_sizes: list[int] = []
            self._tokens = {" ": 0, "<|es|>": 1, "<|fr|>": 2, "<|en|>": 3, "<|unklang|>": 4, "<|pnc|>": 5, "<|endoftext|>": 9}
            self._vocab = {0: " ", 1: "<|es|>", 2: "<|fr|>", 3: "<|en|>", 4: "<|unklang|>", 5: "<|pnc|>", 9: "<|endoftext|>", 10: "Hola", 11: "Hello"}
            self._eos_token_id = 9
            self._transcribe_input = np.zeros((1, 10), dtype=np.int64)
            self._encoder = object()
            self._decoder = _FakeCanaryDecoderSess()

        def _preprocessor(self, waveforms, waveforms_len):
            return np.zeros((waveforms.shape[0], 128, max(4, int(np.max(waveforms_len)) // 160)), dtype=np.float32), (waveforms_len // 160).astype(np.int64)

        def _encode(self, feats, feat_lens):
            self.encode_calls += 1
            self.encode_batch_sizes.append(int(feats.shape[0]))
            t_enc = max(1, feats.shape[2] // 8)
            return np.zeros((feats.shape[0], t_enc, 16), dtype=np.float32), np.ones((feats.shape[0], t_enc), dtype=np.int64)

        def _decode_tokens(self, ids, _ts, _lp):
            class _R:
                def __init__(self, t):
                    self.text = t
            return _R(" ".join(self._vocab[i] for i in ids))

    class _FakeNativeAdapter:
        def __init__(self) -> None:
            self.asr = _FakeNativeCanaryInner()

    r_can = ref_mod.TranscriptRefiner(
        provider="cpu",
        model_kind="canary-1b",
        source_language="es",
        dual_subtitles_enabled=True,
        target_language="en",
        dual_translator="auto",
    )
    fake_ad = _FakeNativeAdapter()
    r_can._model = fake_ad
    r_can.active_model = "canary-1b"
    r_can.active_provider = "CPUExecutionProvider"

    asr_t, ast_t, ast_lg = r_can._refine_and_optional_canary_ast(np.zeros(16000, dtype=np.float32), want_ast=True)
    assert asr_t == "Hola" and ast_t == "Hello" and ast_lg == "en"
    assert fake_ad.asr.encode_calls == 1, f"Expected single Canary encoder pass for joint ASR+AST, got {fake_ad.asr.encode_calls}"

    # Dynamic offline batching sorts mixed durations, batches <= max_batch_size, and preserves input order
    fake_ad.asr.encode_calls = 0
    fake_ad.asr.encode_batch_sizes.clear()
    pcms = [
        np.zeros(48000, dtype=np.float32),
        np.zeros(16000, dtype=np.float32),
        np.zeros(32000, dtype=np.float32),
    ]
    b_res = r_can.translate_audio_batch_offline(pcms, max_batch_size=4)
    assert b_res == [("Hello", "en"), ("Hello", "en"), ("Hello", "en")]
    assert fake_ad.asr.encode_batch_sizes == [3], f"Expected single batched encode of 3 clips, got {fake_ad.asr.encode_batch_sizes}"

    # Draft-translation dedupe suppresses redundant re-translation when Pass 2 normalized text equals Pass 1
    assert r_can._mark_translated_source(42, "  Hola   mundo ") is True
    assert r_can._mark_translated_source(42, "hola mundo") is False
    assert r_can._mark_translated_source(42, "Hola mundo nuevo") is True
