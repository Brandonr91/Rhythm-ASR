"""Speaker embedding batch 1, diarization batch 2, confidence & Auto-Merge v2, and Issue #18/#19 parity."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
import tempfile
import time
import unittest.mock
from pathlib import Path

from tests._helpers import REPO_ROOT


def test_ml_opt_batch1_embeddings() -> None:
    import gui_config

    # 1. Config normalization for speaker_model (incl. redimnet2_plus) and embedding thresholds
    with tempfile.TemporaryDirectory() as td:
        p_plus = Path(td) / "cfg_plus.json"
        p_plus.write_text(
            json.dumps(
                {
                    "speaker_model": "redimnet2_plus",
                    "speaker_ambiguity_margin": 0.04,
                    "speaker_enroll_min_quality": 0.60,
                    "speaker_asnorm_enabled": True,
                    "speaker_strict_cuda": True,
                }
            ),
            encoding="utf-8",
        )
        c_plus = gui_config.load_config(p_plus)
        assert c_plus.speaker_model == "redimnet2_plus"
        assert abs(c_plus.speaker_ambiguity_margin - 0.04) < 1e-6
        assert abs(c_plus.speaker_enroll_min_quality - 0.60) < 1e-6
        assert c_plus.speaker_asnorm_enabled is True and c_plus.speaker_strict_cuda is True

        p_bad = Path(td) / "cfg_bad_sp.json"
        p_bad.write_text(
            json.dumps(
                {
                    "speaker_model": "unknown_arch",
                    "speaker_ambiguity_margin": 9.9,
                    "speaker_enroll_min_quality": True,
                    "speaker_asnorm_enabled": "bad",
                }
            ),
            encoding="utf-8",
        )
        c_bad = gui_config.load_config(p_bad)
        assert c_bad.speaker_model == "redimnet2_plus"
        assert abs(c_bad.speaker_ambiguity_margin - 0.25) < 1e-6
        assert abs(c_bad.speaker_enroll_min_quality - 0.52) < 1e-6
        assert c_bad.speaker_asnorm_enabled is True

    if importlib.util.find_spec("numpy") is None:
        return

    import numpy as np
    import speaker_id as sp

    # 2. Model tag & token disambiguation between ReDimNet2-B6 and ReDimNet2+
    assert sp.SpeakerDiarizer.short_model_tag("ReDimNet2B6.onnx") == "ReDimNet2-B6"
    assert sp.SpeakerDiarizer.short_model_tag("redimnet2_plus_fp32.onnx") == "ReDimNet2+"
    assert sp.SpeakerDiarizer.expected_model_token("redimnet2_b6") == "redimnet2b6"
    assert sp.SpeakerDiarizer.expected_model_token("redimnet2_plus") == "redimnet2_plus"
    assert sp.SpeakerDiarizer.canonical_choice_spec("campplus") == ("wespeaker_en_voxceleb_CAM++_LM.onnx", 512)
    assert sp.SpeakerDiarizer.canonical_choice_spec("resnet293") == ("wespeaker_en_voxceleb_resnet293_LM.onnx", 256)
    v_b6 = sp.canonical_speaker_model_version("ReDimNet2B6.onnx", 192)
    v_plus = sp.canonical_speaker_model_version("redimnet2_plus_fp32.onnx", 192)
    assert v_b6 != v_plus, "192-D B6 and ReDimNet2+ must have distinct canonical version tags"

    # 3. Preprocessing parity: rejects silence/NaN, strips DC + <80 Hz boom, normalizes quiet RMS
    silent_x, silent_q = sp.preprocess_speaker_waveform(np.zeros(16000, dtype=np.float32))
    assert silent_x.size == 0 and silent_q == 0.0
    t_arr = np.arange(32000, dtype=np.float32) / 16000.0
    quiet_boom = (0.25 + 0.08 * np.sin(2 * np.pi * 60.0 * t_arr) + 0.012 * np.sin(2 * np.pi * 440.0 * t_arr)).astype(np.float32)
    norm_x, snr_q = sp.preprocess_speaker_waveform(quiet_boom)
    assert norm_x.size == 32000 and 0.20 <= snr_q <= 1.0
    assert abs(float(np.mean(norm_x))) < 0.01
    assert 0.04 <= float(np.sqrt(np.mean(norm_x * norm_x))) <= 0.12

    # 4. Version-isolated, lossless multi-model voiceprints.json banking (B6 <-> ReDimNet2+ rollback)
    with tempfile.TemporaryDirectory() as td:
        vp_path = Path(td) / "voiceprints.json"
        vec_b6 = np.zeros(192, dtype=np.float32)
        vec_b6[0] = 1.0
        vec_plus = np.zeros(192, dtype=np.float32)
        vec_plus[1] = 1.0

        d_b6 = sp.SpeakerDiarizer(threshold=0.52, max_speakers=6, use_vad=False, voiceprints_path=vp_path)
        d_b6.active_model_name = "ReDimNet2B6.onnx"
        d_b6.active_model_version = v_b6
        d_b6.emb_dim = 192
        d_b6._profiles = [sp.SpeakerProfile("Speaker 1", exemplars=[vec_b6], qualities=[0.91], saved=False)]
        d_b6.rename("Speaker 1", "Alice")
        assert d_b6.save_voiceprint("Speaker 1") == "Alice"

        # Switching to ReDimNet2+ (also 192-D!) MUST NOT load B6 vectors and MUST report inactive badge
        d_plus = sp.SpeakerDiarizer(threshold=0.52, max_speakers=6, use_vad=False, voiceprints_path=vp_path)
        d_plus.active_model_name = "redimnet2_plus_fp32.onnx"
        d_plus.active_model_version = v_plus
        d_plus.emb_dim = 192
        assert d_plus.load_saved_voiceprints() == 0, "192-D B6 vectors must never load into ReDimNet2+"
        meta_before = d_plus.list_saved_voiceprints_detail()
        assert len(meta_before) == 1 and meta_before[0]["name"] == "Alice" and meta_before[0]["active_for_model"] is False

        # Saving Alice under ReDimNet2+ MUST preserve Alice's B6 bank inside variants for instant rollback
        d_plus._profiles = [sp.SpeakerProfile("Speaker 1", exemplars=[vec_plus], qualities=[0.88], saved=False)]
        d_plus.rename("Speaker 1", "Alice")
        assert d_plus.save_voiceprint("Speaker 1") == "Alice"
        meta_after = d_plus.list_saved_voiceprints_detail()
        assert meta_after[0]["active_for_model"] is True
        assert set(meta_after[0]["stored_model_tags"]) == {"ReDimNet2-B6", "ReDimNet2+"}

        # Rollback to ReDimNet2-B6 restores exact vec_b6 ([1, 0, ...]), never vec_plus ([0, 1, ...])
        d_rollback = sp.SpeakerDiarizer(threshold=0.52, max_speakers=6, use_vad=False, voiceprints_path=vp_path)
        d_rollback.active_model_name = "ReDimNet2B6.onnx"
        d_rollback.active_model_version = v_b6
        d_rollback.emb_dim = 192
        assert d_rollback.load_saved_voiceprints() == 1
        assert float(np.dot(d_rollback._profiles[0].exemplars[0], vec_b6)) > 0.999
        assert abs(float(np.dot(d_rollback._profiles[0].exemplars[0], vec_plus))) < 1e-6
        assert b"\r\n" not in vp_path.read_bytes() and not vp_path.read_bytes().startswith(b"\xef\xbb\xbf")

        # 4b. Unload provenance preservation: saving or merging while GPU is unloaded preserves exact model & variants
        vec_b6_extra = np.zeros(192, dtype=np.float32)
        vec_b6_extra[2] = 1.0
        d_rollback._profiles.append(
            sp.SpeakerProfile("Speaker 2", exemplars=[vec_b6_extra], qualities=[0.86], saved=False, seen_in_session=True)
        )
        d_rollback.unload()
        assert d_rollback.active_model_name == ""
        d_rollback.merge_speakers("Speaker 2", "Alice", persist_saved=True)
        meta_unloaded = d_rollback.list_saved_voiceprints_detail()
        assert meta_unloaded[0]["active_for_model"] is True
        assert set(meta_unloaded[0]["stored_model_tags"]) == {"ReDimNet2-B6", "ReDimNet2+"}, (
            f"Saving/merging while unloaded must never drop variants: {meta_unloaded}"
        )

        # Switching speaker_model while paused clears incompatible session profiles immediately
        d_rollback.configure(0.52, 6, model_choice="redimnet2_plus")
        assert d_rollback._profiles == [], "Paused cross-model switch must clear incompatible session profiles"

        # Unloaded 512-D CAM++ voiceprint compatibility badge check
        vp_camp = Path(td) / "vp_camp.json"
        d_camp = sp.SpeakerDiarizer(threshold=0.52, max_speakers=4, model_choice="campplus", use_vad=False, voiceprints_path=vp_camp)
        vec_512 = np.zeros(512, dtype=np.float32)
        vec_512[0] = 1.0
        d_camp._profiles = [sp.SpeakerProfile("Bob", exemplars=[vec_512], qualities=[0.9], saved=False)]
        assert d_camp.save_voiceprint("Bob") == "Bob"
        d_camp.unload()
        meta_camp = d_camp.list_saved_voiceprints_detail()
        assert len(meta_camp) == 1 and meta_camp[0]["active_for_model"] is True

        # 4c. audit_voiceprints --prune-outliers and --merge preserve multi-model variants & qualities
        import audit_voiceprints as av

        noisy_outlier = np.zeros(192, dtype=np.float32)
        noisy_outlier[50] = 1.0
        v0 = np.zeros(192, dtype=np.float32)
        v0[0] = 1.0
        v1 = np.zeros(192, dtype=np.float32)
        v1[0], v1[3] = 0.98, 0.20
        v1 /= float(np.linalg.norm(v1))
        vp_raw = json.loads(vp_path.read_text(encoding="utf-8"))
        vp_raw["Alice"]["exemplars"] = [v0.tolist(), v1.tolist(), noisy_outlier.tolist()]
        vp_raw["Alice"]["qualities"] = [0.91, 0.87, 0.41]
        vp_raw["AliceDup"] = {
            "model": "ReDimNet2B6.onnx",
            "model_version": v_b6,
            "dim": 192,
            "qualities": [0.89],
            "exemplars": [v0.tolist()],
            "variants": {
                "wespeaker_en_voxceleb_resnet293_LM.onnx": {
                    "model": "wespeaker_en_voxceleb_resnet293_LM.onnx",
                    "model_version": "resnet293_lm:v1:256d",
                    "dim": 256,
                    "qualities": [0.93],
                    "exemplars": [[1.0] + [0.0] * 255],
                }
            },
        }
        av._write_compact(vp_path, vp_raw)
        bkp_dir = Path(td) / "bkp"
        assert av.main(["--file", str(vp_path), "--backup-dir", str(bkp_dir), "--prune-outliers", "--apply"]) == 0
        assert av.main(["--file", str(vp_path), "--backup-dir", str(bkp_dir), "--merge", "AliceDup", "Alice", "--apply"]) == 0
        after_av = json.loads(vp_path.read_bytes().decode("utf-8"))
        assert "AliceDup" not in after_av
        assert after_av["Alice"]["model"] == "ReDimNet2B6.onnx"
        assert after_av["Alice"]["model_version"] == v_b6
        assert len(after_av["Alice"]["exemplars"]) == 2
        assert after_av["Alice"]["qualities"] == [0.91, 0.87]
        assert "redimnet2_plus_fp32.onnx" in after_av["Alice"].get("variants", {}), "Prune/merge must preserve ReDimNet2+ variant bank"
        assert "wespeaker_en_voxceleb_resnet293_LM.onnx" in after_av["Alice"].get("variants", {}), "Merge must preserve source non-active variant banks"

    # 5. Top-1 vs Top-2 ambiguity margin rejection & quality-gated centroid poisoning prevention
    d_amb = sp.SpeakerDiarizer(
        threshold=0.52,
        max_speakers=6,
        use_vad=False,
        ambiguity_margin=0.05,
        enroll_min_quality=0.60,
    )
    e1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    e2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    e3 = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    d_amb._profiles = [
        sp.SpeakerProfile("Speaker 1", exemplars=[e1], qualities=[0.9], centroid=e1.copy(), seen_in_session=True),
        sp.SpeakerProfile("Speaker 2", exemplars=[e2], qualities=[0.9], centroid=e2.copy(), seen_in_session=True),
        sp.SpeakerProfile("Speaker 3", exemplars=[e3], qualities=[0.9], centroid=e3.copy(), seen_in_session=True),
    ]
    d_amb._active_id = "Speaker 3"
    # Query sits nearly equidistant between Speaker 1 (cos ~ 0.714) and Speaker 2 (cos ~ 0.700), margin 0.014 < 0.05
    q_amb = np.array([0.714, 0.700, 0.0, 0.0], dtype=np.float32)
    q_amb /= float(np.linalg.norm(q_amb))
    telem_amb: dict = {}
    sp_out, _ = d_amb._assign(q_amb, post_pause=True, quality=0.90, telemetry_out=telem_amb)
    assert sp_out == "Speaker 3" and telem_amb["decision"] == "ambiguous_hold", f"Expected ambiguous_hold, got {telem_amb}"
    assert len(d_amb._profiles[0].exemplars) == 1, "Ambiguous frame must never add exemplars"

    # Low-quality frame (quality=0.35 < enroll_min_quality=0.60) on active speaker matches but does NOT poison exemplars
    d_amb._active_id = "Speaker 1"
    q_noisy = np.array([0.85, 0.526, 0.0, 0.0], dtype=np.float32)
    q_noisy /= float(np.linalg.norm(q_noisy))
    d_amb._assign(q_noisy, post_pause=False, quality=0.35)
    assert len(d_amb._profiles[0].exemplars) == 1, "Low-SNR frame must not contaminate profile exemplars"

    # 6. Batched GPU/ONNX extraction path (_supports_batch=True issues 1 batched sess.run call)
    class _FakeBatchSess:
        def __init__(self) -> None:
            self.batch_sizes: list[int] = []

        def run(self, out_names, feeds):
            arr = feeds["waveform"]
            self.batch_sizes.append(int(arr.shape[0]))
            out = np.ones((arr.shape[0], 192), dtype=np.float32)
            for b in range(arr.shape[0]):
                out[b, b % 192] = 5.0
            return [out]

    d_bat = sp.SpeakerDiarizer(threshold=0.52, max_speakers=4, use_vad=False)
    fake_s = _FakeBatchSess()
    d_bat._sess = fake_s
    d_bat._input_mode = "waveform_96k"
    d_bat._supports_batch = True
    d_bat._in_name = "waveform"
    d_bat._out_name = "embeddings"
    w_tone = (0.08 * np.sin(2 * np.pi * 300.0 * (np.arange(24000, dtype=np.float32) / 16000.0))).astype(np.float32)
    res_b = d_bat.extract_embeddings_batch([w_tone, w_tone * 0.9, w_tone * 1.1])
    assert len(res_b) == 3 and fake_s.batch_sizes == [3], f"Expected single batch=3 run, got {fake_s.batch_sizes}"


def test_ml_opt_batch2_diarization() -> None:
    import gui_config
    import text_format

    # 1. Word-to-speaker straddle realignment on CaptionBuffer and TranscriptLogger
    cfg = gui_config.OverlayConfig(speaker_id_enabled=True, speaker_show_on_overlay=True)
    buf = text_format.CaptionBuffer()
    buf.add(["Speaker", "A", "finished."], "", cfg, now=10.0, speaker_id="Speaker 1")
    # Next 3 words of Speaker 2 arrived at t=10.6..10.9 before async diarizer flipped from Speaker 1 -> Speaker 2
    buf.add(["Actually", "I"], "", cfg, now=10.6, speaker_id="Speaker 1")
    buf.add(["agree"], "completely", cfg, now=10.9, speaker_id="Speaker 1")
    assert buf.relabel_tail_since("Speaker 1", "Speaker 2", since_t=10.5, cfg=cfg) is True
    assert [sp for _sid, sp, _w in buf.items] == [
        "Speaker 1",
        "Speaker 1",
        "Speaker 1",
        "Speaker 2",
        "Speaker 2",
        "Speaker 2",
    ]
    assert buf.pending_speaker == "Speaker 2"

    with tempfile.TemporaryDirectory() as td:
        tl = text_format.TranscriptLogger(Path(td))
        # Words without terminal punctuation straddle Speaker 1 (t=20.0) -> Speaker 2 (t=20.8)
        tl.add_words(["That", "makes", "total", "sense"], now=20.0, cfg=cfg, speaker_label="Alice")
        tl.add_words(["well", "let", "me", "jump", "in"], now=20.8, cfg=cfg, speaker_label="Alice")
        flushed = tl.split_pending_at_speaker_change("Alice", "Bob", since_t=20.5, cfg=cfg, logging_enabled=True)
        assert flushed is not None
        f_idx, f_line = flushed
        assert f_idx == 0 and "Alice: That makes total sense" in f_line
        assert tl._cur_speaker == "Bob" and tl._cur_words == ["well", "let", "me", "jump", "in"]
        fl2 = tl.force_flush(cfg, logging_enabled=True)
        assert fl2 is not None and "Bob: well let me jump in" in fl2[1]

        # When ALL pending words belong to the new speaker, relabel in-place with zero micro-split
        tl.add_words(["Quick", "reply"], now=30.2, cfg=cfg, speaker_label="Alice")
        assert tl.split_pending_at_speaker_change("Alice", "Bob", since_t=30.0, cfg=cfg, logging_enabled=True) is None
        assert tl._cur_speaker == "Bob" and tl._cur_words == ["Quick", "reply"]
        tl.force_flush(cfg, logging_enabled=True)

        # 2. Multi-hour 64-record block-checkpointed _get_grouped() cache parity & O(1) rewind
        tl_big = text_format.TranscriptLogger(Path(td))
        for i in range(320):
            sp_lbl = "Host" if (i % 5) < 3 else "Guest"
            tl_big.add_words(
                [f"Turn{i}", "alpha", "beta", "gamma", "delta."],
                now=100.0 + i * 2.0,
                cfg=cfg,
                speaker_label=sp_lbl,
                logging_enabled=True,
            )
        assert len(tl_big._records) == 320
        assert len(tl_big._group_checkpoints) >= 4
        assert tl_big.entries == text_format.TranscriptLogger._group_records(tl_big._records)

        # Tail Pass 2 polish at index 318 rewinds only to checkpoint 256 (<= 64 records, never 0)
        tl_big._invalidate_grouped_from(318)
        assert tl_big._grouped_cache_len == 256, f"Expected O(1) checkpoint rewind to 256, got {tl_big._grouped_cache_len}"
        tl_big.replace_entry_text(318, "Turn318 polished alpha beta gamma delta.", cfg)
        assert tl_big.entries == text_format.TranscriptLogger._group_records(tl_big._records)
        tl_big.set_entry_translation(319, "Translated tail", "es", cfg)
        assert tl_big.entries == text_format.TranscriptLogger._group_records(tl_big._records)
        tl_big.replace_entry_speaker(140, "CoHost", cfg)
        assert tl_big.entries == text_format.TranscriptLogger._group_records(tl_big._records)
        tl.close()
        tl_big.close()

    if importlib.util.find_spec("numpy") is None:
        return
    import numpy as np
    import speaker_id as sp_mod

    # 3. PyannoteSegmenter collar smoothing, micro-spike de-flicker, change_age_s & straddle guard
    # 1..2(2f spike)..1 -> smoothed to 1; 1..0(5f silence collar)..1 -> bridged to 1; 1..0(5f)..2 -> NOT bridged; 1..4(ov)..1 -> NOT bridged
    raw_cls = np.array([1, 1, 1, 2, 2, 1, 1, 0, 0, 0, 0, 1, 1, 1, 0, 0, 2, 2, 2, 1, 4, 4, 1], dtype=np.int64)
    sm = sp_mod.PyannoteSegmenter.smooth_classes_and_collar(raw_cls, collar_frames=6, spike_frames=2)
    assert np.all(sm[:14] == 1), f"Expected spike + same-speaker silence collar bridged to 1, got {sm[:14]}"
    assert sm[14] == 0 and sm[15] == 0, "Silence between distinct speakers 1 and 2 must never be bridged"
    assert sm[20] == 4 and sm[21] == 4, "Overlap frames (4..6) must never be smoothed away"

    seg = sp_mod.PyannoteSegmenter(collar_ms=120, min_turn_s=0.45)
    seg._sess = object()  # mark active for mocked _classify
    # Simulate 3.0s (~178 frames): first 90 frames speaker 1 (~1.52s), 4 frames silence, last 84 frames speaker 2 (~1.42s)
    cls_seq = np.concatenate([
        np.ones(90, dtype=np.int64),
        np.zeros(4, dtype=np.int64),
        np.full(84, 2, dtype=np.int64),
    ])
    probs_seq = np.full(cls_seq.size, 0.92, dtype=np.float32)
    wav_3s = np.ones(3 * sp_mod.SAMPLE_RATE, dtype=np.float32) * 0.08
    with unittest.mock.patch.object(seg, "_classify", return_value=(cls_seq, probs_seq)):
        clean_tail, ov_r, changed, age_s = seg.analyze_tail_with_boundary(wav_3s, tail_s=2.6)
        assert changed is True and ov_r == 0.0 and clean_tail.size > sp_mod.SAMPLE_RATE
        exp_age = 84 * seg.RF_SHIFT / float(sp_mod.SAMPLE_RATE)
        assert abs(age_s - exp_age) < 0.05, f"Expected change_age_s ~ {exp_age:.3f}, got {age_s:.3f}"

        # Straddled 50/50 2-speaker utterance reports dominant_share < 0.68 so Pass 2 refuses to clobber
        _cp, _ovr, dom_share = seg.extract_dominant_utterance_with_share(wav_3s)
        assert 0.45 <= dom_share <= 0.55 < sp_mod.SpeakerDiarizer.PASS2_DOMINANT_SHARE_MIN


def test_speaker_confidence_automerge_v2() -> None:
    if importlib.util.find_spec("numpy") is None:
        return
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import numpy as np
    import speaker_id as sp
    import build_asnorm_cohort as bac

    # 1. Extended 4.5s clean-speech buffer & 6.0s segmentation window
    assert abs(sp.SpeakerDiarizer.MAX_BUF_S - 4.5) < 1e-6
    assert abs(sp.SpeakerDiarizer.MAX_SEG_BUF_S - 6.0) < 1e-6

    def _unit(vals: list[float], dim: int = 32) -> np.ndarray:
        v = np.zeros(dim, dtype=np.float32)
        for idx, val in enumerate(vals):
            v[idx] = float(val)
        return (v / float(np.linalg.norm(v))).astype(np.float32)

    # 2. Self-healing cold-start outlier eviction + diversity-preserving farthest-first pruning
    bad_cold = _unit([0.0, 1.0, 0.0, 0.0])  # orthogonal noisy glitch exemplar (0.75 <= q < 0.82)
    clean_a = _unit([1.0, 0.0, 0.45, 0.0])
    clean_b = _unit([1.0, 0.0, -0.45, 0.35])
    clean_c = _unit([1.0, 0.0, 0.05, -0.50])
    p_heal = sp.SpeakerProfile("Speaker 1", exemplars=[bad_cold], qualities=[0.76], saved=False)
    p_heal.maybe_add_exemplar(clean_a, max_exemplars=8, quality=0.88)
    p_heal.maybe_add_exemplar(clean_b, max_exemplars=8, quality=0.90)
    p_heal.maybe_add_exemplar(clean_c, max_exemplars=8, quality=0.91)
    assert len(p_heal.exemplars) == 3, f"Expected noisy cold-start outlier evicted at 4th exemplar, got {len(p_heal.exemplars)}"
    assert all(float(np.dot(ex, bad_cold)) < 0.15 for ex in p_heal.exemplars)
    assert p_heal.centroid is not None and float(np.dot(p_heal.centroid, _unit([1.0, 0.0]))) > 0.96

    # 3. Saved-voiceprint RAM-only session channel adaptation (disk exemplars untouched) + saved auto-merge trigger
    with tempfile.TemporaryDirectory() as td:
        vp_p = Path(td) / "vp_conf.json"
        studio_v = _unit([1.0, 0.0, 0.0, 0.0])
        airpods_v1 = _unit([0.66, 0.75, 0.0, 0.0])  # shifted channel (~0.66 cos to studio_v)
        airpods_v2 = _unit([0.60, 0.80, 0.0, 0.0])  # second turn in AirPods channel (~0.996 cos to airpods_v1)

        d_sv = sp.SpeakerDiarizer(threshold=0.52, max_speakers=6, use_vad=False, voiceprints_path=vp_p)
        d_sv.active_model_name = "ReDimNet2B6.onnx"
        d_sv.active_model_version = sp.canonical_speaker_model_version("ReDimNet2B6.onnx", 32)
        d_sv.emb_dim = 32
        prof_host = sp.SpeakerProfile("Host", exemplars=[studio_v], qualities=[0.95], saved=True, seen_in_session=False)
        # Early muffled turn spawned unsaved "Speaker 1" before Host matched
        early_guest_v = _unit([0.68, 0.73, 0.0, 0.0])
        prof_split = sp.SpeakerProfile("Speaker 1", exemplars=[early_guest_v], qualities=[0.65], saved=False, seen_in_session=True, count=1)
        d_sv._profiles = [prof_host, prof_split]
        d_sv._custom_names["Host"] = "Host"
        d_sv._active_id = "Speaker 1"

        sim_before = prof_host.similarity(airpods_v2)
        # Clean turn matches saved Host -> adds RAM session adapter AND auto-merges early "Speaker 1" -> "Host"!
        assigned_id, merges_sv = d_sv._assign(airpods_v1, post_pause=True, quality=0.86)
        assert assigned_id == "Host"
        assert ("Speaker 1", "Host") in merges_sv, f"Expected early guest split to auto-merge into saved Host, got {merges_sv}"
        assert len(prof_host.exemplars) == 1, "RAM session adapter must NEVER mutate persisted disk exemplars"
        assert len(prof_host.session_exemplars) >= 1
        sim_after = prof_host.similarity(airpods_v2)
        assert sim_after >= sim_before + 0.08, f"Expected >= +0.08 channel-adapted similarity gain ({sim_before:.3f} -> {sim_after:.3f})"

        # Persisting Host writes ONLY the 1 studio exemplar (not unapproved RAM adapters)
        d_sv.save_voiceprint("Host")
        saved_raw = json.loads(vp_p.read_text(encoding="utf-8"))
        assert len(saved_raw["Host"]["exemplars"]) == 1

    # 4. Acoustic Co-Occurrence Veto blocks auto-merging co-hosts while allowing multi-turn (count=4) non-vetoed splits
    v_base = _unit([1.0, 0.0, 0.0, 0.0])
    v_close1 = _unit([0.74, 0.67, 0.0, 0.0])
    v_close2 = _unit([0.76, 0.65, 0.05, 0.0])

    d_veto = sp.SpeakerDiarizer(threshold=0.52, max_speakers=6, use_vad=False)
    p_a = sp.SpeakerProfile("Speaker 1", exemplars=[v_base, _unit([0.92, 0.39, 0.0, 0.0])], qualities=[0.9, 0.88], count=8)
    p_b = sp.SpeakerProfile("Speaker 2", exemplars=[v_close1, v_close2], qualities=[0.85, 0.86], count=4)
    d_veto._profiles = [p_a, p_b]
    # Simultaneous overlap co-occurrence vetoes auto-merge immediately
    d_veto.record_cooccurrence("Speaker 1", "Speaker 2", with_overlap=True)
    assert d_veto._maybe_merge_duplicates_locked() == [], "Co-occurring overlapping speakers must NEVER auto-merge"

    # Without co-occurrence veto, the exact same 4-turn split (count=4 > old limit 2) converges and merges cleanly!
    d_ok = sp.SpeakerDiarizer(threshold=0.52, max_speakers=6, use_vad=False)
    p_a2 = sp.SpeakerProfile("Speaker 1", exemplars=[v_base, _unit([0.92, 0.39, 0.0, 0.0])], qualities=[0.9, 0.88], count=8)
    p_b2 = sp.SpeakerProfile("Speaker 2", exemplars=[v_close1, v_close2], qualities=[0.85, 0.86], count=4)
    d_ok._profiles = [p_a2, p_b2]
    # Also verify third-party co-occurrence veto transfers across merge (Speaker 2 vetoed with Speaker 3 -> Speaker 1 inherits veto)
    d_ok.record_cooccurrence("Speaker 2", "Speaker 3", with_overlap=True)
    merged_ok = d_ok._maybe_merge_duplicates_locked()
    assert merged_ok == [("Speaker 2", "Speaker 1")], f"Expected 4-turn split to auto-merge, got {merged_ok}"
    assert d_ok._is_pair_vetoed_locked("Speaker 1", "Speaker 3") is True

    # 4b. Pre-merge co-occurrence strike ordering inside _assign(): overlap switch vetoes BEFORE _maybe_merge_duplicates_locked()
    d_race = sp.SpeakerDiarizer(threshold=0.52, max_speakers=6, use_vad=False)
    d_race._profiles = [
        sp.SpeakerProfile("Speaker 1", exemplars=[v_base, _unit([0.92, 0.39, 0.0, 0.0])], qualities=[0.9, 0.88], count=8),
        sp.SpeakerProfile("Speaker 2", exemplars=[v_close1, v_close2], qualities=[0.85, 0.86], count=4),
    ]
    d_race._active_id = "Speaker 2"
    sw_id, sw_merges = d_race._assign(
        v_base,
        post_pause=True,
        quality=0.88,
        in_window_switch=True,
        cooccur_overlap=True,
    )
    assert sw_id == "Speaker 1" and sw_merges == [], f"Overlap switch must veto auto-merge before merging: {sw_merges}"
    assert d_race._is_pair_vetoed_locked("Speaker 1", "Speaker 2") is True

    # Single clean non-overlap in-window switch (1 strike < 2) from cold-start split into saved Host still merges with 0 dead veto keys
    d_single = sp.SpeakerDiarizer(threshold=0.52, max_speakers=6, use_vad=False)
    d_single._profiles = [
        sp.SpeakerProfile("Host", exemplars=[_unit([1.0, 0.0, 0.0, 0.0])], qualities=[0.95], saved=True, seen_in_session=False),
        sp.SpeakerProfile("Speaker 1", exemplars=[_unit([0.68, 0.73, 0.0, 0.0])], qualities=[0.65], saved=False, seen_in_session=True, count=1),
    ]
    d_single._custom_names["Host"] = "Host"
    d_single._active_id = "Speaker 1"
    s_id, s_merges = d_single._assign(
        _unit([0.66, 0.75, 0.0, 0.0]),
        post_pause=True,
        quality=0.86,
        in_window_switch=True,
        cooccur_overlap=False,
    )
    assert s_id == "Host" and ("Speaker 1", "Host") in s_merges
    assert d_single._cooccur_veto == {}, f"Expected zero dead veto keys after merge, got {d_single._cooccur_veto}"

    # 5. Local $0 AS-Norm cohort builder (diversity dedupe, allow_pickle=False, calibrated diarizer integration)
    with tempfile.TemporaryDirectory() as td:
        cohort_dir = Path(td) / "cohorts"
        rng = np.random.default_rng(42)
        raw_vecs = [rng.standard_normal(32).astype(np.float32) for _ in range(25)]
        # Inject near-duplicate copies of vector 0; diversity filter (max_pairwise_cos=0.72) must collapse them
        dup_v = (raw_vecs[0] / np.linalg.norm(raw_vecs[0])) + 0.02 * rng.standard_normal(32).astype(np.float32)
        c_mat = bac.build_cohort_from_embeddings([raw_vecs[0], dup_v, *raw_vecs[1:]], max_pairwise_cos=0.72)
        assert 10 <= c_mat.shape[0] <= 25 and c_mat.shape[1] == 32
        npz_path = bac.save_cohort_npz(cohort_dir / "asnorm_cohort_redimnet2_plus.npz", c_mat, min_speakers=5)
        assert npz_path.is_file()

        prev_env = os.environ.get("RHYTHM_ASR_COHORT_DIR")
        os.environ["RHYTHM_ASR_COHORT_DIR"] = str(cohort_dir)
        try:
            d_asn = sp.SpeakerDiarizer(threshold=0.52, max_speakers=6, use_vad=False, asnorm_enabled=True, asnorm_top_k=10)
            d_asn.active_model_name = "redimnet2_plus_fp32.onnx"
            d_asn.emb_dim = 32
            d_asn._refresh_asnorm_cohort_locked()
            assert d_asn._cohort_mat is not None and d_asn._cohort_mat.shape == c_mat.shape
            q_vec = _unit([1.0, 0.2, 0.0, 0.0])
            p_target = sp.SpeakerProfile("Alice", exemplars=[_unit([1.0, 0.18, 0.0, 0.0])], qualities=[0.95], saved=True)
            stats = d_asn._asnorm_stats_locked(q_vec)
            cal_score = d_asn._score_profile_locked(p_target, q_vec, stats)
            assert stats is not None and 0.65 <= cal_score <= 1.0
        finally:
            if prev_env is None:
                os.environ.pop("RHYTHM_ASR_COHORT_DIR", None)
            else:
                os.environ["RHYTHM_ASR_COHORT_DIR"] = prev_env

    # 6. Issue #18 promotion & real-audio suite invariants (CUDA 1-shape Conv cache, Canary auto LID, DER & chrF++)
    import bench_ml_pipeline_ab as bml
    import gui_config
    import refiner as ref_lid

    assert gui_config.OverlayConfig().speaker_model == "redimnet2_plus"
    assert gui_config.OverlayConfig().speaker_asnorm_enabled is True
    assert gui_config.default_config_for_hardware(16000).speaker_model == "redimnet2_plus"
    assert gui_config.default_config_for_hardware(8000).speaker_model == "redimnet2_plus"
    assert gui_config.default_config_for_hardware(2000).speaker_model == "campplus"

    # CUDA 1-shape Conv cache guard: CUDAExecutionProvider keeps [1, 96000] slices by default
    class _FakeCudaBatchSess:
        def __init__(self) -> None:
            self.batch_sizes: list[int] = []

        def run(self, _outs, feeds):
            arr = next(iter(feeds.values()))
            self.batch_sizes.append(int(arr.shape[0]))
            out = np.ones((arr.shape[0], 192), dtype=np.float32)
            return [out]

    d_cuda_b = sp.SpeakerDiarizer(threshold=0.52, max_speakers=4, use_vad=False)
    fake_cb = _FakeCudaBatchSess()
    d_cuda_b._sess = fake_cb
    d_cuda_b._input_mode = "waveform_96k"
    d_cuda_b._supports_batch = True
    d_cuda_b.active_provider = "CUDAExecutionProvider"
    d_cuda_b._in_name = "waveform"
    d_cuda_b._out_name = "embeddings"
    w_sig = (0.08 * np.sin(2 * np.pi * 260.0 * (np.arange(24000, dtype=np.float32) / 16000.0))).astype(np.float32)
    out_cb = d_cuda_b.extract_embeddings_batch([w_sig, w_sig * 0.9])
    assert len(out_cb) == 2 and fake_cb.batch_sizes == [1, 1], f"Expected [1, 1] CUDA slices, got {fake_cb.batch_sizes}"
    fake_cb.batch_sizes.clear()
    out_cb_stack = d_cuda_b.extract_embeddings_batch([w_sig, w_sig * 0.9], preserve_cuda_shape_cache=False)
    assert len(out_cb_stack) == 2 and fake_cb.batch_sizes == [2], f"Expected stacked [2], got {fake_cb.batch_sizes}"

    # Canary-1B-v2 source_language='auto' 4-token LID probe routes Spanish -> B=2 ASR+AST and English -> B=1 ASR
    class _FakeLidCanaryDec:
        def __init__(self, detected_tok: int) -> None:
            self.detected_tok = detected_tok
            self.decode_batch_sizes: list[int] = []

        def get_inputs(self):
            class _M:
                def __init__(self, name, shape):
                    self.name = name
                    self.shape = shape
            return [_M("decoder_mems", [4, "B", "T", 16])]

        def run(self, _outs, feeds):
            ids = feeds["input_ids"]
            b_sz = int(ids.shape[0])
            step_n = int(feeds["decoder_mems"].shape[2])
            logits = np.full((b_sz, ids.shape[1], 16), -10.0, dtype=np.float32)
            if step_n == 0 and ids.shape[1] == 4:
                for r_i in range(b_sz):
                    logits[r_i, -1, self.detected_tok] = 12.0
            elif step_n == 0:
                self.decode_batch_sizes.append(b_sz)
                for r_i in range(b_sz):
                    tgt_tok = int(ids[r_i, 5])
                    logits[r_i, -1, 10 if tgt_tok == 1 else 11] = 10.0
            else:
                logits[:, -1, 9] = 10.0
            return [logits, np.zeros((4, b_sz, step_n + 1, 16), dtype=np.float32)]

    class _FakeLidInner:
        def __init__(self, det_tok: int) -> None:
            self._tokens = {" ": 0, "<|es|>": 1, "<|en|>": 3, "<|unklang|>": 4, "<|pnc|>": 5, "<|endoftext|>": 9}
            self._vocab = {0: " ", 1: "<|es|>", 3: "<|en|>", 4: "<|unklang|>", 5: "<|pnc|>", 9: "<|endoftext|>", 10: "Hola mundo", 11: "Hello world"}
            self._eos_token_id = 9
            self._transcribe_input = np.zeros((1, 10), dtype=np.int64)
            self._encoder = object()
            self._decoder = _FakeLidCanaryDec(det_tok)

        def _preprocessor(self, w, wl):
            return np.zeros((w.shape[0], 128, 16), dtype=np.float32), np.full((w.shape[0],), 16, dtype=np.int64)

        def _encode(self, f, _fl):
            return np.zeros((f.shape[0], 4, 16), dtype=np.float32), np.ones((f.shape[0], 4), dtype=np.int64)

        def _decode_tokens(self, ids, _ts, _lp):
            class _Res:
                def __init__(self, txt):
                    self.text = txt
            return _Res(" ".join(self._vocab[i] for i in ids))

    class _FakeLidWrap:
        def __init__(self, det_tok: int) -> None:
            self.asr = _FakeLidInner(det_tok)

    r_auto_es = ref_lid.TranscriptRefiner(
        provider="cpu",
        model_kind="canary-1b",
        source_language="auto",
        dual_subtitles_enabled=True,
        target_language="en",
        dual_translator="canary_ast",
    )
    r_auto_es._model = _FakeLidWrap(1)  # <|es|> = 1
    r_auto_es.active_model = "canary-1b"
    r_auto_es.active_provider = "CPUExecutionProvider"
    asr_es, ast_en, lg_en = r_auto_es._refine_and_optional_canary_ast(np.zeros(16000, dtype=np.float32), want_ast=True)
    assert asr_es == "Hola mundo" and ast_en == "Hello world" and lg_en == "en"
    assert r_auto_es._model.asr._decoder.decode_batch_sizes == [2]

    r_auto_en = ref_lid.TranscriptRefiner(
        provider="cpu",
        model_kind="canary-1b",
        source_language="auto",
        dual_subtitles_enabled=True,
        target_language="en",
        dual_translator="canary_ast",
    )
    r_auto_en._model = _FakeLidWrap(3)  # <|en|> = 3 -> skips redundant en->en AST row
    r_auto_en.active_model = "canary-1b"
    r_auto_en.active_provider = "CPUExecutionProvider"
    same_flag: list[bool] = []
    asr_en, ast_skip, lg_skip = r_auto_en._refine_and_optional_canary_ast(
        np.zeros(16000, dtype=np.float32),
        want_ast=True,
        same_lang_out=same_flag,
    )
    assert asr_en == "Hello world" and ast_skip == "" and lg_skip == "" and same_flag == [True]
    assert r_auto_en._model.asr._decoder.decode_batch_sizes == [1]
    # translate_audio_batch_offline must also skip same-language rows as ("", "") under source_language="auto"
    batch_same = r_auto_en.translate_audio_batch_offline([np.zeros(16000, dtype=np.float32)], max_batch_size=4)
    assert batch_same == [("", "")], f"Expected same-language auto row skipped, got {batch_same}"

    # Full worker _loop() regression: same-language turn under dual_translator='auto' must run 1 encode and 0 LLM calls
    class _CountingLidInner(_FakeLidInner):
        def __init__(self, det_tok: int) -> None:
            super().__init__(det_tok)
            self.encode_calls = 0

        def _encode(self, f, fl):
            self.encode_calls += 1
            return super()._encode(f, fl)

    class _CountingWrap:
        def __init__(self, det_tok: int) -> None:
            self.asr = _CountingLidInner(det_tok)

    llm_invocations: list[tuple] = []
    refined_out: list[str] = []
    r_loop_en = ref_lid.TranscriptRefiner(
        provider="cpu",
        model_kind="canary-1b",
        source_language="auto",
        dual_subtitles_enabled=True,
        target_language="en",
        dual_translator="auto",
        on_refined=lambda _idx, txt: refined_out.append(txt),
        on_translated=lambda _idx, _tr, _lg: llm_invocations.append(("emit", _tr, _lg)),
        llm_translate_fn=lambda txt, s, t: (llm_invocations.append((txt, s, t)) or "LLM"),
    )
    cnt_wrap = _CountingWrap(3)  # detected 'en' == target 'en'
    r_loop_en._model = cnt_wrap
    r_loop_en.active_model = "canary-1b"
    r_loop_en.active_provider = "CPUExecutionProvider"
    try:
        assert r_loop_en.submit(0, np.ones(16000, dtype=np.float32) * 0.05, pass1_text="Hello world") is True
        t_wait = time.perf_counter() + 3.0
        while not refined_out and time.perf_counter() < t_wait:
            time.sleep(0.02)
        time.sleep(0.05)
        assert refined_out == ["Hello world"]
        assert cnt_wrap.asr.encode_calls == 1, f"Expected 1 Canary encode on same-lang auto turn, got {cnt_wrap.asr.encode_calls}"
        assert llm_invocations == [], f"Expected 0 LLM/translation calls on same-lang auto turn, got {llm_invocations}"
    finally:
        r_loop_en.unload()

    # Cross-surface UI parity guard: Native Qt, Web SettingsTab, SpeakersTab, and WebSetup expose redimnet2_plus
    sw_src = (REPO_ROOT / "src" / "rhythm_asr" / "ui" / "settings_window.py").read_text(encoding="utf-8")
    st_src = (REPO_ROOT / "web" / "src" / "components" / "SettingsTab.tsx").read_text(encoding="utf-8")
    spk_src = (REPO_ROOT / "web" / "src" / "components" / "SpeakersTab.tsx").read_text(encoding="utf-8")
    sm_src = (REPO_ROOT / "web" / "src" / "lib" / "speakerModels.ts").read_text(encoding="utf-8")
    ws_src = (REPO_ROOT / "installer" / "WebSetup" / "Program.cs").read_text(encoding="utf-8")
    assert '"redimnet2_plus"' in sw_src and 'or "redimnet2_plus"' in sw_src
    assert 'value: "redimnet2_plus"' in sm_src
    assert "SPEAKER_MODEL_OPTIONS" in st_src
    assert "SPEAKER_MODEL_OPTIONS" in spk_src and '|| "redimnet2_plus"' in spk_src
    assert 'cfg["speaker_model"] = "redimnet2_plus";' in ws_src

    # NIST DER (0.25 s collar, overlap included) and chrF++ mathematical sanity checks
    der_exact = bml.compute_nist_der(
        [(0.0, 5.0, "A"), (5.5, 10.0, "B")],
        [(0.0, 5.0, "SP2"), (5.5, 10.0, "SP1")],
        duration_s=10.5,
        collar_s=0.25,
    )
    assert der_exact["der_pct"] == 0.0 and der_exact["hyp_speakers"] == 2
    assert bml._corpus_chrf_pp(["Thousands of years ago"], ["Thousands of years ago"]) == 100.0

    # 7. Issue #19 cross-surface 11-control ML tuning parity, WCAG 2.2 AA contrast, bundle size, and Pass 1 bench units
    adv_ml_keys = (
        "speaker_asnorm_enabled",
        "speaker_ambiguity_margin",
        "speaker_enroll_min_quality",
        "speaker_collar_ms",
        "speaker_min_turn_s",
        "speaker_strict_cuda",
        "dual_flush_gap_s",
        "dual_context_lines",
        "dual_vocab_hints_enabled",
        "refiner_timeout_s",
        "refiner_min_word_retention",
    )
    assert st_src.count('className="adv-disclosure"') >= 4, "SettingsTab.tsx must expose >= 4 collapsible adv-disclosure panels"
    assert st_src.count("Reset to calibrated defaults") == 3, "SettingsTab.tsx must expose 3 calibrated reset buttons"
    assert "toFixed(decimals)" in st_src, "NumericConfigInput in SettingsTab.tsx must preserve floating-point precision"
    for k_ml in adv_ml_keys:
        assert k_ml in st_src, f"SettingsTab.tsx missing advanced ML key {k_ml}"
        assert k_ml in sw_src, f"settings_window.py missing advanced ML key {k_ml}"
    for qt_hook in (
        "self.adv_refiner_disc",
        "self.adv_dual_disc",
        "self.adv_speaker_disc",
        "def _reset_advanced_refiner_defaults",
        "def _reset_advanced_dual_defaults",
        "def _reset_advanced_speaker_defaults",
    ):
        assert qt_hook in sw_src, f"settings_window.py missing {qt_hook}"

    # Web bundle <= 500 KiB ceiling + WCAG 2.2 AA (>= 4.5:1) contrast across Dark, OLED (#000000), and Light themes
    dist_total_b = sum(p.stat().st_size for p in (REPO_ROOT / "web" / "dist").rglob("*") if p.is_file())
    assert dist_total_b <= 500 * 1024, f"web/dist bundle {dist_total_b} B exceeds 500 KiB ceiling"
    css_src = (REPO_ROOT / "web" / "src" / "styles.css").read_text(encoding="utf-8")
    assert ".adv-disclosure" in css_src

    def _hex_rgb(h_str: str) -> tuple[float, float, float]:
        h_clean = h_str.strip().lstrip("#")
        if len(h_clean) == 3:
            h_clean = "".join(c * 2 for c in h_clean)
        return (int(h_clean[0:2], 16) / 255.0, int(h_clean[2:4], 16) / 255.0, int(h_clean[4:6], 16) / 255.0)

    def _rel_lum(rgb: tuple[float, float, float]) -> float:
        def _lin(v: float) -> float:
            return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
        return 0.2126 * _lin(rgb[0]) + 0.7152 * _lin(rgb[1]) + 0.0722 * _lin(rgb[2])

    def _contrast(c1: tuple[float, float, float], c2: tuple[float, float, float]) -> float:
        l1, l2 = _rel_lum(c1), _rel_lum(c2)
        return (max(l1, l2) + 0.05) / (min(l1, l2) + 0.05)

    for theme_tag in ("Dark", "OLED", "Light"):
        m_blk = re.search(rf'\[data-theme="{theme_tag}"\]\s*\{{([^}}]+)\}}', css_src)
        assert m_blk is not None, f"Missing [data-theme=\"{theme_tag}\"] in styles.css"
        tv = dict(re.findall(r"(--[a-zA-Z0-9_-]+)\s*:\s*([^;]+);", m_blk.group(1)))
        if theme_tag == "OLED":
            assert tv["--bg"].strip() == "#000000"
        c_card = _hex_rgb(tv["--card"])
        c_surf = _hex_rgb(tv["--surface-container"])
        c_inp = _hex_rgb(tv["--input-bg"])
        c_txt = _hex_rgb(tv["--text"])
        c_mut = _hex_rgb(tv["--text-muted"])
        assert _contrast(c_txt, c_surf) >= 4.5, f"{theme_tag} text/surface contrast < 4.5"
        assert _contrast(c_mut, c_surf) >= 4.5, f"{theme_tag} muted/surface contrast < 4.5"
        assert _contrast(c_mut, c_card) >= 4.5, f"{theme_tag} muted/card contrast < 4.5"
        assert _contrast(c_txt, c_inp) >= 4.5, f"{theme_tag} text/input contrast < 4.5"

    # Pure-ONNX Multilingual Pass 1 benchmark unit invariants (LocalAgreement-2 sliding anchor + WER)
    import bench_multilingual_pass1 as bmp1
    assert bmp1.normalize_words("Milenios atrás, don't stop!") == ["milenios", "atrás", "don't", "stop"]
    assert bmp1.levenshtein_distance(["a", "b", "c"], ["a", "x", "c"]) == (1, 3)
    assert bmp1.SlidingWindowTdtStreamer._anchor_after_committed(["hello", "world"], ["hello", "world", "again"], False) == 2
    assert bmp1.SlidingWindowTdtStreamer._anchor_after_committed(
        ["one", "two", "three", "four", "five"],
        ["three", "four", "five", "six", "seven"],
        True,
    ) == 3
