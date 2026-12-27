"""$0 deterministic scorecard analyzer for Rhythm-ASR diagnostic telemetry (.jsonl).

Usage:
  python analyze_telemetry.py                     # analyzes newest telemetry/*.jsonl
  python analyze_telemetry.py path/to/file.jsonl  # analyzes a specific session
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

APP_DIR = Path(__file__).resolve().parent
TELEMETRY_DIR = APP_DIR / "telemetry"


def _pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = int(round((len(s) - 1) * max(0.0, min(1.0, p))))
    return s[idx]


def _extract_word_diffs(p1: str, p2: str) -> list[tuple[str, str]]:
    """Find compact 1-to-3 word substitutions between Pass 1 and Pass 2."""
    w1 = [re.sub(r"^[^\w']+|[^\w']+$", "", w) for w in p1.split()]
    w2 = [re.sub(r"^[^\w']+|[^\w']+$", "", w) for w in p2.split()]
    w1 = [w for w in w1 if w]
    w2 = [w for w in w2 if w]
    if not w1 or not w2:
        return []
    sm = difflib.SequenceMatcher(None, [w.lower() for w in w1], [w.lower() for w in w2])
    out: list[tuple[str, str]] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "replace" and 1 <= (i2 - i1) <= 3 and 1 <= (j2 - j1) <= 3:
            src = " ".join(w1[i1:i2]).lower()
            dst = " ".join(w2[j1:j2])
            if src and dst and src != dst.lower():
                out.append((src, dst))
    return out


def find_latest_telemetry(folder: Path = TELEMETRY_DIR) -> Path | None:
    if not folder.is_dir():
        return None
    files = sorted(
        [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".jsonl"],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return files[0] if files else None


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _float_or(val: Any, default: float) -> float:
    parsed = _safe_float(val)
    return parsed if parsed is not None else default


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _iter_session_parts(path: Path) -> list[Path]:
    """Return `[path]` plus any rotated `stem.partN.jsonl` files in part order."""
    parts = [path]
    if path.suffix.lower() == ".jsonl" and ".part" not in path.stem:
        siblings = []
        prefix = f"{path.stem}.part"
        for sib in path.parent.glob(f"{prefix}*.jsonl"):
            suffix = sib.stem[len(prefix):]
            if suffix.isdigit():
                siblings.append((int(suffix), sib))
        siblings.sort(key=lambda pair: pair[0])
        parts.extend(sib for _, sib in siblings)
    return parts


def analyze_jsonl(path: Path) -> dict[str, Any]:
    events: list[dict[str, Any]] = []
    bad_lines = 0
    part_paths = _iter_session_parts(path)
    for part in part_paths:
        for raw in part.read_text(encoding="utf-8", errors="replace").splitlines():
            s = raw.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except Exception:
                bad_lines += 1
                continue
            if not isinstance(obj, dict):
                bad_lines += 1
                continue
            events.append(obj)

    by_ev: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ev in events:
        by_ev[str(ev.get("ev", "unknown"))].append(ev)

    t_vals = [v for e in events if (v := _safe_float(e.get("t_s"))) is not None]
    duration_s = max(t_vals, default=0.0)
    sessions = by_ev["session_start"]
    rollups = by_ev["audio_rollup"]
    sp_evals = by_ev["speaker_eval"]
    sp_merges = by_ev["speaker_merge"]
    ref_jobs = by_ev["refiner_job"]
    ref_errors = by_ev["refiner_error"]
    pass3_jobs = by_ev["pass3_job"]
    pass3a_jobs = by_ev["pass3a_job"]
    pass3b_sweeps = by_ev["pass3b_sweep"]
    resources = by_ev["resource_sample"]
    turn_bounds = by_ev["turn_boundary"]
    tr_traces = by_ev["translation_trace"]
    cap_emits = by_ev["caption_emit"]
    merge_evals = by_ev["speaker_merge_eval"]
    soak_digests = by_ev["soak_digest"]

    # Attribution & translation layer correlation
    tr_stages = Counter(str(e.get("stage", "unknown")) for e in tr_traces)
    tr_latencies = [
        v for e in tr_traces if e.get("stage") != "dropped_stale_epoch" and (v := _safe_float(e.get("latency_ms"))) is not None
    ]
    tr_stale_drops = tr_stages.get("dropped_stale_epoch", 0)
    sp_flips = sum(1 for e in turn_bounds if e.get("event") == "speaker_polished" and e.get("speaker_changed"))
    sp_boundaries = sum(1 for e in turn_bounds if e.get("event") == "speaker_boundary")
    final_sp_by_entry: dict[int, str] = {}
    for e in turn_bounds:
        if e.get("event") == "speaker_polished" and e.get("speaker_id"):
            final_sp_by_entry[_safe_int(e.get("entry_idx"), -1)] = str(e.get("speaker_id"))
    tr_apply_mismatches = 0
    for e in cap_emits:
        if e.get("surface") == "translation_apply":
            eidx = _safe_int(e.get("entry_idx"), -1)
            sp_at = str(e.get("speaker_id") or "")
            final_sp = final_sp_by_entry.get(eidx, "")
            if eidx >= 0 and sp_at and final_sp and sp_at != final_sp:
                tr_apply_mismatches += 1
    cap_surfaces = Counter(str(e.get("surface", "unknown")) for e in cap_emits)

    # Merge decision & near-miss audit
    merge_merged = [e for e in merge_evals if e.get("decision") == "merged"]
    merge_rejected = [e for e in merge_evals if e.get("decision") == "rejected"]
    merge_triggers = Counter(str(e.get("trigger", "unknown")) for e in merge_merged)
    merge_reject_reasons = Counter(str(e.get("reject_reason", "unknown")) for e in merge_rejected)
    near_miss_sorted = sorted(
        merge_rejected,
        key=lambda e: max(
            _float_or(e.get("c_margin"), -9.0),
            _float_or(e.get("e_margin"), -9.0),
            _float_or(e.get("sym_margin"), -9.0) if e.get("is_orphan") else -9.0,
        ),
        reverse=True,
    )
    top_near_misses = [
        {
            "keep_id": str(e.get("keep_id", "")),
            "drop_id": str(e.get("drop_id", "")),
            "reject_reason": str(e.get("reject_reason", "")),
            "centroid_sim": e.get("centroid_sim"),
            "c_thresh": e.get("c_thresh"),
            "c_margin": _safe_float(e.get("c_margin")),
            "exemplar_sim": e.get("exemplar_sim"),
            "e_thresh": e.get("e_thresh"),
        }
        for e in near_miss_sorted[:5]
    ]

    # Speaker-switch & hold decision audit (from debug_attribution_trace fields on speaker_eval)
    sw_evals = [e for e in sp_evals if "switch_reason" in e]
    sw_switches = [e for e in sw_evals if e.get("switched")]
    sw_holds = [e for e in sw_evals if str(e.get("decision", "")) in ("hold", "ambiguous_hold")]
    sw_reasons = Counter(str(e.get("switch_reason", "")) for e in sw_switches)
    hold_reasons = Counter(str(e.get("switch_reason", "")) for e in sw_holds)
    sw_margins = [
        v for e in sw_switches if (v := _safe_float(e.get("switch_margin"))) is not None
    ]
    enrolled_cnt = sum(1 for e in sw_evals if e.get("enrolled"))

    # Extended soak metrics
    max_q_hw = max((_safe_int(e.get("queue_high_water", 0)) for e in soak_digests), default=0)
    max_ws_drops = max((_safe_int(e.get("ws_dropped_frames", 0)) for e in soak_digests), default=0)
    max_telem_drops = max((_safe_int(e.get("telemetry_dropped", 0)) for e in soak_digests), default=0)

    # Audio & Pass 1 latency (skip silent rollups with step_count == 0 when aggregating step latency)
    active_rollups = [r for r in rollups if _safe_int(r.get("step_count", 1), 1) > 0]
    step_p50s = [v for r in active_rollups if (v := _safe_float(r.get("step_p50_ms"))) is not None]
    step_p95s = [v for r in active_rollups if (v := _safe_float(r.get("step_p95_ms"))) is not None]
    step_maxs = [v for r in active_rollups if (v := _safe_float(r.get("step_max_ms"))) is not None]
    rms_avgs = [v for r in rollups if (v := _safe_float(r.get("rms_db_avg"))) is not None]
    clip_total = sum(_safe_int(r.get("clip_frames", 0)) for r in rollups)
    active_s_total = sum(v for r in rollups if (v := _safe_float(r.get("active_s"))) is not None)
    silent_s_total = sum(v for r in rollups if (v := _safe_float(r.get("silent_s"))) is not None)

    # Pass 2 refiner
    ref_dropped = sum(1 for r in ref_jobs if r.get("dropped"))
    ref_ok = [r for r in ref_jobs if not r.get("dropped")]
    ref_infers = [v for r in ref_ok if (v := _safe_float(r.get("infer_ms"))) is not None]
    ref_rtfs = [v for r in ref_ok if (v := _safe_float(r.get("rtf"))) is not None]
    ref_w_infer_ms = 0.0
    ref_w_audio_s = 0.0
    for r in ref_ok:
        ims = _safe_float(r.get("infer_ms"))
        ts_val = _safe_float(r.get("trimmed_s"))
        if ts_val is None or ts_val <= 0.0:
            ts_val = _safe_float(r.get("audio_s"))
        if ims is not None and ts_val is not None and ts_val > 0.0:
            ref_w_infer_ms += ims
            ref_w_audio_s += ts_val
    ref_weighted_rtf = round((ref_w_infer_ms / 1000.0) / ref_w_audio_s, 4) if ref_w_audio_s > 0.0 else 0.0
    ref_changed = sum(1 for r in ref_ok if r.get("changed"))
    word_diffs: Counter[tuple[str, str]] = Counter()
    for r in ref_ok:
        p1 = str(r.get("pass1_text") or "")
        p2 = str(r.get("pass2_text") or "")
        if p1 and p2 and p1 != p2:
            for pair in _extract_word_diffs(p1, p2):
                word_diffs[pair] += 1

    # Pass 3 context copy-editor (LLM)
    p3_applied = sum(1 for p in pass3_jobs if str(p.get("status", "")) == "applied")
    p3_unchanged = sum(1 for p in pass3_jobs if str(p.get("status", "")) == "unchanged")
    p3_rejected = sum(1 for p in pass3_jobs if str(p.get("status", "")) == "rejected")
    p3_errors = sum(1 for p in pass3_jobs if str(p.get("status", "")) == "error")
    p3_changed = sum(1 for p in pass3_jobs if bool(p.get("changed")))
    p3_infers = [v for p in pass3_jobs if (v := _safe_float(p.get("infer_ms"))) is not None and v >= 0.0]
    p3_rets = [v for p in pass3_jobs if (v := _safe_float(p.get("token_retention"))) is not None]
    p3_reject_reasons = Counter(
        str(p.get("reason") or "unknown")
        for p in pass3_jobs
        if str(p.get("status", "")) == "rejected"
    )
    p3_ws_actions = Counter(
        str(p.get("ws_action"))
        for p in pass3_jobs
        if p.get("ws_action")
    )
    p3b_infers = [v for s in pass3b_sweeps if (v := _safe_float(s.get("infer_ms"))) is not None and v >= 0.0]
    p3b_sweeps_ms = [v for s in pass3b_sweeps if (v := _safe_float(s.get("sweep_ms"))) is not None and v >= 0.0]

    # Pass 3A unbroken 30 s acoustic beam re-decode
    p3a_applied = sum(1 for p in pass3a_jobs if str(p.get("status", "")) == "applied")
    p3a_unchanged = sum(1 for p in pass3a_jobs if str(p.get("status", "")) == "unchanged")
    p3a_rejected = sum(1 for p in pass3a_jobs if str(p.get("status", "")) == "rejected")
    p3a_yielded = sum(1 for p in pass3a_jobs if str(p.get("status", "")) in ("busy", "yielded"))
    p3a_errors = sum(1 for p in pass3a_jobs if str(p.get("status", "")) == "error")
    p3a_changed = sum(1 for p in pass3a_jobs if bool(p.get("changed")))
    p3a_eval_denom = max(0, len(pass3a_jobs) - p3a_errors - p3a_yielded)
    p3a_infers = [
        v for p in pass3a_jobs
        if str(p.get("status", "")) not in ("busy", "yielded")
        and (v := _safe_float(p.get("infer_ms"))) is not None
        and v >= 0.0
    ]
    p3a_durs = [v for p in pass3a_jobs if (v := _safe_float(p.get("audio_dur_s"))) is not None and v > 0.0]
    p3a_rets = [v for p in pass3a_jobs if (v := _safe_float(p.get("token_retention"))) is not None and v > 0.0]
    p3a_reject_reasons = Counter(
        str(p.get("reason") or "unknown")
        for p in pass3a_jobs
        if str(p.get("status", "")) == "rejected"
    )
    p3a_ws_actions = Counter(
        str(p.get("ws_action"))
        for p in pass3a_jobs
        if p.get("ws_action")
    )

    # Speaker ID decisions & cosine histogram
    sp_decisions = Counter(str(e.get("decision", "?")) for e in sp_evals)
    sp_sources = Counter(str(e.get("source", "?")) for e in sp_evals)
    sp_infers = [v for e in sp_evals if (v := _safe_float(e.get("infer_ms"))) is not None]
    top1_sims = [v for e in sp_evals if (v := _safe_float(e.get("top1_sim"))) is not None and v > -0.5]
    margins = [v for e in sp_evals if (v := _safe_float(e.get("margin"))) is not None]
    hist = Counter()
    for sim in top1_sims:
        if sim < 0.45:
            hist["<0.45"] += 1
        elif sim < 0.50:
            hist["0.45-0.50"] += 1
        elif sim < 0.55:
            hist["0.50-0.55"] += 1
        elif sim < 0.65:
            hist["0.55-0.65"] += 1
        else:
            hist[">=0.65"] += 1

    # Resource drift (steady-state starts at t >= 45 s so initial background model load doesn't skew drift)
    rss_vals = [v for r in resources if (v := _safe_float(r.get("rss_mb"))) is not None]
    rss_steady = [
        v for r in resources
        if (ts := _safe_float(r.get("t_s"))) is not None and ts >= 45.0
        and (v := _safe_float(r.get("rss_mb"))) is not None
    ]
    if not rss_steady and len(rss_vals) >= 2:
        rss_steady = rss_vals[1:]
    vram_vals = [v for r in resources if (v := _safe_float(r.get("vram_used_mb"))) is not None]
    gpu_utils = [v for r in resources if (v := _safe_float(r.get("gpu_util_pct"))) is not None]
    gc_objs = [_safe_int(r.get("gc_objects"), -1) for r in resources if r.get("gc_objects") is not None]
    gc_objs = [v for v in gc_objs if v >= 0]

    return {
        "file": str(path),
        "total_events": len(events),
        "bad_lines": bad_lines,
        "duration_s": round(duration_s, 1),
        "session_cfg": sessions[-1] if sessions else {},
        "audio": {
            "rollups": len(rollups),
            "active_s": round(active_s_total, 1),
            "silent_s": round(silent_s_total, 1),
            "step_p50_ms": round(_pct(step_p50s, 0.5), 2),
            "step_p95_ms": round(_pct(step_p95s, 0.95), 2),
            "step_max_ms": round(max(step_maxs, default=0.0), 2),
            "rms_db_avg": round(sum(rms_avgs) / len(rms_avgs), 1) if rms_avgs else None,
            "clip_frames": clip_total,
        },
        "refiner": {
            "total": len(ref_jobs),
            "completed": len(ref_ok),
            "dropped": ref_dropped,
            "errors": len(ref_errors),
            "changed_pct": round(100.0 * ref_changed / max(1, len(ref_ok)), 1),
            "infer_p50_ms": round(_pct(ref_infers, 0.5), 1),
            "infer_p95_ms": round(_pct(ref_infers, 0.95), 1),
            "avg_rtf": round(sum(ref_rtfs) / len(ref_rtfs), 4) if ref_rtfs else 0.0,
            "weighted_rtf": ref_weighted_rtf,
            "top_word_fixes": word_diffs.most_common(12),
        },
        "pass3": {
            "total": len(pass3_jobs),
            "applied": p3_applied,
            "unchanged": p3_unchanged,
            "rejected": p3_rejected,
            "errors": p3_errors,
            "changed_pct": round(100.0 * p3_changed / max(1, len(pass3_jobs) - p3_errors), 1)
            if (len(pass3_jobs) - p3_errors) > 0
            else 0.0,
            "infer_p50_ms": round(_pct(p3_infers, 0.5), 1),
            "infer_p95_ms": round(_pct(p3_infers, 0.95), 1),
            "token_retention_p50": round(_pct(p3_rets, 0.5), 3),
            "reject_reasons": dict(p3_reject_reasons),
            "ws_actions": dict(p3_ws_actions),
        },
        "pass3b": {
            "sweeps": len(pass3b_sweeps),
            "turns_evaluated": sum(_safe_int(s.get("turns_evaluated", 0)) for s in pass3b_sweeps),
            "new_embs": sum(_safe_int(s.get("new_embs", 0)) for s in pass3b_sweeps),
            "merges": sum(_safe_int(s.get("merges", 0)) for s in pass3b_sweeps),
            "turn_flips": sum(_safe_int(s.get("turn_flips", 0)) for s in pass3b_sweeps),
            "vetoed_pairs": sum(_safe_int(s.get("vetoed_pairs", 0)) for s in pass3b_sweeps),
            "ensemble_sweeps": sum(1 for s in pass3b_sweeps if bool(s.get("ensemble_active"))),
            "infer_p50_ms": round(_pct(p3b_infers, 0.5), 1),
            "infer_p95_ms": round(_pct(p3b_infers, 0.95), 1),
            "sweep_p50_ms": round(_pct(p3b_sweeps_ms, 0.5), 1),
            "sweep_p95_ms": round(_pct(p3b_sweeps_ms, 0.95), 1),
        },
        "pass3a": {
            "total": len(pass3a_jobs),
            "applied": p3a_applied,
            "unchanged": p3a_unchanged,
            "rejected": p3a_rejected,
            "yielded": p3a_yielded,
            "errors": p3a_errors,
            "changed_pct": round(100.0 * p3a_changed / max(1, p3a_eval_denom), 1)
            if p3a_eval_denom > 0
            else 0.0,
            "infer_p50_ms": round(_pct(p3a_infers, 0.5), 1),
            "infer_p95_ms": round(_pct(p3a_infers, 0.95), 1),
            "audio_dur_p50_s": round(_pct(p3a_durs, 0.5), 2),
            "token_retention_p50": round(_pct(p3a_rets, 0.5), 3),
            "reject_reasons": dict(p3a_reject_reasons),
            "ws_actions": dict(p3a_ws_actions),
        },
        "speaker": {
            "evals": len(sp_evals),
            "sources": dict(sp_sources),
            "decisions": dict(sp_decisions),
            "merges": len(sp_merges),
            "infer_p50_ms": round(_pct(sp_infers, 0.5), 1),
            "infer_p95_ms": round(_pct(sp_infers, 0.95), 1),
            "top1_sim_p50": round(_pct(top1_sims, 0.5), 3),
            "margin_p50": round(_pct(margins, 0.5), 3),
            "sim_histogram": {k: hist.get(k, 0) for k in ("<0.45", "0.45-0.50", "0.50-0.55", "0.55-0.65", ">=0.65")},
        },
        "resources": {
            "samples": len(resources),
            "rss_start_mb": rss_vals[0] if rss_vals else None,
            "rss_steady_start_mb": rss_steady[0] if rss_steady else (rss_vals[0] if rss_vals else None),
            "rss_end_mb": rss_vals[-1] if rss_vals else None,
            "rss_peak_mb": max(rss_vals) if rss_vals else None,
            "vram_start_mb": vram_vals[0] if vram_vals else None,
            "vram_end_mb": vram_vals[-1] if vram_vals else None,
            "vram_peak_mb": max(vram_vals) if vram_vals else None,
            "gpu_util_avg_pct": round(sum(gpu_utils) / len(gpu_utils), 1) if gpu_utils else None,
            "gc_objects_start": gc_objs[0] if gc_objs else None,
            "gc_objects_end": gc_objs[-1] if gc_objs else None,
        },
        "attribution": {
            "turn_boundaries": len(turn_bounds),
            "speaker_flips": sp_flips,
            "boundary_splits": sp_boundaries,
            "translation_events": len(tr_traces),
            "translation_stages": dict(tr_stages),
            "translation_stale_drops": tr_stale_drops,
            "translation_p50_ms": round(_pct(tr_latencies, 0.5), 1),
            "translation_p95_ms": round(_pct(tr_latencies, 0.95), 1),
            "caption_emits": dict(cap_surfaces),
            "translation_speaker_mismatches": tr_apply_mismatches,
            "merge_evals": {
                "merged": len(merge_merged),
                "rejected": len(merge_rejected),
                "triggers": dict(merge_triggers),
                "reject_reasons": dict(merge_reject_reasons),
                "top_near_misses": top_near_misses,
            },
            "switch_audit": {
                "traced_evals": len(sw_evals),
                "switches": len(sw_switches),
                "holds": len(sw_holds),
                "switch_reasons": dict(sw_reasons),
                "hold_reasons": dict(hold_reasons),
                "switch_margin_p50": round(_pct(sw_margins, 0.5), 3),
                "enrolled_pct": round(100.0 * enrolled_cnt / max(1, len(sw_evals)), 1) if sw_evals else 0.0,
            },
        },
        "soak": {
            "parts": len(part_paths),
            "digests": len(soak_digests),
            "max_queue_high_water": max_q_hw,
            "max_ws_dropped_frames": max_ws_drops,
            "max_telemetry_dropped": max_telem_drops,
        },
    }


def format_scorecard(report: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("=" * 72)
    lines.append(f"RHYTHM-ASR TELEMETRY SCORECARD: {Path(report['file']).name}")
    lines.append("=" * 72)
    lines.append(
        f"Duration: {report['duration_s']} s | Events: {report['total_events']} | Malformed lines: {report['bad_lines']}"
    )
    sc = report.get("session_cfg") or {}
    if sc:
        lines.append(
            f"Config: preset={sc.get('model_preset', '?')} | refiner={sc.get('refiner_model', '?')}/{sc.get('refiner_precision', '?')} | "
            f"speaker={sc.get('speaker_model', '?')} (thresh={sc.get('speaker_threshold', '?')}, max={sc.get('speaker_max_count', '?')}) | "
            f"step={sc.get('step_chunks', '?')} look={sc.get('right_frames', '?')} agc={sc.get('use_agc', '?')}"
        )

    a = report["audio"]
    lines.append("\n1. PASS 1 STREAMING & AUDIO PIPELINE")
    lines.append(
        f"   Active: {a['active_s']} s | Silent: {a['silent_s']} s | "
        f"Step latency p50={a['step_p50_ms']} ms, p95={a['step_p95_ms']} ms, max={a['step_max_ms']} ms"
    )
    lines.append(f"   RMS avg: {a['rms_db_avg']} dBFS | Clipping frames: {a['clip_frames']}")

    r = report["refiner"]
    lines.append("\n2. PASS 2 REFINER & VOCAB DIFFS")
    lines.append(
        f"   Jobs: {r['completed']} completed, {r['dropped']} dropped, {r.get('errors', 0)} errors | Changed: {r['changed_pct']}% | "
        f"Latency p50={r['infer_p50_ms']} ms, p95={r['infer_p95_ms']} ms | Avg RTF={r['avg_rtf']} (weighted={r.get('weighted_rtf', 0.0)})"
    )
    if r["top_word_fixes"]:
        lines.append("   Top Pass 1 -> Pass 2 corrections (custom_vocab candidates):")
        for (src, dst), cnt in r["top_word_fixes"][:8]:
            lines.append(f"     ({cnt}x) {src} => {dst}")

    p3 = report.get("pass3") or {}
    if p3.get("total"):
        lines.append("\n2B. PASS 3 CONTEXT COPY-EDITOR (LLM)")
        lines.append(
            f"   Jobs: {p3['total']} total ({p3['applied']} applied, {p3['unchanged']} unchanged, "
            f"{p3['rejected']} rejected, {p3['errors']} errors) | Changed: {p3['changed_pct']}%"
        )
        lines.append(
            f"   Latency p50={p3['infer_p50_ms']} ms, p95={p3['infer_p95_ms']} ms | "
            f"Retention p50={p3['token_retention_p50']} | WS actions={p3.get('ws_actions', {})}"
        )
        if p3.get("reject_reasons"):
            lines.append(f"   Diff-guard rejections: {p3['reject_reasons']}")

    p3b = report.get("pass3b") or {}
    if p3b.get("sweeps"):
        lines.append("\n2C. PASS 3B 5-MIN SPEAKER RE-CLUSTERING")
        lines.append(
            f"   Sweeps: {p3b['sweeps']} (ensemble={p3b['ensemble_sweeps']}) | Turns: {p3b['turns_evaluated']} "
            f"(new_embs={p3b['new_embs']}) | Merges: {p3b['merges']} | Flips: {p3b['turn_flips']} | Vetoed: {p3b['vetoed_pairs']}"
        )
        lines.append(
            f"   Infer p50={p3b['infer_p50_ms']} ms, p95={p3b['infer_p95_ms']} ms | "
            f"Sweep p50={p3b['sweep_p50_ms']} ms, p95={p3b['sweep_p95_ms']} ms"
        )

    p3a = report.get("pass3a") or {}
    if p3a.get("total"):
        lines.append("\n2D. PASS 3A 30S ACOUSTIC BEAM RE-DECODE")
        lines.append(
            f"   Jobs: {p3a['total']} total ({p3a['applied']} applied, {p3a['unchanged']} unchanged, "
            f"{p3a['rejected']} rejected, {p3a['yielded']} yielded, {p3a['errors']} errors) | Changed: {p3a['changed_pct']}%"
        )
        lines.append(
            f"   Latency p50={p3a['infer_p50_ms']} ms, p95={p3a['infer_p95_ms']} ms | "
            f"Span p50={p3a['audio_dur_p50_s']} s | Retention p50={p3a['token_retention_p50']}"
        )
        if p3a.get("reject_reasons"):
            lines.append(f"   Diff-guard rejections: {p3a['reject_reasons']}")

    s = report["speaker"]
    lines.append("\n3. SPEAKER ID & DIARIZATION")
    lines.append(
        f"   Evals: {s['evals']} {s['sources']} | Merges: {s['merges']} | "
        f"Infer p50={s['infer_p50_ms']} ms, p95={s['infer_p95_ms']} ms"
    )
    lines.append(f"   Decisions: {s['decisions']}")
    lines.append(f"   Top-1 cosine p50={s['top1_sim_p50']} | Margin p50={s['margin_p50']}")
    lines.append(f"   Cosine histogram: {s['sim_histogram']}")

    res = report["resources"]
    lines.append("\n4. SYSTEM & GPU DRIFT")
    if res["samples"] > 0:
        steady_s = res.get("rss_steady_start_mb")
        steady_part = (
            f" | steady={steady_s} -> {res['rss_end_mb']} MB"
            if steady_s is not None and steady_s != res["rss_start_mb"]
            else ""
        )
        lines.append(
            f"   RSS RAM: start={res['rss_start_mb']} MB -> end={res['rss_end_mb']} MB "
            f"(peak={res['rss_peak_mb']} MB{steady_part})"
        )
        lines.append(
            f"   GPU VRAM: start={res['vram_start_mb']} MB -> end={res['vram_end_mb']} MB "
            f"(peak={res['vram_peak_mb']} MB, avg util={res['gpu_util_avg_pct']}%)"
        )
        if res.get("gc_objects_start") is not None:
            lines.append(
                f"   Python GC objects: start={res['gc_objects_start']:,} -> end={res['gc_objects_end']:,}"
            )
    else:
        lines.append("   No resource samples recorded yet (sampled every 30 s while live).")

    # Actionable tuning hints
    hints: list[str] = []
    if r["dropped"] > 0:
        hints.append(f"Refiner dropped {r['dropped']} utterance(s): queue saturated; consider faster refiner or larger queue.")
    if a["clip_frames"] > 10:
        hints.append(f"Detected {a['clip_frames']} clipped audio frames: lower source volume or check AGC headroom.")
    new_cnt = s["decisions"].get("new", 0)
    if s["merges"] >= 3 or (s["evals"] >= 20 and new_cnt > 0 and s["merges"] / max(1, new_cnt) >= 0.4):
        hints.append("High speaker split + auto-merge rate: consider lowering speaker_threshold by 0.02-0.04 or raising min new-speaker duration.")
    rss_base = res.get("rss_steady_start_mb") or res["rss_start_mb"]
    if rss_base and res["rss_end_mb"] and (res["rss_end_mb"] - rss_base) > 300:
        hints.append(f"Steady-state RSS RAM grew by {res['rss_end_mb'] - rss_base:.0f} MB during session: inspect buffer retention.")
    if hints:
        lines.append("\n5. DATA-DRIVEN TUNING HINTS")
        for h in hints:
            lines.append(f"   - {h}")

    attr = report.get("attribution") or {}
    me = attr.get("merge_evals") or {}
    sw = attr.get("switch_audit") or {}
    if (
        attr.get("turn_boundaries")
        or attr.get("translation_events")
        or attr.get("caption_emits")
        or me.get("merged")
        or me.get("rejected")
        or sw.get("traced_evals")
    ):
        lines.append("\n6. SPEAKER & TRANSLATION ATTRIBUTION AUDIT")
        lines.append(
            f"   Boundaries: {attr.get('boundary_splits', 0)} splits, {attr.get('speaker_flips', 0)} retroactive flips | "
            f"Translation/speaker mismatches: {attr.get('translation_speaker_mismatches', 0)}"
        )
        lines.append(
            f"   Translations: {attr.get('translation_events', 0)} {attr.get('translation_stages', {})} | "
            f"Latency p50={attr.get('translation_p50_ms', 0.0)} ms, p95={attr.get('translation_p95_ms', 0.0)} ms | "
            f"Stale drops={attr.get('translation_stale_drops', 0)}"
        )
        lines.append(f"   Caption/Transcript emits: {attr.get('caption_emits', {})}")
        if sw.get("traced_evals"):
            lines.append(
                f"   Switch decisions: {sw.get('switches', 0)} switches {sw.get('switch_reasons', {})} | "
                f"{sw.get('holds', 0)} holds {sw.get('hold_reasons', {})} | "
                f"Switch margin p50={sw.get('switch_margin_p50', 0.0)} | Enrolled={sw.get('enrolled_pct', 0.0)}%"
            )
        if me.get("merged") or me.get("rejected"):
            lines.append(
                f"   Merge decisions: {me.get('merged', 0)} merged {me.get('triggers', {})} | "
                f"{me.get('rejected', 0)} near-miss rejected {me.get('reject_reasons', {})}"
            )
            for nm in me.get("top_near_misses") or []:
                cm_val = _safe_float(nm.get("c_margin"))
                cm_str = f"{cm_val:+.3f}" if cm_val is not None else "n/a"
                lines.append(
                    f"     Near-miss {nm['drop_id']} -> {nm['keep_id']} ({nm['reject_reason']}): "
                    f"c={nm['centroid_sim']}/{nm['c_thresh']} (margin {cm_str}), "
                    f"ex={nm['exemplar_sim']}/{nm['e_thresh']}"
                )

    soak = report.get("soak") or {}
    if soak.get("digests") or (soak.get("parts", 1) > 1):
        lines.append("\n7. EXTENDED SOAK DIAGNOSTICS")
        lines.append(
            f"   Parts: {soak.get('parts', 1)} | Digests: {soak.get('digests', 0)} | "
            f"Peak queue: {soak.get('max_queue_high_water', 0)} | "
            f"WS drops: {soak.get('max_ws_dropped_frames', 0)} | "
            f"Telemetry drops: {soak.get('max_telemetry_dropped', 0)}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze Rhythm-ASR diagnostic telemetry JSONL.")
    parser.add_argument("path", nargs="?", help="Path to telemetry-*.jsonl (defaults to newest in telemetry/)")
    parser.add_argument("--json", action="store_true", help="Output raw JSON scorecard instead of text")
    args = parser.parse_args(argv)

    target = Path(args.path) if args.path else find_latest_telemetry()
    if target is None or not target.is_file():
        if args.path:
            print(f"Telemetry file not found: {args.path}")
        else:
            print(
                f"No telemetry .jsonl files found in {TELEMETRY_DIR}. "
                "Enable 'Diagnostic Telemetry (.jsonl)' in Settings -> Captions & Audio -> Audio Device & Startup."
            )
        return 1

    report = analyze_jsonl(target)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(format_scorecard(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
