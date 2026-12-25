"""Offline voiceprint hygiene, duplicate audit, outlier cleaner, and safe merger.

Deterministic $0 local utility (NumPy + stdlib only, zero GPU, dry-run by default).

Examples:
  # Read-only audit of voiceprints.json (duplicates, outlier exemplars, file size):
  python audit_voiceprints.py

  # Manually merge two saved voiceprints (creates timestamped backup first):
  python audit_voiceprints.py --merge "Guest Copy" "Ariel-X" --apply

  # Prune poisoned/noisy outlier exemplars (leave-one-out similarity < 0.50):
  python audit_voiceprints.py --prune-outliers --apply

  # Ultra-high-confidence auto-merge (only >= 0.80 centroid AND >= 0.82 best exemplar):
  python audit_voiceprints.py --auto-merge --apply

  # Compact pretty-printed voiceprints.json (~3.3x smaller, UTF-8/LF):
  python audit_voiceprints.py --compact --apply
"""

from __future__ import annotations

import argparse
import datetime
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from speaker_id import (
    ROOT_DIR,
    VOICEPRINTS_FILE,
    SpeakerDiarizer,
    SpeakerProfile,
    canonical_speaker_model_version,
)

MAX_EXEMPLARS = SpeakerDiarizer.MAX_EXEMPLARS


def _normalize(vec: np.ndarray) -> np.ndarray:
    v = vec.astype(np.float32, copy=False)
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32, copy=False) if n > 1e-8 else v


def _load_voiceprints(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Voiceprints file not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return raw


def _write_compact(path: Path, data: dict) -> None:
    """Write compact UTF-8/LF JSON matching SpeakerDiarizer._write_voiceprints_json()."""
    def _round_entry(obj: dict) -> dict:
        out_e = dict(obj)
        if isinstance(out_e.get("exemplars"), list):
            out_e["exemplars"] = [
                [round(float(x), 6) for x in vec] if isinstance(vec, list) else vec
                for vec in out_e["exemplars"]
            ]
        if isinstance(out_e.get("qualities"), list):
            out_e["qualities"] = [round(float(q), 4) for q in out_e["qualities"]]
        if isinstance(out_e.get("variants"), dict):
            out_e["variants"] = {
                str(mk): (_round_entry(mv) if isinstance(mv, dict) else mv)
                for mk, mv in out_e["variants"].items()
            }
        return out_e

    parts: list[str] = ["{"]
    items = list(data.items())
    for idx, (k, entry) in enumerate(items):
        comma = "," if idx < len(items) - 1 else ""
        compact_entry = _round_entry(entry) if isinstance(entry, dict) else entry
        val_json = json.dumps(compact_entry, separators=(",", ":"))
        parts.append(f"  {json.dumps(k)}: {val_json}{comma}")
    parts.append("}")
    payload = "\n".join(parts) + "\n"
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        f.write(payload)
    tmp.replace(path)


def _backup_file(path: Path, backup_dir: Path) -> Path:
    backup_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    dst = backup_dir / f"{path.stem}_{ts}{path.suffix}"
    shutil.copy2(path, dst)
    return dst


def _build_profiles(data: dict) -> dict[str, tuple[str, int, SpeakerProfile]]:
    profiles: dict[str, tuple[str, int, SpeakerProfile]] = {}
    for name, entry in data.items():
        if not isinstance(entry, dict):
            continue
        model = str(entry.get("model", ""))
        dim = int(entry.get("dim", 0))
        raw_ex = entry.get("exemplars", [])
        raw_qs = entry.get("qualities", [])
        vecs: list[np.ndarray] = []
        quals: list[float] = []
        for idx_v, v in enumerate(raw_ex):
            if not (isinstance(v, list) and len(v) == dim and dim > 0):
                continue
            arr = np.array(v, dtype=np.float32)
            if not np.all(np.isfinite(arr)) or float(np.linalg.norm(arr)) <= 1e-8:
                continue
            vecs.append(_normalize(arr))
            qv = 1.0
            if isinstance(raw_qs, list) and idx_v < len(raw_qs):
                try:
                    qv = max(0.2, min(1.0, float(raw_qs[idx_v])))
                except (TypeError, ValueError):
                    qv = 1.0
            quals.append(qv)
        if not vecs:
            continue
        prof = SpeakerProfile(
            speaker_id=str(name),
            exemplars=vecs[:MAX_EXEMPLARS],
            qualities=quals[:MAX_EXEMPLARS],
            saved=True,
            count=len(vecs),
        )
        profiles[str(name)] = (model, dim, prof)
    return profiles


def _find_duplicate_pairs(
    profiles: dict[str, tuple[str, int, SpeakerProfile]],
    review_centroid: float = 0.65,
    review_exemplar: float = 0.72,
) -> list[tuple[str, str, float, float]]:
    names = sorted(profiles.keys())
    pairs: list[tuple[str, str, float, float]] = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            na, nb = names[i], names[j]
            ma, da, pa = profiles[na]
            mb, db, pb = profiles[nb]
            if ma != mb or da != db or pa.centroid is None or pb.centroid is None:
                continue
            c_sim = float(np.dot(pa.centroid, pb.centroid))
            max_ex = max(
                float(np.dot(ea, eb))
                for ea in pa.exemplars
                for eb in pb.exemplars
            )
            if c_sim >= review_centroid or max_ex >= review_exemplar:
                pairs.append((na, nb, c_sim, max_ex))
    pairs.sort(key=lambda item: (-item[2], -item[3], item[0], item[1]))
    return pairs


def _find_outliers(
    profiles: dict[str, tuple[str, int, SpeakerProfile]],
    outlier_thresh: float = 0.50,
) -> list[tuple[str, int, float]]:
    """Return `(speaker_name, exemplar_idx, leave_one_out_sim)` for noisy/poisoned exemplars."""
    outliers: list[tuple[str, int, float]] = []
    for name in sorted(profiles.keys()):
        _m, _d, prof = profiles[name]
        if len(prof.exemplars) < 3:
            continue
        for idx, ex in enumerate(prof.exemplars):
            others = [e for k, e in enumerate(prof.exemplars) if k != idx]
            other_mean = _normalize(np.stack(others, axis=0).mean(axis=0))
            loo_sim = float(np.dot(ex, other_mean))
            if loo_sim < outlier_thresh:
                outliers.append((name, idx, loo_sim))
    return outliers


def _merge_entry(data: dict, profiles: dict[str, tuple[str, int, SpeakerProfile]], src_name: str, tgt_name: str) -> int:
    if src_name not in profiles or tgt_name not in profiles:
        raise KeyError(f"Speaker not found (source={src_name!r}, target={tgt_name!r}).")
    if src_name == tgt_name:
        raise ValueError("Source and target speakers must be distinct.")
    ms, ds, ps = profiles[src_name]
    mt, dt, pt = profiles[tgt_name]
    if ms != mt or ds != dt:
        raise ValueError(f"Model/dim mismatch: {src_name} ({ms}/{ds}) vs {tgt_name} ({mt}/{dt}).")

    absorbed = 0
    for ex, qv in zip(ps.exemplars, ps.qualities):
        if pt.absorb_manual_exemplar(ex, max_exemplars=MAX_EXEMPLARS, quality=float(qv)):
            absorbed += 1
    prev_src = data.get(src_name)
    prev_tgt = data.get(tgt_name)
    merged_entry = dict(prev_tgt) if isinstance(prev_tgt, dict) else {}
    active_bank = {
        "model": mt,
        "model_version": canonical_speaker_model_version(mt, dt),
        "dim": dt,
        "qualities": [round(float(q), 4) for q in pt.qualities[:MAX_EXEMPLARS]],
        "exemplars": [[round(float(x), 6) for x in ex] for ex in pt.exemplars[:MAX_EXEMPLARS]],
    }
    merged_entry.update(active_bank)

    # Preserve and merge all non-active banked model variants across both source and target entries
    combined_vars: dict[str, dict] = {}
    for entry_obj in (prev_tgt, prev_src):
        if not isinstance(entry_obj, dict):
            continue
        evars = entry_obj.get("variants")
        if isinstance(evars, dict):
            for mk, mv in evars.items():
                if not isinstance(mv, dict) or not isinstance(mv.get("exemplars"), list):
                    continue
                mk_s = str(mk)
                if mk_s == mt:
                    continue
                if mk_s not in combined_vars:
                    combined_vars[mk_s] = dict(mv)
                else:
                    # Merge diverse exemplars for matching non-active variant bank
                    dst_v = combined_vars[mk_s]
                    v_dim = int(dst_v.get("dim", 0) or 0)
                    if int(mv.get("dim", 0) or 0) == v_dim and v_dim > 0:
                        d_vecs = [
                            _normalize(np.array(v, dtype=np.float32))
                            for v in dst_v.get("exemplars", [])
                            if isinstance(v, list) and len(v) == v_dim
                        ]
                        d_qs = [
                            float(q) for q in (dst_v.get("qualities") or [1.0] * len(d_vecs))
                        ][: len(d_vecs)]
                        if d_vecs:
                            tmp_p = SpeakerProfile(tgt_name, exemplars=d_vecs, qualities=d_qs, saved=True)
                            s_raw_q = mv.get("qualities") if isinstance(mv.get("qualities"), list) else []
                            for s_i, sv in enumerate(mv.get("exemplars", [])):
                                if isinstance(sv, list) and len(sv) == v_dim:
                                    sq = float(s_raw_q[s_i]) if s_i < len(s_raw_q) else 1.0
                                    tmp_p.absorb_manual_exemplar(
                                        _normalize(np.array(sv, dtype=np.float32)),
                                        max_exemplars=MAX_EXEMPLARS,
                                        quality=sq,
                                    )
                            dst_v["exemplars"] = [
                                [round(float(x), 6) for x in ex] for ex in tmp_p.exemplars[:MAX_EXEMPLARS]
                            ]
                            dst_v["qualities"] = [
                                round(float(q), 4) for q in tmp_p.qualities[:MAX_EXEMPLARS]
                            ]
    if combined_vars or (isinstance(merged_entry.get("variants"), dict) and len(merged_entry["variants"]) > 1):
        combined_vars[mt] = dict(active_bank)
        merged_entry["variants"] = combined_vars
    data[tgt_name] = merged_entry
    data.pop(src_name, None)
    profiles.pop(src_name, None)
    return absorbed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit, de-poison, compact, and safely merge saved voiceprints (dry-run by default)."
    )
    parser.add_argument("--file", type=Path, default=VOICEPRINTS_FILE, help="Path to voiceprints.json")
    parser.add_argument("--backup-dir", type=Path, default=ROOT_DIR / "backups", help="Backup folder for --apply writes")
    parser.add_argument("--apply", action="store_true", help="Write approved changes after creating a timestamped backup")
    parser.add_argument("--merge", nargs=2, metavar=("SOURCE", "TARGET"), help="Merge SOURCE voiceprint into TARGET")
    parser.add_argument("--auto-merge", action="store_true", help="Auto-merge ultra-high-confidence duplicate pairs")
    parser.add_argument("--min-centroid", type=float, default=0.80, help="Min centroid cosine for --auto-merge (default: 0.80)")
    parser.add_argument("--min-exemplar", type=float, default=0.82, help="Min best-exemplar cosine for --auto-merge (default: 0.82)")
    parser.add_argument("--prune-outliers", action="store_true", help="Remove noisy/poisoned exemplars below --outlier-thresh")
    parser.add_argument("--outlier-thresh", type=float, default=0.50, help="Leave-one-out cosine threshold for outliers (default: 0.50)")
    parser.add_argument("--compact", action="store_true", help="Rewrite voiceprints.json in compact UTF-8/LF format")
    args = parser.parse_args(argv)

    vp_path: Path = args.file
    if not vp_path.is_file():
        print(f"No voiceprints file found at {vp_path}.")
        return 0

    raw_size = vp_path.stat().st_size
    data = _load_voiceprints(vp_path)
    profiles = _build_profiles(data)
    total_ex = sum(len(p.exemplars) for _, _, p in profiles.values())

    print(f"=== Voiceprints Audit: {vp_path} ===")
    print(f"Speakers: {len(profiles)} | Total exemplars: {total_ex} | File size: {raw_size / 1024:.1f} KB")
    for name in sorted(profiles.keys()):
        model, dim, prof = profiles[name]
        print(f"  - {name}: {len(prof.exemplars)}/{MAX_EXEMPLARS} exemplars ({model}, dim={dim})")

    pairs = _find_duplicate_pairs(profiles)
    very_high = [p for p in pairs if p[2] >= args.min_centroid and p[3] >= args.min_exemplar]
    review = [p for p in pairs if p not in very_high]

    print(f"\nDuplicate candidates (very high >= {args.min_centroid:.2f} centroid & >= {args.min_exemplar:.2f} exemplar): {len(very_high)}")
    for na, nb, c_sim, ex_sim in very_high:
        print(f"  [VERY HIGH] {na!r} <-> {nb!r}: centroid={c_sim:.3f}, max_exemplar={ex_sim:.3f}")
    if review:
        print(f"Review candidates (similar voices, verify manually): {len(review)}")
        for na, nb, c_sim, ex_sim in review:
            print(f"  [REVIEW]    {na!r} <-> {nb!r}: centroid={c_sim:.3f}, max_exemplar={ex_sim:.3f}")

    outliers = _find_outliers(profiles, outlier_thresh=args.outlier_thresh)
    print(f"\nOutlier exemplars (leave-one-out < {args.outlier_thresh:.2f}): {len(outliers)}")
    for name, idx, sim in outliers:
        print(f"  [OUTLIER]   {name!r} exemplar[{idx}]: loo_sim={sim:.3f}")

    wants_write = bool(args.merge or args.auto_merge or args.prune_outliers or args.compact)
    if not wants_write:
        print("\nMode: READ-ONLY AUDIT (no files modified).")
        return 0

    changed = False
    actions: list[str] = []

    if args.prune_outliers and outliers:
        by_sp: dict[str, set[int]] = {}
        for name, idx, _sim in outliers:
            by_sp.setdefault(name, set()).add(idx)
        for name, bad_idxs in sorted(by_sp.items()):
            model, dim, prof = profiles[name]
            kept_pairs = [
                (ex, prof.qualities[k] if k < len(prof.qualities) else 1.0)
                for k, ex in enumerate(prof.exemplars)
                if k not in bad_idxs
            ]
            if not kept_pairs:
                # Never leave a speaker empty: keep the exemplar closest to the centroid
                best_k = int(np.argmax([float(np.dot(ex, prof.centroid)) for ex in prof.exemplars]))
                best_q = prof.qualities[best_k] if best_k < len(prof.qualities) else 1.0
                kept_pairs = [(prof.exemplars[best_k], best_q)]
            removed_n = len(prof.exemplars) - len(kept_pairs)
            if removed_n > 0:
                kept = [ex for ex, _ in kept_pairs]
                kept_qs = [float(q) for _, q in kept_pairs]
                prof.exemplars = kept
                prof.qualities = kept_qs
                prof._recompute_centroid()
                prev_e = dict(data.get(name)) if isinstance(data.get(name), dict) else {}
                updated_bank = {
                    "model": model,
                    "model_version": canonical_speaker_model_version(model, dim),
                    "dim": dim,
                    "qualities": [round(float(q), 4) for q in kept_qs],
                    "exemplars": [[round(float(x), 6) for x in ex] for ex in kept],
                }
                prev_e.update(updated_bank)
                if isinstance(prev_e.get("variants"), dict) and model in prev_e["variants"]:
                    prev_vars = dict(prev_e["variants"])
                    prev_vars[model] = dict(updated_bank)
                    prev_e["variants"] = prev_vars
                data[name] = prev_e
                actions.append(f"Pruned {removed_n} outlier exemplar(s) from {name!r} ({len(kept)} kept)")
                changed = True

    if args.merge:
        src_name, tgt_name = args.merge
        absorbed = _merge_entry(data, profiles, src_name, tgt_name)
        actions.append(f"Merged {src_name!r} -> {tgt_name!r} (absorbed {absorbed} diverse exemplar(s))")
        changed = True

    if args.auto_merge:
        while True:
            cur_pairs = _find_duplicate_pairs(profiles, review_centroid=args.min_centroid, review_exemplar=args.min_exemplar)
            eligible = [p for p in cur_pairs if p[2] >= args.min_centroid and p[3] >= args.min_exemplar]
            if not eligible:
                break
            na, nb, c_sim, ex_sim = eligible[0]
            # Keep whichever has more exemplars (tie-break alphabetically)
            pa, pb = profiles[na][2], profiles[nb][2]
            if len(pb.exemplars) > len(pa.exemplars):
                src_name, tgt_name = na, nb
            else:
                src_name, tgt_name = nb, na
            absorbed = _merge_entry(data, profiles, src_name, tgt_name)
            actions.append(
                f"Auto-merged {src_name!r} -> {tgt_name!r} "
                f"(centroid={c_sim:.3f}, max_ex={ex_sim:.3f}, absorbed={absorbed})"
            )
            changed = True

    if args.compact:
        actions.append("Rewrote voiceprints.json in compact UTF-8/LF format")
        changed = True

    if not changed:
        print("\nNo matching changes to apply.")
        return 0

    print("\nPlanned actions:")
    for act in actions:
        print(f"  * {act}")

    if not args.apply:
        print("\nDRY-RUN ONLY: pass --apply to create a backup and write these changes.")
        return 0

    bak = _backup_file(vp_path, args.backup_dir)
    _write_compact(vp_path, data)
    new_size = vp_path.stat().st_size
    print(f"\nBackup saved: {bak}")
    print(f"Rollback:     Copy-Item '{bak}' '{vp_path}' -Force")
    print(f"Updated {vp_path}: {raw_size / 1024:.1f} KB -> {new_size / 1024:.1f} KB ({len(profiles)} speaker(s))")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
