"""Deterministic $0 local AS-Norm imposter cohort builder for Rhythm-ASR.

Generates L2-normalized `models/speaker/cohorts/asnorm_cohort_<model>.npz` files
(`speaker_centroids` float32 `[N, D]`, loaded with `allow_pickle=False`) from
local `.wav` directories and/or version-matched `voiceprints.json` profiles.

Examples:
  # Build cohort for ReDimNet2-B6 and ReDimNet2+ from local speech WAV clips:
  python scripts/build_asnorm_cohort.py --wav-dir transcripts/clips --include-voiceprints --models redimnet2_b6 redimnet2_plus
"""

from __future__ import annotations

import argparse
import json
import sys
import wave
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import speaker_id as sp


def load_wav_16k_mono(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        pcm = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width {sw} in {path}")
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1)
    if sr != 16000:
        n_out = max(1, int(round(pcm.size * 16000.0 / float(sr))))
        xp = np.linspace(0.0, 1.0, pcm.size, endpoint=False)
        xq = np.linspace(0.0, 1.0, n_out, endpoint=False)
        pcm = np.interp(xq, xp, pcm).astype(np.float32)
    return np.ascontiguousarray(pcm, dtype=np.float32)


def build_cohort_from_embeddings(
    embeddings: list[np.ndarray],
    *,
    max_pairwise_cos: float = 0.72,
    max_cohort_size: int = 400,
) -> np.ndarray:
    """Select diverse L2-normalized speaker centroids so duplicate voices never skew AS-Norm."""
    selected: list[np.ndarray] = []
    cap = max(5, int(max_cohort_size))
    cos_ceil = float(max(0.40, min(0.95, max_pairwise_cos)))
    for raw in embeddings:
        v = np.asarray(raw, dtype=np.float32).reshape(-1)
        if v.size == 0 or not np.all(np.isfinite(v)):
            continue
        if selected and v.size != selected[0].size:
            continue
        nrm = float(np.linalg.norm(v))
        if nrm <= 1e-8:
            continue
        v = (v / nrm).astype(np.float32, copy=False)
        if selected:
            mat = np.stack(selected, axis=0)
            if float(np.max(mat @ v)) >= cos_ceil:
                continue
        selected.append(v)
        if len(selected) >= cap:
            break
    if not selected:
        return np.zeros((0, 0), dtype=np.float32)
    return np.ascontiguousarray(np.stack(selected, axis=0), dtype=np.float32)


def extract_version_matched_voiceprints(
    voiceprints_path: Path,
    model_choice: str,
) -> list[np.ndarray]:
    """Load strictly version-compatible speaker centroids from voiceprints.json."""
    if not voiceprints_path.is_file():
        return []
    raw = json.loads(voiceprints_path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict):
        return []
    want_file, want_dim = sp.SpeakerDiarizer.canonical_choice_spec(model_choice)
    want_ver = sp.canonical_speaker_model_version(want_file, want_dim)
    out: list[np.ndarray] = []
    for _name, entry in sorted(raw.items()):
        if not isinstance(entry, dict):
            continue
        matched = sp.SpeakerDiarizer._select_voiceprint_variant(entry, want_file, want_ver, want_dim)
        if matched is None:
            continue
        vecs = [
            np.asarray(v, dtype=np.float32)
            for v in matched.get("exemplars", [])
            if isinstance(v, list) and len(v) == want_dim
        ]
        vecs = [v for v in vecs if np.all(np.isfinite(v)) and float(np.linalg.norm(v)) > 1e-8]
        if not vecs:
            continue
        qs_raw = matched.get("qualities", [])
        ws = np.array(
            [
                max(0.2, float(qs_raw[i])) if (isinstance(qs_raw, list) and i < len(qs_raw)) else 1.0
                for i in range(len(vecs))
            ],
            dtype=np.float32,
        )
        mean_v = (np.stack(vecs, axis=0) * ws[:, None]).sum(axis=0)
        nrm = float(np.linalg.norm(mean_v))
        if nrm > 1e-8:
            out.append((mean_v / nrm).astype(np.float32, copy=False))
    return out


def save_cohort_npz(out_path: Path, centroids: np.ndarray, *, min_speakers: int = 5) -> Path:
    if centroids.ndim != 2 or centroids.shape[0] < min_speakers:
        raise ValueError(
            f"AS-Norm cohort requires at least {min_speakers} diverse speakers (got {centroids.shape[0] if centroids.ndim == 2 else 0})."
        )
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = target.with_name(target.name + ".tmp")
    try:
        with tmp_npz.open("wb") as f_out:
            np.savez_compressed(
                f_out,
                speaker_centroids=np.ascontiguousarray(centroids, dtype=np.float32),
            )
        with np.load(str(tmp_npz), allow_pickle=False) as check_npz:
            loaded = np.asarray(check_npz["speaker_centroids"], dtype=np.float32)
            if loaded.shape != centroids.shape:
                raise RuntimeError("AS-Norm cohort verification shape mismatch")
        tmp_npz.replace(target)
    except Exception:
        try:
            tmp_npz.unlink(missing_ok=True)
        except Exception:
            pass
        raise
    return target


def build_for_model(
    model_choice: str,
    *,
    wav_dirs: list[Path],
    voiceprints_path: Path | None,
    out_dir: Path,
    provider: str = "cuda",
    min_quality: float = 0.50,
    max_pairwise_cos: float = 0.72,
    max_cohort_size: int = 400,
    min_speakers: int = 5,
) -> tuple[Path, int]:
    candidates: list[np.ndarray] = []
    if voiceprints_path is not None:
        candidates.extend(extract_version_matched_voiceprints(voiceprints_path, model_choice))

    wav_paths: list[Path] = []
    for d in wav_dirs:
        if d.is_dir():
            wav_paths.extend(sorted(d.rglob("*.wav")))
    if wav_paths:
        diar = sp.SpeakerDiarizer(
            model_choice=model_choice,
            provider=provider,
            use_vad=False,
            strict_cuda=(provider == "cuda"),
        )
        diar.load()
        try:
            for wp in wav_paths:
                try:
                    pcm = load_wav_16k_mono(wp)
                    if pcm.size < sp.SAMPLE_RATE:
                        continue
                    emb, q = diar.extract_embedding_with_quality(pcm)
                    if emb is not None and q >= min_quality:
                        candidates.append(emb)
                except Exception:
                    continue
        finally:
            diar.unload()

    mat = build_cohort_from_embeddings(
        candidates,
        max_pairwise_cos=max_pairwise_cos,
        max_cohort_size=max_cohort_size,
    )
    out_path = out_dir / f"asnorm_cohort_{model_choice}.npz"
    save_cohort_npz(out_path, mat, min_speakers=min_speakers)
    return out_path, int(mat.shape[0])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build local AS-Norm imposter cohorts for Rhythm-ASR speaker models.")
    ap.add_argument("--models", nargs="+", default=["redimnet2_b6"], choices=["redimnet2_b6", "redimnet2_plus", "resnet293"])
    ap.add_argument("--wav-dir", action="append", type=Path, default=[], help="Folder(s) containing 16 kHz / WAV speech clips")
    ap.add_argument("--include-voiceprints", action="store_true", help="Include version-matched centroids from voiceprints.json")
    ap.add_argument("--voiceprints-path", type=Path, default=sp.VOICEPRINTS_FILE)
    ap.add_argument("--out-dir", type=Path, default=sp.COHORTS_DIR)
    ap.add_argument("--provider", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--min-quality", type=float, default=0.50)
    ap.add_argument("--max-pairwise-cos", type=float, default=0.72)
    ap.add_argument("--max-cohort-size", type=int, default=400)
    ap.add_argument("--min-speakers", type=int, default=5)
    args = ap.parse_args(argv)

    vp = args.voiceprints_path if args.include_voiceprints else None
    for m in args.models:
        out_p, count = build_for_model(
            m,
            wav_dirs=list(args.wav_dir),
            voiceprints_path=vp,
            out_dir=args.out_dir,
            provider=args.provider,
            min_quality=args.min_quality,
            max_pairwise_cos=args.max_pairwise_cos,
            max_cohort_size=args.max_cohort_size,
            min_speakers=args.min_speakers,
        )
        print(f"[ok] Built {out_p} ({count} diverse speaker centroids)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
