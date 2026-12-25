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


AUDIO_EXTS = (".wav", ".flac", ".ogg")


def load_wav_16k_mono(path: Path) -> np.ndarray:
    """Load `.wav` (PCM or IEEE float32), `.flac`, or `.ogg` as 16 kHz mono float32."""
    pcm: np.ndarray | None = None
    sr = 16000
    try:
        import soundfile as sf

        data, sr_in = sf.read(str(path), dtype="float32", always_2d=False)
        sr = int(sr_in)
        arr = np.asarray(data, dtype=np.float32)
        pcm = arr.mean(axis=1) if arr.ndim > 1 else arr
    except Exception:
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
    if sr != 16000 and pcm.size > 0:
        try:
            import soxr

            pcm = soxr.resample(pcm, sr, 16000).astype(np.float32, copy=False)
        except Exception:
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


def _degrade_xspaces_codec(pcm: np.ndarray, seed: int) -> np.ndarray:
    """Apply deterministic X Spaces Opus bandpass, room reflections, AGC, and ~26 dB noise."""
    rng = np.random.default_rng(seed)
    x = pcm.astype(np.float32, copy=False).reshape(-1)
    n = x.size
    if n < 512:
        return x.copy()
    reverb = x.copy()
    for d, g in ((288, 0.24), (688, 0.16), (1424, 0.10)):
        if d < n:
            reverb[d:] += g * x[:-d]
    spec = np.fft.rfft(reverb)
    freqs = np.fft.rfftfreq(n, d=1.0 / 16000.0)
    low_roll = np.clip((freqs - 125.0) / 145.0, 0.18, 1.0)
    boom = 0.35 * np.exp(-0.5 * ((freqs - 74.0) / 18.0) ** 2)
    high_roll = np.where(freqs <= 6400.0, 1.0, np.exp(-((freqs - 6400.0) / 650.0) ** 2))
    shaped = np.fft.irfft(spec * ((low_roll + boom) * high_roll), n=n).astype(np.float32)
    rms = float(np.sqrt(np.mean(shaped * shaped)) + 1e-8)
    comp = np.tanh((shaped / (rms * 3.0)) * 1.40).astype(np.float32) * 0.24
    noise_rms = float(np.sqrt(np.mean(comp * comp)) + 1e-8) * 0.048
    out = comp + rng.standard_normal(n).astype(np.float32) * noise_rms
    return np.clip(out, -0.98, 0.98).astype(np.float32)


def _collect_audio_files(root_dir: Path) -> list[Path]:
    files: list[Path] = []
    for p in sorted(root_dir.rglob("*")):
        if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
            files.append(p)
    return files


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
    group_by_parent: bool = False,
    max_clips_per_speaker: int = 3,
    augment_xspaces: bool = False,
) -> tuple[Path, int]:
    candidates: list[np.ndarray] = []
    aug_candidates: list[np.ndarray] = []
    if voiceprints_path is not None:
        candidates.extend(extract_version_matched_voiceprints(voiceprints_path, model_choice))

    wav_paths: list[Path] = []
    for d in wav_dirs:
        if d.is_dir():
            wav_paths.extend(_collect_audio_files(d))
    if wav_paths:
        diar = sp.SpeakerDiarizer(
            model_choice=model_choice,
            provider=provider,
            use_vad=False,
            strict_cuda=(provider == "cuda"),
        )
        diar.load()
        try:
            aug_seed = 70000
            if group_by_parent:
                grouped: dict[Path, list[Path]] = {}
                for wp in wav_paths:
                    grouped.setdefault(wp.parent, []).append(wp)
                clip_cap = max(1, int(max_clips_per_speaker))
                for _spk_dir, paths in sorted(grouped.items(), key=lambda kv: str(kv[0])):
                    embs: list[np.ndarray] = []
                    weights: list[float] = []
                    xsp_embs: list[np.ndarray] = []
                    xsp_weights: list[float] = []
                    for wp in paths[:clip_cap]:
                        try:
                            pcm = load_wav_16k_mono(wp)
                            if pcm.size < sp.SAMPLE_RATE:
                                continue
                            emb, q = diar.extract_embedding_with_quality(pcm)
                            if emb is not None and q >= min_quality:
                                embs.append(emb)
                                weights.append(max(0.2, float(q)))
                            if augment_xspaces:
                                deg = _degrade_xspaces_codec(pcm, seed=aug_seed)
                                aug_seed += 1
                                x_emb, x_q = diar.extract_embedding_with_quality(deg)
                                if x_emb is not None and x_q >= max(0.35, min_quality - 0.10):
                                    xsp_embs.append(x_emb)
                                    xsp_weights.append(max(0.2, float(x_q)))
                        except Exception:
                            continue
                    if embs:
                        w_arr = np.asarray(weights, dtype=np.float32)
                        mean_v = (np.stack(embs, axis=0) * w_arr[:, None]).sum(axis=0)
                        nrm = float(np.linalg.norm(mean_v))
                        if nrm > 1e-8:
                            candidates.append((mean_v / nrm).astype(np.float32, copy=False))
                    if xsp_embs:
                        xw_arr = np.asarray(xsp_weights, dtype=np.float32)
                        xmean_v = (np.stack(xsp_embs, axis=0) * xw_arr[:, None]).sum(axis=0)
                        xnrm = float(np.linalg.norm(xmean_v))
                        if xnrm > 1e-8:
                            aug_candidates.append((xmean_v / xnrm).astype(np.float32, copy=False))
            else:
                for wp in wav_paths:
                    try:
                        pcm = load_wav_16k_mono(wp)
                        if pcm.size < sp.SAMPLE_RATE:
                            continue
                        emb, q = diar.extract_embedding_with_quality(pcm)
                        if emb is not None and q >= min_quality:
                            candidates.append(emb)
                        if augment_xspaces:
                            deg = _degrade_xspaces_codec(pcm, seed=aug_seed)
                            aug_seed += 1
                            x_emb, x_q = diar.extract_embedding_with_quality(deg)
                            if x_emb is not None and x_q >= max(0.35, min_quality - 0.10):
                                aug_candidates.append(x_emb)
                    except Exception:
                        continue
        finally:
            diar.unload()

    half_cap = max(5, max_cohort_size // 2) if aug_candidates else max_cohort_size
    clean_mat = build_cohort_from_embeddings(
        candidates,
        max_pairwise_cos=max_pairwise_cos,
        max_cohort_size=half_cap,
    )
    if aug_candidates:
        aug_mat = build_cohort_from_embeddings(
            aug_candidates,
            max_pairwise_cos=max_pairwise_cos,
            max_cohort_size=max(5, max_cohort_size - int(clean_mat.shape[0])),
        )
        if clean_mat.size > 0 and aug_mat.size > 0 and clean_mat.shape[1] == aug_mat.shape[1]:
            mat = np.ascontiguousarray(np.concatenate([clean_mat, aug_mat], axis=0), dtype=np.float32)
        else:
            mat = clean_mat if clean_mat.size > 0 else aug_mat
    else:
        mat = clean_mat
    out_path = out_dir / f"asnorm_cohort_{model_choice}.npz"
    save_cohort_npz(out_path, mat, min_speakers=min_speakers)
    return out_path, int(mat.shape[0])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build local AS-Norm imposter cohorts for Rhythm-ASR speaker models.")
    ap.add_argument("--models", nargs="+", default=["redimnet2_plus"], choices=["redimnet2_b6", "redimnet2_plus", "resnet293"])
    ap.add_argument("--wav-dir", action="append", type=Path, default=[], help="Folder(s) containing WAV/FLAC/OGG speech clips")
    ap.add_argument("--group-by-parent", action="store_true", help="Aggregate clips per speaker parent folder into 1 centroid")
    ap.add_argument("--max-clips-per-speaker", type=int, default=3, help="Max clips aggregated per speaker folder")
    ap.add_argument("--augment-xspaces", action="store_true", help="Add X Spaces codec-matched imposter centroids alongside clean centroids")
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
            group_by_parent=bool(args.group_by_parent),
            max_clips_per_speaker=int(args.max_clips_per_speaker),
            augment_xspaces=bool(args.augment_xspaces),
        )
        print(f"[ok] Built {out_p} ({count} diverse speaker centroids)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
