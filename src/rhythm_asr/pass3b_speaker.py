"""Pass 3B: 5-Minute Retroactive Speaker Re-Clustering over RollingAudioSlotRing (#28 Phase 2).

Consumes the bounded 5 x 60 s RAM audio slot ring (`RollingAudioSlotRing.extract_range`) to:
  1. Collapse ghost speaker splits via AS-Norm-calibrated agglomerative clustering with strict
     co-occurrence overlap vetoes and saved/user-named speaker protection.
  2. Re-attribute isolated misattributed settled turns with high confidence margin so broken
     cross-speaker fragments re-stitch cleanly into unbroken same-speaker paragraphs.

Runs at +0 MB extra VRAM by default (reusing the resident speaker model with fixed [1, 96000]
CUDA shape-cache preservation). Optionally loads an auxiliary ReDimNet2-B6 embedder when
`pass3_speaker_ensemble_enabled=True` and `models/speaker/ReDimNet2B6.onnx` is installed on disk,
fusing primary + B6 similarities conservatively with a fail-closed agreement veto and guaranteed
VRAM release on disable / unload / shutdown.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from rhythm_asr.gui_config import OverlayConfig
from rhythm_asr.replay_clip import RollingAudioSlotRing
from rhythm_asr.speaker_id import REDIMNET2_B6_MODEL, SAMPLE_RATE, SpeakerDiarizer
from rhythm_asr.text_format import TranscriptLogger

logger = logging.getLogger("parakeet_pass3b")

PASS3B_LOOKBACK_S = 300.0
PASS3B_SETTLE_DELAY_S = 15.0
PASS3B_SWEEP_INTERVAL_S = 45.0
PASS3B_MIN_TURN_AUDIO_S = 1.2
PASS3B_MIN_FLIP_AUDIO_S = 1.5
PASS3B_MAX_TURN_EXTRACT_S = 14.0
PASS3B_MAX_OVERLAP_CLUSTER = 0.25
PASS3B_MAX_OVERLAP_FLIP = 0.20
PASS3B_MIN_QUALITY_CLUSTER = 0.45
PASS3B_MIN_QUALITY_FLIP = 0.58
PASS3B_FLIP_MARGIN = 0.14
PASS3B_ENSEMBLE_PRIMARY_WEIGHT = 0.60
PASS3B_ENSEMBLE_B6_WEIGHT = 0.40
PASS3B_MAX_MERGES_PER_SWEEP = 4
PASS3B_MAX_FLIPS_PER_SWEEP = 8
PASS3B_MAX_CACHE_ENTRIES = 500
PASS3B_MAX_NEW_EMBS_PER_SWEEP = 24

_GUEST_NUM_RE = re.compile(r"^Speaker\s+(\d+)$", re.IGNORECASE)


def _guest_sort_num(sp_id: str) -> int:
    m = _GUEST_NUM_RE.match((sp_id or "").strip())
    return int(m.group(1)) if m else 10**9


@dataclass(frozen=True)
class Pass3BTurnFeature:
    """Cached acoustic speaker embedding & quality metadata for a single settled turn."""

    entry_idx: int
    speaker_id: str
    speaker_label: str
    started_t: float
    created_t: float
    duration_s: float
    primary_emb: np.ndarray
    quality: float
    overlap_ratio: float
    b6_emb: np.ndarray | None = None
    b6_quality: float = 0.0


@dataclass(frozen=True)
class Pass3BClusterMerge:
    drop_id: str
    keep_id: str
    centroid_sim: float
    avg_linkage_sim: float
    top2_sim: float
    ensemble_used: bool = False


@dataclass(frozen=True)
class Pass3BTurnFlip:
    entry_idx: int
    old_speaker_id: str
    old_speaker_label: str
    new_speaker_id: str
    new_speaker_label: str
    new_sim: float
    old_sim: float
    margin: float
    ensemble_used: bool = False


@dataclass(frozen=True)
class Pass3BSweepResult:
    epoch: int
    merges: tuple[Pass3BClusterMerge, ...] = ()
    flips: tuple[Pass3BTurnFlip, ...] = ()
    turns_evaluated: int = 0
    new_embs: int = 0
    vetoed_pairs: int = 0
    ensemble_active: bool = False
    infer_ms: float = 0.0
    sweep_ms: float = 0.0


def _l2_normalize(vec: np.ndarray) -> np.ndarray | None:
    n = float(np.linalg.norm(vec))
    if not np.isfinite(n) or n <= 1e-8:
        return None
    return (vec / n).astype(np.float32, copy=False)


def _weighted_centroid(embs: list[np.ndarray], weights: list[float]) -> np.ndarray | None:
    if not embs:
        return None
    w = np.array([max(0.2, float(x)) for x in weights], dtype=np.float32)
    mat = np.stack(embs, axis=0)
    return _l2_normalize((mat * w[:, None]).sum(axis=0))


def _canonical_pair(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a < b else (b, a)


def _choose_keep_drop(
    sp_a: str,
    sp_b: str,
    profiles: dict[str, dict[str, Any]],
) -> tuple[str, str] | None:
    """Choose (keep_id, drop_id) preserving saved/named/higher-count/older speakers; None if both protected."""
    pa = profiles.get(sp_a, {})
    pb = profiles.get(sp_b, {})
    a_prot = bool(pa.get("saved") or pa.get("named"))
    b_prot = bool(pb.get("saved") or pb.get("named"))
    if a_prot and b_prot:
        return None
    if a_prot and not b_prot:
        return sp_a, sp_b
    if b_prot and not a_prot:
        return sp_b, sp_a
    cnt_a = int(pa.get("count", 0))
    cnt_b = int(pb.get("count", 0))
    if cnt_a != cnt_b:
        return (sp_a, sp_b) if cnt_a > cnt_b else (sp_b, sp_a)
    na, nb = _guest_sort_num(sp_a), _guest_sort_num(sp_b)
    if na != nb:
        return (sp_a, sp_b) if na < nb else (sp_b, sp_a)
    return (sp_a, sp_b) if sp_a < sp_b else (sp_b, sp_a)


def _cluster_pair_linkage(
    turns_a: list[Pass3BTurnFeature],
    turns_b: list[Pass3BTurnFeature],
    score_pair_fn: Callable[[np.ndarray, np.ndarray], float],
    *,
    use_b6: bool = False,
) -> tuple[float, float, float] | None:
    """Compute (centroid_sim, avg_linkage_sim, top2_sim) between two clusters."""
    if use_b6:
        ea = [t.b6_emb for t in turns_a if t.b6_emb is not None]
        wa = [t.b6_quality for t in turns_a if t.b6_emb is not None]
        eb = [t.b6_emb for t in turns_b if t.b6_emb is not None]
        wb = [t.b6_quality for t in turns_b if t.b6_emb is not None]
    else:
        ea = [t.primary_emb for t in turns_a]
        wa = [t.quality for t in turns_a]
        eb = [t.primary_emb for t in turns_b]
        wb = [t.quality for t in turns_b]
    if not ea or not eb:
        return None
    ca = _weighted_centroid(ea, wa)
    cb = _weighted_centroid(eb, wb)
    if ca is None or cb is None:
        return None
    c_sim = float(score_pair_fn(ca, cb))
    # Cap cross-turn pairs to most recent 10 turns per cluster to keep O(1) bounded CPU
    ea_cap = ea[-10:]
    eb_cap = eb[-10:]
    sims: list[float] = []
    for va in ea_cap:
        for vb in eb_cap:
            sims.append(float(score_pair_fn(va, vb)))
    if not sims:
        return None
    avg_sim = float(sum(sims) / len(sims))
    if len(sims) >= 2:
        s_sorted = sorted(sims, reverse=True)
        top2_sim = 0.5 * (s_sorted[0] + s_sorted[1])
    else:
        top2_sim = sims[0]
    return c_sim, avg_sim, top2_sim


def plan_pass3b_actions(
    turns: list[Pass3BTurnFeature],
    *,
    profiles: dict[str, dict[str, Any]],
    vetoed_pairs: frozenset[tuple[str, str]],
    threshold: float,
    score_primary_pair: Callable[[np.ndarray, np.ndarray], float],
    score_primary_profiles: Callable[[np.ndarray], dict[str, float]],
    score_b6_pair: Callable[[np.ndarray, np.ndarray], float] | None = None,
    already_flipped_indices: frozenset[int] = frozenset(),
) -> tuple[list[Pass3BClusterMerge], list[Pass3BTurnFlip], int]:
    """Pure deterministic planner for Pass 3B agglomerative cluster merges and turn flips.

    Returns `(planned_merges, planned_flips, vetoed_pair_count)`.
    """
    clean_turns = [
        t
        for t in turns
        if t.speaker_id in profiles
        and t.overlap_ratio <= PASS3B_MAX_OVERLAP_CLUSTER
        and t.quality >= PASS3B_MIN_QUALITY_CLUSTER
    ]
    if not clean_turns:
        return [], [], 0

    thr = float(threshold)
    std_c_floor = max(thr + 0.09, 0.60)
    std_t2_floor = max(thr + 0.11, 0.62)
    std_avg_floor = max(thr + 0.05, 0.56)
    orphan_c_floor = max(thr + 0.08, 0.59)
    orphan_t2_floor = max(thr + 0.10, 0.61)
    ens_agree_floor = max(thr + 0.04, 0.54)

    clusters: dict[str, list[Pass3BTurnFeature]] = {}
    for t in clean_turns:
        clusters.setdefault(t.speaker_id, []).append(t)

    active_vetoes: set[tuple[str, str]] = {_canonical_pair(a, b) for a, b in vetoed_pairs}
    sim_profiles: dict[str, dict[str, Any]] = {k: dict(v) for k, v in profiles.items()}
    planned_merges: list[Pass3BClusterMerge] = []
    merged_into: dict[str, str] = {}
    vetoed_seen: set[tuple[str, str]] = set()

    for _step in range(PASS3B_MAX_MERGES_PER_SWEEP):
        sp_ids = sorted(clusters.keys())
        if len(sp_ids) < 2:
            break
        best_cand: tuple[float, Pass3BClusterMerge] | None = None
        for i in range(len(sp_ids)):
            for j in range(i + 1, len(sp_ids)):
                a, b = sp_ids[i], sp_ids[j]
                pair_key = _canonical_pair(a, b)
                if pair_key in active_vetoes:
                    vetoed_seen.add(pair_key)
                    continue
                kd = _choose_keep_drop(a, b, sim_profiles)
                if kd is None:
                    continue
                keep_id, drop_id = kd
                ta, tb = clusters[keep_id], clusters[drop_id]
                prim = _cluster_pair_linkage(ta, tb, score_primary_pair, use_b6=False)
                if prim is None:
                    continue
                c_sim, avg_sim, top2_sim = prim
                ens_used = False
                if score_b6_pair is not None:
                    b6 = _cluster_pair_linkage(ta, tb, score_b6_pair, use_b6=True)
                    if b6 is not None:
                        b6_c, b6_avg, b6_t2 = b6
                        # Fail-closed dual-model agreement guard: never merge if B6 disagrees
                        if min(c_sim, b6_c) < ens_agree_floor or min(top2_sim, b6_t2) < ens_agree_floor:
                            continue
                        c_sim = PASS3B_ENSEMBLE_PRIMARY_WEIGHT * c_sim + PASS3B_ENSEMBLE_B6_WEIGHT * b6_c
                        avg_sim = PASS3B_ENSEMBLE_PRIMARY_WEIGHT * avg_sim + PASS3B_ENSEMBLE_B6_WEIGHT * b6_avg
                        top2_sim = PASS3B_ENSEMBLE_PRIMARY_WEIGHT * top2_sim + PASS3B_ENSEMBLE_B6_WEIGHT * b6_t2
                        ens_used = True

                drop_turns_n = len(tb)
                drop_prot = bool(sim_profiles.get(drop_id, {}).get("saved") or sim_profiles.get(drop_id, {}).get("named"))
                is_orphan_cluster = (not drop_prot) and drop_turns_n <= 3 and int(sim_profiles.get(drop_id, {}).get("count", 0)) <= 6
                std_ok = c_sim >= std_c_floor and top2_sim >= std_t2_floor and avg_sim >= std_avg_floor
                orphan_ok = is_orphan_cluster and c_sim >= orphan_c_floor and top2_sim >= orphan_t2_floor
                if not (std_ok or orphan_ok):
                    continue
                rank_score = 0.5 * c_sim + 0.3 * top2_sim + 0.2 * avg_sim
                if best_cand is None or rank_score > best_cand[0]:
                    best_cand = (
                        rank_score,
                        Pass3BClusterMerge(
                            drop_id=drop_id,
                            keep_id=keep_id,
                            centroid_sim=round(c_sim, 4),
                            avg_linkage_sim=round(avg_sim, 4),
                            top2_sim=round(top2_sim, 4),
                            ensemble_used=ens_used,
                        ),
                    )
        if best_cand is None:
            break
        m = best_cand[1]
        planned_merges.append(m)
        merged_into[m.drop_id] = m.keep_id
        clusters[m.keep_id].extend(clusters.pop(m.drop_id))
        if m.keep_id in sim_profiles and m.drop_id in sim_profiles:
            sim_profiles[m.keep_id]["count"] = int(sim_profiles[m.keep_id].get("count", 0)) + int(
                sim_profiles[m.drop_id].get("count", 0)
            )
        # Propagate co-occurrence vetoes from drop_id onto keep_id so subsequent merges respect them
        next_vetoes: set[tuple[str, str]] = set()
        for va, vb in active_vetoes:
            na = m.keep_id if va == m.drop_id else va
            nb = m.keep_id if vb == m.drop_id else vb
            if na != nb:
                next_vetoes.add(_canonical_pair(na, nb))
        active_vetoes = next_vetoes

    def _resolve_id(sp: str) -> str:
        seen: set[str] = set()
        cur = sp
        while cur in merged_into and cur not in seen:
            seen.add(cur)
            cur = merged_into[cur]
        return cur

    # Precompute B6 cluster centroids for turn-level ensemble verification
    b6_centroids: dict[str, np.ndarray] = {}
    if score_b6_pair is not None:
        for sp_id, cl_turns in clusters.items():
            b6_es = [t.b6_emb for t in cl_turns if t.b6_emb is not None]
            b6_ws = [t.b6_quality for t in cl_turns if t.b6_emb is not None]
            cent = _weighted_centroid(b6_es, b6_ws)
            if cent is not None:
                b6_centroids[sp_id] = cent

    # Precompute 5-min primary cluster centroids (helps catch turns whose cluster shifted)
    prim_centroids: dict[str, np.ndarray] = {}
    for sp_id, cl_turns in clusters.items():
        cent = _weighted_centroid([t.primary_emb for t in cl_turns], [t.quality for t in cl_turns])
        if cent is not None:
            prim_centroids[sp_id] = cent

    flip_floor = max(thr + 0.10, 0.62)
    planned_flips: list[Pass3BTurnFlip] = []

    for t in clean_turns:
        if len(planned_flips) >= PASS3B_MAX_FLIPS_PER_SWEEP:
            break
        if t.entry_idx in already_flipped_indices:
            continue
        if t.duration_s < PASS3B_MIN_FLIP_AUDIO_S:
            continue
        if t.quality < PASS3B_MIN_QUALITY_FLIP or t.overlap_ratio > PASS3B_MAX_OVERLAP_FLIP:
            continue
        eff_cur = _resolve_id(t.speaker_id)
        if eff_cur not in sim_profiles:
            continue
        prof_scores = score_primary_profiles(t.primary_emb)
        # Fold merged speaker IDs onto canonical surviving IDs by taking max score
        folded_scores: dict[str, float] = {}
        for sp_k, sc in prof_scores.items():
            rk = _resolve_id(sp_k)
            if rk in sim_profiles:
                prev = folded_scores.get(rk)
                if prev is None or sc > prev:
                    folded_scores[rk] = float(sc)
        # Blend with 5-min window centroid when available for candidates with >= 2 turns
        for sp_k, cent in prim_centroids.items():
            if len(clusters.get(sp_k, ())) >= 2:
                c_sc = float(score_primary_pair(t.primary_emb, cent))
                if sp_k in folded_scores:
                    folded_scores[sp_k] = 0.65 * folded_scores[sp_k] + 0.35 * c_sc
                else:
                    folded_scores[sp_k] = c_sc

        if eff_cur not in folded_scores or len(folded_scores) < 2:
            continue
        cur_sim = folded_scores[eff_cur]
        ranked = sorted(folded_scores.items(), key=lambda kv: kv[1], reverse=True)
        best_id, best_sim = ranked[0]
        if best_id == eff_cur:
            continue
        best_meta = sim_profiles.get(best_id, {})
        if not best_meta.get("saved") and int(best_meta.get("count", 0)) < 2:
            continue
        margin = best_sim - cur_sim
        if best_sim < flip_floor or margin < PASS3B_FLIP_MARGIN:
            continue
        ens_used = False
        if score_b6_pair is not None and t.b6_emb is not None:
            b6_best_c = b6_centroids.get(best_id)
            if b6_best_c is not None:
                b6_best = float(score_b6_pair(t.b6_emb, b6_best_c))
                # Leave-one-out B6 centroid for eff_cur so isolated 1-turn misattributions
                # are not vetoed by self-similarity (~1.0) against their own embedding.
                cur_other_b6 = [
                    ct for ct in clusters.get(eff_cur, ())
                    if ct.entry_idx != t.entry_idx and ct.b6_emb is not None
                ]
                if cur_other_b6:
                    b6_cur_c = _weighted_centroid(
                        [ct.b6_emb for ct in cur_other_b6 if ct.b6_emb is not None],
                        [ct.b6_quality for ct in cur_other_b6 if ct.b6_emb is not None],
                    )
                    if b6_cur_c is not None:
                        b6_cur = float(score_b6_pair(t.b6_emb, b6_cur_c))
                        if b6_best < ens_agree_floor or (b6_best - b6_cur) < 0.06:
                            continue
                        best_sim = PASS3B_ENSEMBLE_PRIMARY_WEIGHT * best_sim + PASS3B_ENSEMBLE_B6_WEIGHT * b6_best
                        cur_sim = PASS3B_ENSEMBLE_PRIMARY_WEIGHT * cur_sim + PASS3B_ENSEMBLE_B6_WEIGHT * b6_cur
                        margin = best_sim - cur_sim
                        ens_used = True
                else:
                    if b6_best < ens_agree_floor:
                        continue
                    best_sim = PASS3B_ENSEMBLE_PRIMARY_WEIGHT * best_sim + PASS3B_ENSEMBLE_B6_WEIGHT * b6_best
                    margin = best_sim - cur_sim
                    ens_used = True

        new_label = str(best_meta.get("display_name") or best_id)
        old_label = str(sim_profiles.get(eff_cur, {}).get("display_name") or t.speaker_label or eff_cur)
        planned_flips.append(
            Pass3BTurnFlip(
                entry_idx=t.entry_idx,
                old_speaker_id=eff_cur,
                old_speaker_label=old_label,
                new_speaker_id=best_id,
                new_speaker_label=new_label,
                new_sim=round(best_sim, 4),
                old_sim=round(cur_sim, 4),
                margin=round(margin, 4),
                ensemble_used=ens_used,
            )
        )

    return planned_merges, planned_flips, len(vetoed_seen)


class AuxiliaryB6Embedder:
    """Opt-in auxiliary ReDimNet2-B6 embedder for Pass 3B dual-model ensemble (+0.9 GiB VRAM).

    Loads lazily ONLY when `pass3_speaker_ensemble_enabled=True`, primary speaker model is not
    already ReDimNet2-B6, and `models/speaker/ReDimNet2B6.onnx` exists on disk. Unloads cleanly
    on toggle-OFF, `unload_gpu_models()`, or shutdown so zero VRAM is retained when inactive.
    """

    def __init__(self, model_path=REDIMNET2_B6_MODEL) -> None:
        self._model_path = model_path
        self._lock = threading.Lock()
        self._diar: SpeakerDiarizer | None = None
        self._failed_once: bool = False

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return bool(self._diar is not None and self._diar.is_loaded)

    def ensure_loaded(self, *, provider: str, asnorm_enabled: bool, primary_model: str) -> bool:
        prim_norm = (primary_model or "").strip().lower()
        if "b6" in prim_norm or "redimnet2_b6" in prim_norm:
            return False
        if not self._model_path.is_file():
            return False
        with self._lock:
            if self._diar is not None and self._diar.is_loaded:
                return True
            if self._failed_once:
                return False
            eff_prov = "cuda" if "cuda" in (provider or "").strip().lower() else "cpu"
            diar = SpeakerDiarizer(
                model_path=self._model_path,
                threshold=0.52,
                max_speakers=4,
                model_choice="redimnet2_b6",
                provider=eff_prov,
                use_vad=False,
                use_segmentation=False,
                asnorm_enabled=bool(asnorm_enabled),
            )
            try:
                diar.load()
                if diar.is_loaded:
                    self._diar = diar
                    logger.info("Pass 3B auxiliary ReDimNet2-B6 ensemble embedder loaded (%s)", diar.active_provider)
                    return True
                self._failed_once = True
                try:
                    diar.unload()
                except Exception:
                    pass
            except Exception as exc:
                logger.warning("Pass 3B auxiliary ReDimNet2-B6 load skipped: %s", exc)
                self._failed_once = True
                try:
                    diar.unload()
                except Exception:
                    pass
            return False

    def extract_embedding(self, pcm_16k: np.ndarray) -> tuple[np.ndarray | None, float]:
        with self._lock:
            diar = self._diar
        if diar is None or not diar.is_loaded:
            return None, 0.0
        emb, qual, _ov, _dom = diar.extract_turn_embedding_for_pass3b(pcm_16k)
        return emb, qual

    def score_pair(self, emb_a: np.ndarray, emb_b: np.ndarray) -> float:
        with self._lock:
            diar = self._diar
        if diar is None or not diar.is_loaded:
            return float(np.dot(emb_a, emb_b))
        return diar.score_embeddings_pair(emb_a, emb_b)

    def unload(self) -> None:
        with self._lock:
            diar = self._diar
            self._diar = None
            self._failed_once = False
        if diar is not None:
            try:
                diar.unload()
            except Exception:
                pass


class Pass3BSpeakerReclusterer:
    """Dedicated low-priority background worker (`rhythm-pass3b-speaker`) for Pass 3B (#28 Phase 2)."""

    def __init__(
        self,
        *,
        transcript: TranscriptLogger,
        audio_ring: RollingAudioSlotRing,
        diarizer: SpeakerDiarizer,
        get_config: Callable[[], OverlayConfig],
        on_sweep_ready: Callable[[Pass3BSweepResult], None] | None = None,
        on_telemetry: Callable[[str, dict[str, Any]], None] | None = None,
        enabled: bool = False,
        ensemble_enabled: bool = False,
        sweep_interval_s: float = PASS3B_SWEEP_INTERVAL_S,
        settle_delay_s: float = PASS3B_SETTLE_DELAY_S,
        lookback_s: float = PASS3B_LOOKBACK_S,
        aux_embedder: AuxiliaryB6Embedder | None = None,
    ) -> None:
        self.transcript = transcript
        self.audio_ring = audio_ring
        self.diarizer = diarizer
        self._get_config = get_config
        self.on_sweep_ready = on_sweep_ready
        self.on_telemetry = on_telemetry

        self._lock = threading.Lock()
        self._enabled: bool = bool(enabled)
        self._ensemble_enabled: bool = bool(ensemble_enabled)
        self._sweep_interval_s: float = max(1.0, float(sweep_interval_s))
        self._settle_delay_s: float = max(0.0, float(settle_delay_s))
        self._lookback_s: float = max(30.0, float(lookback_s))

        self._turn_epoch: int = 0
        self._cancel_evt = threading.Event()
        self._stop_evt = threading.Event()
        self._wake_evt = threading.Event()
        self._thread: threading.Thread | None = None

        self._cache_model_token: str = ""
        self._emb_cache: OrderedDict[tuple[int, float, float, bool], Pass3BTurnFeature] = OrderedDict()
        self._flipped_indices: set[int] = set()
        self._aux_b6 = aux_embedder if aux_embedder is not None else AuxiliaryB6Embedder()

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def is_running(self) -> bool:
        th = self._thread
        return bool(th is not None and th.is_alive())

    @property
    def ensemble_loaded(self) -> bool:
        return self._aux_b6.is_loaded

    def current_epoch(self) -> int:
        with self._lock:
            return self._turn_epoch

    def bump_epoch(self) -> int:
        """Invalidate in-flight sweeps and cached embeddings (speaker reset / transcript clear / stop)."""
        with self._lock:
            self._turn_epoch += 1
            self._cancel_evt.set()
            self._cancel_evt = threading.Event()
            self._emb_cache.clear()
            self._flipped_indices.clear()
            ep = self._turn_epoch
        return ep

    def configure(
        self,
        *,
        enabled: bool | None = None,
        ensemble_enabled: bool | None = None,
    ) -> None:
        should_stop = False
        should_unload_b6 = False
        with self._lock:
            if enabled is not None:
                want = bool(enabled)
                if not want and self._enabled:
                    should_stop = True
                    should_unload_b6 = True
                self._enabled = want
            if ensemble_enabled is not None:
                want_ens = bool(ensemble_enabled)
                if not want_ens and self._ensemble_enabled:
                    should_unload_b6 = True
                self._ensemble_enabled = want_ens
            if not self._enabled:
                should_unload_b6 = True
        if should_stop:
            self.stop()
        if should_unload_b6:
            self._aux_b6.unload()

    def unload_aux_models(self) -> None:
        self._aux_b6.unload()

    def start(self) -> bool:
        with self._lock:
            if not self._enabled:
                return False
            if self._thread is not None and self._thread.is_alive():
                return True
            self._stop_evt = threading.Event()
            self._wake_evt = threading.Event()
            stop_evt = self._stop_evt
            wake_evt = self._wake_evt
            th = threading.Thread(
                target=self._worker_loop,
                args=(stop_evt, wake_evt),
                daemon=True,
                name="rhythm-pass3b-speaker",
            )
            self._thread = th
            th.start()
            return True

    def stop(self, timeout: float = 1.5) -> None:
        with self._lock:
            th = self._thread
            stop_evt = self._stop_evt
            wake_evt = self._wake_evt
            self._cancel_evt.set()
            self._cancel_evt = threading.Event()
            self._turn_epoch += 1
            self._emb_cache.clear()
            self._flipped_indices.clear()
            stop_evt.set()
            wake_evt.set()
            self._thread = None
        if th is not None and th.is_alive():
            th.join(timeout=max(0.05, float(timeout)))
        self._aux_b6.unload()

    def mark_flipped(self, entry_idx: int, epoch: int) -> None:
        """Record an entry as flipped ONLY after the main thread commits replace_entry_speaker()."""
        with self._lock:
            if self._turn_epoch == epoch:
                self._flipped_indices.add(int(entry_idx))

    def notify(self) -> None:
        with self._lock:
            if not self._enabled or self._thread is None or not self._thread.is_alive():
                return
            wake_evt = self._wake_evt
        wake_evt.set()

    def _emit_telemetry(self, fields: dict[str, Any]) -> None:
        cb = self.on_telemetry
        if cb is not None:
            try:
                cb("pass3b_sweep", fields)
            except Exception:
                pass

    def sweep_once(self, now: float | None = None) -> Pass3BSweepResult | None:
        """Run one bounded Pass 3B 5-minute speaker re-clustering sweep synchronously."""
        t_sweep0 = time.perf_counter()
        t_now = time.monotonic() if now is None else float(now)
        with self._lock:
            if not self._enabled:
                return None
            epoch = self._turn_epoch
            cancel_evt = self._cancel_evt
            want_ens = self._ensemble_enabled

        if cancel_evt.is_set():
            return None

        cfg = self._get_config()
        if not bool(getattr(cfg, "pass3_speaker_recluster_enabled", self._enabled)):
            return None
        if not bool(getattr(cfg, "speaker_id_enabled", True)):
            return None
        if not self.diarizer.is_loaded:
            return None

        want_ens = bool(getattr(cfg, "pass3_speaker_ensemble_enabled", want_ens))
        ctx = self.diarizer.get_pass3b_cluster_context()
        profiles = ctx["profiles"]
        if len(profiles) < 2:
            return None
        label_to_id: dict[str, str] = ctx["label_to_id"]
        model_token = str(ctx.get("active_model") or "")

        ens_active = False
        if want_ens:
            ens_active = self._aux_b6.ensure_loaded(
                provider=str(ctx.get("active_provider") or "cuda"),
                asnorm_enabled=bool(ctx.get("asnorm_enabled", True)),
                primary_model=model_token,
            )
        elif self._aux_b6.is_loaded:
            self._aux_b6.unload()

        with self._lock:
            if self._cache_model_token != model_token:
                self._emb_cache.clear()
                self._cache_model_token = model_token

        min_created_t = max(0.0, t_now - self._lookback_s) if t_now > self._lookback_s else 0.0
        rows = self.transcript.snapshot_pass3_records(min_created_t=min_created_t)
        if not rows:
            return None

        settle_cutoff = t_now - self._settle_delay_s
        window_turns: list[Pass3BTurnFeature] = []
        new_embs = 0
        infer_ms_total = 0.0

        for rec in rows:
            if cancel_evt.is_set():
                return None
            idx, _stamp, sp_label, _text, _settled, _p3_done, started_t, created_t = rec
            if created_t <= 0.0 or created_t > settle_cutoff:
                continue
            sp_id = label_to_id.get(sp_label, "")
            if not sp_id or sp_id not in profiles:
                continue
            t0 = started_t if (started_t > 0.0 and started_t < created_t) else max(0.0, created_t - 3.0)
            dur_s = created_t - t0
            if dur_s < PASS3B_MIN_TURN_AUDIO_S:
                continue
            t_start = max(t0, created_t - PASS3B_MAX_TURN_EXTRACT_S)
            cache_key = (idx, round(t_start, 2), round(created_t, 2), ens_active)

            with self._lock:
                cached = self._emb_cache.get(cache_key)
                if cached is not None:
                    self._emb_cache.move_to_end(cache_key)
            if cached is not None:
                # Refresh current speaker_id/label in case an earlier merge relabeled this turn
                if cached.speaker_id != sp_id or cached.speaker_label != sp_label:
                    cached = Pass3BTurnFeature(
                        entry_idx=cached.entry_idx,
                        speaker_id=sp_id,
                        speaker_label=sp_label,
                        started_t=cached.started_t,
                        created_t=cached.created_t,
                        duration_s=cached.duration_s,
                        primary_emb=cached.primary_emb,
                        quality=cached.quality,
                        overlap_ratio=cached.overlap_ratio,
                        b6_emb=cached.b6_emb,
                        b6_quality=cached.b6_quality,
                    )
                window_turns.append(cached)
                continue

            if new_embs >= PASS3B_MAX_NEW_EMBS_PER_SWEEP:
                continue
            pcm = self.audio_ring.extract_range(t_start, created_t, as_float32=True)
            if pcm is None or len(pcm) < int(PASS3B_MIN_TURN_AUDIO_S * SAMPLE_RATE):
                continue

            t_inf0 = time.perf_counter()
            emb, qual, ov_ratio, _dom = self.diarizer.extract_turn_embedding_for_pass3b(pcm)
            b6_emb: np.ndarray | None = None
            b6_q = 0.0
            if emb is not None and ens_active and ov_ratio <= PASS3B_MAX_OVERLAP_CLUSTER:
                b6_emb, b6_q = self._aux_b6.extract_embedding(pcm)
            infer_ms_total += (time.perf_counter() - t_inf0) * 1000.0
            new_embs += 1
            if emb is None:
                continue

            feat = Pass3BTurnFeature(
                entry_idx=idx,
                speaker_id=sp_id,
                speaker_label=sp_label,
                started_t=t_start,
                created_t=created_t,
                duration_s=float(len(pcm)) / float(SAMPLE_RATE),
                primary_emb=emb,
                quality=qual,
                overlap_ratio=ov_ratio,
                b6_emb=b6_emb,
                b6_quality=b6_q,
            )
            with self._lock:
                self._emb_cache[cache_key] = feat
                while len(self._emb_cache) > PASS3B_MAX_CACHE_ENTRIES:
                    self._emb_cache.popitem(last=False)
            window_turns.append(feat)
            # Yield briefly so live feed_audio() / Pass 2 never wait behind Pass 3B extraction
            time.sleep(0.002)

        if cancel_evt.is_set() or epoch != self.current_epoch():
            return None

        with self._lock:
            flipped_snap = frozenset(self._flipped_indices)

        merges, flips, vetoed_n = plan_pass3b_actions(
            window_turns,
            profiles=profiles,
            vetoed_pairs=ctx["vetoed_pairs"],
            threshold=float(ctx["threshold"]),
            score_primary_pair=self.diarizer.score_embeddings_pair,
            score_primary_profiles=self.diarizer.score_embedding_against_profiles,
            score_b6_pair=(self._aux_b6.score_pair if ens_active else None),
            already_flipped_indices=flipped_snap,
        )

        if cancel_evt.is_set() or epoch != self.current_epoch():
            return None

        sweep_ms = round((time.perf_counter() - t_sweep0) * 1000.0, 1)
        result = Pass3BSweepResult(
            epoch=epoch,
            merges=tuple(merges),
            flips=tuple(flips),
            turns_evaluated=len(window_turns),
            new_embs=new_embs,
            vetoed_pairs=vetoed_n,
            ensemble_active=ens_active,
            infer_ms=round(infer_ms_total, 1),
            sweep_ms=sweep_ms,
        )
        if merges or flips or new_embs > 0:
            self._emit_telemetry(
                {
                    "turns_evaluated": result.turns_evaluated,
                    "new_embs": result.new_embs,
                    "merges": len(result.merges),
                    "turn_flips": len(result.flips),
                    "vetoed_pairs": result.vetoed_pairs,
                    "ensemble_active": result.ensemble_active,
                    "infer_ms": result.infer_ms,
                    "sweep_ms": result.sweep_ms,
                }
            )
        if (merges or flips) and self.on_sweep_ready is not None:
            try:
                self.on_sweep_ready(result)
            except Exception as exc:
                logger.warning("Pass 3B on_sweep_ready callback failed: %s", exc)
        return result

    def _worker_loop(
        self,
        stop_evt: threading.Event,
        wake_evt: threading.Event,
    ) -> None:
        while not stop_evt.is_set():
            wake_evt.wait(timeout=self._sweep_interval_s)
            wake_evt.clear()
            if stop_evt.is_set():
                break
            try:
                self.sweep_once()
            except Exception as exc:
                logger.warning("Pass 3B sweep iteration failed: %s", exc)
