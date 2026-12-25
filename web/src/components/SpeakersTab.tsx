import React, { useEffect, useMemo, useRef, useState } from "react";
import { SPEAKER_MODEL_OPTIONS, speakerModelShortLabel } from "../lib/speakerModels";
import type {
  MergeCandidate,
  OverlayConfig,
  SavedVoiceprintMeta,
  SpeakerInfo,
} from "../types";

interface SpeakersTabProps {
  speakers: SpeakerInfo[];
  savedVoiceprints: string[];
  savedVoiceprintsMeta?: SavedVoiceprintMeta[];
  config: OverlayConfig;
  focusSpeakerId?: string;
  openMergeSpeakerId?: string;
  onClearSpeakerFocus?: () => void;
  onAction: (action: string, params?: Record<string, unknown>) => Promise<void>;
  onPatchConfig?: (patch: Partial<OverlayConfig>) => void;
}

type ConfidenceTier = "high" | "possible" | "low";
type SpeakerSortMode = "order" | "name";

const STORAGE_SPEAKER_SORT = "rhythm_asr_speaker_sort_v1";

function loadSpeakerSortMode(): SpeakerSortMode {
  try {
    return window.localStorage.getItem(STORAGE_SPEAKER_SORT) === "name" ? "name" : "order";
  } catch {
    return "order";
  }
}

function saveSpeakerSortMode(mode: SpeakerSortMode): void {
  try {
    window.localStorage.setItem(STORAGE_SPEAKER_SORT, mode);
  } catch {
    // Ignore storage quota errors
  }
}

function normalizeSpeakerSortKey(label: string): string {
  return label.trim().replace(/^@+/, "").trim();
}

interface SuggestedMerge {
  pairKey: string;
  ignoreKey: string;
  isNamedPair: boolean;
  sourceId: string;
  sourceLabel: string;
  sourceColor: string;
  targetId: string;
  targetLabel: string;
  targetColor: string;
  targetIsSaved: boolean;
  similarity: number;
  tier: ConfidenceTier;
  canSwap: boolean;
}

const SUGGESTED_MERGE_MIN_SIM = 0.50;
const STORAGE_IGNORED_PAIRS = "rhythm_asr_ignored_merge_pairs_v1";

function loadPersistedIgnoredPairs(): string[] {
  try {
    const raw = window.localStorage.getItem(STORAGE_IGNORED_PAIRS);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.filter((x): x is string => typeof x === "string" && x.length > 0).slice(0, 200);
  } catch {
    return [];
  }
}

function savePersistedIgnoredPairs(keys: string[]): void {
  try {
    window.localStorage.setItem(STORAGE_IGNORED_PAIRS, JSON.stringify(keys.slice(-200)));
  } catch {
    // Ignore storage quota errors
  }
}

function isAutoSpeakerLabel(label: string): boolean {
  return /^Speaker\s+\d+$/i.test(label.trim());
}

function getConfidenceThresholds(
  speakerThreshold: number,
  ambiguityMargin?: number
): {
  highFloor: number;
  possibleFloor: number;
  marginFloor: number;
} {
  const th = Number.isFinite(speakerThreshold) ? speakerThreshold : 0.52;
  const margin = Number.isFinite(ambiguityMargin) ? Math.max(0, ambiguityMargin!) : 0.035;
  return {
    highFloor: Math.max(0.42, th - 0.04 + margin * 0.5),
    possibleFloor: Math.max(0.35, th - 0.14),
    marginFloor: margin,
  };
}

function classifyConfidence(
  similarity: number,
  highFloor: number,
  possibleFloor: number
): ConfidenceTier {
  if (similarity >= highFloor) return "high";
  if (similarity >= possibleFloor) return "possible";
  return "low";
}

function formatSimilarityPct(similarity: number): number {
  const clamped = Math.max(0, Math.min(1, Number.isFinite(similarity) ? similarity : 0));
  return Math.round(clamped * 100);
}

export const SpeakersTab = React.memo(function SpeakersTab({
  speakers,
  savedVoiceprints,
  savedVoiceprintsMeta,
  config,
  focusSpeakerId,
  openMergeSpeakerId,
  onClearSpeakerFocus,
  onAction,
  onPatchConfig,
}: SpeakersTabProps): React.ReactElement {
  const [renameDrafts, setRenameDrafts] = useState<Record<string, string>>({});
  const [mergePickerSpeakerId, setMergePickerSpeakerId] = useState<string | null>(null);
  const [mergePickerQuery, setMergePickerQuery] = useState("");
  const [preferredSourceByPair, setPreferredSourceByPair] = useState<Record<string, string>>({});
  const [persistedIgnored, setPersistedIgnored] = useState<string[]>(() =>
    loadPersistedIgnoredPairs()
  );
  const [sessionIgnored, setSessionIgnored] = useState<string[]>([]);
  const [sortMode, setSortMode] = useState<SpeakerSortMode>(() => loadSpeakerSortMode());
  const [mergingKey, setMergingKey] = useState<string | null>(null);
  const [confirmReset, setConfirmReset] = useState(false);
  const confirmResetTimerRef = useRef<number | null>(null);
  const mergingRef = useRef(false);

  useEffect(() => {
    if (openMergeSpeakerId && speakers.some((s) => s.id === openMergeSpeakerId)) {
      setMergePickerSpeakerId(openMergeSpeakerId);
      setMergePickerQuery("");
      onClearSpeakerFocus?.();
    } else if (focusSpeakerId) {
      const el = document.getElementById(`speaker-row-${focusSpeakerId}`);
      if (el) {
        el.scrollIntoView({ behavior: "smooth", block: "center" });
      }
      onClearSpeakerFocus?.();
    }
  }, [focusSpeakerId, onClearSpeakerFocus, openMergeSpeakerId, speakers]);

  useEffect(() => {
    if (!mergePickerSpeakerId) return;
    const onEsc = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setMergePickerSpeakerId(null);
      }
    };
    window.addEventListener("keydown", onEsc);
    return () => window.removeEventListener("keydown", onEsc);
  }, [mergePickerSpeakerId]);

  useEffect(() => {
    return () => {
      if (confirmResetTimerRef.current !== null) {
        window.clearTimeout(confirmResetTimerRef.current);
        confirmResetTimerRef.current = null;
      }
    };
  }, []);

  const handleResetClick = () => {
    if (!confirmReset) {
      setConfirmReset(true);
      if (confirmResetTimerRef.current !== null) {
        window.clearTimeout(confirmResetTimerRef.current);
      }
      confirmResetTimerRef.current = window.setTimeout(() => {
        confirmResetTimerRef.current = null;
        setConfirmReset(false);
      }, 8000);
      return;
    }
    if (confirmResetTimerRef.current !== null) {
      window.clearTimeout(confirmResetTimerRef.current);
      confirmResetTimerRef.current = null;
    }
    setConfirmReset(false);
    void onAction("reset_speakers");
  };

  const handleSortModeChange = (nextMode: SpeakerSortMode) => {
    setSortMode(nextMode);
    saveSpeakerSortMode(nextMode);
  };

  const sortedSessionSpeakers = useMemo(() => {
    if (sortMode === "order") return speakers;
    return [...speakers].sort((a, b) => {
      const aAuto = isAutoSpeakerLabel(a.label);
      const bAuto = isAutoSpeakerLabel(b.label);
      // Named speakers A-Z at top; unnamed "Speaker N" placeholders at bottom
      if (aAuto !== bAuto) {
        return aAuto ? 1 : -1;
      }
      const cmp = normalizeSpeakerSortKey(a.label).localeCompare(
        normalizeSpeakerSortKey(b.label),
        undefined,
        { numeric: true, sensitivity: "base" }
      );
      if (cmp !== 0) return cmp;
      return a.id.localeCompare(b.id, undefined, { numeric: true, sensitivity: "base" });
    });
  }, [sortMode, speakers]);

  const sortedSavedVoiceprints = useMemo(() => {
    return [...savedVoiceprints].sort((a, b) =>
      normalizeSpeakerSortKey(a).localeCompare(normalizeSpeakerSortKey(b), undefined, {
        numeric: true,
        sensitivity: "base",
      })
    );
  }, [savedVoiceprints]);

  const ignoredSet = useMemo(
    () => new Set([...persistedIgnored, ...sessionIgnored]),
    [persistedIgnored, sessionIgnored]
  );

  const { highFloor, possibleFloor } = useMemo(
    () => getConfidenceThresholds(config.speaker_threshold, config.speaker_ambiguity_margin),
    [config.speaker_ambiguity_margin, config.speaker_threshold]
  );

  const voiceprintMetaByName = useMemo(() => {
    const map = new Map<string, SavedVoiceprintMeta>();
    if (Array.isArray(savedVoiceprintsMeta)) {
      for (const m of savedVoiceprintsMeta) {
        if (m && typeof m.name === "string") {
          map.set(m.name, m);
        }
      }
    }
    return map;
  }, [savedVoiceprintsMeta]);

  const { suggestedMerges, hiddenIgnoredCount } = useMemo<{
    suggestedMerges: SuggestedMerge[];
    hiddenIgnoredCount: number;
  }>(() => {
    const byId = new Map<string, { speaker: SpeakerInfo; order: number }>();
    speakers.forEach((sp, idx) => byId.set(sp.id, { speaker: sp, order: idx }));

    const bestByPair = new Map<string, SuggestedMerge>();
    for (const sp of speakers) {
      const candidates = sp.merge_candidates;
      if (!Array.isArray(candidates) || candidates.length === 0) continue;

      for (const cand of candidates) {
        if (!Number.isFinite(cand.similarity) || cand.similarity < SUGGESTED_MERGE_MIN_SIM) continue;
        const tier = classifyConfidence(cand.similarity, highFloor, possibleFloor);

        let pairKey: string;
        let sourceId: string;
        let sourceLabel: string;
        let sourceColor: string;
        let targetId: string;
        let targetLabel: string;
        let targetColor: string;
        let canSwap: boolean;

        if (cand.is_saved) {
          pairKey = `saved::${sp.id}::${cand.id}`;
          sourceId = sp.id;
          sourceLabel = sp.label;
          sourceColor = sp.color || "var(--primary)";
          targetId = cand.id;
          targetLabel = cand.label;
          targetColor = "var(--primary)";
          canSwap = false;
        } else {
          const otherMeta = byId.get(cand.id);
          const selfMeta = byId.get(sp.id);
          if (!otherMeta || !selfMeta) continue;
          const orderedIds = [sp.id, cand.id].sort();
          pairKey = `pair::${orderedIds[0]}::${orderedIds[1]}`;

          const selfAuto = isAutoSpeakerLabel(sp.label);
          const otherAuto = isAutoSpeakerLabel(otherMeta.speaker.label);
          let src = sp;
          let tgt = otherMeta.speaker;
          if (!selfAuto && otherAuto) {
            src = otherMeta.speaker;
            tgt = sp;
          } else if (selfAuto === otherAuto && selfMeta.order < otherMeta.order) {
            src = otherMeta.speaker;
            tgt = sp;
          }

          sourceId = src.id;
          sourceLabel = src.label;
          sourceColor = src.color || "var(--primary)";
          targetId = tgt.id;
          targetLabel = tgt.label;
          targetColor = tgt.color || "var(--primary)";
          canSwap = true;
        }

        const isNamedPair = !isAutoSpeakerLabel(sourceLabel) && !isAutoSpeakerLabel(targetLabel);
        const ignoreKey = isNamedPair
          ? `names::${[sourceLabel.trim().toLowerCase(), targetLabel.trim().toLowerCase()].sort().join("::")}`
          : pairKey;

        const existing = bestByPair.get(pairKey);
        if (!existing || cand.similarity > existing.similarity) {
          bestByPair.set(pairKey, {
            pairKey,
            ignoreKey,
            isNamedPair,
            sourceId,
            sourceLabel,
            sourceColor,
            targetId,
            targetLabel,
            targetColor,
            targetIsSaved: Boolean(cand.is_saved),
            similarity: cand.similarity,
            tier,
            canSwap,
          });
        }
      }
    }

    const allSorted = Array.from(bestByPair.values()).sort((a, b) => {
      if (b.similarity !== a.similarity) return b.similarity - a.similarity;
      return a.sourceLabel.localeCompare(b.sourceLabel);
    });
    let ignoredCount = 0;
    const visible: SuggestedMerge[] = [];
    for (const item of allSorted) {
      if (ignoredSet.has(item.ignoreKey) || ignoredSet.has(item.pairKey)) {
        ignoredCount += 1;
        continue;
      }
      visible.push(item);
    }
    return {
      suggestedMerges: visible.slice(0, 8),
      hiddenIgnoredCount: ignoredCount,
    };
  }, [highFloor, ignoredSet, possibleFloor, speakers]);

  const handleIgnoreSuggestion = (item: SuggestedMerge) => {
    if (item.isNamedPair) {
      setPersistedIgnored((prev) => {
        if (prev.includes(item.ignoreKey)) return prev;
        const next = [...prev, item.ignoreKey];
        savePersistedIgnoredPairs(next);
        return next;
      });
    } else {
      setSessionIgnored((prev) => (prev.includes(item.pairKey) ? prev : [...prev, item.pairKey]));
    }
  };

  const handleResetIgnored = () => {
    setSessionIgnored([]);
    setPersistedIgnored([]);
    savePersistedIgnoredPairs([]);
  };

  const executeMerge = async (key: string, sourceId: string, targetId: string) => {
    if (!sourceId || !targetId || sourceId === targetId || mergingRef.current) return;
    mergingRef.current = true;
    setMergingKey(key);
    try {
      await onAction("merge_speakers", { source_id: sourceId, target_id: targetId });
      setMergePickerSpeakerId((cur) => (cur === sourceId ? null : cur));
    } finally {
      mergingRef.current = false;
      setMergingKey(null);
    }
  };

  const mergePickerSpeaker = useMemo(
    () => (mergePickerSpeakerId ? speakers.find((s) => s.id === mergePickerSpeakerId) ?? null : null),
    [mergePickerSpeakerId, speakers]
  );

  const mergePickerCandidates = useMemo<MergeCandidate[]>(() => {
    if (!mergePickerSpeaker) return [];
    const base: MergeCandidate[] = Array.isArray(mergePickerSpeaker.merge_candidates)
      ? mergePickerSpeaker.merge_candidates
      : speakers
          .filter((o) => o.id !== mergePickerSpeaker.id)
          .map((o) => ({
            id: o.id,
            label: o.label,
            similarity: -1,
            is_saved: false,
          }));
    const q = mergePickerQuery.trim().toLowerCase();
    if (!q) return base;
    return base.filter(
      (c) => c.label.toLowerCase().includes(q) || c.id.toLowerCase().includes(q)
    );
  }, [mergePickerQuery, mergePickerSpeaker, speakers]);

  return (
    <section className="panel" aria-label="Speakers and voiceprints">
      {suggestedMerges.length > 0 || hiddenIgnoredCount > 0 ? (
        <div className="section-block">
          <div className="suggested-head">
            <div>
              <h2 className="panel-heading" style={{ margin: 0 }}>
                Suggested merges ({suggestedMerges.length})
              </h2>
              <p className="setting-sub" style={{ margin: "3px 0 0" }}>
                Showing voice matches at 50% or higher. Ignore pairs that are different people.
              </p>
            </div>
            {hiddenIgnoredCount > 0 ? (
              <button
                className="btn btn-ghost"
                type="button"
                onClick={handleResetIgnored}
              >
                Reset ignored ({hiddenIgnoredCount})
              </button>
            ) : null}
          </div>

          {suggestedMerges.length > 0 ? (
            <div className="suggested-list">
              {suggestedMerges.map((item) => {
                const preferredSrc = preferredSourceByPair[item.pairKey];
                const isSwapped = item.canSwap && preferredSrc === item.targetId;
                const srcId = isSwapped ? item.targetId : item.sourceId;
                const srcLabel = isSwapped ? item.targetLabel : item.sourceLabel;
                const srcColor = isSwapped ? item.targetColor : item.sourceColor;
                const tgtId = isSwapped ? item.sourceId : item.targetId;
                const tgtLabel = isSwapped ? item.sourceLabel : item.targetLabel;
                const tgtColor = isSwapped ? item.sourceColor : item.targetColor;
                const pct = formatSimilarityPct(item.similarity);
                const tierLabel = item.tier === "high" ? "High" : "Possible";

                return (
                  <div key={item.pairKey} className="suggested-item">
                    <div className="suggested-pair">
                      <span className="conf-pill tabular" data-tier={item.tier}>
                        {pct}% {tierLabel}
                      </span>
                      <span className="suggested-names">
                        <span
                          className="speaker-swatch"
                          style={{ backgroundColor: srcColor }}
                          aria-hidden="true"
                        />
                        <span className="suggested-name">{srcLabel}</span>
                        <span className="suggested-arrow" aria-hidden="true">
                          -&gt;
                        </span>
                        <span
                          className="speaker-swatch"
                          style={{ backgroundColor: tgtColor }}
                          aria-hidden="true"
                        />
                        <span className="suggested-name">
                          {tgtLabel}
                          {!isSwapped && item.targetIsSaved ? " (saved)" : ""}
                        </span>
                      </span>
                    </div>

                    <div className="suggested-actions">
                      <button
                        className="btn btn-ghost"
                        type="button"
                        aria-label={`Ignore merge suggestion for ${srcLabel} and ${tgtLabel}`}
                        disabled={mergingKey !== null}
                        onClick={() => handleIgnoreSuggestion(item)}
                      >
                        Ignore
                      </button>
                      {item.canSwap ? (
                        <button
                          className="btn btn-ghost"
                          type="button"
                          aria-label={`Swap merge direction for ${srcLabel} and ${tgtLabel}`}
                          disabled={mergingKey !== null}
                          onClick={() =>
                            setPreferredSourceByPair((prev) => ({
                              ...prev,
                              [item.pairKey]: tgtId,
                            }))
                          }
                        >
                          Swap
                        </button>
                      ) : null}
                      <button
                        className="btn btn-primary"
                        type="button"
                        disabled={mergingKey !== null}
                        onClick={() => void executeMerge(item.pairKey, srcId, tgtId)}
                      >
                        Merge
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          ) : null}
        </div>
      ) : null}

      <div className="section-block">
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 10,
            marginBottom: 12,
            flexWrap: "wrap",
          }}
        >
          <h2 className="panel-heading" style={{ margin: 0 }}>
            Session speakers
          </h2>
          <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
            {speakers.length > 1 ? (
              <div className="segmented" role="group" aria-label="Sort session speakers">
                <button
                  type="button"
                  aria-pressed={sortMode === "order"}
                  title="Order speakers by arrival in session"
                  onClick={() => handleSortModeChange("order")}
                >
                  Order
                </button>
                <button
                  type="button"
                  aria-pressed={sortMode === "name"}
                  title="Sort named speakers A-Z first, unnamed speakers at bottom"
                  onClick={() => handleSortModeChange("name")}
                >
                  By name
                </button>
              </div>
            ) : null}
            <button
              className="btn btn-danger"
              type="button"
              onClick={handleResetClick}
            >
              {confirmReset ? "Confirm reset?" : "Reset session speakers"}
            </button>
          </div>
        </div>

        {speakers.length === 0 ? (
          <p style={{ margin: 0, color: "var(--text-muted)" }}>
            No speakers detected in the current session yet.
          </p>
        ) : (
          <div className="speaker-list">
            {sortedSessionSpeakers.map((sp) => {
              const hasRanked = Array.isArray(sp.merge_candidates);
              const candidates: MergeCandidate[] = hasRanked
                ? sp.merge_candidates!
                : speakers
                    .filter((o) => o.id !== sp.id)
                    .map((o) => ({
                      id: o.id,
                      label: o.label,
                      similarity: -1,
                      is_saved: false,
                    }));

              const draft = renameDrafts[sp.id] ?? "";
              const topCand = candidates[0] ?? null;
              const hasSim = Boolean(
                topCand &&
                  Number.isFinite(topCand.similarity) &&
                  topCand.similarity >= 0
              );
              const topPct = hasSim ? formatSimilarityPct(topCand!.similarity) : 0;
              const topTier: ConfidenceTier = hasSim
                ? classifyConfidence(topCand!.similarity, highFloor, possibleFloor)
                : "low";
              const safeId = sp.id.replace(/[^a-zA-Z0-9_-]/g, "_");

              return (
                <div key={sp.id} id={`speaker-row-${sp.id}`} className="speaker-item">
                  <div className="speaker-identity">
                    <span
                      className="speaker-swatch"
                      style={{ backgroundColor: sp.color || "var(--primary)" }}
                    />
                    <div>
                      <div style={{ fontWeight: 600 }}>{sp.label}</div>
                      {sp.label !== sp.id ? (
                        <div style={{ fontSize: "var(--text-sm)", color: "var(--text-muted)" }}>
                          {sp.id}
                        </div>
                      ) : null}
                    </div>
                  </div>

                  <div className="speaker-actions">
                    <input
                      id={`sp-rename-${safeId}`}
                      name={`sp-rename-${safeId}`}
                      className="input"
                      type="text"
                      style={{ width: 165 }}
                      aria-label={`Rename ${sp.label}`}
                      value={draft}
                      onChange={(e) =>
                        setRenameDrafts((prev) => ({ ...prev, [sp.id]: e.target.value }))
                      }
                      onKeyDown={(e) => {
                        if (e.key === "Enter" && draft.trim()) {
                          e.preventDefault();
                          const clean = draft.trim();
                          void onAction("rename_speaker", {
                            speaker_id: sp.id,
                            new_name: clean,
                          }).then(() =>
                            setRenameDrafts((prev) => ({ ...prev, [sp.id]: "" }))
                          );
                        }
                      }}
                      placeholder="Rename speaker"
                    />
                    <button
                      className="btn"
                      type="button"
                      disabled={!draft.trim()}
                      onClick={() => {
                        const clean = draft.trim();
                        if (!clean) return;
                        void onAction("rename_speaker", {
                          speaker_id: sp.id,
                          new_name: clean,
                        }).then(() =>
                          setRenameDrafts((prev) => ({ ...prev, [sp.id]: "" }))
                        );
                      }}
                    >
                      Rename
                    </button>

                    {candidates.length > 0 ? (
                      <div className="merge-group">
                        {hasSim && topCand ? (
                          <span
                            className="conf-pill tabular"
                            data-tier={topTier}
                            title={`Top match: ${topCand.label} (${topPct}% similarity)`}
                          >
                            Top: {topPct}%
                          </span>
                        ) : null}

                        <button
                          className="btn"
                          type="button"
                          disabled={mergingKey !== null}
                          onClick={() => {
                            setMergePickerSpeakerId(sp.id);
                            setMergePickerQuery("");
                          }}
                        >
                          Merge...
                        </button>
                      </div>
                    ) : null}

                    <button
                      className="btn btn-primary"
                      type="button"
                      onClick={() => void onAction("save_voiceprint", { speaker_id: sp.id })}
                    >
                      Save voiceprint
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>

      <div className="section-block">
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 10,
            marginBottom: 8,
            flexWrap: "wrap",
          }}
        >
          <div>
            <h3 className="section-title" style={{ margin: 0 }}>
              Saved voiceprints ({speakerModelShortLabel(config.speaker_model)})
            </h3>
            <p className="setting-sub" style={{ margin: "3px 0 0" }}>
              Vectors are version-isolated per embedding model so B6 and ReDimNet2+ profiles never
              mix.
            </p>
          </div>
          {onPatchConfig ? (
            <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
              <select
                id="sp-saved-model"
                name="sp-saved-model"
                className="select"
                aria-label="Speaker embedding model"
                style={{ width: 250 }}
                value={config.speaker_model || "redimnet2_plus"}
                onChange={(e) => onPatchConfig({ speaker_model: e.target.value })}
              >
                {SPEAKER_MODEL_OPTIONS.map((opt) => (
                  <option key={opt.value} value={opt.value}>
                    {opt.label}
                  </option>
                ))}
              </select>
            </div>
          ) : null}
        </div>
        {sortedSavedVoiceprints.length === 0 ? (
          <p style={{ margin: 0, color: "var(--text-muted)" }}>
            No persistent voiceprints saved yet.
          </p>
        ) : (
          <div className="speaker-list">
            {sortedSavedVoiceprints.map((name) => {
              const meta = voiceprintMetaByName.get(name);
              const isActiveModel = meta ? Boolean(meta.active_for_model) : true;
              const storedTags =
                meta && Array.isArray(meta.stored_model_tags) && meta.stored_model_tags.length > 0
                  ? meta.stored_model_tags.join(" + ")
                  : "";
              return (
                <div key={name} className="speaker-item">
                  <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                    <span style={{ fontWeight: 600 }}>{name}</span>
                    {meta ? (
                      <span
                        className="conf-pill tabular"
                        data-tier={isActiveModel ? "high" : "low"}
                        title={
                          isActiveModel
                            ? `Active for ${meta.active_model_tag} (${meta.exemplar_count} exemplars)`
                            : `Stored for ${storedTags || "other model"} - speak and save to add ${meta.active_model_tag} bank`
                        }
                      >
                        {isActiveModel
                          ? `${meta.active_model_tag} (${meta.exemplar_count})`
                          : `Re-enroll for ${meta.active_model_tag}${storedTags ? ` (kept: ${storedTags})` : ""}`}
                      </span>
                    ) : null}
                  </div>
                  <button
                    className="btn btn-danger"
                    type="button"
                    onClick={() => void onAction("delete_voiceprint", { name })}
                  >
                    Delete
                  </button>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {mergePickerSpeaker ? (
        <div
          className="modal-backdrop"
          role="dialog"
          aria-modal="true"
          aria-labelledby="merge-picker-title"
          onClick={(e) => {
            if (e.target === e.currentTarget) setMergePickerSpeakerId(null);
          }}
        >
          <div className="modal-sheet merge-picker-sheet">
            <div className="suggested-head" style={{ marginBottom: 10 }}>
              <div>
                <h3 id="merge-picker-title" className="panel-heading" style={{ margin: 0 }}>
                  Merge {mergePickerSpeaker.label} into...
                </h3>
                <p className="setting-sub" style={{ margin: "3px 0 0" }}>
                  Choose the target speaker or saved voiceprint to absorb {mergePickerSpeaker.label}.
                </p>
              </div>
              <button
                className="btn btn-ghost"
                type="button"
                onClick={() => setMergePickerSpeakerId(null)}
              >
                Close
              </button>
            </div>

            <input
              id="merge-picker-search"
              name="merge-picker-search"
              className="input"
              type="search"
              aria-label="Filter merge targets"
              value={mergePickerQuery}
              onChange={(e) => setMergePickerQuery(e.target.value)}
              placeholder="Filter speakers or saved voiceprints..."
              style={{ marginBottom: 10 }}
            />

            <div className="merge-picker-list">
              {mergePickerCandidates.length === 0 ? (
                <p style={{ margin: "8px 0", color: "var(--text-muted)" }}>
                  No matching target speakers.
                </p>
              ) : (
                mergePickerCandidates.map((cand) => {
                  const hasSim = Number.isFinite(cand.similarity) && cand.similarity >= 0;
                  const pct = hasSim ? formatSimilarityPct(cand.similarity) : 0;
                  const tier: ConfidenceTier = hasSim
                    ? classifyConfidence(cand.similarity, highFloor, possibleFloor)
                    : "low";
                  return (
                    <div key={cand.id} className="merge-picker-row">
                      <div className="merge-picker-target">
                        {hasSim ? (
                          <span className="conf-pill tabular" data-tier={tier}>
                            {pct}%
                          </span>
                        ) : null}
                        <span style={{ fontWeight: 600 }}>
                          {cand.label}
                          {cand.is_saved ? " (saved)" : ""}
                        </span>
                      </div>
                      <button
                        className="btn btn-primary"
                        type="button"
                        disabled={mergingKey !== null}
                        onClick={() =>
                          void executeMerge(
                            `picker::${mergePickerSpeaker.id}::${cand.id}`,
                            mergePickerSpeaker.id,
                            cand.id
                          )
                        }
                      >
                        Merge
                      </button>
                    </div>
                  );
                })
              )}
            </div>
          </div>
        </div>
      ) : null}
    </section>
  );
});
