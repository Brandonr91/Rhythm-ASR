import React, { useMemo, useRef, useState } from "react";
import type { MergeCandidate, OverlayConfig, SpeakerInfo } from "../types";

interface SpeakersTabProps {
  speakers: SpeakerInfo[];
  savedVoiceprints: string[];
  config: OverlayConfig;
  onPatchConfig: (patch: Partial<OverlayConfig>) => void;
  onAction: (action: string, params?: Record<string, unknown>) => Promise<void>;
}

type ConfidenceTier = "high" | "possible" | "low";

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

function getConfidenceThresholds(speakerThreshold: number): {
  highFloor: number;
  possibleFloor: number;
} {
  const th = Number.isFinite(speakerThreshold) ? speakerThreshold : 0.52;
  return {
    highFloor: Math.max(0.42, th - 0.04),
    possibleFloor: Math.max(0.35, th - 0.14),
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

export function SpeakersTab({
  speakers,
  savedVoiceprints,
  config,
  onPatchConfig,
  onAction,
}: SpeakersTabProps): React.ReactElement {
  const [renameDrafts, setRenameDrafts] = useState<Record<string, string>>({});
  const [mergeTargets, setMergeTargets] = useState<Record<string, string>>({});
  const [preferredSourceByPair, setPreferredSourceByPair] = useState<Record<string, string>>({});
  const [persistedIgnored, setPersistedIgnored] = useState<string[]>(() =>
    loadPersistedIgnoredPairs()
  );
  const [sessionIgnored, setSessionIgnored] = useState<string[]>([]);
  const [mergingKey, setMergingKey] = useState<string | null>(null);
  const mergingRef = useRef(false);

  const ignoredSet = useMemo(
    () => new Set([...persistedIgnored, ...sessionIgnored]),
    [persistedIgnored, sessionIgnored]
  );

  const { highFloor, possibleFloor } = useMemo(
    () => getConfidenceThresholds(config.speaker_threshold),
    [config.speaker_threshold]
  );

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
    } finally {
      mergingRef.current = false;
      setMergingKey(null);
    }
  };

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
          <button
            className="btn btn-danger"
            type="button"
            onClick={() => void onAction("reset_speakers")}
          >
            Reset session speakers
          </button>
        </div>

        {speakers.length === 0 ? (
          <p style={{ margin: 0, color: "var(--text-muted)" }}>
            No speakers detected in the current session yet.
          </p>
        ) : (
          <div className="speaker-list">
            {speakers.map((sp) => {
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
              const savedChoice = mergeTargets[sp.id];
              const selectedCand =
                candidates.find((c) => c.id === savedChoice) ?? candidates[0] ?? null;
              const target = selectedCand?.id ?? "";
              const hasSim = Boolean(
                selectedCand &&
                  Number.isFinite(selectedCand.similarity) &&
                  selectedCand.similarity >= 0
              );
              const selectedPct = hasSim ? formatSimilarityPct(selectedCand!.similarity) : 0;
              const selectedTier: ConfidenceTier = hasSim
                ? classifyConfidence(selectedCand!.similarity, highFloor, possibleFloor)
                : "low";

              return (
                <div key={sp.id} className="speaker-item">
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
                      className="input"
                      type="text"
                      style={{ width: 165 }}
                      aria-label={`Rename ${sp.label}`}
                      value={draft}
                      onChange={(e) =>
                        setRenameDrafts((prev) => ({ ...prev, [sp.id]: e.target.value }))
                      }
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
                        <select
                          className="select merge-select tabular"
                          aria-label={`Merge ${sp.label} into`}
                          value={target}
                          onChange={(e) =>
                            setMergeTargets((prev) => ({ ...prev, [sp.id]: e.target.value }))
                          }
                        >
                          {candidates.map((c) => {
                            const namePart = c.is_saved ? `${c.label} (saved)` : c.label;
                            const optText =
                              Number.isFinite(c.similarity) && c.similarity >= 0
                                ? `${formatSimilarityPct(c.similarity)}% · ${namePart}`
                                : namePart;
                            return (
                              <option key={c.id} value={c.id}>
                                {optText}
                              </option>
                            );
                          })}
                        </select>

                        {hasSim ? (
                          <span
                            className="conf-pill tabular"
                            data-tier={selectedTier}
                            title={`Voice similarity: ${selectedPct}% (${selectedTier} match)`}
                          >
                            {selectedPct}%
                          </span>
                        ) : null}

                        <button
                          className="btn"
                          type="button"
                          disabled={!target || mergingKey !== null}
                          onClick={() => void executeMerge(`row::${sp.id}`, sp.id, target)}
                        >
                          Merge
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
        <h3 className="section-title">Saved voiceprints</h3>
        {savedVoiceprints.length === 0 ? (
          <p style={{ margin: 0, color: "var(--text-muted)" }}>
            No persistent voiceprints saved yet.
          </p>
        ) : (
          <div className="speaker-list">
            {savedVoiceprints.map((name) => (
              <div key={name} className="speaker-item">
                <span style={{ fontWeight: 600 }}>{name}</span>
                <button
                  className="btn btn-danger"
                  type="button"
                  onClick={() => void onAction("delete_voiceprint", { name })}
                >
                  Delete
                </button>
              </div>
            ))}
          </div>
        )}
      </div>

      <div className="section-block">
        <h3 className="section-title">Speaker detection tuning</h3>

        <div className="setting-row">
          <div className="setting-meta">
            <span className="setting-label">Enable local speaker ID</span>
            <span className="setting-sub">
              Identifies voices locally with ReDimNet2-B6, ResNet293-LM, or CAM++
            </span>
          </div>
          <button
            type="button"
            role="switch"
            aria-label="Enable local speaker ID"
            aria-checked={config.speaker_id_enabled}
            className="switch-btn"
            onClick={() => onPatchConfig({ speaker_id_enabled: !config.speaker_id_enabled })}
          >
            <span className="switch-thumb" />
          </button>
        </div>

        <div className="setting-row">
          <div className="setting-meta">
            <label className="setting-label" htmlFor="sp-model-sel">
              Speaker embedding model
            </label>
          </div>
          <div className="setting-ctrl setting-ctrl-wide">
            <select
              id="sp-model-sel"
              className="select"
              value={config.speaker_model}
              onChange={(e) => onPatchConfig({ speaker_model: e.target.value })}
            >
              <option value="redimnet2_b6">ReDimNet2-B6 (GPU, best)</option>
              <option value="resnet293">ResNet293-LM (GPU)</option>
              <option value="campplus">CAM++ (CPU lightweight)</option>
            </select>
          </div>
        </div>

        <div className="setting-row">
          <div className="setting-meta">
            <label className="setting-label" htmlFor="sp-thresh">
              Speaker match threshold
            </label>
            <span className="setting-sub">
              Lower merges echoes more aggressively; higher separates similar voices
            </span>
          </div>
          <div className="setting-ctrl setting-ctrl-wide">
            <input
              id="sp-thresh"
              type="range"
              min="0.35"
              max="0.80"
              step="0.01"
              value={config.speaker_threshold}
              onChange={(e) =>
                onPatchConfig({ speaker_threshold: Number(e.target.value) })
              }
              style={{ flex: 1 }}
            />
            <span className="tabular" style={{ width: 42, textAlign: "right" }}>
              {config.speaker_threshold.toFixed(2)}
            </span>
          </div>
        </div>

        <div className="setting-row">
          <div className="setting-meta">
            <label className="setting-label" htmlFor="sp-max">
              Maximum session speakers (2 to 50)
            </label>
          </div>
          <div className="setting-ctrl">
            <input
              id="sp-max"
              className="input tabular"
              type="number"
              min={2}
              max={50}
              style={{ width: 90 }}
              value={config.speaker_max_count}
              onChange={(e) => {
                const n = Math.max(2, Math.min(50, Number(e.target.value) || 8));
                onPatchConfig({ speaker_max_count: n });
              }}
            />
          </div>
        </div>

        <div className="setting-row">
          <div className="setting-meta">
            <span className="setting-label">Silero VAD + overlap guard</span>
          </div>
          <button
            type="button"
            role="switch"
            aria-label="Silero VAD and overlap guard"
            aria-checked={config.speaker_use_vad}
            className="switch-btn"
            onClick={() => onPatchConfig({ speaker_use_vad: !config.speaker_use_vad })}
          >
            <span className="switch-thumb" />
          </button>
        </div>

        <div className="setting-row">
          <div className="setting-meta">
            <span className="setting-label">Show speaker names on overlay</span>
          </div>
          <button
            type="button"
            role="switch"
            aria-label="Show speaker names on overlay"
            aria-checked={config.speaker_show_on_overlay}
            className="switch-btn"
            onClick={() =>
              onPatchConfig({ speaker_show_on_overlay: !config.speaker_show_on_overlay })
            }
          >
            <span className="switch-thumb" />
          </button>
        </div>

        <div className="setting-row">
          <div className="setting-meta">
            <span className="setting-label">Color-code speakers</span>
          </div>
          <button
            type="button"
            role="switch"
            aria-label="Color-code speakers"
            aria-checked={config.speaker_colors_enabled}
            className="switch-btn"
            onClick={() =>
              onPatchConfig({ speaker_colors_enabled: !config.speaker_colors_enabled })
            }
          >
            <span className="switch-thumb" />
          </button>
        </div>
      </div>
    </section>
  );
}
