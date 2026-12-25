export interface SpeakerModelOption {
  value: string;
  label: string;
  shortLabel: string;
}

export const SPEAKER_MODEL_OPTIONS: readonly SpeakerModelOption[] = [
  {
    value: "redimnet2_plus",
    label: "ReDimNet2+ (Default GPU, X Spaces / Multi-Mic)",
    shortLabel: "ReDimNet2+ (LMFT)",
  },
  {
    value: "redimnet2_b6",
    label: "ReDimNet2-B6 (Studio GPU)",
    shortLabel: "ReDimNet2-B6",
  },
  {
    value: "resnet293",
    label: "ResNet293-LM (GPU)",
    shortLabel: "ResNet293-LM",
  },
  {
    value: "campplus",
    label: "CAM++ (CPU 0-VRAM)",
    shortLabel: "CAM++ (CPU)",
  },
] as const;

export function speakerModelShortLabel(choice: string): string {
  const low = (choice || "").trim().toLowerCase();
  const hit = SPEAKER_MODEL_OPTIONS.find((opt) => opt.value === low);
  return hit ? hit.shortLabel : choice || SPEAKER_MODEL_OPTIONS[0].shortLabel;
}
