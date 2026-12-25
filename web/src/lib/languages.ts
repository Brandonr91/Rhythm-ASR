export const SUBTITLE_LANG_OPTIONS: readonly [string, string][] = [
  ["en", "English"],
  ["he", "Hebrew"],
  ["yi", "Yiddish"],
  ["es", "Spanish"],
  ["fr", "French"],
  ["de", "German"],
  ["ru", "Russian"],
  ["ar", "Arabic"],
  ["pt", "Portuguese"],
  ["it", "Italian"],
  ["zh", "Chinese"],
  ["ja", "Japanese"],
  ["ko", "Korean"],
  ["uk", "Ukrainian"],
  ["nl", "Dutch"],
  ["pl", "Polish"],
] as const;

export const SOURCE_LANG_OPTIONS: readonly [string, string][] = [
  ["auto", "Auto-Detect (Multilingual)"],
  ...SUBTITLE_LANG_OPTIONS,
] as const;
