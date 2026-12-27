export type UiTheme = "Light" | "Dark" | "OLED";
export type UiMode = "native_gui" | "local_web" | "hosted_pwa";
export type TranslationView = "per_turn" | "translation_only" | "split_docs" | "original";
export type EngineState = "live" | "loading" | "off" | "error";

export interface HealthResponse {
  app: string;
  engine_version: string;
  api_version: number;
  ui_mode: UiMode;
  paired: boolean;
  interactive_pair?: boolean;
  port: number;
  ws_path: string;
  obs_path: string;
}

export interface PairRequestResponse {
  ok: boolean;
  request_id: string;
  poll_secret: string;
  expires_in: number;
}

export interface PairPollResponse {
  status: "pending" | "approved" | "denied" | "expired" | "cancelled";
  expires_in?: number;
  token?: string;
}

export interface OverlayConfig {
  font_family: string;
  font_size: number;
  bold: boolean;
  italic: boolean;
  uppercase: boolean;
  text_color: string;
  transcript_text_color?: string;
  translation_text_color?: string;
  text_opacity: number;
  outline_color: string;
  outline_width: number;
  shadow_color: string;
  shadow_offset: number;
  shadow_softness: number;
  background: "none" | "line" | "block";
  background_color: string;
  bg_opacity: number;
  padding_x: number;
  padding_y: number;
  corner_radius: number;
  line_spacing: number;
  align: "left" | "center" | "right";
  max_lines: number;
  max_chars: number;
  width: number;
  flow_mode: "rollup" | "pop";
  animate_rollup: boolean;
  fade_ms: number;
  clear_after_s: number;
  sentence_breaks: boolean;
  hide_fillers: boolean;
  smart_formatting: boolean;
  collapse_stutters: boolean;
  overlay_highlight_entities: boolean;
  overlay_highlight_nouns: boolean;
  overlay_highlight_keywords: boolean;
  overlay_highlight_entity_color: string;
  overlay_highlight_keyword_color: string;
  x: number | null;
  y: number | null;
  locked: boolean;
  visible: boolean;
  transcript_logging_enabled: boolean;
  transcript_autosave: boolean;
  transcript_dir: string;
  copy_lines_count: number;
  replay_buffer_enabled: boolean;
  replay_buffer_seconds: number;
  recap_window_min: number;
  keyword_watch_enabled: boolean;
  keyword_watch_terms: string;
  keyword_watch_cooldown_s: number;
  keyword_watch_notify_tray: boolean;
  summary_provider: "ollama" | "lmstudio" | "openai_compat";
  summary_model: string;
  summary_base_url: string;
  summary_api_key_env: string;
  summary_fast_no_think: boolean;
  summary_auto_open_on_stop: boolean;
  summary_auto_save_md: boolean;
  summary_unload_asr_gpu: boolean;
  summary_modules: Record<string, boolean>;
  speaker_id_enabled: boolean;
  speaker_show_on_overlay: boolean;
  speaker_colors_enabled: boolean;
  speaker_threshold: number;
  speaker_ambiguity_margin: number;
  speaker_enroll_min_quality: number;
  speaker_max_count: number;
  speaker_model: string;
  speaker_use_vad: boolean;
  speaker_collar_ms: number;
  speaker_min_turn_s: number;
  speaker_asnorm_enabled: boolean;
  speaker_strict_cuda: boolean;
  model_preset: string;
  step_chunks: number;
  right_frames: number;
  capture_block_ms: number;
  use_agc: boolean;
  enabled_vocab_packs: string[];
  custom_vocab: string;
  refiner_enabled: boolean;
  refiner_model: string;
  refiner_precision: string;
  refiner_timeout_s: number;
  refiner_min_word_retention: number;
  pass3_refiner_enabled: boolean;
  pass3_window_s: number;
  pass3_min_token_retention: number;
  pass3_speaker_recluster_enabled: boolean;
  pass3_speaker_ensemble_enabled: boolean;
  pass3_acoustic_redecode_enabled: boolean;
  pass3_beam_size: number;
  overlay_polish_enabled: boolean;
  source_language: string;
  dual_subtitles_enabled: boolean;
  target_language: string;
  translation_view: TranslationView;
  dual_translator: "auto" | "canary_ast" | "local_llm";
  dual_log_translations: boolean;
  dual_flush_gap_s: number;
  dual_context_lines: number;
  dual_vocab_hints_enabled: boolean;
  ui_theme: UiTheme;
  ui_mode: UiMode;
  provider: "cuda" | "cpu";
  device: string;
  autostart_live: boolean;
  auto_stop_idle_enabled: boolean;
  auto_stop_idle_min: number;
  auto_stop_unload_gpu: boolean;
  standby_audio_remind_enabled: boolean;
  standby_audio_remind_s: number;
  standby_audio_cooldown_min: number;
  web_bridge_enabled: boolean;
  web_bridge_host: string;
  web_bridge_port: number;
  web_bridge_allowed_origins: string[];
  telemetry_enabled: boolean;
  debug_attribution_trace: boolean;
  debug_soak_metrics: boolean;
}

export type HighlightSpanTuple = [number, number, "keyword" | "entity" | "noun"];

export interface CaptionLine {
  text: string;
  speaker_id: string;
  speaker_label?: string;
  speaker_prefix: string;
  color: string;
  speaker_color?: string;
  is_translation?: boolean;
  spans?: HighlightSpanTuple[];
}

export interface CaptionBlockLine {
  text: string;
  speaker_id: string;
  speaker_label?: string;
  speaker_prefix: string;
  color: string;
  speaker_color?: string;
  is_passthrough?: boolean;
}

export interface CaptionTurnBlock {
  speaker_id: string;
  speaker_label?: string;
  speaker_prefix: string;
  color: string;
  speaker_color?: string;
  native: string;
  translated: string;
}

export interface CaptionBlocks {
  turns?: CaptionTurnBlock[];
  translated: CaptionBlockLine[];
  native: CaptionBlockLine[];
  live: CaptionBlockLine | null;
}

export interface MergeCandidate {
  id: string;
  label: string;
  similarity: number;
  is_saved: boolean;
}

export interface SpeakerInfo {
  id: string;
  label: string;
  color: string;
  merge_candidates?: MergeCandidate[];
}

export interface VocabPackMeta {
  pack_id: string;
  title: string;
  description: string;
  rule_count: number;
}

export interface AnalysisModuleMeta {
  key: string;
  label: string;
  description: string;
  requires_llm: boolean;
}

export interface SavedVoiceprintMeta {
  name: string;
  active_for_model: boolean;
  active_model_tag: string;
  stored_model_tags: string[];
  exemplar_count: number;
}

export interface StateSnapshot {
  api_version?: number;
  engine_version?: string;
  state: EngineState;
  status: string;
  running: boolean;
  has_loaded_gpu_models: boolean;
  config: OverlayConfig;
  speakers: SpeakerInfo[];
  saved_voiceprints: string[];
  saved_voiceprints_meta?: SavedVoiceprintMeta[];
  devices: string[];
  transcript_count: number;
  transcript_tail: string[];
  pending_transcript_line?: string;
  caption_blocks?: CaptionBlocks;
  bound_filename: string;
  has_unsaved: boolean;
  logging_enabled: boolean;
  look_presets: string[];
  model_presets: string[];
  vocab_packs: VocabPackMeta[];
  analysis_modules: AnalysisModuleMeta[];
  analysis_running?: boolean;
  recap_running?: boolean;
}

export interface TranscriptItem {
  index: number;
  line: string;
  spans: [number, number][];
}

export interface TranscriptPage {
  total: number;
  session_total: number;
  offset: number;
  limit: number;
  items: TranscriptItem[];
}

export interface TranscriptDelta {
  seq: number;
  action: string;
  count: number;
  tailOffset: number;
  tailLines: string[];
}

export interface OllamaRecommendation {
  recommended_model: string;
  tier: string;
  recommend_unload_asr: boolean;
  note: string;
}

export interface OllamaModelsResponse {
  ok: boolean;
  provider: string;
  models: string[];
  vram_mb: number;
  recommendation: OllamaRecommendation;
  error?: string;
}

export type WsEventType =
  | "hello"
  | "caption"
  | "transcript_line"
  | "speaker_update"
  | "status"
  | "config_updated"
  | "analyzer_status"
  | "analyzer_chunk"
  | "analyzer_done"
  | "analyzer_error"
  | "recap_status"
  | "recap_chunk"
  | "recap_done"
  | "recap_error"
  | "keyword_alert"
  | "pong"
  | (string & {});

export interface WsEnvelope {
  type: WsEventType;
  seq?: number;
  ts?: number;
  data?: Record<string, unknown>;
}
