"""Persistent JSON configuration and visual presets for Rhythm-ASR OLED Overlay."""

from __future__ import annotations

import json
import logging
import subprocess
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from urllib.parse import urlsplit

from rhythm_asr.paths import APP_ROOT
from rhythm_asr.transcript_analyzer import default_summary_modules, normalize_summary_modules

logger = logging.getLogger("parakeet_config")

CONFIG_PATH = APP_ROOT / "config.json"
VALID_UI_MODES = frozenset({"native_gui", "local_web", "hosted_pwa"})
VALID_TRANSLATION_VIEWS = frozenset({"per_turn", "translation_only", "split_docs", "original"})
VALID_DUAL_TRANSLATORS = frozenset({"auto", "canary_ast", "local_llm"})
VALID_SPEAKER_MODELS = frozenset({"redimnet2_b6", "redimnet2_plus", "resnet293", "campplus"})

SUBTITLE_LANGUAGES: tuple[tuple[str, str], ...] = (
    ("en", "English"),
    ("he", "Hebrew"),
    ("yi", "Yiddish"),
    ("es", "Spanish"),
    ("fr", "French"),
    ("de", "German"),
    ("ru", "Russian"),
    ("ar", "Arabic"),
    ("pt", "Portuguese"),
    ("it", "Italian"),
    ("zh", "Chinese"),
    ("ja", "Japanese"),
    ("ko", "Korean"),
    ("uk", "Ukrainian"),
    ("nl", "Dutch"),
    ("pl", "Polish"),
)
SOURCE_LANGUAGES: tuple[tuple[str, str], ...] = (
    ("auto", "Auto-Detect (Multilingual)"),
    *SUBTITLE_LANGUAGES,
)
LANGUAGE_NAMES: dict[str, str] = dict(SOURCE_LANGUAGES)
VALID_TARGET_LANGUAGES: frozenset[str] = frozenset(code for code, _ in SUBTITLE_LANGUAGES)
VALID_SOURCE_LANGUAGES: frozenset[str] = frozenset(code for code, _ in SOURCE_LANGUAGES)


def normalize_bridge_origins(raw: object) -> list[str]:
    """Validate and deduplicate strict scheme://host[:port] CORS/WS origins (never '*')."""
    if not isinstance(raw, list):
        return []
    seen: set[str] = set()
    out: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            continue
        s = item.strip().rstrip("/")
        if not s or "*" in s or any(ch.isspace() for ch in s):
            continue
        parts = urlsplit(s)
        if parts.scheme not in ("http", "https") or not parts.netloc or not parts.hostname:
            continue
        try:
            _ = parts.port
        except ValueError:
            continue
        if parts.path or parts.query or parts.fragment or parts.username or parts.password:
            continue
        norm = f"{parts.scheme.lower()}://{parts.netloc.lower()}"
        if norm not in seen:
            seen.add(norm)
            out.append(norm)
    return out


@dataclass
class OverlayConfig:
    # Appearance (5K2K OLED defaults: transparent background, soft off-white, pure black outline)
    font_family: str = "Segoe UI"
    font_size: int = 36
    bold: bool = True
    italic: bool = False
    uppercase: bool = False
    text_color: str = "#FFEAEAEA"
    transcript_text_color: str = ""   # "" = theme Auto; hex #FFRRGGBB overrides transcript log body text
    translation_text_color: str = ""  # "" = theme Auto (#FFFFD580 on overlay/OBS); hex #FFRRGGBB overrides translations
    text_opacity: int = 100           # 30..100 percent
    outline_color: str = "#FF000000"
    outline_width: float = 2.0
    shadow_color: str = "#B4000000"
    shadow_offset: float = 1.5
    shadow_softness: float = 3.0
    background: str = "none"          # none | line | block
    background_color: str = "#FF0E0E12"
    bg_opacity: int = 60              # 0..100 percent (used when background != none)
    padding_x: int = 14
    padding_y: int = 4
    corner_radius: int = 8
    line_spacing: float = 1.15
    align: str = "center"             # left | center | right

    # Layout, flow & formatting
    max_lines: int = 3
    max_chars: int = 56
    width: int = 960
    flow_mode: str = "rollup"         # rollup | pop
    animate_rollup: bool = True
    fade_ms: int = 180                # 0..600 ms fade-out when clearing
    clear_after_s: float = 5.0
    sentence_breaks: bool = True
    hide_fillers: bool = True
    smart_formatting: bool = True
    collapse_stutters: bool = True
    overlay_highlight_entities: bool = False  # highlight proper nouns, acronyms, numbers & matched vocab
    overlay_highlight_nouns: bool = False     # subtle bionic-style contrast on settled English nouns
    overlay_highlight_keywords: bool = False  # highlight Keyword Watch terms on live overlay & /obs
    overlay_highlight_entity_color: str = "#FF7DD3FC"   # soft OLED sky cyan
    overlay_highlight_keyword_color: str = "#FFFFB84D"  # warm OLED amber
    x: int | None = None
    y: int | None = None
    locked: bool = False
    visible: bool = True

    # Transcript utilities
    transcript_logging_enabled: bool = True
    transcript_autosave: bool = False
    transcript_dir: str = ""          # "" = <project>/transcripts
    copy_lines_count: int = 10
    replay_buffer_enabled: bool = False  # opt-in ShadowPlay rolling RAM audio buffer (0 bytes when OFF)
    replay_buffer_seconds: int = 60      # 15..120 s rolling RAM window (~1.83 MB at 60 s int16 16 kHz)
    recap_window_min: int = 5            # 1..30 min rolling window for "Catch Me Up" (Ctrl+Alt+R)
    keyword_watch_enabled: bool = False  # opt-in live keyword watch & mention pings (#6)
    keyword_watch_terms: str = ""        # newline or comma-separated trigger words/phrases
    keyword_watch_cooldown_s: int = 30   # 5..300 s per-keyword anti-spam cooldown
    keyword_watch_notify_tray: bool = True  # fire desktop tray alert on matched keyword

    # End-of-recording Transcript Analyzer (all modules toggle-able, never locked)
    summary_provider: str = "ollama"       # ollama | lmstudio | openai_compat
    summary_model: str = "qwen3.5:9b"
    summary_base_url: str = ""             # "" = provider default localhost URL
    summary_api_key_env: str = ""          # env var name only (never raw keys)
    summary_fast_no_think: bool = True
    summary_auto_open_on_stop: bool = False
    summary_auto_save_md: bool = True
    summary_unload_asr_gpu: bool = True
    summary_modules: dict[str, bool] = field(default_factory=default_summary_modules)

    # Speaker identification (ReDimNet2-B6 / ReDimNet2+ / WeSpeaker ResNet293-LM / CAM++ ONNX + Silero VAD)
    speaker_id_enabled: bool = True
    speaker_show_on_overlay: bool = True
    speaker_colors_enabled: bool = True
    speaker_threshold: float = 0.52   # cosine similarity threshold (0.35..0.80)
    speaker_ambiguity_margin: float = 0.035  # top-1 vs top-2 margin rejection guard (0.00..0.25)
    speaker_enroll_min_quality: float = 0.52  # min SNR/cleanliness quality floor for centroid updates (0.20..0.95)
    speaker_max_count: int = 8        # 2..50
    speaker_model: str = "redimnet2_plus"  # redimnet2_plus (GPU) | redimnet2_b6 (GPU) | resnet293 (GPU) | campplus (CPU)
    speaker_use_vad: bool = True
    speaker_collar_ms: int = 120      # 0..400 ms temporal collar smoothing for segmentation masks
    speaker_min_turn_s: float = 0.45  # 0.20..2.00 s min contiguous speech to establish a turn switch
    speaker_asnorm_enabled: bool = True   # top-K adaptive score normalization when local cohort is present
    speaker_strict_cuda: bool = True  # fail-closed against silent CPU fallback when provider == "cuda"

    # Accuracy & low-latency Pro options
    model_preset: str = "Best · Cohere 2B (Multi)"
    step_chunks: int = 1              # 1=80ms Ultra-Fast | 2=160ms Fast | 3=240ms Balanced
    right_frames: int = 16            # 8=80ms Fast | 16=160ms Standard (aligned multiple of 8)
    capture_block_ms: int = 10        # 5 | 10 | 25 ms WASAPI capture block size
    use_agc: bool = True              # smooth RMS audio leveler
    enabled_vocab_packs: list[str] = field(default_factory=list)  # toggle-able vocab_packs/*.vocab IDs
    custom_vocab: str = ""            # newline-separated "heard => Replacement" rules (overrides packs)
    refiner_enabled: bool = True      # 2nd-pass offline GPU polish
    refiner_model: str = "tdt-v3"     # cohere-2b | cohere-nano | tdt-v2 | tdt-v3 | canary-1b
    refiner_precision: str = "fp32"   # fp32 | q4f16 | int8
    refiner_timeout_s: float = 6.0    # 1.0..20.0 s soft latency ceiling before falling back cleanly to Pass 1
    refiner_min_word_retention: float = 0.40  # 0.0..0.85 Pass 1->Pass 2 retention/similarity floor (EN)
    pass3_refiner_enabled: bool = False  # opt-in 3rd-pass 5-min context LLM copy-editor + 5x60s audio ring (#28)
    pass3_window_s: int = 45          # 30..60 s settled lookback refinement block window (presets 30/45/60s)
    pass3_min_token_retention: float = 0.78  # 0.60..0.95 fail-closed Pass 3 content-token retention floor
    pass3_speaker_recluster_enabled: bool = False  # opt-in Pass 3B 5-min retroactive speaker re-clustering (#28 Phase 2)
    pass3_speaker_ensemble_enabled: bool = False   # opt-in Pass 3B dual-model ReDimNet2+ + ReDimNet2-B6 ensemble (+0.9 GiB)
    pass3_acoustic_redecode_enabled: bool = False  # opt-in Pass 3A unbroken 25-35s acoustic beam re-decode (#28 Phase 3)
    pass3_beam_size: int = 3          # 2..4 Cohere beam search width for Pass 3A acoustic re-decode
    overlay_polish_enabled: bool = True  # retroactively polish finished sentence on live overlay
    source_language: str = "en"       # auto | en | he | yi | es | fr | de | ru | ar | pt | it | zh | ja | ko | uk | nl | pl
    dual_subtitles_enabled: bool = False  # opt-in Live Translation Subtitles (#9, #25)
    target_language: str = "en"       # target ISO code from VALID_TARGET_LANGUAGES
    translation_view: str = "per_turn"  # per_turn | translation_only | split_docs | original
    dual_translator: str = "auto"     # auto | canary_ast | local_llm
    dual_log_translations: bool = True  # append [LANG: translation] to TranscriptLogger entries
    dual_flush_gap_s: float = 1.15    # 0.50..3.00 s pause-gated utterance boundary emission when dual subtitles active
    dual_context_lines: int = 2       # 0..4 rolling read-only prior utterances for LLM subtitle coherence
    dual_vocab_hints_enabled: bool = True  # preserve matched domain vocab-pack spellings during translation

    # Engine & audio
    ui_theme: str = "Dark"            # Dark | OLED | Light (iOS 27.3 stylized menu)
    ui_mode: str = "native_gui"       # native_gui | local_web | hosted_pwa (optional Local GUI always kept)
    provider: str = "cuda"            # cuda | cpu
    device: str = ""                  # "" = Windows default output loopback
    autostart_live: bool = True
    auto_stop_idle_enabled: bool = True         # auto-pause after prolonged continuous silence
    auto_stop_idle_min: int = 5                 # 1..60 minutes of continuous silence
    auto_stop_unload_gpu: bool = True           # unload GPU models to 0 MB VRAM on auto-stop
    standby_audio_remind_enabled: bool = True   # 0-VRAM standby loopback reminder on sustained audio
    standby_audio_remind_s: int = 15            # 5..120 seconds of sustained audio before toast
    standby_audio_cooldown_min: int = 10        # 1..60 minutes anti-spam cooldown between reminders
    web_bridge_enabled: bool = True             # v2 Wave 0 local HTTP/WS bridge (strict 127.0.0.1 default)
    web_bridge_host: str = "127.0.0.1"          # strict loopback default; explicit opt-in for Tailscale/LAN
    web_bridge_port: int = 8765                 # 1024..65535 bounded port
    web_bridge_allowed_origins: list[str] = field(default_factory=list)  # explicit HTTPS origins (never '*')
    telemetry_enabled: bool = False   # opt-in JSONL diagnostic telemetry in telemetry/
    debug_attribution_trace: bool = False  # opt-in speaker/translation/caption attribution trace
    debug_soak_metrics: bool = False  # opt-in 1h+ soak queue/WS/LRU watermarks & 50 MB JSONL rotation


LOOK_PRESETS: dict[str, dict] = {
    "OLED Soft White": {
        "font_family": "Segoe UI",
        "font_size": 36,
        "bold": True,
        "italic": False,
        "uppercase": False,
        "text_color": "#FFEAEAEA",
        "text_opacity": 100,
        "outline_color": "#FF000000",
        "outline_width": 2.0,
        "shadow_color": "#B4000000",
        "shadow_offset": 1.5,
        "shadow_softness": 3.0,
        "background": "none",
        "line_spacing": 1.15,
    },
    "Pure White": {
        "font_family": "Segoe UI",
        "font_size": 38,
        "bold": True,
        "italic": False,
        "uppercase": False,
        "text_color": "#FFFFFFFF",
        "text_opacity": 100,
        "outline_color": "#FF000000",
        "outline_width": 2.5,
        "shadow_color": "#B4000000",
        "shadow_offset": 2.0,
        "shadow_softness": 3.5,
        "background": "none",
    },
    "Classic Yellow": {
        "font_family": "Segoe UI",
        "font_size": 38,
        "bold": True,
        "italic": False,
        "uppercase": False,
        "text_color": "#FFFFE14D",
        "text_opacity": 100,
        "outline_color": "#FF000000",
        "outline_width": 2.5,
        "shadow_color": "#B4000000",
        "shadow_offset": 1.5,
        "shadow_softness": 2.5,
        "background": "none",
    },
    "Soft Box": {
        "font_family": "Segoe UI",
        "font_size": 36,
        "bold": False,
        "italic": False,
        "uppercase": False,
        "text_color": "#FFEAEAEA",
        "text_opacity": 100,
        "outline_width": 0.0,
        "shadow_offset": 1.0,
        "shadow_softness": 2.5,
        "background": "block",
        "background_color": "#FF0E0E12",
        "bg_opacity": 55,
        "corner_radius": 12,
    },
    "Cinema Serif": {
        "font_family": "Georgia",
        "font_size": 40,
        "bold": False,
        "italic": False,
        "uppercase": False,
        "text_color": "#FFF5F1E6",
        "text_opacity": 100,
        "outline_color": "#FF000000",
        "outline_width": 1.8,
        "shadow_color": "#B4000000",
        "shadow_offset": 2.5,
        "shadow_softness": 5.0,
        "background": "none",
    },
    "High Contrast": {
        "font_family": "Segoe UI",
        "font_size": 42,
        "bold": True,
        "italic": False,
        "uppercase": False,
        "text_color": "#FFFFFF00",
        "text_opacity": 100,
        "outline_width": 0.0,
        "shadow_offset": 0.0,
        "shadow_softness": 0.0,
        "background": "line",
        "background_color": "#FF000000",
        "bg_opacity": 95,
        "corner_radius": 4,
    },
}


def apply_look_preset(cfg: OverlayConfig, preset_name: str) -> bool:
    preset = LOOK_PRESETS.get(preset_name)
    if not preset:
        return False
    for k, v in preset.items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)
    return True


_CALIBRATED_PRESET_BASE: dict[str, object] = {
    # Reset calibrated Pass 2, Speaker, and Pass 3A/3B/3C knobs cleanly on every preset switch
    "refiner_timeout_s": 6.0,
    "refiner_min_word_retention": 0.40,
    "speaker_threshold": 0.52,
    "speaker_asnorm_enabled": True,
    "speaker_ambiguity_margin": 0.035,
    "speaker_enroll_min_quality": 0.52,
    "speaker_collar_ms": 120,
    "speaker_min_turn_s": 0.45,
    "speaker_strict_cuda": True,
    "pass3_refiner_enabled": False,
    "pass3_window_s": 45,
    "pass3_min_token_retention": 0.78,
    "pass3_speaker_recluster_enabled": False,
    "pass3_speaker_ensemble_enabled": False,
    "pass3_acoustic_redecode_enabled": False,
    "pass3_beam_size": 3,
}


MODEL_PRESETS: dict[str, dict] = {
    "Best · Cohere 2B (Multi)": {
        **_CALIBRATED_PRESET_BASE,
        "model_preset": "Best · Cohere 2B (Multi)",
        "provider": "cuda",
        "step_chunks": 1,               # 80 ms Ultra-Fast GPU step
        "right_frames": 16,             # 160 ms Standard lookahead (2x right-context stability)
        "capture_block_ms": 10,         # 10 ms native WASAPI block
        "use_agc": True,
        "speaker_id_enabled": True,
        "speaker_model": "redimnet2_plus", # ReDimNet2+ LMFT on CUDA (low VRAM, X Spaces calibrated)
        "speaker_use_vad": True,
        "refiner_enabled": True,
        "refiner_model": "cohere-2b",   # Cohere Transcribe 2 (2B Q4F16, Clean Mode)
        "refiner_precision": "q4f16",
        "overlay_polish_enabled": True,
    },
    "Fast · Cohere Nano (Multi)": {
        **_CALIBRATED_PRESET_BASE,
        "model_preset": "Fast · Cohere Nano (Multi)",
        "provider": "cuda",
        "step_chunks": 1,               # 80 ms Ultra-Fast GPU step
        "right_frames": 8,              # 80 ms Fast lookahead
        "capture_block_ms": 10,         # 10 ms native WASAPI block
        "use_agc": True,
        "speaker_id_enabled": True,
        "speaker_model": "redimnet2_plus", # ReDimNet2+ LMFT on CUDA (low VRAM, X Spaces calibrated)
        "speaker_use_vad": True,
        "refiner_enabled": True,
        "refiner_model": "cohere-nano", # Cohere Transcribe 2 Nano (450M FP32, Clean Mode)
        "refiner_precision": "fp32",
        "overlay_polish_enabled": True,
    },
    "Verbatim · TDT v3 FP32 (Multi)": {
        **_CALIBRATED_PRESET_BASE,
        "model_preset": "Verbatim · TDT v3 FP32 (Multi)",
        "provider": "cuda",
        "step_chunks": 1,               # 80 ms Ultra-Fast GPU step
        "right_frames": 16,             # 160 ms Standard lookahead (2x right-context stability)
        "capture_block_ms": 10,         # 10 ms native WASAPI block
        "use_agc": True,
        "speaker_id_enabled": True,
        "speaker_model": "redimnet2_plus", # ReDimNet2+ LMFT on CUDA (low VRAM, X Spaces calibrated)
        "speaker_use_vad": True,
        "refiner_enabled": True,
        "refiner_model": "tdt-v3",      # Full FP32 Parakeet TDT 0.6B v3 on CUDA (~43 ms)
        "refiner_precision": "fp32",
        "overlay_polish_enabled": True,
    },
    "Balanced · TDT v3 INT8 (Multi)": {
        **_CALIBRATED_PRESET_BASE,
        "model_preset": "Balanced · TDT v3 INT8 (Multi)",
        "provider": "cuda",
        "step_chunks": 2,               # 160 ms Fast GPU step
        "right_frames": 16,             # 160 ms Standard lookahead
        "capture_block_ms": 25,         # 25 ms relaxed WASAPI block
        "use_agc": True,
        "speaker_id_enabled": True,
        "speaker_model": "redimnet2_plus", # ReDimNet2+ LMFT on CUDA (low VRAM, X Spaces calibrated)
        "speaker_use_vad": True,
        "refiner_enabled": True,
        "refiner_model": "tdt-v3",      # Compact int8 Parakeet TDT 0.6B v3
        "refiner_precision": "int8",
        "overlay_polish_enabled": True,
    },
    "Alt · Canary 1B v2 (Multi)": {
        **_CALIBRATED_PRESET_BASE,
        "model_preset": "Alt · Canary 1B v2 (Multi)",
        "provider": "cuda",
        "step_chunks": 1,               # 80 ms Ultra-Fast GPU step
        "right_frames": 16,             # 160 ms Standard lookahead (2x right-context stability)
        "capture_block_ms": 10,         # 10 ms native WASAPI block
        "use_agc": True,
        "speaker_id_enabled": True,
        "speaker_model": "redimnet2_plus", # ReDimNet2+ LMFT on CUDA (low VRAM, X Spaces calibrated)
        "speaker_use_vad": True,
        "refiner_enabled": True,
        "refiner_model": "canary-1b",   # NVIDIA Canary-1B-v2 (1.0B FP32 on CUDA)
        "refiner_precision": "fp32",
        "overlay_polish_enabled": True,
    },
    "Instant · Live Only (EN)": {
        **_CALIBRATED_PRESET_BASE,
        "model_preset": "Instant · Live Only (EN)",
        "provider": "cuda",
        "step_chunks": 1,               # 80 ms Ultra-Fast GPU step
        "right_frames": 8,              # 80 ms Fast lookahead
        "capture_block_ms": 5,          # 5 ms minimum WASAPI block
        "use_agc": True,
        "speaker_id_enabled": True,
        "speaker_model": "redimnet2_plus",
        "speaker_use_vad": True,
        "refiner_enabled": False,
        "refiner_model": "tdt-v3",
        "refiner_precision": "int8",
        "overlay_polish_enabled": False,
    },
    "Eco · Low VRAM (EN)": {
        **_CALIBRATED_PRESET_BASE,
        "model_preset": "Eco · Low VRAM (EN)",
        "provider": "cuda",
        "step_chunks": 3,               # 240 ms Balanced GPU step
        "right_frames": 16,             # 160 ms Standard lookahead
        "capture_block_ms": 25,         # 25 ms relaxed WASAPI block
        "use_agc": True,
        "speaker_id_enabled": True,
        "speaker_model": "campplus",    # CAM++ on CPU (0 extra VRAM)
        "speaker_use_vad": True,
        "refiner_enabled": False,
        "refiner_model": "tdt-v3",
        "refiner_precision": "int8",
        "overlay_polish_enabled": False,
    },
}


LEGACY_PRESET_ALIASES: dict[str, str] = {
    "Max Accuracy (Cohere-2B)": "Best · Cohere 2B (Multi)",
    "Max Accuracy (Cohere-2B, Multi)": "Best · Cohere 2B (Multi)",
    "Fast - Clean (Cohere-Nano)": "Fast · Cohere Nano (Multi)",
    "Fast - Clean (Cohere-Nano, Multi)": "Fast · Cohere Nano (Multi)",
    "Fast - High Accuracy": "Verbatim · TDT v3 FP32 (Multi)",
    "Fast - High Accuracy (Multi)": "Verbatim · TDT v3 FP32 (Multi)",
    "Fast - Accurate": "Balanced · TDT v3 INT8 (Multi)",
    "Fast - Accurate (Multi)": "Balanced · TDT v3 INT8 (Multi)",
    "Max Accuracy (Canary-1B-v2)": "Alt · Canary 1B v2 (Multi)",
    "Max Accuracy (Canary-1B-v2, Multi)": "Alt · Canary 1B v2 (Multi)",
    "Ultra-Low Latency (No Refiner)": "Instant · Live Only (EN)",
    "Light (Low VRAM)": "Eco · Low VRAM (EN)",
}


def normalize_model_preset(name: str) -> str:
    return LEGACY_PRESET_ALIASES.get(name, name)


def apply_model_preset(cfg: OverlayConfig, preset_name: str) -> bool:
    preset = MODEL_PRESETS.get(normalize_model_preset(preset_name))
    if not preset:
        return False
    for k, v in preset.items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)
    return True


def detect_gpu_vram_mb() -> int:
    """Return primary NVIDIA GPU total VRAM in MiB via nvidia-smi, or 0 if unavailable."""
    try:
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            timeout=1.0,
            creationflags=creationflags,
            text=True,
        )
        first = out.strip().splitlines()[0].strip()
        return max(0, int(float(first)))
    except Exception:
        return 0


def default_config_for_hardware(vram_mb: int | None = None) -> OverlayConfig:
    """Pick an OOM-free starter preset on first launch based on detected NVIDIA VRAM."""
    cfg = OverlayConfig()
    vram = detect_gpu_vram_mb() if vram_mb is None else int(vram_mb)
    if vram >= 11500:
        apply_model_preset(cfg, "Best · Cohere 2B (Multi)")
    elif vram >= 7500:
        apply_model_preset(cfg, "Balanced · TDT v3 INT8 (Multi)")
    elif vram >= 3500:
        apply_model_preset(cfg, "Eco · Low VRAM (EN)")
    else:
        apply_model_preset(cfg, "Eco · Low VRAM (EN)")
        cfg.provider = "cpu"
    return cfg


def load_config(path: Path = CONFIG_PATH) -> OverlayConfig:
    if not path.is_file():
        return default_config_for_hardware()
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(raw, dict):
            raise ValueError("config.json root must be a JSON object")
        valid = {f.name for f in fields(OverlayConfig)}
        filtered = {k: v for k, v in raw.items() if k in valid}
        if isinstance(filtered.get("model_preset"), str):
            filtered["model_preset"] = normalize_model_preset(filtered["model_preset"])
        if "summary_modules" in filtered:
            filtered["summary_modules"] = normalize_summary_modules(filtered["summary_modules"])
        if "enabled_vocab_packs" in filtered:
            raw_packs = filtered["enabled_vocab_packs"]
            if isinstance(raw_packs, list):
                seen_packs: set[str] = set()
                clean_packs: list[str] = []
                for item in raw_packs:
                    if isinstance(item, str):
                        pid = item.strip()
                        if pid and pid not in seen_packs:
                            seen_packs.add(pid)
                            clean_packs.append(pid)
                filtered["enabled_vocab_packs"] = clean_packs
            else:
                filtered["enabled_vocab_packs"] = []
        for key, lo, hi, default_val in (
            ("auto_stop_idle_min", 1, 60, 5),
            ("standby_audio_remind_s", 5, 120, 15),
            ("standby_audio_cooldown_min", 1, 60, 10),
            ("web_bridge_port", 1024, 65535, 8765),
            ("replay_buffer_seconds", 15, 120, 60),
            ("recap_window_min", 1, 30, 5),
            ("keyword_watch_cooldown_s", 5, 300, 30),
            ("speaker_collar_ms", 0, 400, 120),
            ("dual_context_lines", 0, 4, 2),
            ("pass3_window_s", 30, 60, 45),
            ("pass3_beam_size", 2, 4, 3),
        ):
            if key in filtered:
                val = filtered[key]
                if isinstance(val, bool):
                    filtered[key] = default_val
                else:
                    try:
                        filtered[key] = max(lo, min(hi, int(val)))
                    except (TypeError, ValueError):
                        filtered[key] = default_val
        if "ui_mode" in filtered:
            mode = str(filtered["ui_mode"]).strip() if isinstance(filtered["ui_mode"], str) else ""
            filtered["ui_mode"] = mode if mode in VALID_UI_MODES else "native_gui"
        if "speaker_model" in filtered:
            spm = str(filtered["speaker_model"]).strip().lower() if isinstance(filtered["speaker_model"], str) else ""
            filtered["speaker_model"] = spm if spm in VALID_SPEAKER_MODELS else "redimnet2_plus"
        for fkey, flo, fhi, fdef in (
            ("speaker_ambiguity_margin", 0.0, 0.25, 0.035),
            ("speaker_enroll_min_quality", 0.20, 0.95, 0.52),
            ("speaker_min_turn_s", 0.20, 2.00, 0.45),
            ("dual_flush_gap_s", 0.50, 3.00, 1.15),
            ("refiner_timeout_s", 1.0, 20.0, 6.0),
            ("refiner_min_word_retention", 0.0, 0.85, 0.40),
            ("pass3_min_token_retention", 0.60, 0.95, 0.78),
        ):
            if fkey in filtered:
                fval = filtered[fkey]
                if isinstance(fval, bool):
                    filtered[fkey] = fdef
                else:
                    try:
                        fv = float(fval)
                        filtered[fkey] = max(flo, min(fhi, fv)) if fv == fv and abs(fv) != float("inf") else fdef
                    except (TypeError, ValueError):
                        filtered[fkey] = fdef
        for bkey, bdef in (
            ("speaker_asnorm_enabled", True),
            ("speaker_strict_cuda", True),
            ("dual_vocab_hints_enabled", True),
            ("pass3_refiner_enabled", False),
            ("pass3_speaker_recluster_enabled", False),
            ("pass3_speaker_ensemble_enabled", False),
            ("pass3_acoustic_redecode_enabled", False),
            ("overlay_highlight_entities", False),
            ("overlay_highlight_nouns", False),
            ("overlay_highlight_keywords", False),
        ):
            if bkey in filtered and not isinstance(filtered[bkey], bool):
                filtered[bkey] = bdef
        for ckey, cdef in (
            ("text_color", "#FFEAEAEA"),
            ("overlay_highlight_entity_color", "#FF7DD3FC"),
            ("overlay_highlight_keyword_color", "#FFFFB84D"),
        ):
            if ckey in filtered:
                cval = str(filtered[ckey]).strip() if isinstance(filtered[ckey], str) else ""
                if len(cval) == 7 and cval.startswith("#") and all(ch in "0123456789abcdefABCDEF" for ch in cval[1:]):
                    filtered[ckey] = f"#FF{cval[1:].upper()}"
                elif len(cval) == 9 and cval.startswith("#") and all(ch in "0123456789abcdefABCDEF" for ch in cval[1:]):
                    filtered[ckey] = cval.upper()
                else:
                    filtered[ckey] = cdef
        for opt_ckey in ("transcript_text_color", "translation_text_color"):
            if opt_ckey in filtered:
                cval = str(filtered[opt_ckey]).strip() if isinstance(filtered[opt_ckey], str) else ""
                if cval == "":
                    filtered[opt_ckey] = ""
                elif len(cval) == 7 and cval.startswith("#") and all(ch in "0123456789abcdefABCDEF" for ch in cval[1:]):
                    filtered[opt_ckey] = f"#FF{cval[1:].upper()}"
                elif len(cval) == 9 and cval.startswith("#") and all(ch in "0123456789abcdefABCDEF" for ch in cval[1:]):
                    filtered[opt_ckey] = cval.upper()
                else:
                    filtered[opt_ckey] = ""
        if "source_language" in filtered:
            sl = str(filtered["source_language"]).strip() if isinstance(filtered["source_language"], str) else ""
            filtered["source_language"] = sl.lower() if sl.lower() in VALID_SOURCE_LANGUAGES else "en"
        if "target_language" in filtered:
            tl = str(filtered["target_language"]).strip() if isinstance(filtered["target_language"], str) else ""
            filtered["target_language"] = tl.lower() if tl.lower() in VALID_TARGET_LANGUAGES else "en"
        if "translation_view" in filtered:
            tv = str(filtered["translation_view"]).strip() if isinstance(filtered["translation_view"], str) else ""
            filtered["translation_view"] = tv.lower() if tv.lower() in VALID_TRANSLATION_VIEWS else "per_turn"
        if "dual_translator" in filtered:
            dt = str(filtered["dual_translator"]).strip() if isinstance(filtered["dual_translator"], str) else ""
            filtered["dual_translator"] = dt.lower() if dt.lower() in VALID_DUAL_TRANSLATORS else "auto"
        if "web_bridge_host" in filtered:
            host = filtered["web_bridge_host"].strip() if isinstance(filtered["web_bridge_host"], str) else ""
            filtered["web_bridge_host"] = host or "127.0.0.1"
        if "web_bridge_allowed_origins" in filtered:
            filtered["web_bridge_allowed_origins"] = normalize_bridge_origins(filtered["web_bridge_allowed_origins"])
        return OverlayConfig(**filtered)
    except Exception as exc:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        backup = path.with_name(f"{path.name}.corrupt.{stamp}")
        try:
            if not backup.exists():
                backup.write_bytes(path.read_bytes())
        except Exception:
            pass
        logger.warning(
            "Could not parse %s (backed up to %s); falling back to hardware defaults: %s",
            path.name,
            backup.name,
            exc,
        )
        return default_config_for_hardware()


def save_config(cfg: OverlayConfig, path: Path = CONFIG_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    payload = json.dumps(asdict(cfg), indent=2) + "\n"
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as f:
            f.write(payload)
        tmp.replace(path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass
        raise
