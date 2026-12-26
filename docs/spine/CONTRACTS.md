# Rhythm-ASR Shared Interface & Data Contracts (Wave 0 Locks)

**Canonical Stamp:** `doc_id=CONTRACTS | version=v1.15 | updated=2026-12-26 | authority=git-main-canonical`

*Any change touching the schemas or protocols below is a **Wave 0 Contract Lock** and MUST land and pass `scripts/verify_release.py` before downstream UI, installer, or feature work begins.*

---

## 1. Persistent Config Contract (`gui_config.py` <-> `config.example.json`)
* **1:1 Field Parity:** Every dataclass field of `OverlayConfig` in `gui_config.py` MUST exist in `config.example.json` (`0` missing, `0` extra), verified by Stage 3 of `scripts/verify_release.py`.
* **First-Run Auto-VRAM Preset (`default_config_for_hardware()`):**
  * `vram_mb >= 11500` -> `Best · Cohere 2B (Multi)` (`provider="cuda"`, `refiner_model="cohere-2b"`, `refiner_precision="q4f16"`, `speaker_model="redimnet2_plus"`)
  * `7500 <= vram_mb < 11500` -> `Balanced · TDT v3 INT8 (Multi)` (`provider="cuda"`, `refiner_model="tdt-v3"`, `refiner_precision="int8"`, `speaker_model="redimnet2_plus"`)
  * `3500 <= vram_mb < 7500` -> `Eco · Low VRAM (EN)` (`provider="cuda"`, `refiner_enabled=False`, `speaker_model="campplus"`)
  * `vram_mb < 3500` -> `Eco · Low VRAM (EN)` (`provider="cpu"`, `refiner_enabled=False`, `speaker_model="campplus"`)
* **Non-Destructive Load:** `load_config()` reads UTF-8 with optional BOM (`utf-8-sig`), runs `default_config_for_hardware()` ONLY when `config.json` does not exist on disk, backs up corrupt JSON to `config.json.corrupt.<ts>` before falling back, and writes atomic LF UTF-8 via `save_config()`.
* **Legacy Preset Compatibility:** Renamed presets MUST remain mapped in `LEGACY_PRESET_ALIASES` so older `config.json` files upgrade silently.
* **v2 Wave 0 Local Bridge Config (`v1.2`, Issue `#10`):**
  * `ui_mode: str = "native_gui"` (`native_gui` | `local_web` | `hosted_pwa`; Local GUI always remains available).
  * `web_bridge_enabled: bool = True`, `web_bridge_host: str = "127.0.0.1"`, `web_bridge_port: int = 8765` (`1024..65535`), `web_bridge_allowed_origins: list[str] = []` (strict `scheme://host[:port]` only; wildcards `*` are rejected by `normalize_bridge_origins()`).
* **Community Vocab Packs & Idle Watchdog Defaults (`v1.1`):**
  * `enabled_vocab_packs: list[str] = []` (ordered pack IDs matching `vocab_packs/<id>.vocab`; personal `custom_vocab` always overrides packs via last-wins compilation).
  * `auto_stop_idle_enabled: bool = True`, `auto_stop_idle_min: int = 5` (`1..60`), `auto_stop_unload_gpu: bool = True`.
  * `standby_audio_remind_enabled: bool = True`, `standby_audio_remind_s: int = 15` (`5..120`), `standby_audio_cooldown_min: int = 10` (`1..60`).
* **v2.1 Live Power Features Config (`v1.7` to `v1.10`, Issues `#4`, `#5`, `#6`, `#9`):**
  * `replay_buffer_enabled: bool = False`, `replay_buffer_seconds: int = 60` (`15..120`).
  * `recap_window_min: int = 5` (`1..30`).
  * `keyword_watch_enabled: bool = False`, `keyword_watch_terms: str = ""`, `keyword_watch_cooldown_s: int = 30` (`5..300`), `keyword_watch_notify_tray: bool = True`.
  * `source_language: str = "en"` (`VALID_SOURCE_LANGUAGES`: `auto` + 16 ISO codes), `dual_subtitles_enabled: bool = False`, `translation_mode: str = "bilingual"` (`VALID_TRANSLATION_MODES`: `single` replaces live captions with L1 only and relaxes `min_lines` to 1; `bilingual` translates all incoming languages via 1-shot `<L1>`/`<L2>` LLM into L1 on Line 1 + warm-gold L2 on Line 2 with `min_lines=2`), `target_language: str = "en"` (`VALID_TARGET_LANGUAGES`), `target_language_secondary: str = "es"` (`VALID_TARGET_LANGUAGES`), `dual_translator: str = "auto"` (`auto` | `canary_ast` | `local_llm`), `dual_log_translations: bool = True` (preserves original spoken text in Transcript log and appends non-redundant `[L1: ...]` / `[L2: ...]` tags).
* **ML Pipeline Optimization & Safety Guards Config (`v1.14`, Issues `#16`, `#17`, `#18`):**
  * Speaker embedding & diarization controls: `speaker_model: str = "redimnet2_plus"` accepts `VALID_SPEAKER_MODELS` (`redimnet2_plus` | `redimnet2_b6` | `resnet293` | `campplus`), `speaker_ambiguity_margin: float = 0.035` (`0.0..0.25`), `speaker_enroll_min_quality: float = 0.52` (`0.20..0.95`), `speaker_collar_ms: int = 120` (`0..400`), `speaker_min_turn_s: float = 0.45` (`0.20..2.00`), `speaker_asnorm_enabled: bool = True` (engages automatically when a version-matched `models/speaker/cohorts/asnorm_cohort_<model>.npz` file exists; clean calibrated fallback otherwise), `speaker_strict_cuda: bool = True`.
  * Dual-subtitle & Pass 2 safety controls: `dual_flush_gap_s: float = 1.15` (`0.50..3.00`), `dual_context_lines: int = 2` (`0..4`), `dual_vocab_hints_enabled: bool = True`, `refiner_timeout_s: float = 6.0` (`1.0..20.0`), `refiner_min_word_retention: float = 0.40` (`0.0..0.85`).
* **Opt-In Attribution & Soak Diagnostics Config (`v1.13`, Issue `#15`):**
  * `telemetry_enabled: bool = False` (master JSONL logger), `debug_attribution_trace: bool = False` (correlated `entry_idx` trace events across `turn_boundary`, `translation_trace`, and `caption_emit`), `debug_soak_metrics: bool = False` (1h+ soak `soak_digest` watermarks and 50 MB JSONL rotation). Session-only CLI overrides (`--telemetry`, `--debug-attribution`, `--soak`) never mutate saved `config.json`.

---

## 2. ONNX Model & Tier Download Contract (`download_model.py`, `download_pro_models.py`, `setup.ps1`)
Governed structurally by `docs/schemas/model-manifest.schema.json`. Every `--tier` option in `download_pro_models.py` MUST stay aligned with `gui_config.py` presets and `setup.ps1`:

| Tier | Downloaded Models | Matched Starter Preset |
|---|---|---|
| `best` | Pass 1 `parakeet-unified-en-0.6b-streaming-240ms`, `silero_vad.onnx`, `pyannote-segmentation-3.0`, `redimnet2_plus_fp32.onnx` (SHA-256 `567e2056...315e17ec`), `cohere-transcribe-2.0` (`q4f16`) | `Best · Cohere 2B (Multi)` |
| `fast` | Pass 1, Silero VAD, pyannote-seg, `redimnet2_plus_fp32.onnx`, `cohere-transcribe-2.0-nano` (`fp32`) | `Fast · Cohere Nano (Multi)` |
| `balanced` | Pass 1, Silero VAD, pyannote-seg, `redimnet2_plus_fp32.onnx`, `parakeet-tdt-0.6b-v3` (`int8`) | `Balanced · TDT v3 INT8 (Multi)` |
| `eco` / `cpu` | Pass 1, Silero VAD, pyannote-seg, `wespeaker_en_voxceleb_CAM++_LM.onnx` | `Eco · Low VRAM (EN)` |
| `all` | All models above + `ReDimNet2B6.onnx` (SHA-256 `d960e9f7...6ce59ec`), `ResNet293-LM`, `TDT v3 FP32`, `TDT v2 FP32`, `Canary-1B-v2 FP32` | All 7 presets |

* **Default LMFT Speaker Model & Optional B6 Rollback (`--include-redimnet2-b6` / `--include-redimnet2-plus`):** GPU tiers (`best`, `fast`, `balanced`) download `models/speaker/redimnet2_plus_fp32.onnx` verified against pinned SHA-256 `567e20568262b39b1d78fb34d0b783759ce33a8033fb6fdc0436a6bd315e17ec`; `--tier all` or `--include-redimnet2-b6` also downloads `models/speaker/ReDimNet2B6.onnx` verified against pinned SHA-256 `d960e9f713eaba712f44498e82221b6fc12fcd7eaacd367c9eac45d3a6ce59ec`.
* **Upstream License Tracking:** NVIDIA NeMo (`CC-BY-4.0`), Cohere Transcribe 2 (`Apache-2.0`), Silero VAD (`MIT`), pyannote-segmentation-3.0 (`MIT`), ReDimNet2-B6 / ReDimNet2+ / WeSpeaker (`Apache-2.0` / upstream repo terms).

---

## 3. Local Runtime File Contracts (Gitignored)
* **`voiceprints.json`:** Speaker-name map `{ "<speaker_name>": { "model": "<active_model_name>", "model_version": "<canonical_version>", "dim": <int>, "qualities": [float, ...], "exemplars": [[float, ...], ...], "variants"?: { "<model_name>": { ... } } } }`, filtered at load time (`speaker_id.py`) by exact canonical `model_version` (`redimnet2_b6:v1:192d` vs `redimnet2_plus:lmft_v1:192d` vs `resnet293_lm:v1:256d` vs `campplus_lm:v1:512d`) and `dim` (`MAX_EXEMPLARS = 8`). Never mix embeddings across different speaker models even when both share 192-D output (`ReDimNet2-B6` vs `ReDimNet2+`). Optional `"variants"` preserves banked exemplars from prior speaker models for lossless rollback, and `audit_voiceprints.py` preserves `"variants"`, `"model_version"`, and `"qualities"` across `--prune-outliers` and `--merge`. `save_voiceprint()` retains profile provenance across `unload()`, fails closed if provenance is unknown, serializes file I/O under `_vp_file_lock`, and backs up corrupt `voiceprints.json` (`voiceprints.json.corrupt.<ts>`) + raises `RuntimeError` rather than wiping saved entries.
* **`telemetry/telemetry-YYYYMMDD-HHMMSS.jsonl`:** Opt-in only (`telemetry_enabled=False` default, zero allocation when OFF). UTF-8 without BOM, LF, 1 JSON object per line with `ts`, `t_s`, `ev` (`session_start`, `audio_rollup`, `refiner_job`, `speaker_eval`, `speaker_merge`, `resource_sample`, `state_change`, `refiner_error`, plus opt-in `turn_boundary`, `translation_trace`, `caption_emit`, `speaker_merge_eval`, and `soak_digest`). When `debug_soak_metrics=True`, files rotate cleanly at `50 MB` (`telemetry-YYYYMMDD-HHMMSS.partN.jsonl`) and emit 5-minute `soak_digest` watermarks. Idle auto-stop and standby audio reminders emit `state_change` with `reason="auto_idle_stop"` or `reason="standby_audio_reminder"`. Parsed 1:1 by `analyze_telemetry.py --json`.
* **`transcripts/*.txt`, `*.summary.md`, & `transcripts/clips/clip-YYYYMMDD-HHMMSS.{wav,txt}` (Issue `#4`):** UTF-8 without BOM, LF lines formatted `[HH:MM:SS] Speaker: text` (midnight-safe chronological parsing in `transcript_analyzer.py`). Opt-in ShadowPlay RAM replay (`replay_buffer_enabled=False` default, `0` bytes when OFF; `replay_buffer_seconds=60` clamped `15..120`, `~1.83 MB` int16 16 kHz mono at `60 s`, `0 MB` VRAM, `< 0.1 ms` capture push, cleared on stop/exit) saves atomic 16-bit PCM mono 16 kHz `.wav` paired with its monotonic-window `.txt` snippet via `Ctrl+Alt+K` or `POST /api/action` `save_replay_clip`.
* **`vocab_packs/*.vocab` (Tracked Community Packs, Issue `#8`):** UTF-8 without BOM, LF, zero em dashes (`U+2014`), optional `# Title:` and `# Description:` header comments, and `heard => Replacement` rules. Stage 3 of `scripts/verify_release.py` fails closed on duplicate source keys inside any pack, pure lowercase identity rules (`src.lower() == dst == dst.lower()`), banned common-English homophone collisions (`school`, `sure`, `spiel`, `benching`, `tish`, `tisch`, `barack`, `gomorrah`, `nissan`), or combined match latency exceeding `0.05 ms/call` with all packs enabled.
* **0-VRAM Standby Audio Watchdog (`idle_watchdog.py` + `overlay_app.py`, Issue `#2`):** Runs ONLY while live capture is paused/standby and `standby_audio_remind_enabled=True`. Uses CPU-only WASAPI loopback RMS (`0 MB` VRAM, ~50 ms blocks), tolerates natural speech breaths (`grace_gap_s = 1.5 s`), enforces anti-spam cooldown (`standby_audio_cooldown_min`), stops immediately BEFORE `CaptureWorker.start()` and inside `_cleanup()`, and wires tray notification click (`tray.messageClicked`) to one-click resume.

---

## 4. Local Ollama & LLM Analyzer Contract (`transcript_analyzer.py`)
* **Default Local Endpoint:** `http://127.0.0.1:11434` (`GET /api/tags`, `POST /api/chat` with `stream: true`).
* **Mandatory VRAM Release:** Final Ollama request MUST pass `"keep_alive": 0` so VRAM returns immediately to Rhythm-ASR.
* **v2 Proxy Law:** In v2 Web/PWA mode, the browser NEVER calls Ollama (`11434`) directly; all Analyzer and `"Catch Me Up"` requests flow through `web_bridge.py` (`127.0.0.1:8765`), avoiding `OLLAMA_ORIGINS` CORS errors, coordinating `Unload ASR GPU`, and enabling remote Tailscale PWA summaries.
* **Smart Model Suggestion (Onboarding):** When Ollama responds on `127.0.0.1:11434/api/tags`, suggest VRAM-matched defaults (`>= 11.5 GB`: `qwen3.5:9b`; `7.5-11.4 GB`: `qwen3.5:4b` or `Unload ASR GPU`; `< 7.5 GB` / CPU: `$0` Speaker Talk Stats or external OpenAI-compat env-var key).

---

## 5. v2 Local Web/PWA Bridge Contract (`web_bridge.py`, Issue `#10`, Wave 0 Active)
* **Zero-Dependency Runtime:** Pure Python stdlib `asyncio` HTTP/1.1 + RFC 6455 WebSocket server (zero extra pip dependencies; 100% live-socket testable in headless CI).
* **Bind, Secret Isolation & Auth:** Default bind `127.0.0.1:8765` (configurable; optional explicit Tailscale/LAN opt-in). Per-install random 256-bit bearer token (`secrets.token_urlsafe(32)`) stored exclusively in gitignored `bridge_token.secret` (never inside `config.json`, never logged, never echoed by `/api/health`); verified via constant-time `hmac.compare_digest`.
* **Strict Origin / CORS / CSWSH, Host & Clickjacking Guards:** Always allows local `http://127.0.0.1:<port>`, `http://localhost:<port>`, the official hosted PWA origin `https://asr.eudaemon.cloud` (`DEFAULT_HOSTED_ORIGINS`), plus any user-configured validated `web_bridge_allowed_origins` (never `*`). Rejects unauthorized `Origin` headers with `403` on both HTTP and `WS /ws` handshake (preventing Cross-Site WebSocket Hijacking). When explicitly bound to `0.0.0.0` or `::`, `_is_host_allowed()` permits only loopback, private/CGNAT (`100.64.0.0/10`) IPs, or allowlisted origin hostnames (blocking public-domain DNS rebinding). Non-`/obs` HTML responses emit `X-Frame-Options: DENY` and `Content-Security-Policy: frame-ancestors 'none'`. Sets `Access-Control-Allow-Private-Network: true` and `Vary: Origin` on allowed responses and `OPTIONS` preflights.
* **Required Handshake (`GET /api/health`, unauthenticated metadata only, zero transcript/speaker/token leakage):**
  ```json
  { "app": "rhythm-asr", "engine_version": "2.1.0", "api_version": 1, "ui_mode": "native_gui", "paired": false, "interactive_pair": true, "port": 8765, "ws_path": "/ws", "obs_path": "/obs" }
  ```
* **Consumer 1-Click Interactive Pairing (`POST /api/pair/request`, `POST /api/pair/poll`, `POST /api/pair/cancel`):**
  * Unauthenticated browser routes that strictly require a non-empty allowlisted `Origin` header (`https://asr.eudaemon.cloud`, local loopback bridge origins, or user-configured `web_bridge_allowed_origins`); missing or unauthorized origins return `403` before any desktop UI opens.
  * Enforces single active pairing prompt (`409` while active) and 5-second post-denial and post-cancel cooldown (`429`), 60-second automatic expiry, and cryptographic 128-bit `request_id` + `poll_secret` bound to the requesting `Origin` (verified via constant-time `hmac.compare_digest`).
  * Triggers an explicit native desktop **Allow / Deny** dialog (`PairApprovalDialog`) showing the requesting site host; on approval, `POST /api/pair/poll` delivers the bridge bearer token strictly once and immediately invalidates the pairing session so replays return `404`.
* **Authenticated Endpoints (`Authorization: Bearer <token>`, or `?token=<token>` for `WS /ws`):**
  * `GET /api/state` (shared `_build_state_snapshot()` payload mirrored 1:1 on `WS hello`: controller state, sanitized config, speakers with ranked `merge_candidates` `[{id, label, similarity, is_saved}]` from `rank_merge_targets()`, voiceprints, `saved_voiceprints_meta` per-model compatibility badges, audio devices, vocab packs, presets, transcript counts, `analysis_running`, `recap_running`)
  * `GET /api/transcript?query=&speaker=&offset=0&limit=500` (offloaded full-session search via `search_transcript_entries()`)
  * `PATCH /api/config` (validates & applies allowed `OverlayConfig` fields serialized under `_config_patch_lock`; blocks remote HTTP mutation of `web_bridge_host`, `web_bridge_port`, `web_bridge_allowed_origins`, `web_bridge_enabled`, `summary_base_url`, `summary_api_key_env`, and `transcript_dir`)
  * `POST /api/action` (`toggle_live`, `start_live`, `pause_live`, `unload_gpu`, `toggle_lock`, `toggle_visible`, `locate_box`, `test_caption`, `snap_bottom_center`, `rename_speaker`, `merge_speakers`, `save_voiceprint`, `delete_voiceprint`, `reset_speakers`, `toggle_logging`, `clear_transcript`, `save_transcript`, `save_replay_clip` without host paths, `apply_look_preset`, `apply_model_preset`, `analyze`, `cancel_analyze`, `catch_me_up`, `cancel_recap`; LLM endpoints enforce desktop-only `summary_base_url`/`summary_api_key_env`, `*_API_KEY` env-var suffix, 3xx redirect block, and link-local/metadata IP block)
  * `GET /api/ollama/models` (proxied to local Ollama/LM Studio via `transcript_analyzer.list_backend_models()` + VRAM-matched suggestion; browser never calls port `11434`)
  * `WS /ws` (pushes `hello`, `caption`, `transcript_line`, `speaker_update`, `status`, `config_updated`, `analyzer_status`, `analyzer_chunk`, `analyzer_done`, `analyzer_error`, `recap_status`, `recap_chunk`, `recap_done`, `recap_error`, `keyword_alert` with bounded per-client send queues; `caption` line objects include `text`, `speaker_id`, `speaker_label`, `speaker_prefix`, `color`, `speaker_color`, and `is_translation` keyed by canonical `speaker_id`)
  * `GET /` (serves static `web/dist/` safely when `#11` PWA bundle exists; lightweight local status fallback otherwise) and `GET /obs` (or `/obs/`, serves `web/dist/obs.html` transparent OBS Browser Source `#7` with `#token=<token>` fragment pairing, `rgba(0,0,0,0)` alpha canvas, live `OverlayConfig` style sync, and optional query overrides `?lines=&size=&align=&speakers=&colors=&bg=&bg_opacity=&outline=&shadow=&fade=&rollup=&uppercase=&font=`)
* **Clean Teardown:** `LocalWebBridge.stop()` closes the listening socket, cancels active WS connections, stops the `asyncio` loop, and joins the worker thread with `0` stray listening sockets.

---

## 6. v2 Live Web-Bootstrapper & Immutable Release Contract (`installer/WebSetup/`, `scripts/build_installer.py`, `.github/workflows/release.yml`, Issue `#12`)
* **Zero-UAC Per-User Web-Bootstrapper (`Rhythm-ASR-WebSetup.exe`):** Compiled deterministically (`<= 5 MB` hard ceiling; `~57 KB` actual) from `installer/WebSetup/Program.cs` targeting built-in Windows `.NET Framework 4.8` (`asInvoker` manifest, `PerMonitorV2` DPI). Installs per-user into `%LOCALAPPDATA%\Programs\Rhythm-ASR` (configurable), detects NVIDIA VRAM via `nvidia-smi`, exposes first-class Model Tier and UI Mode (`hosted_pwa` | `local_web` | `native_gui`) pickers, registers per-user Windows Installed Apps (`HKCU\Software\Microsoft\Windows\CurrentVersion\Uninstall\Rhythm-ASR`), and supports `--uninstall` (`--keep-user-data` default).
* **Cryptographic Verification & Portable Python Bootstrap:** Enforces TLS 1.2+ and strict HTTPS host pinning (`api.github.com`, `github.com`, `objects.githubusercontent.com`, `release-assets.githubusercontent.com`, `codeload.github.com`, `api.nuget.org`, `globalcdn.nuget.org`), verifies `Rhythm-ASR-App-<tag>.zip` against `SHA256SUMS.txt` (plus GitHub API `asset.digest` when present) fail-closed before extraction, blocks Zip-Slip path traversal, and auto-bootstraps official PSF CPython `3.13.17` (`python.3.13.17.nupkg`, pinned SHA-512 `0e6679...6b29c`) into `runtime/python/` whenever Python `3.11-3.13` is absent (ignoring `WindowsApps` Store alias stubs).
* **Upgrade Preservation Law:** Neither `Rhythm-ASR-WebSetup.exe` nor `setup.ps1` may ever overwrite or delete an existing `config.json`, `voiceprints.json`, `bridge_token.secret`, or `transcripts/` during upgrades or default uninstalls.
* **Pinned Supply-Chain Release Pipeline (`.github/workflows/release.yml`):** Every GitHub Action is pinned to a 40-char commit SHA with minimal job-scoped `permissions` (`permissions: {}` top-level). Tag pushes (`v*.*.*`) run `scripts/verify_release.py`, build deterministic assets, optionally sign via SignPath Foundation (`signpath/github-action-submit-signing-request`), emit `SHA256SUMS.txt` + OIDC Sigstore Build Provenance Attestation (`actions/attest-build-provenance`), upload to a **Draft Release**, verify asset count, and publish (`--draft=false`) into an Immutable Release.
