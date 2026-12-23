# Rhythm-ASR Shared Interface & Data Contracts (Wave 0 Locks)

**Canonical Stamp:** `doc_id=CONTRACTS | version=v1.1 | updated=2026-12-23 | authority=git-main-canonical`

*Any change touching the schemas or protocols below is a **Wave 0 Contract Lock** and MUST land and pass `scripts/verify_release.py` before downstream UI, installer, or feature work begins.*

---

## 1. Persistent Config Contract (`gui_config.py` <-> `config.example.json`)
* **1:1 Field Parity:** Every dataclass field of `OverlayConfig` in `gui_config.py` MUST exist in `config.example.json` (`0` missing, `0` extra), verified by Stage 3 of `scripts/verify_release.py`.
* **First-Run Auto-VRAM Preset (`default_config_for_hardware()`):**
  * `vram_mb >= 11500` -> `Best · Cohere 2B (Multi)` (`provider="cuda"`, `refiner_model="cohere-2b"`, `refiner_precision="q4f16"`, `speaker_model="redimnet2_b6"`)
  * `7500 <= vram_mb < 11500` -> `Balanced · TDT v3 INT8 (Multi)` (`provider="cuda"`, `refiner_model="tdt-v3"`, `refiner_precision="int8"`, `speaker_model="redimnet2_b6"`)
  * `3500 <= vram_mb < 7500` -> `Eco · Low VRAM (EN)` (`provider="cuda"`, `refiner_enabled=False`, `speaker_model="campplus"`)
  * `vram_mb < 3500` -> `Eco · Low VRAM (EN)` (`provider="cpu"`, `refiner_enabled=False`, `speaker_model="campplus"`)
* **Non-Destructive Load:** `load_config()` runs `default_config_for_hardware()` ONLY when `config.json` does not exist on disk and NEVER overwrites an existing `config.json`.
* **Legacy Preset Compatibility:** Renamed presets MUST remain mapped in `LEGACY_PRESET_ALIASES` so older `config.json` files upgrade silently.
* **Community Vocab Packs & Idle Watchdog Defaults (`v1.1`):**
  * `enabled_vocab_packs: list[str] = []` (ordered pack IDs matching `vocab_packs/<id>.vocab`; personal `custom_vocab` always overrides packs via last-wins compilation).
  * `auto_stop_idle_enabled: bool = True`, `auto_stop_idle_min: int = 5` (`1..60`), `auto_stop_unload_gpu: bool = True`.
  * `standby_audio_remind_enabled: bool = True`, `standby_audio_remind_s: int = 15` (`5..120`), `standby_audio_cooldown_min: int = 10` (`1..60`).

---

## 2. ONNX Model & Tier Download Contract (`download_model.py`, `download_pro_models.py`, `setup.ps1`)
Governed structurally by `docs/schemas/model-manifest.schema.json`. Every `--tier` option in `download_pro_models.py` MUST stay aligned with `gui_config.py` presets and `setup.ps1`:

| Tier | Downloaded Models | Matched Starter Preset |
|---|---|---|
| `best` | Pass 1 `parakeet-unified-en-0.6b-streaming-240ms`, `silero_vad.onnx`, `pyannote-segmentation-3.0`, `ReDimNet2B6.onnx` (SHA-256 `d960e9f7...6ce59ec`), `cohere-transcribe-2.0` (`q4f16`) | `Best · Cohere 2B (Multi)` |
| `fast` | Pass 1, Silero VAD, pyannote-seg, `ReDimNet2B6.onnx`, `cohere-transcribe-2.0-nano` (`fp32`) | `Fast · Cohere Nano (Multi)` |
| `balanced` | Pass 1, Silero VAD, pyannote-seg, `ReDimNet2B6.onnx`, `parakeet-tdt-0.6b-v3` (`int8`) | `Balanced · TDT v3 INT8 (Multi)` |
| `eco` / `cpu` | Pass 1, Silero VAD, pyannote-seg, `wespeaker_en_voxceleb_CAM++_LM.onnx` | `Eco · Low VRAM (EN)` |
| `all` | All models above + `ResNet293-LM`, `TDT v3 FP32`, `TDT v2 FP32`, `Canary-1B-v2 FP32` | All 7 presets |

* **Upstream License Tracking:** NVIDIA NeMo (`CC-BY-4.0`), Cohere Transcribe 2 (`Apache-2.0`), Silero VAD (`MIT`), pyannote-segmentation-3.0 (`MIT`), ReDimNet2-B6 / WeSpeaker (`Apache-2.0` / upstream repo terms).

---

## 3. Local Runtime File Contracts (Gitignored)
* **`voiceprints.json`:** Flat speaker-name map `{ "<speaker_name>": { "model": "<active_model_name>", "dim": <int>, "exemplars": [[float, ...], ...] } }`, filtered at load time (`speaker_id.py`) by exact `entry.get("model") == self.active_model_name` and `int(entry.get("dim", 0)) == self.emb_dim` (`MAX_EXEMPLARS = 8`). Never mix embeddings across different speaker models (`redimnet2_b6` 192-D vs `resnet293` 256-D vs `campplus`).
* **`telemetry/telemetry-YYYYMMDD-HHMMSS.jsonl`:** Opt-in only (`telemetry_enabled=False` default, zero allocation when OFF). UTF-8 without BOM, LF, 1 JSON object per line with `ts`, `t_s`, `ev` (`session_start`, `audio_rollup`, `refiner_job`, `speaker_eval`, `speaker_merge`, `resource_sample`, `state_change`, `refiner_error`). Idle auto-stop and standby audio reminders emit `state_change` with `reason="auto_idle_stop"` or `reason="standby_audio_reminder"`. Parsed 1:1 by `analyze_telemetry.py --json`.
* **`transcripts/*.txt` & `*.summary.md`:** UTF-8 without BOM, LF lines formatted `[HH:MM:SS] Speaker: text` (midnight-safe chronological parsing in `transcript_analyzer.py`).
* **`vocab_packs/*.vocab` (Tracked Community Packs, Issue `#8`):** UTF-8 without BOM, LF, zero em dashes (`U+2014`), optional `# Title:` and `# Description:` header comments, and `heard => Replacement` rules. Stage 3 of `scripts/verify_release.py` fails closed on duplicate source keys inside any pack, pure lowercase identity rules (`src.lower() == dst == dst.lower()`), banned common-English homophone collisions (`school`, `sure`, `spiel`, `benching`, `tish`, `tisch`, `barack`, `gomorrah`, `nissan`), or combined match latency exceeding `0.05 ms/call` with all packs enabled.
* **0-VRAM Standby Audio Watchdog (`idle_watchdog.py` + `overlay_app.py`, Issue `#2`):** Runs ONLY while live capture is paused/standby and `standby_audio_remind_enabled=True`. Uses CPU-only WASAPI loopback RMS (`0 MB` VRAM, ~50 ms blocks), tolerates natural speech breaths (`grace_gap_s = 1.5 s`), enforces anti-spam cooldown (`standby_audio_cooldown_min`), stops immediately BEFORE `CaptureWorker.start()` and inside `_cleanup()`, and wires tray notification click (`tray.messageClicked`) to one-click resume.

---

## 4. Local Ollama & LLM Analyzer Contract (`transcript_analyzer.py`)
* **Default Local Endpoint:** `http://127.0.0.1:11434` (`GET /api/tags`, `POST /api/chat` with `stream: true`).
* **Mandatory VRAM Release:** Final Ollama request MUST pass `"keep_alive": 0` so VRAM returns immediately to Rhythm-ASR.
* **v2 Proxy Law:** In v2 Web/PWA mode, the browser NEVER calls Ollama (`11434`) directly; all Analyzer and `"Catch Me Up"` requests flow through `web_bridge.py` (`127.0.0.1:8765`), avoiding `OLLAMA_ORIGINS` CORS errors, coordinating `Unload ASR GPU`, and enabling remote Tailscale PWA summaries.
* **Smart Model Suggestion (Onboarding):** When Ollama responds on `127.0.0.1:11434/api/tags`, suggest VRAM-matched defaults (`>= 11.5 GB`: `qwen3.5:9b`; `7.5-11.4 GB`: `qwen3.5:4b` or `Unload ASR GPU`; `< 7.5 GB` / CPU: `$0` Speaker Talk Stats or external OpenAI-compat env-var key).

---

## 5. v2 Local Web/PWA Bridge Contract (Issue `#3` & `#7`, Planned)
* **Bind & Auth:** Default bind `127.0.0.1:8765` (configurable; optional explicit Tailscale/LAN opt-in). Random 256-bit bearer token generated on first launch; strict origin allowlist (local `http://127.0.0.1:8765` + configured hosted PWA origin, never `*`); responds to Chrome/Edge Local Network Access (`Access-Control-Allow-Private-Network: true`).
* **Required Handshake (`GET /api/health`, unauthenticated metadata only):**
  ```json
  { "app": "rhythm-asr", "engine_version": "2.0.0", "api_version": 1, "ui_mode": "hosted_pwa", "paired": false }
  ```
* **Authenticated Endpoints (`Authorization: Bearer <token>`):**
  * `GET /api/state`, `PATCH /api/config`, `POST /api/action` (`toggle_live`, `unload_gpu`, `rename_speaker`, `merge_speakers`, `save_voiceprint`, `save_transcript`, `analyze`, `catch_me_up`, `save_replay_clip`)
  * `GET /api/ollama/models` (proxied to local Ollama/LM Studio)
  * `WS /ws` (pushes live `caption`, `transcript_line`, `speaker_update`, `status`, `telemetry`, `analyzer_chunk`, `keyword_alert` events)
  * `GET /obs` (transparent Browser Source page for OBS Studio, Issue `#7`)
