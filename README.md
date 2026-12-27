# Rhythm-ASR

A standalone, ground-up Windows 10/11 local AI live-captioning, speaker-diarization, and transcript-intelligence desktop suite. Runs **100% locally** on `onnxruntime-gpu` (or CPU fallback) + `PySide6` with **zero PyTorch dependencies**, **zero subscriptions**, and **zero cloud audio uploads**.

Built for **live system audio** (X Spaces, Zoom/Teams/Discord calls, YouTube, podcasts, lectures, and accessibility captions) across any 1080p to 5K2K / OLED / multi-monitor display, scaling from **CPU-only laptops** and **8 GB gaming GPUs** up to **16 to 24+ GB RTX workstations**.

---

## Hardware Compatibility

| Hardware Tier | Recommended Presets | Speaker ID | Local LLM Analyzer |
|---|---|---|---|
| **12 to 24+ GB NVIDIA RTX** *(3060 12GB, 4070+, 4080, 4090, 5070, 5080, 5090)* | `Best · Cohere 2B (Multi)` or `Fast · Cohere Nano (Multi)` | `ReDimNet2+` (GPU, default) + optional `ReDimNet2-B6` Pass 3B ensemble | Full local Ollama (`qwen3.5:9b`) alongside or with `Unload ASR GPU` |
| **8 GB NVIDIA RTX** *(3060 Ti, 3070, 4060 / Ti, RTX gaming laptops)* | `Fast · Cohere Nano (Multi)`, `Verbatim · TDT v3`, `Balanced · TDT v3 INT8`, or `Instant · Live Only` | `ReDimNet2+` (GPU) or `CAM++` (CPU) | Local Ollama / LM Studio with `Unload ASR GPU` enabled |
| **4 to 6 GB GPU or CPU-Only Windows PC** *(best-effort CPU fallback)* | `Eco · Low VRAM (EN)` or `Engine Provider: CPU` | `CAM++` (CPU, 0 VRAM) | `$0` deterministic `Speaker Talk Stats` or external OpenAI-compat endpoint |

> **Platform Scope:** Windows 10/11 (uses native WASAPI loopback capture via `PyAudioWPatch` and Win32 click-through/global hotkeys). Real-time live captioning targets NVIDIA CUDA 12 GPUs; CPU-only mode runs `Parakeet Unified 0.6B FP32` strictly on `CPUExecutionProvider` (`0 MiB` VRAM) as a best-effort fallback (see measured CPU RTF below).

---

## System Architecture

```mermaid
flowchart LR
    A["Windows WASAPI Loopback\n(5 / 10 / 25 ms, Auto-Reconnect)"] --> B["soxr 16 kHz Resampler\n+ IdleSilenceGate"]
    B --> C["Pass 1 Streaming ASR\nParakeet Unified (CUDA / CPU)"]
    B --> D["Background Speaker ID\nSilero VAD + Pyannote Seg + ReDimNet2+"]
    C --> E["CaptionBuffer & TranscriptLogger\n(Smart Format, Custom Vocab, Dedupe)"]
    D --> E
    E --> F["DPI-Aware Click-Through Overlay\n+ 3-Tab iOS Settings UI"]
    B --> G["Pass 2 Async GPU Refiner\nCohere 2B / Nano CUDA IOBinding"]
    G -->|"Retroactive Polish"| E
    E --> H["End-of-Recording Analyzer\nOllama / LM Studio / OpenAI-Compat + $0 Stats"]
    C -.-> I["Opt-In JSONL Telemetry\ntelemetry.py -> analyze_telemetry.py"]
    D -.-> I
    G -.-> I
```

---

## Key Capabilities

### 1. Pass 1: Ultra-Low-Latency Streaming ASR (`engine.py`, `overlay_app.py`)
* **Streaming Engine:** NVIDIA `parakeet-unified-en-0.6b-streaming-240ms` on CUDA with selectable GPU step latency (`80 / 160 / 240 ms`), model lookahead (`80 / 160 ms`), native WASAPI loopback capture (`5 / 10 / 25 ms` via `PyAudioWPatch` + `soxr`), and smooth RMS Audio Auto-Gain (AGC) for quiet X Spaces or YouTube feeds.
* **Fast Startup (~2.6 s to Live Captions):** Dynamically sized dummy warmup inside `ParakeetUnifiedEngine.load()` pre-warms the full STFT -> encoder -> decoder -> joiner path across all step/lookahead presets, while `ReDimNet2+` and Pass 2 pre-warm asynchronously in the background.
* **Idle & Display-Sleep Resilience:** `IdleSilenceGate` eliminates idle GPU burn during silence, and `CaptureWorker` automatically recovers from monitor-sleep / HDMI-DP WASAPI endpoint disconnects (re-enumerating and falling back cleanly every 2 s without crashing).

### 2. Pass 2: Asynchronous GPU Refiner & Retroactive Polish (`cohere_refiner.py`, `refiner.py`, `text_format.py`)
* **Custom Pure-ONNX Cohere Transcribe 2 Runner (`cohere_refiner.py`):** Zero-PyTorch runner for **Cohere Transcribe 2 (2B Q4F16; upstream model-card `4.97%` EN WER)** and **Cohere Transcribe 2 Nano (450M FP32; upstream model-card `5.77%` EN WER)** featuring an exact Slaney 128-mel log filterbank frontend, pure-Python BPE tokenizer with `<|clean|>` filler removal, and GPU-resident ping-pong CUDA `IOBinding`.
* **Multi-Model Refiner Support (`refiner.py`):** Also supports **Parakeet TDT 0.6B v3** (`FP32` / `INT8`), **Parakeet TDT 0.6B v2** (`EN`), and **NVIDIA Canary-1B-v2** (`FP32`).
* **Background Pre-Warm & Long-Run Memory Hygiene:** Automatically pre-warms the active refiner on a worker thread when captions go live (generation-guarded against mid-load unload races). Disables static ORT `enable_mem_pattern` and `enable_cpu_mem_arena` for dynamic shapes and shrinks CUDA `"gpu:0"` arenas every 8 utterances and immediately after long utterances (`>= 6 s` or `>= 36` tokens).
* **Clean Utterance Boundaries:** Split-boundary mid-stream slicing (`0.22 s` incoming pre-roll with `0.14 s` outgoing tail holdback while preserving a `>= 1.0 s` floor), leading/trailing silence trimming, cross-speaker `k >= 2` boundary overlap deduplication, and 2-to-3 word phrase-stutter collapse.

### 3. Multi-Stage Local Speaker Diarization & Voiceprints (`speaker_id.py`, `audit_voiceprints.py`)
* **Default GPU Speaker Model:** **ReDimNet2+** (`192-D` LMFT, fixed `6.0 s` waveform input on CUDA at `~20.2 to 22.0 ms` flat with `578 MiB` VRAM delta and `0.53%` X Spaces Cross-Ch EER with AS-Norm), plus selectable **ReDimNet2-B6** (`192-D`, CUDA; also available as the optional Pass 3B dual-model ensemble embedder), **WeSpeaker ResNet293-LM** (`256-D`, CUDA), and **CAM++** (CPU, 0 VRAM).
* **Overlap-Aware Turn Slicing:** Streaming **Silero VAD v5** (CPU) and **pyannote-segmentation-3.0** (`5.7 MB` CPU ONNX, 0 VRAM) with `p >= 0.70` confidence-gated single-speaker extraction and overlap masking (`> 25%` simultaneous crosstalk skipped).
* **Anti-Fragmentation & Multi-Hour Scaling:**
  * Supports up to **50 concurrent session speakers** with a **16-color OLED-safe palette**, quality-weighted multi-exemplar memory (`MAX_EXEMPLARS=8` with farthest-first diversity pruning), and Pass 2 full-utterance speaker verification.
  * `threshold - 0.05` new-speaker deadband + 2-hit phantom-speaker guard prevent expressive voice dips from spawning ghost speakers.
  * Automatic duplicate/orphan speaker merging, similarity-ranked 1-click manual speaker merge (including all saved voiceprints and `>= 50%` suggested merge cards with persistent Ignore), model-scoped persistent `voiceprints.json`, and **tiered LRU stale-guest recycling** (recycles brief `1-2`-turn unnamed glitches after `15 min` and established `3+`-turn unnamed guests after `60 min` using monotonic session IDs while permanently protecting saved and user-named speakers).

### 4. High-DPI Click-Through Overlay & 4-Screen iOS-Styled Settings UI (`overlay_app.py`, `settings_window.py`, `ui_theme.py`, `ios_widgets.py`)
* **Broadcast-Grade Transparent Overlay:** Frameless, click-through transparent overlay with cached vector-outlined + Gaussian-shadow pixmap rendering, pixel-snapped smooth roll-up (`160 ms`) or pop-on flow, completed-turn `custom_vocab` caching in `CaptionBuffer`, and a zero-leak module-level Win32 `HotkeyFilter`.
* **4-Screen iOS Redesign (`Dark` / `OLED` / `Light` Themes):**
  * **Look Tab:** Visual presets, typography, outline/shadow disclosure card, background pill/block opacity, caption flow, and overlay sizing.
  * **Captions & Audio Tab:** 7 `Role · Model (Lang)` presets, latency/lookahead/WASAPI tuning, AGC, Pass 2 refiner & precision selector, text formatting toggles, live `custom_vocab` (`heard => Replacement`) editor, and collapsible **Audio Device & Startup** card (device, CUDA/CPU provider, auto-start, opt-in diagnostic telemetry).
  * **Transcript Tab:** Independent `Start / Stop Logging`, non-blocking `Save As...` (`Save & Follow`), `Analyze...`, speaker rename/merge/voiceprint controls, collapsible **Speaker Detection** card (`ReDimNet2+` / Match threshold / Max Speakers `2..50`), and a debounced non-destructive **Live Log** search & speaker filter bar.
  * **Transcript Analyzer Dialog:** Non-blocking end-of-recording intelligence panel (detailed below).

### 5. Web / PWA Companion & OBS Studio Transparent Browser Source (`/obs`) (`web_bridge.py`, `web/`)
* **100% Local Bridge + Optional Hosted PWA:** Pure-stdlib `asyncio` HTTP/1.1 + RFC 6455 WebSocket bridge on `127.0.0.1:8765` with per-install bearer authentication and 1-click desktop Allow/Deny pairing (`http://127.0.0.1:8765/` offline or `https://asr.eudaemon.cloud/` installable PWA), while keeping the native PySide6 desktop GUI always accessible from the system tray.
* **OBS Studio Transparent Browser Source (`/obs`):** Zero-chrome, `rgba(0,0,0,0)` alpha-transparent live closed-captioning overlay for OBS Studio, Twitch, and YouTube streams that mirrors your active Look preset, speaker colors, behind-fill vector outline, drop shadow, `160 ms` roll-up, silence fade-out, and retroactive Pass 2 Cohere/TDT polish:
  1. Click **Copy OBS URL** in Rhythm-ASR (`Settings -> Web / PWA Bridge`, Web UI `Settings`, or system tray `More Tools -> Copy OBS URL`).
  2. In OBS Studio, add **Sources -> `+` -> Browser**, paste the copied URL into **URL**, and set **Width** to `1200` and **Height** to `240` (no custom CSS required; `#token=` stays in the local URL fragment and is stripped automatically after pairing).
  3. *(Optional)* Add query overrides before `#token=` to customize OBS independently of your desktop overlay, for example:
     `http://127.0.0.1:8765/obs?lines=2&size=36&align=center&speakers=1&bg=none#token=...`
     Supported query overrides: `lines` (`1..12`), `size` (`12..120`), `align` (`left` | `center` | `right`), `speakers` (`1` | `0`), `colors` (`1` | `0`), `bg` (`none` | `line` | `block`), `bg_opacity` (`0..100`), `outline` (`0..12`), `shadow` (`0..30`), `fade` (`0..2000`), `rollup` (`1` | `0`), `uppercase` (`1` | `0`), `font` (font family name).

### 6. End-of-Recording Transcript Analyzer & X Spaces Workflow Pack (`transcript_analyzer.py`, `settings_window.py`)
* **Multi-Backend Local & Custom LLM Support:** Zero-dependency HTTP/SSE streaming client for **Ollama** (e.g., `qwen3.5:9b` with `keep_alive: 0` instant VRAM release and optional `Fast (No Think)` mode), **LM Studio**, and custom OpenAI-compatible endpoints (environment-variable-only API keys; raw secrets are never saved to `config.json`).
* **10 A-La-Carte Toggle-able Modules (None Locked):**
  1. `Full Document Summary`
  2. `Timestamped Chapters`
  3. `Speaker Summaries`
  4. `Agreements`
  5. `Disagreements & Clashes`
  6. `Claims & Fact-Check Watch`
  7. `Notable Quotes & Clips`
  8. `Action Items & Resources`
  9. `Entities & Vocab Hints` (pairs with **1-click `+ Vocab (N)`** import straight into `custom_vocab`)
  10. `Speaker Talk Stats ($0)` (instant local deterministic word/turn/share/active-window table)
* **Long-Recording & Workflow Features:** Midnight-safe `[HH:MM:SS]` time-range slicing, speaker focus + isolate-speaker toggle, custom prompt override, automatic 2-stage chronological map-reduce for multi-hour transcripts, optional **Unload ASR GPU** before local LLM inference + contextual **`Resume Captions`** button, **`Recent...`** picker (10 newest `.txt` files with `✓` badge when `.summary.md` exists), and atomic `.summary.md` auto-save.

---

## Model Presets (`Role · Model (Lang)`)

All GPU presets pair live streaming Pass 1 with **ReDimNet2+** GPU Speaker ID (`Eco · Low VRAM (EN)` uses `CAM++` on CPU; `ReDimNet2-B6` remains selectable and powers the opt-in Pass 3B speaker ensemble):

| Preset | Pass 1 Live | Speaker Model | 2nd-Pass Refiner | Notes |
|---|---|---|---|---|
| **`Best · Cohere 2B (Multi)`** | `80 ms + 160 ms`, `10 ms` blk | `ReDimNet2+` (GPU) | `Cohere 2B · Q4F16` | Default. Upstream card `4.97%` EN WER, Clean Mode, `~319 to 392 ms` on 7.4 s |
| **`Fast · Cohere Nano (Multi)`** | `80 ms + 80 ms`, `10 ms` blk | `ReDimNet2+` (GPU) | `Cohere Nano · FP32` | Upstream card `5.77%` EN WER, Clean Mode, `~136 to 155 ms` p50 |
| **`Verbatim · TDT v3 FP32 (Multi)`** | `80 ms + 160 ms`, `10 ms` blk | `ReDimNet2+` (GPU) | `TDT v3 · FP32` | Fastest verbatim refiner (`~43 ms`) |
| **`Balanced · TDT v3 INT8 (Multi)`** | `160 ms + 160 ms`, `25 ms` blk | `ReDimNet2+` (GPU) | `TDT v3 · INT8` | Lower GPU load, compact refiner |
| **`Alt · Canary 1B v2 (Multi)`** | `80 ms + 160 ms`, `10 ms` blk | `ReDimNet2+` (GPU) | `Canary 1B v2 · FP32` | NVIDIA Canary-1B-v2 alternative |
| **`Instant · Live Only (EN)`** | `80 ms + 80 ms`, `5 ms` blk | `ReDimNet2+` (GPU) | `OFF` | Zero refiner latency; Pass 2 speaker ID stays active |
| **`Eco · Low VRAM (EN)`** | `240 ms + 160 ms`, `25 ms` blk | `CAM++` (CPU) | `OFF` | Lowest VRAM footprint / CPU-only fallback |

> **Why `Cohere 2B` uses `Q4F16` instead of `FP32`:** `Cohere 2B FP32` is `8.63 GB` of raw weights alone (`~17 to 19 GB` total VRAM with Pass 1 + Speaker ID + desktop apps, exceeding 16 GB VRAM). `Q4F16` is `1.61 GB` on disk (`~5.9 GiB` VRAM delta), `2 to 3x` faster on Tensor Cores, and within `~0.05 to 0.15%` WER of `FP32`.

---

## Verified Reference Benchmarks (RTX 5080 16 GB) & 1-Hour Soak Test

### 1-Hour Continuous Live Soak Test (`Fast · Cohere Nano (Multi)`, Commit `9aeedce`)
Full telemetry history across commits is logged in [OPTIMIZATION_LOG.md](OPTIMIZATION_LOG.md):

| Metric | Measured 1-Hour Result (`60.2 min`, `8,220` events) |
|---|---|
| **Cold Time-to-Live Captions** | **`2.56 s`** (`ReDimNet2-B6` attached at `4.27 s`, `Cohere Nano` pre-warmed in `1.78 s`) |
| **Pass 1 Streaming Latency** | `p95 = 20.71 ms`, `p99 max = 54.26 ms` (well inside `80 ms` budget), `0` clipped frames |
| **Pass 2 Refiner (`cohere-nano/fp32`)** | **`883 / 883` completed, `0` dropped, `0` errors**, `queue_depth = 0` on 100% of jobs, `p50 = 136.1 ms` (`Avg RTF = 0.0471`, 21x real-time) |
| **Speaker ID (`ReDimNet2-B6`)** | **`6,847` evals**, `p50 = 21.1 ms` (`p95 = 30.1 ms`), **0 ms latency drift**, `3` auto-merges (`0` after minute 2.4) |
| **Memory & Python GC Stability** | Steady RSS **`1,650.9 -> 597.8 MB`** (`peak = 1,669.6 MB`), GC objects **`47,230 -> 49,401`** (`+1,126/hr` steady), `5` threads locked |
| **GPU Thermals & Utilization** | **`34.5 C` median** (`37.0 C` max), **`17.7%` avg GPU util**, VRAM `9,155 -> 9,374 MB` |

### 2nd-Pass Cohere CUDA `IOBinding` Latency (Bit-Exact Parity)
Reproducible post-IOBinding JSON/MD artifact: [bench_results/xspaces_ab_20261225.md](bench_results/xspaces_ab_20261225.md) and [bench_results/xspaces_ab_20261225.json](bench_results/xspaces_ab_20261225.json) (`cohere-2b/q4f16`, `32` preallocated empty KV tensors, `0.wav` `7.43 s`: `392.0 ms` p50 / `0.0527` RTF under shared GPU; `540.1 ms` p50 and `1.85%` WER vs. `39.49%` Pass 1 on `mixed_mic_boom_5m`). Earlier isolated-GPU host-bounce vs. `IOBinding` comparison:

| Model | 7.4 s Clip (`0.wav`) | 20.0 s Clip (`youtube_capture.wav`) | Speedup vs. Host-Bounce |
|---|---:|---:|---:|
| `Cohere-Nano (FP32)` | `154.8 ms` | `277.0 ms` | `1.30x to 1.58x` |
| `Cohere-2B (Q4F16)` | `319.2 ms` *(isolated)* / `392.0 ms` *(artifact)* | `603.5 ms` | `1.66x to 1.90x` |

### Speaker ID Accuracy ([bench_results/speaker_ab_20261225_011459.md](bench_results/speaker_ab_20261225_011459.md))
Evaluated zero-leakage on 73 unseen LibriSpeech `test-clean` + `test-other` speakers across studio, noisy, simulated X Spaces (bandpass + room echo + 80 Hz boom + compression), and short `1.5 s` turn conditions:

| Model | Clean EER | Noisy EER | X Spaces Cross-Ch EER | X Spaces Same-Ch EER | Short 1.5s EER | CUDA 2.5s / 5.0s | Peak VRAM Delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ResNet293-LM` (256-D, Raw) | `1.49%` | `1.08%` | `1.99%` | `2.43%` | `2.15%` | `14.5 / 17.9 ms` | `584 MiB` |
| **`ReDimNet2+` + AS-Norm** *(default)* | **`0.51%`** | **`0.00%`** | **`0.53%`** | `1.90%` | `1.06%` | **`20.2 / 22.0 ms`** | **`578 MiB`** |
| `ReDimNet2-B6` (192-D, Raw) | `0.06%` | `0.00%` | `0.55%` | `0.82%` | `0.82%` | `20.7 / 20.7 ms` | `1,207 MiB` |

### CPU-Only Fallback Benchmark ([bench_results/cpu_only_20261226.md](bench_results/cpu_only_20261226.md))
Measured strictly on `CPUExecutionProvider` (`0 MiB` GPU VRAM, `onnxruntime==1.23.2`, `AMD Ryzen 9 9950X3D`, `0.wav` `7.43 s`; reproducible via `python scripts/bench_cpu_only.py`):

| Component / Config | Step Budget | Latency p50 / p95 | Median RTF (Speed) | RSS |
|---|---:|---:|---:|---:|
| Pass 1 `Eco` (`240 ms` step + `160 ms` lookahead, CPU) | `240 ms` | `347.7 / 368.1 ms` | `1.453` (`0.69x`) | `2,588 MiB` |
| Pass 1 `160 ms` step + `160 ms` lookahead (CPU) | `160 ms` | `351.7 / 367.1 ms` | `2.173` (`0.46x`) | `2,588 MiB` |
| Speaker ID `CAM++` (`2.5 s` / `5.0 s` turn, CPU) | n/a | `12.2 / 17.9 ms` p50 | n/a | `0 MiB` VRAM |
| Streaming VAD `Silero v5` (`32 ms` frame, CPU) | `32 ms` | `0.05 / 0.09 ms` | n/a | `0 MiB` VRAM |

> **CPU-Only Takeaway:** `CAM++` and `Silero VAD v5` are fast on CPU, while the `0.6B FP32` streaming Pass 1 encoder is compute-bound on CPU (`< 1.0x` real-time on continuous speech even on a 16-core desktop CPU, with higher lag on laptops). An NVIDIA CUDA GPU (`>= 4 GB` VRAM) is recommended for continuous live captioning.

---

## Setup & Installation (Windows 10/11)

### Option A: 1-Click Windows Web Setup (No Python or Admin UAC Required)
1. Visit **[https://asr.eudaemon.cloud](https://asr.eudaemon.cloud)** and click **Download for Windows** (or download **[`Rhythm-ASR-WebSetup.exe`](https://github.com/Brandonr91/Rhythm-ASR/releases/latest/download/Rhythm-ASR-WebSetup.exe)** directly from GitHub Releases, or run `irm https://asr.eudaemon.cloud/install.ps1 | iex` in PowerShell).
2. Run `Rhythm-ASR-WebSetup.exe` (`~60 KB`, installs per-user into `%LOCALAPPDATA%\Programs\Rhythm-ASR` with zero administrator UAC prompt). It automatically detects your NVIDIA GPU VRAM (or CPU-only mode), bootstraps portable PSF Python `3.13.17` (SHA-512 verified) if Python `3.11-3.13` is not already installed, lets you pick your preferred control interface (**Hosted PWA**, **100% Offline Local Web UI**, or **Native Desktop GUI**), downloads only your tier's ONNX models, and pairs in one click.
3. Verify release provenance anytime with GitHub CLI:
   ```powershell
   gh attestation verify Rhythm-ASR-WebSetup.exe -R Brandonr91/Rhythm-ASR
   ```

### Option B: Git Clone / AI Agent Setup (Python 3.11 to 3.13)
Double-click **`launch.bat`** (auto-runs setup if `.venv` does not exist) or run `setup.ps1` in PowerShell. Using an AI coding agent (Antigravity, Claude Code, Cursor, or Codex)? Point it at [AGENT_INSTALL.md](AGENT_INSTALL.md).

```powershell
# Auto-detects NVIDIA GPU VRAM (or CPU-only fallback), installs matching runtime, and downloads only your tier's models
powershell -ExecutionPolicy Bypass -File .\setup.ps1

# Optional: choose a specific tier (best | fast | balanced | eco | cpu | all), UI mode (hosted_pwa | local_web | native_gui), and Start Menu shortcut
powershell -ExecutionPolicy Bypass -File .\setup.ps1 -Tier fast -UiMode local_web -Shortcut
```

On first launch without an existing `config.json`, the app automatically selects an OOM-free starter preset matched to your GPU VRAM (or CPU mode on non-NVIDIA laptops). Upgrades always preserve existing `config.json`, `voiceprints.json`, `bridge_token.secret`, and `transcripts/`.

### Option C: Manual Setup (PowerShell)

```powershell
# 1. Create and populate the isolated virtual environment
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt      # NVIDIA CUDA GPUs
# .\.venv\Scripts\python.exe -m pip install -r requirements-cpu.txt # CPU-only laptops

# 2. Verify CUDA 12 / cuDNN 9 DLL resolution (NVIDIA GPUs only)
.\.venv\Scripts\python.exe verify_cuda.py

# 3. Download ONNX models (HF_HUB_DISABLE_XET=1 avoids Windows hf-xet stalls)
$env:HF_HUB_DISABLE_XET = "1"
.\.venv\Scripts\python.exe download_model.py
.\.venv\Scripts\python.exe download_pro_models.py --tier best  # or fast | balanced | eco | all
```

### Optional Local LLM Setup (for Transcript Analyzer)
Install [Ollama](https://ollama.com/) (or LM Studio) and pull a fast local summarization model:
```powershell
ollama pull qwen3.5:9b
```
The Analyzer defaults to `http://127.0.0.1:11434` (`qwen3.5:9b`), sends `keep_alive: 0` so VRAM releases immediately after each report, and supports `$0` deterministic **Speaker Talk Stats** even with no LLM installed.

---

## Usage & Global Hotkeys

```powershell
# Quiet tray launch (ideal for Windows Startup)
.\.venv\Scripts\pythonw.exe overlay_app.py

# Launch and open the 3-tab Settings panel immediately
.\.venv\Scripts\pythonw.exe overlay_app.py --settings

# Standalone terminal streaming CLI
.\.venv\Scripts\python.exe transcribe_stream.py
```

| Hotkey | Action |
|---|---|
| `Ctrl+Alt+S` | Pause / Resume live captions |
| `Ctrl+Alt+L` | Lock / Unlock click-through overlay (flashes box frame on unlock) |
| `Ctrl+Alt+H` | Hide / Show overlay |
| `Ctrl+Alt+C` | Copy recent transcript lines to clipboard |
| `Ctrl+Alt+K` | Save ShadowPlay rolling RAM replay clip (`.wav` + matching `.txt` in `transcripts/clips/`) |
| `Ctrl+Alt+R` | "Catch Me Up" live 3-bullet recap of the last 5 min without pausing captions |

---

## Diagnostics, Maintenance & Benchmarking CLIs

* **Opt-In Diagnostic Telemetry Scorecard ([analyze_telemetry.py](analyze_telemetry.py)):** Toggle **Diagnostic Telemetry (.jsonl)** ON under **Settings -> Captions & Audio -> Audio Device & Startup** (zero allocation and zero disk writes when OFF), run a session, then generate a `$0` local scorecard covering Pass 1 latency percentiles, Pass 2 RTF & word diffs, Speaker ID cosine histograms, RSS/VRAM drift, and Python GC object counts:
  ```powershell
  .\.venv\Scripts\python.exe analyze_telemetry.py
  .\.venv\Scripts\python.exe analyze_telemetry.py telemetry\telemetry-YYYYMMDD-HHMMSS.jsonl --json
  ```
* **Voiceprint Audit CLI ([audit_voiceprints.py](audit_voiceprints.py)):** Inspects `voiceprints.json` read-only by default (leave-one-out exemplar coherence and cross-speaker similarity), with opt-in `--prune-outliers`, `--merge`, `--auto-merge`, and `--compact` mutations gated behind `--apply` (creates a timestamped backup before writing):
  ```powershell
  .\.venv\Scripts\python.exe audit_voiceprints.py
  .\.venv\Scripts\python.exe audit_voiceprints.py --prune-outliers --compact --apply
  ```
* **End-to-End Config Sweep ([bench_config.py](bench_config.py)):** Benchmarks ASR latency, real-time factor, VRAM delta, and transcript cleanliness across model presets.
* **Speaker Accuracy Benchmark ([bench_speaker_accuracy.py](bench_speaker_accuracy.py)):** Reproduces the 6-config `ResNet293-LM` / `ReDimNet2+` / `ReDimNet2-B6` + `AS-Norm` evaluation using cached OpenSLR LibriSpeech splits under `RHYTHM_BENCH_CACHE` (defaults to `~/.cache/rhythm-asr-bench/`).

---

## Project Layout

| File | Purpose |
|---|---|
| `overlay_app.py` | DPI-aware click-through overlay, `CaptureWorker` (WASAPI auto-reconnect, split-boundary slicing), `IdleSilenceGate`, tray menu, leak-free `HotkeyFilter`, single-instance lock |
| `settings_window.py` | 3-tab iOS-styled Settings UI (`Look`, `Captions & Audio`, `Transcript`), `SaveTranscriptDialog`, and `TranscriptAnalyzerDialog` |
| `engine.py` | `ParakeetUnifiedEngine` (`80 / 160 / 240 ms` CUDA encoder + CPU decoder/joiner + dynamic warmup + `AudioLeveler` AGC) |
| `cohere_refiner.py` | Pure-ONNX Cohere Transcribe 2 (2B / Nano) runner with Slaney 128-mel frontend, ping-pong CUDA `IOBinding`, and dynamic-shape ORT arena shrinkage |
| `refiner.py` | Background Pass 2 `TranscriptRefiner` queue with generation-guarded `prewarm_async()`, multilingual source prompt routing (Cohere, Parakeet TDT v2/v3, Canary-1B-v2), and Live Dual-Language Subtitles (Canary native AST + Local LLM) |
| `speaker_id.py` | `SpeakerDiarizer` (`ReDimNet2+` / `ReDimNet2-B6` / `ResNet293-LM` / `CAM++`), `SileroStreamVad`, `PyannoteSegmenter`, deadband guard, auto/manual merge, and LRU stale-guest recycling |
| `text_format.py` | Smart formatting, `custom_vocab` + `KeywordWatchMatcher` prefix-trie matchers, cross-speaker `dedupe_boundary_overlap()`, phrase-stutter collapse, `CaptionBuffer` turn caching, and `TranscriptLogger` |
| `replay_clip.py` | Opt-in ShadowPlay 0-VRAM circular RAM audio buffer (`Ctrl+Alt+K`, `~1.83 MB` at 60 s), atomic `.wav` + `.txt` clip saver, and X/Markdown quote formatter |
| `transcript_analyzer.py` | Zero-dep toggle-able local LLM & `$0` stats analyzer (Ollama / LM Studio / OpenAI-compat), vocab hint extractor, recent transcript scanner, map-reduce engine |
| `gui_config.py` | Persistent `config.json` dataclass, 7 `MODEL_PRESETS`, `LEGACY_PRESET_ALIASES`, 6 `LOOK_PRESETS`, Analyzer & telemetry settings |
| `ui_theme.py` / `ios_widgets.py` | Dark / OLED / Light QSS themes, custom PySide6 switches, collapsible disclosure cards, segmented controls, and vector quick-action tiles |
| `web_bridge.py` / `web/` | Pure-stdlib `asyncio` HTTP + RFC 6455 WebSocket loopback bridge (`127.0.0.1:8765`), 1-click pairing, local Ollama proxy, Vite/React 19 PWA (`web/dist/`), and transparent OBS Browser Source (`/obs`) |
| `vocab_packs/*.vocab` | 6 audited toggle-able community vocabulary packs (`tech_ai`, `finance_macro`, `yeshivish_torah`, `yiddish_conversational`, `medical_clinical`, `legal_policy`) |
| `telemetry.py` | Opt-in, non-blocking background JSONL diagnostic telemetry logger (64-bit Win32 RSS + `gc_objects` + `nvidia-smi` VRAM; zero allocation when OFF) |
| `analyze_telemetry.py` | `$0` local scorecard CLI for `telemetry/*.jsonl` latency, speaker cosine histograms, Pass 2 diffs, and steady-state RAM/VRAM drift |
| `cuda_env.py` / `verify_cuda.py` | Windows `.venv` CUDA 12 / cuDNN 9 DLL bootstrap, tuned `CUDAExecutionProvider` options, and GPU verification script |
| `download_*.py` | Resumable model downloaders with SHA-256 verification (`ReDimNet2B6.onnx`) |
| `audit_voiceprints.py` | Offline `$0` voiceprint health audit, outlier pruning, merging, and compaction CLI |
| `bench_*.py` | Reproducible ASR and speaker diarization benchmark runners (`bench_results/` outputs) |
| `transcribe_stream.py` | Standalone terminal streaming transcription CLI |
| `setup.ps1` / `launch.bat` | One-command Windows hardware-detecting installer (`-Tier`, `-UiMode`, `-Shortcut`, `-DesktopShortcut`) and launcher |
| `installer/WebSetup/` & `scripts/build_installer.py` | Zero-UAC `< 100 KB` `.NET Framework 4.8` GUI/CLI live web-bootstrapper (`Rhythm-ASR-WebSetup.exe`), SHA-256/SHA-512 verification, portable PSF Python 3.13.17 fallback, per-user Installed Apps registration, and `.github/workflows/release.yml` (SignPath + Sigstore attestation + Draft-to-Immutable GitHub Releases) |
| `requirements.txt` / `requirements-cpu.txt` | Pinned NVIDIA CUDA 12 (`onnxruntime-gpu`) and CPU-only (`onnxruntime`) dependency manifests |
| `config.example.json` | Clean reference starter configuration (`config.json` is auto-generated locally and gitignored) |
| `OPTIMIZATION_LOG.md` | Commit-by-commit optimization ledger, 1:1 reproducible telemetry progression, and verified engineering invariants |
| `AGENTS.md` / `AGENT_INSTALL.md` | Lean AI agent governance boot pointer (GitHub Issues source of truth) and agent-executable install contract |
| `docs/spine/` & `docs/schemas/` | Canonical governance spine (`LEDGER.md`, `INV-CORE.md`, `CONTRACTS.md`), SHA-256 `manifest.json`, Draft 2020-12 schemas, and append-only `audit-stamps.jsonl` / `release-ledger.jsonl` |
| `scripts/verify_release.py` | Fail-closed multi-stage verification pipeline (Stages 1-6 fast CI + `--gpu` Stage 7 CUDA smoke), `run_quiet.py`, `sync_spine_manifest.py`, and `verify_audit_stamps.py` |
| `LICENSE` | MIT License for the Rhythm-ASR application code |

---

## License & Upstream Model Credits

* **Application Code:** Released under the [MIT License](LICENSE).
* **Upstream Open-Weight Models (downloaded locally at setup time, governed by their respective licenses):**
  * **NVIDIA NeMo (`Parakeet Unified 0.6B`, `Parakeet TDT 0.6B v2/v3`, `Canary-1B-v2`):** NVIDIA (`CC-BY-4.0`)
  * **Cohere Transcribe 2 (`2B` & `450M Nano` ONNX):** Cohere / `onnx-community` (`Apache-2.0`)
  * **ReDimNet2+, ReDimNet2-B6 & WeSpeaker (`ResNet293-LM`, `CAM++`):** IDRnd / WeSpeaker / `k2-fsa` / `suprim` / `soniqo`
  * **Silero VAD v5 (`silero_vad.onnx`):** Silero Team (`MIT`)
  * **pyannote-segmentation-3.0 (`model.onnx`):** pyannote (`MIT`)

---

## Privacy, Git Hygiene & Optional Cleanup

* **Local-Only Runtime Data:** `config.json`, `models/`, `.venv/`, `backups/`, `telemetry/`, `transcripts/`, `voiceprints.json`, `rhythm-asr.log`, raw `.wav`/`.flac`/`.mp3`/`.npz` captures, and `.env` secrets are excluded via `.gitignore`.
* **No Stored Cloud Secrets:** Custom OpenAI-compatible endpoints in the Analyzer store only an environment variable name (never a raw API key).
* **Optional Windows Shortcut Cleanup:**
  ```powershell
  Remove-Item -LiteralPath "$env:APPDATA\Microsoft\Windows\Start Menu\Programs\Rhythm-ASR.lnk" -ErrorAction SilentlyContinue
  Remove-Item -LiteralPath "$env:APPDATA\Microsoft\Windows\Start Menu\Programs\Startup\Rhythm-ASR.lnk" -ErrorAction SilentlyContinue
  ```
