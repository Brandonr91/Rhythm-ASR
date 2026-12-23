# Parakeet ASR Pro

A pure-ONNX, local Windows 11 live system-audio captioning and speaker diarization suite built for **NVIDIA RTX 5080 (Blackwell)** and high-DPI OLED displays. Runs end-to-end on `onnxruntime-gpu` + `PySide6` with **zero PyTorch dependencies**.

---

## Key Capabilities

* **Pass 1 (Ultra-Low-Latency Streaming ASR):** NVIDIA `parakeet-unified-en-0.6b-streaming-240ms` on CUDA with configurable GPU step (`80 / 160 / 240 ms`), model lookahead (`80 / 160 ms`), native WASAPI loopback capture (`5 / 10 / 25 ms` via `PyAudioWPatch` + `soxr`), smooth RMS Audio Auto-Gain (AGC), and an `IdleSilenceGate` to eliminate idle GPU burn.
* **Pass 2 (Asynchronous Offline GPU Refiner & Retroactive Overlay Polish):**
  * Pure-ONNX runner ([cohere_refiner.py](cohere_refiner.py)) for **Cohere Transcribe 2 (2B Q4F16, `4.97%` EN WER)** and **Cohere Transcribe 2 Nano (450M FP32, `5.77%` EN WER)** with native `<|clean|>` filler removal, GPU-resident ping-pong CUDA `IOBinding`, and dynamic-shape ORT memory hygiene (`enable_mem_pattern=False`, `enable_cpu_mem_arena=False`, periodic `"gpu:0"` arena shrinkage).
  * **Background Pass 2 Pre-Warm:** Automatically loads and warms up the active refiner on a worker thread as soon as captions go live (generation-guarded against mid-load unload races) so sentence #1 polishes with zero cold-start stall.
  * Also supports **Parakeet TDT 0.6B v3** (`FP32` / `INT8`), **Parakeet TDT 0.6B v2** (`EN`), and **NVIDIA Canary-1B-v2** (`FP32`).
  * `0.35 s` utterance boundary pre-roll, `>= 1.0 s`-safe leading/trailing silence trimming, and normalized boundary overlap deduplication prevent mid-word boundary chops without duplicating edge phrases.
* **Speaker Identification & Overlap-Aware Diarization:**
  * Default **ReDimNet2-B6** (`192-D`, fixed `6.0 s` waveform input on CUDA at `~18.5 ms` flat with zero cuDNN shape-eviction spikes), plus selectable **WeSpeaker ResNet293-LM** (`256-D`, CUDA) and **CAM++** (CPU, 0 VRAM).
  * Streaming **Silero VAD v5** (CPU) and **pyannote-segmentation-3.0** (`5.7 MB` CPU ONNX, 0 VRAM) with `p >= 0.70` confidence-gated single-speaker frame extraction and overlap masking (`> 25%` crosstalk skipped).
  * Pass 2 full-utterance speaker verification, 2-hit + short-window borderline phantom-speaker guard, automatic duplicate/orphan speaker merging, similarity-ranked 1-click manual speaker merge (`MAX_EXEMPLARS=8` with farthest-first diversity pruning), and compact model-scoped `voiceprints.json`.
* **End-of-Recording Transcript Analyzer & X Spaces Workflow Pack:**
  * Toggle-able local LLM analyzer ([transcript_analyzer.py](transcript_analyzer.py)) supporting **Ollama** (`qwen3.5:9b`, `keep_alive: 0`, optional `Fast (No Think)`), **LM Studio**, and custom OpenAI-compatible endpoints (env-var-only API keys) with 10 a-la-carte modules (including `$0` deterministic `Speaker Talk Stats`), midnight-safe time-range slicing, speaker focus, and automatic chunked map-reduce for multi-hour transcripts.
  * `Recent...` transcript picker (10 newest `.txt` files with `✓` badge when `.summary.md` exists), 1-click `+ Vocab (N)` import from Analyzer suggestions directly into `custom_vocab`, contextual `Resume Captions` button after GPU unload, and a debounced non-destructive Live Log search & speaker filter in Tab 3.
* **5K2K OLED Overlay, 3-Tab Settings UI & Opt-In Diagnostic Telemetry:**
  * Frameless, click-through transparent overlay with cached glyph rendering, smooth roll-up or pop-on flow, speaker color coding, and Dark / OLED / Light UI themes.
  * Independent `Start / Stop Logging`, non-blocking `Save As...` (`Save & Follow`), on-demand `Unload GPU` standby, clause-aware sentence flushing with same-speaker paragraph grouping, regex `custom_vocab` (`heard => Replacement`) rules, and an opt-in zero-overhead-when-off JSONL diagnostic telemetry logger (`telemetry.py` + `analyze_telemetry.py`).

---

## Model Presets (`Role · Model (Lang)`)

All GPU presets pair live streaming Pass 1 with **ReDimNet2-B6** GPU Speaker ID (`Eco · Low VRAM (EN)` uses `CAM++` on CPU):

| Preset | Pass 1 Live | Speaker Model | 2nd-Pass Refiner | Notes |
|---|---|---|---|---|
| **`Best · Cohere 2B (Multi)`** | `80 ms + 80 ms`, `10 ms` blk | `ReDimNet2-B6` (GPU) | `Cohere 2B · Q4F16` | Default. `4.97%` EN WER, Clean Mode, `~319 ms` on 7.4 s |
| **`Fast · Cohere Nano (Multi)`** | `80 ms + 80 ms`, `10 ms` blk | `ReDimNet2-B6` (GPU) | `Cohere Nano · FP32` | `5.77%` EN WER, Clean Mode, `~155 ms` on 7.4 s |
| **`Verbatim · TDT v3 FP32 (Multi)`** | `80 ms + 80 ms`, `10 ms` blk | `ReDimNet2-B6` (GPU) | `TDT v3 · FP32` | Fastest verbatim refiner (`~43 ms`) |
| **`Balanced · TDT v3 INT8 (Multi)`** | `160 ms + 160 ms`, `25 ms` blk | `ReDimNet2-B6` (GPU) | `TDT v3 · INT8` | Lower GPU load, compact refiner |
| **`Alt · Canary 1B v2 (Multi)`** | `80 ms + 80 ms`, `10 ms` blk | `ReDimNet2-B6` (GPU) | `Canary 1B v2 · FP32` | NVIDIA Canary-1B-v2 alternative |
| **`Instant · Live Only (EN)`** | `80 ms + 80 ms`, `5 ms` blk | `ReDimNet2-B6` (GPU) | `OFF` | Zero refiner latency; Pass 2 speaker ID stays active |
| **`Eco · Low VRAM (EN)`** | `240 ms + 160 ms`, `25 ms` blk | `CAM++` (CPU) | `OFF` | Lowest VRAM footprint |

> **Why `Cohere 2B` uses `Q4F16` instead of `FP32`:** `Cohere 2B FP32` is `8.63 GB` of raw weights alone (`~17 to 19 GB` total VRAM with Pass 1 + Speaker ID + desktop apps, exceeding 16 GB VRAM). `Q4F16` is `1.61 GB` on disk (`~5.9 GiB` VRAM delta), `2 to 3x` faster on Tensor Cores, and within `~0.05 to 0.15%` WER of `FP32`.

---

## Verified RTX 5080 Benchmarks

### 2nd-Pass Cohere CUDA `IOBinding` Latency (Bit-Exact Parity)
| Model | 7.4 s Clip (`0.wav`) | 20.0 s Clip (`youtube_capture.wav`) | Speedup vs. Host-Bounce |
|---|---:|---:|---:|
| `Cohere-Nano (FP32)` | `154.8 ms` | `277.0 ms` | `1.30x to 1.58x` |
| `Cohere-2B (Q4F16)` | `319.2 ms` | `603.5 ms` | `1.66x to 1.90x` |

### Speaker ID Accuracy (`bench_results/speaker_ab_20261223_000742.md`)
Evaluated zero-leakage on 73 unseen LibriSpeech `test-clean` + `test-other` speakers across studio, noisy, simulated X Spaces (bandpass + room echo + 80 Hz boom + compression), and short `1.5 s` turn conditions:

| Model (Raw Cosine) | Clean EER | Noisy EER | X Spaces Cross-Ch EER | X Spaces Same-Ch EER | Short 1.5s EER | CUDA 2.5s / 5.0s | Peak VRAM Delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ResNet293-LM` (256-D) | `1.49%` | `1.08%` | `1.99%` | `2.43%` | `2.15%` | `13.1 / 17.1 ms` | `667 MiB` |
| **`ReDimNet2-B6` (192-D)** | **`0.03%`** | **`0.00%`** | **`0.55%`** | **`1.03%`** | **`0.82%`** | **`18.8 / 18.5 ms`** | `1,070 MiB` |

---

## Setup & Installation (Windows 11, Python 3.13)

Run sequentially in PowerShell from the repository root:

```powershell
# 1. Create and populate the isolated virtual environment
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Verify RTX CUDA 12 / cuDNN 9 DLL resolution
.\.venv\Scripts\python.exe verify_cuda.py

# 3. Download ONNX models (HF_HUB_DISABLE_XET=1 avoids Windows hf-xet stalls)
$env:HF_HUB_DISABLE_XET = "1"
.\.venv\Scripts\python.exe download_model.py
.\.venv\Scripts\python.exe download_speaker_model.py
.\.venv\Scripts\python.exe download_pro_models.py
```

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

---

## Maintenance & Benchmarking Tools

* **Diagnostic Telemetry Scorecard ([analyze_telemetry.py](analyze_telemetry.py)):** Enable **Diagnostic Telemetry (.jsonl)** under **Settings -> Captions & Audio -> Audio Device & Startup**, run a live session, then generate a `$0` local scorecard covering Pass 1 latency percentiles, Pass 2 RTF & word diffs, Speaker ID cosine histograms, and RSS/VRAM drift:
  ```powershell
  .\.venv\Scripts\python.exe analyze_telemetry.py
  ```
* **Voiceprint Audit CLI ([audit_voiceprints.py](audit_voiceprints.py)):** Inspects `voiceprints.json` read-only by default (leave-one-out exemplar coherence and cross-speaker similarity), with opt-in `--prune-outliers`, `--merge`, `--auto-merge`, and `--compact` mutations gated behind `--apply` (auto-backs up before writing):
  ```powershell
  .\.venv\Scripts\python.exe audit_voiceprints.py
  .\.venv\Scripts\python.exe audit_voiceprints.py --prune-outliers --compact --apply
  ```
* **End-to-End Config Sweep ([bench_config.py](bench_config.py)):** Benchmarks ASR latency, real-time factor, VRAM delta, and transcript cleanliness across presets.
* **Speaker Accuracy Benchmark ([bench_speaker_accuracy.py](bench_speaker_accuracy.py)):** Reproduces the 6-config `ResNet293-LM` / `ReDimNet2+` / `ReDimNet2-B6` + `AS-Norm` evaluation using cached OpenSLR LibriSpeech splits under `D:\dev-cache\parakeet-asr-bench\`.

---

## Project Layout

| File | Purpose |
|---|---|
| `overlay_app.py` | 5K2K OLED overlay, `CaptureWorker`, `IdleSilenceGate`, tray menu, hotkeys, single-instance lock |
| `settings_window.py` | 3-tab iOS-styled Settings UI (`Look`, `Captions & Audio`, `Transcript`), `SaveTranscriptDialog`, and `TranscriptAnalyzerDialog` |
| `transcript_analyzer.py` | Zero-dep toggle-able local LLM & `$0` stats analyzer (Ollama / LM Studio / OpenAI-compat), vocab hint extractor, recent transcript scanner |
| `telemetry.py` | Opt-in, non-blocking background JSONL diagnostic telemetry logger (zero allocation when off) |
| `analyze_telemetry.py` | `$0` local scorecard CLI for `telemetry/*.jsonl` latency, speaker cosine histograms, Pass 2 diffs, and RAM/VRAM drift |
| `engine.py` | `ParakeetUnifiedEngine` (`80 / 160 / 240 ms` CUDA encoder + CPU decoder/joiner + `AudioLeveler` AGC) |
| `cohere_refiner.py` | Pure-ONNX Cohere Transcribe 2 (2B / Nano) runner with Slaney 128-mel frontend and GPU `IOBinding` |
| `refiner.py` | Background Pass 2 `TranscriptRefiner` queue routing Cohere, Parakeet TDT v2/v3, and Canary-1B-v2 |
| `speaker_id.py` | `SpeakerDiarizer` (`ReDimNet2-B6` / `ResNet293-LM` / `CAM++`), `SileroStreamVad`, `PyannoteSegmenter` |
| `text_format.py` | Smart formatting, `custom_vocab`, `dedupe_boundary_overlap()`, `CaptionBuffer`, `TranscriptLogger` |
| `gui_config.py` | Persistent `config.json` dataclass, 7 `MODEL_PRESETS`, `LEGACY_PRESET_ALIASES`, 6 `LOOK_PRESETS` |
| `ui_theme.py` / `ios_widgets.py` | Dark / OLED / Light QSS themes and custom PySide6 controls |
| `cuda_env.py` | Windows `.venv` CUDA 12 / cuDNN 9 DLL bootstrap and tuned `CUDAExecutionProvider` options |
| `download_*.py` | Resumable model downloaders with SHA-256 verification (`ReDimNet2B6.onnx`) |
| `audit_voiceprints.py` | Offline `$0` voiceprint health audit, outlier pruning, and compaction CLI |
| `bench_*.py` | Reproducible ASR and speaker diarization benchmark runners (`bench_results/` outputs) |

> **Ignored Runtime Directories:** `models/`, `.venv/`, `backups/`, `telemetry/`, `transcripts/`, `voiceprints.json`, `parakeet-asr.log`, and raw `.wav` captures are excluded via `.gitignore`.

---

## Optional Windows Shortcut Cleanup

```powershell
Remove-Item -LiteralPath "$env:APPDATA\Microsoft\Windows\Start Menu\Programs\Parakeet ASR.lnk" -ErrorAction SilentlyContinue
Remove-Item -LiteralPath "$env:APPDATA\Microsoft\Windows\Start Menu\Programs\Startup\Parakeet ASR.lnk" -ErrorAction SilentlyContinue
```
