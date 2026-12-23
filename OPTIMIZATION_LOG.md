# Parakeet ASR Optimization & Telemetry Ledger

Tracks every verified optimization milestone against its Git commit, measured telemetry scorecard, and exact problem solved so improvements move strictly forward without regressions or circular tuning.

## Commit & Feature Progression

| Commit | Focus | Key Changes | Independent Audit |
|---|---|---|---|
| `505b2e9` | Core RTX 5080 Pro Baseline | `Parakeet Unified` 80 ms streaming + `Cohere 2B / Nano` CUDA `IOBinding` + `ReDimNet2-B6` GPU Speaker ID + `Silero VAD` + `pyannote-segmentation-3.0` | `PASS` |
| `99e221b` | Documentation | Full `README.md` with verified RTX 5080 latency & LibriSpeech EER benchmarks | `PASS` |
| `80447a7` | Analyzer + iOS UI | Zero-dep toggle-able `transcript_analyzer.py` (Ollama / LM Studio / OpenAI-compat) + 4-screen Stitch iOS redesign | `PASS` |
| `f3f7885` | Pre-Warm, Workflow Pack & Telemetry | Background Pass 2 pre-warm, Live Log search/speaker filter, `Recent...` picker, `+ Vocab (N)` import, opt-in `telemetry.py` + `analyze_telemetry.py`, Cohere `enable_mem_pattern=False` | `PASS` |
| `ed46cd7` | Startup, Boundaries & VRAM | ~3 s fast startup (background Speaker ID + dynamic Pass 1 warmup), cross-speaker `k >= 2` boundary dedupe, Cohere decoder CUDA arena shrink | `PASS` |
| `fc35d3e` | Memory Leak, Stability & 6-Line UI | Fixed `HotkeyFilter` per-message `ctypes` leak (`+3.27M` GC objects -> `0`), added WASAPI monitor-sleep auto-reconnect, raised Max Speakers to `25` (16-color palette), cached `CaptionBuffer` turns + pixel-snapped roll-up | `PASS` |
| `9aeedce` | Speaker Deadband & Stutter Polish | Added `threshold - 0.05` new-speaker deadband, `0.22 s` pre-roll + 2-to-3 word Pass 2 phrase stutter collapse, steady-state RSS drift (`t >= 45 s`) | `PASS` |
| *(Milestone)* | Long-Run Soak Polish | LRU stale-guest speaker recycling (`idle >= 10 min`, monotonic guest IDs), split-boundary mid-stream audio slicing (`trim_tail_s=0.14 s`), post-long-utterance + 8-call Cohere CUDA arena shrink | `PASS` |

## Live Telemetry Scorecard Progression (`Fast · Cohere Nano (Multi)`, RTX 5080)

All numbers below reproduce 1:1 from `python analyze_telemetry.py telemetry/<file>.jsonl`:

| Telemetry Session | Commit Tested | Duration | Time to Live | Pass 1 `p95` / `max` | Pass 2 `p50` / Drops / Errs | Steady-State RSS (`t >= 45 s`) | Python GC Objects | GPU VRAM (start -> end) / Temp | Auto-Merges |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `telemetry-20261223-023105.jsonl` | `f3f7885` | 12.6 min | ~3.8 s | `19.23 ms` / `267.22 ms` | `148.0 ms` / `0` / `0` | `1,864.0 -> 2,373.8 MB` (`+510 MB`) | *(not logged)* | `6,031 -> 9,320 MB` | `1` |
| `telemetry-20261223-030200.jsonl` | `ed46cd7` | 22.6 min *(display sleep stop)* | `2.97 s` | `19.86 ms` / `431.62 ms` | `158.3 ms` / `0` / `0` | `1,739.0 -> 2,484.4 MB` (`+745 MB`) | `194,251 -> 3,469,208` *(caught leak)* | `5,398 -> 8,947 MB` / `35 C` | `1` |
| `telemetry-20261223-121239.jsonl` | `fc35d3e` | 26.0 min | `5.58 s` | `19.81 ms` / `64.67 ms` | `139.3 ms` / `0` / `0` | **`1,669.2 -> 1,675.3 MB` (`+6.1 MB`)** | **`47,223 -> 48,846`** *(flat)* | `8,582 -> 9,217 MB` / `34 C` | `12` *(pre-deadband)* |
| `telemetry-20261223-123848.jsonl` | `9aeedce` | **60.2 min** | **`2.56 s`** | **`20.71 ms` / `152.24 ms`** *(p99 `54.26 ms`)* | **`136.1 ms` / `0` / `0`** (`883` jobs, `q=0` 100%) | **`1,650.9 -> 597.8 MB`** *(pk `1,669.6 MB`)* | **`47,230 -> 49,401`** (`+1,126/hr` steady) | `9,155 -> 9,374 MB` / `34.5 C` | **`3`** (`0` after min 2.4) |

## Verified Invariants (Do Not Regress)
1. **Zero `ctypes` type creation inside `HotkeyFilter.nativeEventFilter()`** (`_WIN_MSG` and `_WIN_MSG_PTR` stay at module scope).
2. **Dynamic-shape Cohere ONNX sessions** keep `enable_mem_pattern = False`, `enable_cpu_mem_arena = False`, and periodic `"gpu:0"` arena shrinkage.
3. **Speaker ID lock ordering** always respects `_sess_lock -> _vad_lock -> _lock` with `_load_gen` and `_eval_gen` guarding async unload/reset.
4. **WASAPI loopback capture** opens `stream = p.open(...)` before emitting `"live"` and retries cleanly on `(OSError, RuntimeError, LookupError)`.
5. **Opt-in telemetry** keeps `diarizer.on_telemetry = None` and `refiner.on_telemetry = None` when disabled (zero allocation).
