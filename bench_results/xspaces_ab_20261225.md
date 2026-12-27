# Real-Audio X Spaces, Mixed-Mic & Bilingual A/B Benchmark Report

- Generated: `2026-12-25T02:20:00`
- GPU: `NVIDIA GeForce RTX 5080` (`16303 MiB` total VRAM)
- AS-Norm Cohort: `146` multi-condition centroids (`73` clean + `73` X Spaces codec-augmented from `73` disjoint OpenSLR `dev-clean` + `dev-other` speakers, `K = 30`, `allow_pickle=False`)
- DER Protocol: NIST `0.25 s` boundary collar, multi-speaker crosstalk overlaps included (`20 ms` grid, exact Hungarian speaker mapping)

## 1. Multi-Speaker Diarization Error Rate (DER) & Convergence

| Fixture | Duration (s) | True Spk | Model Config | Pred Spk | Auto-Merges | Co-Occur Vetoes | Miss % | FA % | Confusion % | Total DER % | RTF |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `xspaces_panel_15m` | 909.74 | 6 | `redimnet2_b6` (Raw/Cal) | 6 | 0 | 4 | 2.05% | 0.11% | 16.54% | **18.70%** | 0.0586 |
| `xspaces_panel_15m` | 909.74 | 6 | `redimnet2_b6` + AS-Norm | 6 | 0 | 4 | 2.05% | 0.11% | 16.92% | **19.07%** | 0.0586 |
| `xspaces_panel_15m` | 909.74 | 6 | `redimnet2_plus` (Raw/Cal) | 6 | 1 | 4 | 2.05% | 0.11% | 17.22% | **19.38%** | 0.0540 |
| `xspaces_panel_15m` | 909.74 | 6 | `redimnet2_plus` + AS-Norm | 6 | 0 | 4 | 2.05% | 0.11% | 17.16% | **19.31%** | 0.0563 |
| `mixed_mic_boom_5m` | 308.39 | 4 | `redimnet2_b6` (Raw/Cal) | 5 | 1 | 0 | 0.65% | 0.21% | 20.85% | **21.71%** | 0.0553 |
| `mixed_mic_boom_5m` | 308.39 | 4 | `redimnet2_b6` + AS-Norm | 4 | 0 | 0 | 0.65% | 0.21% | 17.66% | **18.52%** | 0.0558 |
| `mixed_mic_boom_5m` | 308.39 | 4 | `redimnet2_plus` (Raw/Cal) | 4 | 3 | 0 | 0.65% | 0.21% | 17.86% | **18.72%** | 0.0519 |
| `mixed_mic_boom_5m` | 308.39 | 4 | `redimnet2_plus` + AS-Norm | 4 | 0 | 0 | 0.65% | 0.21% | 16.43% | **17.29%** | 0.0537 |

## 2. Pass 1 Streaming vs Pass 2 Cohere-2B Q4F16 WER (`mixed_mic_boom_5m`)

| Turns | Ref Words | Pass 1 Streaming WER | Pass 2 Cohere-2B WER | WER Delta | Quiet-Boom Pass 1 WER | Quiet-Boom Pass 2 WER | Pass 1 Step p50/p95 (ms) | Pass 2 Turn p50/p95 (ms) | Diff-Guard Rollbacks |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 24 | 433 | 39.49% | **1.85%** | **-37.64 pp** | 52.00% | **4.00%** | 37.82 / 54.70 | 540.14 / 752.22 | 0 |

## 3. Bilingual ES/EN Dual-Language Subtitles (`bilingual_code_switch_5m`, Canary-1B-v2)

| Total Turns (ES / EN) | Joint B=2 Infer p50 / p95 (ms) | End-to-End Subtitle Lag p50 / p95 (ms) | Offline Batch-4 (ms/turn) | ES->EN Joint chrF++ | ES->EN Batch-4 chrF++ | All Code-Switched chrF++ |
|---:|---:|---:|---:|---:|---:|---:|
| 39 (26 / 13) | 268.44 / 534.09 | **1418.44 / 1684.09** | 91.92 | **57.66** | 57.66 | **67.79** |

## 4. Local Workspace Real-Audio Capture Sanity (incl. IEEE Float32 WAV)

| Clip | Duration (s) | Model | Cohort Loaded | Detected Spk | SNR Quality | Process Time (ms) |
|---|---:|---|---|---:|---:|---:|
| `youtube_capture.wav` | 20.0 | `redimnet2_b6` | `True` | 1 | 1.000 | 1274.22 |
| `clip-20261224-150546.wav` | 15.19 | `redimnet2_b6` | `True` | 1 | 1.000 | 1123.50 |
| `youtube_capture.wav` | 20.0 | `redimnet2_plus` | `True` | 1 | 1.000 | 1337.49 |
| `clip-20261224-150546.wav` | 15.19 | `redimnet2_plus` | `True` | 1 | 1.000 | 1109.74 |

## 5. Post-IOBinding Pass 2 Cohere-2B Q4F16 CUDA Latency (`0.wav`, Companion JSON)

Recorded in `bench_results/xspaces_ab_20261225.json` (`cohere_pass2`):

| Model | Provider | Preallocated Empty KV Tensors | Load (s) | VRAM Delta (MiB) | Audio (s) | Infer p50 (ms) | Infer p95 (ms) | RTF p50 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `cohere-2b/q4f16` | `CUDAExecutionProvider` | 32 | 4.823 | 2175 | 7.43 | 392.00 | 597.21 | 0.0527 |
