# Multilingual Streaming Pass 1 Feasibility Benchmark (Issue #19)

- **Date:** `2026-12-25`
- **Hardware:** `NVIDIA GeForce RTX 5080` (`onnxruntime-gpu==1.23.2`, zero PyTorch)
- **English Corpus:** `24` unseen LibriSpeech utterances (`12` `test-clean` + `12` `test-other`, `202.7 s` total)
- **Spanish Corpus:** `16` CC-BY-4.0 `google/fleurs` Spanish utterances (`155.9 s` total)
- **Default Promotion Gates (`INV-CORE [AUDIO-ASR]`):** `step p95 <= 40.0 ms` AND `English streaming WER delta <= +0.20 pp` vs `parakeet_unified_160ms_prod`
- **Verdict:** **KEEP_PARAKEET_UNIFIED_DEFAULT** - Keep `ParakeetUnifiedEngine` (`parakeet_unified_160ms_prod`) as production Pass 1 default; no sliding-window `Parakeet-TDT-0.6B-v3` configuration met both `step p95 <= 40.0 ms` and `English WER delta <= +0.20 pp`.

## 1. End-to-End Streaming Matrix

| Candidate | Precision | Win / Step | Peak VRAM (MiB) | Step p50 / p95 (ms) | EN Stream WER (%) | EN Delta (pp) | EN Offline UB (%) | ES Stream WER (%) | ES Offline UB (%) | ES Draft Lag p50 (ms) | Gate Pass |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `parakeet_unified_80ms` | `FP32` | `5.6s / 80ms` | `3003` | `18.19 / 21.30` | `5.93%` | `+0.58` | `n/a` | `91.86%` | `n/a` | `324` | **NO-GO** |
| `parakeet_unified_160ms_prod` | `FP32` | `5.6s / 160ms` | `3091` | `18.94 / 22.52` | `5.35%` | `+0.00` | `n/a` | `93.81%` | `n/a` | `328` | **BASELINE** |
| `parakeet_unified_240ms` | `FP32` | `5.6s / 240ms` | `2839` | `19.66 / 24.55` | `5.16%` | `-0.19` | `n/a` | `88.93%` | `n/a` | `586` | **NO-GO** |
| `tdt_v3_int8_w32_s240` | `INT8` | `3.2s / 240ms` | `569` | `100.26 / 111.56` | `13.77%` | `+8.42` | `1.72%` | `13.36%` | `2.93%` | `323` | **NO-GO** |
| `tdt_v3_int8_w32_s480` | `INT8` | `3.2s / 480ms` | `632` | `98.04 / 107.84` | `22.18%` | `+16.83` | `1.72%` | `3.91%` | `2.93%` | `675` | **NO-GO** |
| `tdt_v3_int8_w56_s480` | `INT8` | `5.6s / 480ms` | `668` | `142.37 / 154.22` | `11.47%` | `+6.12` | `1.72%` | `2.93%` | `2.93%` | `674` | **NO-GO** |
| `tdt_v3_fp32_w32_s240` | `FP32` | `3.2s / 240ms` | `2810` | `28.15 / 33.50` | `14.72%` | `+9.37` | `2.10%` | `11.07%` | `2.93%` | `268` | **NO-GO** |
| `tdt_v3_fp32_w32_s480` | `FP32` | `3.2s / 480ms` | `2922` | `27.84 / 33.30` | `24.09%` | `+18.74` | `2.10%` | `4.23%` | `2.93%` | `594` | **NO-GO** |
| `tdt_v3_fp32_w56_s480` | `FP32` | `5.6s / 480ms` | `3030` | `34.08 / 42.11` | `6.31%` | `+0.96` | `2.10%` | `6.51%` | `2.93%` | `595` | **NO-GO** |

## 2. English Clean vs Noisy Split Breakdown

| Candidate | `test-clean` Stream WER (%) | `test-other` Stream WER (%) | Step p50 (ms) | Step p95 (ms) |
| :--- | ---: | ---: | ---: | ---: |
| `parakeet_unified_80ms` | `3.72%` | `8.81%` | `18.19` | `21.30` |
| `parakeet_unified_160ms_prod` | `3.04%` | `8.37%` | `18.94` | `22.52` |
| `parakeet_unified_240ms` | `3.04%` | `7.93%` | `19.66` | `24.55` |
| `tdt_v3_int8_w32_s240` | `21.28%` | `3.96%` | `100.26` | `111.56` |
| `tdt_v3_int8_w32_s480` | `29.05%` | `13.22%` | `98.04` | `107.84` |
| `tdt_v3_int8_w56_s480` | `13.85%` | `8.37%` | `142.37` | `154.22` |
| `tdt_v3_fp32_w32_s240` | `18.58%` | `9.69%` | `28.15` | `33.50` |
| `tdt_v3_fp32_w32_s480` | `32.77%` | `12.78%` | `27.84` | `33.30` |
| `tdt_v3_fp32_w56_s480` | `7.09%` | `5.29%` | `34.08` | `41.98` |

## 3. Architectural Analysis & Production Recommendation

- Production `parakeet_unified_160ms_prod` achieves `18.94 ms` p50 / `22.52 ms` p95 GPU step latency at `3091 MiB` isolated CUDA VRAM and `5.35%` English streaming WER, because its streaming encoder processes incremental `160 ms` chunks with cached decoder hidden states (`s0`, `s1`) instead of re-encoding the full window.
- English-only `parakeet_unified_160ms_prod` yields `93.81%` WER on Spanish (phonetic English approximations), confirming why non-English sources require either multilingual Pass 1 or the existing Pass 2 multilingual refiner/translator (`Parakeet-TDT-0.6B-v3` / `Canary-1B-v2`).
- Best multilingual sliding-window candidate `tdt_v3_int8_w56_s480` cuts live Spanish streaming draft WER to `2.93%` (offline full-utterance upper bound `2.93%`, Spanish draft lag p50 `674 ms`), with `154.22 ms` step p95 and `+6.12 pp` English streaming WER delta vs `parakeet_unified_160ms_prod` at `668 MiB` VRAM.
- Why full-utterance offline TDT-v3 beats sliding-window streaming TDT-v3 on WER: `Parakeet-TDT-0.6B-v3` uses bidirectional full-attention FastConformer layers without stateful KV/activation caching in its public ONNX export, so causal `3.2 s` / `5.6 s` sliding windows truncate right-context and incur `O(W)` full-window re-encode cost at every step plus LocalAgreement-2 boundary stabilization lag.
