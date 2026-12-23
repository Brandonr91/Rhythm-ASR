"""Verify onnxruntime-gpu CUDA 12 execution and Parakeet-unified 0.6B streaming decode."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from engine import ParakeetUnifiedEngine

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent / "models" / "parakeet-unified-en-0.6b-streaming-240ms"


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify CUDA load and streaming decode on test WAV.")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--wav", type=Path, default=None)
    parser.add_argument("--provider", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()

    wav_path = args.wav or (args.model_dir / "test_wavs" / "0.wav")
    engine = ParakeetUnifiedEngine(args.model_dir, provider=args.provider)
    load_s = engine.load()
    print(f"Active encoder EP   : {engine.active_provider}")
    print(f"Model load + warmup : {load_s:.2f}s")

    samples, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    mono = samples.mean(axis=1).astype(np.float32, copy=False)
    duration_s = len(mono) / float(sr)

    words: list[str] = []
    chunk_samples = int(0.1 * sr)  # 100 ms blocks
    t0 = time.perf_counter()
    for start in range(0, len(mono), chunk_samples):
        res = engine.feed(mono[start : start + chunk_samples], sample_rate=sr)
        words.extend(res.committed)
    res = engine.flush()
    words.extend(res.committed)
    decode_s = time.perf_counter() - t0

    transcript = " ".join(words).strip()
    rtf = decode_s / duration_s if duration_s > 0 else 0.0

    print(f"Audio file          : {wav_path} ({duration_s:.2f}s @ {sr} Hz)")
    print(f"Decode time         : {decode_s:.3f}s (RTF = {rtf:.3f})")
    print(f"Transcript          : {transcript}")

    if not transcript:
        raise RuntimeError("Empty transcript returned from verification WAV.")
    if args.provider == "cuda" and rtf >= 1.0:
        raise RuntimeError(f"CUDA decode is slower than real time (RTF={rtf:.3f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
