"""Resumable downloader for csukuangfj2/sherpa-onnx-nemo-parakeet-unified-en-0.6b-streaming-240ms."""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO_ID = "csukuangfj2/sherpa-onnx-nemo-parakeet-unified-en-0.6b-streaming-240ms"
DEFAULT_MODEL_DIR = Path(__file__).resolve().parent / "models" / "parakeet-unified-en-0.6b-streaming-240ms"

REQUIRED_FILES = (
    "encoder.onnx",
    "encoder.weights",
    "decoder.onnx",
    "joiner.onnx",
    "tokens.txt",
    "test_wavs/0.wav",
)


def download_model(target_dir: Path = DEFAULT_MODEL_DIR) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    for rel_path in REQUIRED_FILES:
        dst = target_dir / rel_path
        if dst.is_file() and dst.stat().st_size > 0:
            print(f"[ok] Already present: {rel_path} ({dst.stat().st_size:,} bytes)")
            continue
        print(f"[download] Fetching {rel_path} from {REPO_ID} ...")
        hf_hub_download(
            repo_id=REPO_ID,
            filename=rel_path,
            local_dir=str(target_dir),
        )
        print(f"[done] Saved {rel_path} ({dst.stat().st_size:,} bytes)")
    return target_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="Download Parakeet-unified 0.6B streaming ONNX files.")
    parser.add_argument("--dir", type=Path, default=DEFAULT_MODEL_DIR, help="Destination model directory.")
    args = parser.parse_args()
    out = download_model(args.dir)
    print(f"\nModel ready at: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
