"""Downloader for wespeaker_en_voxceleb_CAM++_LM.onnx (27.9 MB) speaker embedding model."""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

MODEL_NAME = "wespeaker_en_voxceleb_CAM++_LM.onnx"
MODEL_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-recongition-models/wespeaker_en_voxceleb_CAM%2B%2B_LM.onnx"
)
DEFAULT_SPEAKER_DIR = Path(__file__).resolve().parent / "models" / "speaker"


def download_speaker_model(target_dir: Path = DEFAULT_SPEAKER_DIR) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    dst = target_dir / MODEL_NAME
    if dst.is_file() and dst.stat().st_size > 1_000_000:
        print(f"[ok] Already present: {dst} ({dst.stat().st_size:,} bytes)")
        return dst
    tmp = dst.with_suffix(".partial")
    print(f"[download] Fetching {MODEL_NAME} ...")
    req = urllib.request.Request(MODEL_URL, headers={"User-Agent": "parakeet-asr"})
    with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as out:
        while True:
            chunk = resp.read(1 << 18)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(dst)
    print(f"[done] Saved {dst} ({dst.stat().st_size:,} bytes)")
    return dst


def main() -> int:
    parser = argparse.ArgumentParser(description="Download WeSpeaker CAM++ ONNX speaker embedding model.")
    parser.add_argument("--dir", type=Path, default=DEFAULT_SPEAKER_DIR)
    args = parser.parse_args()
    download_speaker_model(args.dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
