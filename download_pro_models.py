"""Download Phase 3 Pro models:
1. WeSpeaker ResNet293-LM ONNX (109 MB) -> models/speaker/wespeaker_en_voxceleb_resnet293_LM.onnx
2. Silero VAD v5 ONNX (~2 MB)          -> models/vad/silero_vad.onnx
3. Parakeet TDT 0.6B v3 int8 (~650 MB) -> models/refiner/nemo-parakeet-tdt-0.6b-v3/
"""

from __future__ import annotations

import argparse
import hashlib
import os
import urllib.request
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from huggingface_hub import hf_hub_download, snapshot_download

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"

REDIMNET2_B6_NAME = "ReDimNet2B6.onnx"
REDIMNET2_B6_REPO = "soniqo/ReDimNet2-B6-ONNX-FP32"
REDIMNET2_B6_SHA256 = "d960e9f713eaba712f44498e82221b6fc12fcd7eaacd367c9eac45d3a6ce59ec"
REDIMNET2_PLUS_NAME = "redimnet2_plus_fp32.onnx"
REDIMNET2_PLUS_REPO = "suprim/redimnet2-plus-onnx"
REDIMNET2_PLUS_REMOTE = "speaker/redimnet2_plus_fp32.onnx"
REDIMNET2_PLUS_SHA256 = "567e20568262b39b1d78fb34d0b783759ce33a8033fb6fdc0436a6bd315e17ec"
RESNET_NAME = "wespeaker_en_voxceleb_resnet293_LM.onnx"
RESNET_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-recongition-models/wespeaker_en_voxceleb_resnet293_LM.onnx"
)
SPEAKER_DIR = MODELS_DIR / "speaker"
PYANNOTE_SEG_DIR = SPEAKER_DIR / "pyannote-segmentation-3.0"
VAD_DIR = MODELS_DIR / "vad"
REFINER_DIR = MODELS_DIR / "refiner" / "nemo-parakeet-tdt-0.6b-v3"
TDT_V2_DIR = MODELS_DIR / "refiner" / "nemo-parakeet-tdt-0.6b-v2"
CANARY_DIR = MODELS_DIR / "refiner" / "nemo-canary-1b-v2"
COHERE_2B_DIR = MODELS_DIR / "refiner" / "cohere-transcribe-2.0"
COHERE_NANO_DIR = MODELS_DIR / "refiner" / "cohere-transcribe-2.0-nano"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def download_redimnet2_b6() -> Path:
    SPEAKER_DIR.mkdir(parents=True, exist_ok=True)
    dst = SPEAKER_DIR / REDIMNET2_B6_NAME
    if dst.is_file() and dst.stat().st_size > 40_000_000 and _sha256_file(dst) == REDIMNET2_B6_SHA256:
        print(f"[ok] Already present: {dst.name} ({dst.stat().st_size:,} bytes, SHA-256 ok)")
        return dst
    print(f"[download] Fetching {REDIMNET2_B6_REPO}/{REDIMNET2_B6_NAME} (~51.2 MB) ...")
    cached = Path(hf_hub_download(repo_id=REDIMNET2_B6_REPO, filename=REDIMNET2_B6_NAME))
    tmp = dst.with_suffix(".partial")
    tmp.write_bytes(cached.read_bytes())
    got = _sha256_file(tmp)
    if got != REDIMNET2_B6_SHA256:
        tmp.unlink(missing_ok=True)
        raise ValueError(f"SHA-256 mismatch for {REDIMNET2_B6_NAME}: {got} != {REDIMNET2_B6_SHA256}")
    tmp.replace(dst)
    print(f"[done] Saved {dst.name} ({dst.stat().st_size:,} bytes, SHA-256 ok)")
    return dst


def download_redimnet2_plus() -> Path:
    SPEAKER_DIR.mkdir(parents=True, exist_ok=True)
    dst = SPEAKER_DIR / REDIMNET2_PLUS_NAME
    if dst.is_file() and dst.stat().st_size > 40_000_000 and _sha256_file(dst) == REDIMNET2_PLUS_SHA256:
        print(f"[ok] Already present: {dst.name} ({dst.stat().st_size:,} bytes, SHA-256 ok)")
        return dst
    print(f"[download] Fetching {REDIMNET2_PLUS_REPO}/{REDIMNET2_PLUS_REMOTE} (~51.0 MB) ...")
    cached = Path(hf_hub_download(repo_id=REDIMNET2_PLUS_REPO, filename=REDIMNET2_PLUS_REMOTE))
    tmp = dst.with_suffix(".partial")
    tmp.write_bytes(cached.read_bytes())
    got = _sha256_file(tmp)
    if got != REDIMNET2_PLUS_SHA256:
        tmp.unlink(missing_ok=True)
        raise ValueError(f"SHA-256 mismatch for {REDIMNET2_PLUS_NAME}: {got} != {REDIMNET2_PLUS_SHA256}")
    tmp.replace(dst)
    print(f"[done] Saved {dst.name} ({dst.stat().st_size:,} bytes, SHA-256 ok)")
    return dst


def download_resnet293() -> Path:
    SPEAKER_DIR.mkdir(parents=True, exist_ok=True)
    dst = SPEAKER_DIR / RESNET_NAME
    if dst.is_file() and dst.stat().st_size > 50_000_000:
        print(f"[ok] Already present: {dst.name} ({dst.stat().st_size:,} bytes)")
        return dst
    tmp = dst.with_suffix(".partial")
    print(f"[download] Fetching {RESNET_NAME} (~109 MB) ...")
    req = urllib.request.Request(RESNET_URL, headers={"User-Agent": "rhythm-asr"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        while True:
            chunk = resp.read(1 << 18)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(dst)
    print(f"[done] Saved {dst.name} ({dst.stat().st_size:,} bytes)")
    return dst


def download_silero_vad() -> Path:
    VAD_DIR.mkdir(parents=True, exist_ok=True)
    dst = VAD_DIR / "silero_vad.onnx"
    if dst.is_file() and dst.stat().st_size > 500_000:
        print(f"[ok] Already present: {dst} ({dst.stat().st_size:,} bytes)")
        return dst
    print("[download] Fetching Silero VAD ONNX (~2 MB) ...")
    snapshot_download(
        repo_id="istupakov/silero-vad-onnx",
        local_dir=str(VAD_DIR),
        allow_patterns=["config.json", "silero_vad.onnx"],
    )
    print(f"[done] Saved Silero VAD in {VAD_DIR}")
    return dst


def download_pyannote_segmentation() -> Path:
    PYANNOTE_SEG_DIR.mkdir(parents=True, exist_ok=True)
    dst = PYANNOTE_SEG_DIR / "model.onnx"
    if dst.is_file() and dst.stat().st_size > 3_000_000:
        print(f"[ok] Already present: {dst} ({dst.stat().st_size:,} bytes)")
        return dst
    print("[download] Fetching pyannote-segmentation-3.0 ONNX (~5.7 MB) ...")
    hf_hub_download(
        repo_id="csukuangfj/sherpa-onnx-pyannote-segmentation-3-0",
        filename="model.onnx",
        local_dir=str(PYANNOTE_SEG_DIR),
    )
    print(f"[done] Saved pyannote-segmentation-3.0 in {PYANNOTE_SEG_DIR}")
    return dst


def download_refiner(precision: str = "fp32") -> Path:
    REFINER_DIR.mkdir(parents=True, exist_ok=True)
    if precision == "fp16":
        patterns = [
            "config.json",
            "vocab.txt",
            "nemo128.onnx",
            "encoder-model.fp16.onnx",
            "decoder_joint-model.fp16.onnx",
        ]
        check_file = REFINER_DIR / "encoder-model.fp16.onnx"
    elif precision == "fp32":
        patterns = [
            "config.json",
            "vocab.txt",
            "nemo128.onnx",
            "encoder-model.onnx",
            "encoder-model.onnx.data",
            "decoder_joint-model.onnx",
        ]
        check_file = REFINER_DIR / "encoder-model.onnx.data"
    else:
        patterns = [
            "config.json",
            "vocab.txt",
            "nemo128.onnx",
            "encoder-model.int8.onnx",
            "decoder_joint-model.int8.onnx",
        ]
        check_file = REFINER_DIR / "encoder-model.int8.onnx"

    if check_file.is_file() and (REFINER_DIR / "vocab.txt").is_file():
        print(f"[ok] Already present ({precision}): {REFINER_DIR}")
        return REFINER_DIR
    print(f"[download] Fetching Parakeet TDT 0.6B v3 ({precision}) ...")
    snapshot_download(
        repo_id="istupakov/parakeet-tdt-0.6b-v3-onnx",
        local_dir=str(REFINER_DIR),
        allow_patterns=patterns,
    )
    print(f"[done] Saved Parakeet TDT 0.6B v3 ({precision}) in {REFINER_DIR}")
    return REFINER_DIR


def download_canary_1b() -> Path:
    CANARY_DIR.mkdir(parents=True, exist_ok=True)
    if (
        (CANARY_DIR / "encoder-model.onnx").is_file()
        and (CANARY_DIR / "encoder-model.onnx.data").is_file()
        and (CANARY_DIR / "decoder-model.onnx").is_file()
        and (CANARY_DIR / "vocab.txt").is_file()
    ):
        print(f"[ok] Already present (canary-1b-v2 fp32): {CANARY_DIR}")
        return CANARY_DIR
    print("[download] Fetching NVIDIA Canary-1B-v2 FP32 (~3.63 GB, skipping alignment files) ...")
    snapshot_download(
        repo_id="istupakov/canary-1b-v2-onnx",
        local_dir=str(CANARY_DIR),
        allow_patterns=[
            "config.json",
            "vocab.txt",
            "encoder-model.onnx",
            "encoder-model.onnx.data",
            "decoder-model.onnx",
        ],
    )
    print(f"[done] Saved NVIDIA Canary-1B-v2 FP32 in {CANARY_DIR}")
    return CANARY_DIR


def download_tdt_v2(precision: str = "fp32") -> Path:
    TDT_V2_DIR.mkdir(parents=True, exist_ok=True)
    if precision == "int8":
        patterns = ["config.json", "vocab.txt", "nemo128.onnx", "encoder-model.int8.onnx", "decoder_joint-model.int8.onnx"]
        check_file = TDT_V2_DIR / "encoder-model.int8.onnx"
    else:
        patterns = ["config.json", "vocab.txt", "nemo128.onnx", "encoder-model.onnx", "encoder-model.onnx.data", "decoder_joint-model.onnx"]
        check_file = TDT_V2_DIR / "encoder-model.onnx.data"
    if check_file.is_file() and (TDT_V2_DIR / "vocab.txt").is_file():
        print(f"[ok] Already present (tdt-v2 {precision}): {TDT_V2_DIR}")
        return TDT_V2_DIR
    print(f"[download] Fetching Parakeet TDT 0.6B v2 ({precision}) ...")
    snapshot_download(
        repo_id="istupakov/parakeet-tdt-0.6b-v2-onnx",
        local_dir=str(TDT_V2_DIR),
        allow_patterns=patterns,
    )
    print(f"[done] Saved Parakeet TDT 0.6B v2 ({precision}) in {TDT_V2_DIR}")
    return TDT_V2_DIR


def download_cohere_2b(precision: str = "q4f16") -> Path:
    COHERE_2B_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "" if precision == "fp32" else f"_{precision}"
    check_file = COHERE_2B_DIR / "onnx" / f"encoder_model{suffix}.onnx"
    if check_file.is_file() and (COHERE_2B_DIR / "tokenizer.json").is_file():
        print(f"[ok] Already present (cohere-2b {precision}): {COHERE_2B_DIR}")
        return COHERE_2B_DIR
    patterns = [
        "config.json",
        "generation_config.json",
        "preprocessor_config.json",
        "processor_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        f"onnx/encoder_model{suffix}.onnx*",
        f"onnx/decoder_model_merged{suffix}.onnx*",
    ]
    print(f"[download] Fetching Cohere Transcribe 2 (2B, {precision}) ...")
    snapshot_download(
        repo_id="onnx-community/cohere-transcribe-2.0-ONNX",
        local_dir=str(COHERE_2B_DIR),
        allow_patterns=patterns,
    )
    print(f"[done] Saved Cohere Transcribe 2 (2B, {precision}) in {COHERE_2B_DIR}")
    return COHERE_2B_DIR


def download_cohere_nano(precision: str = "fp32") -> Path:
    COHERE_NANO_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "" if precision == "fp32" else f"_{precision}"
    check_file = COHERE_NANO_DIR / "onnx" / f"encoder_model{suffix}.onnx"
    if check_file.is_file() and (COHERE_NANO_DIR / "tokenizer.json").is_file():
        print(f"[ok] Already present (cohere-nano {precision}): {COHERE_NANO_DIR}")
        return COHERE_NANO_DIR
    patterns = [
        "config.json",
        "generation_config.json",
        "preprocessor_config.json",
        "processor_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        f"onnx/encoder_model{suffix}.onnx*",
        f"onnx/decoder_model_merged{suffix}.onnx*",
    ]
    print(f"[download] Fetching Cohere Transcribe 2 Nano (450M, {precision}) ...")
    snapshot_download(
        repo_id="onnx-community/cohere-transcribe-2.0-nano-ONNX",
        local_dir=str(COHERE_NANO_DIR),
        allow_patterns=patterns,
    )
    print(f"[done] Saved Cohere Transcribe 2 Nano (450M, {precision}) in {COHERE_NANO_DIR}")
    return COHERE_NANO_DIR


def main(argv: list[str] | None = None) -> int:
    from download_speaker_model import download_speaker_model

    parser = argparse.ArgumentParser(description="Download Rhythm-ASR ONNX speaker, VAD, and refiner models.")
    parser.add_argument(
        "--tier",
        choices=("best", "fast", "balanced", "eco", "all"),
        default="all",
        help="Model tier to download (default: all). 'best'=Cohere 2B, 'fast'=Cohere Nano, 'balanced'=TDT v3 INT8, 'eco'=CAM++ CPU Speaker ID + VAD + Seg.",
    )
    parser.add_argument(
        "--include-redimnet2-plus",
        action="store_true",
        help="Ensure ReDimNet2+ (LMFT, ~51.0 MB, default GPU X Spaces model) is downloaded (useful with --tier eco).",
    )
    parser.add_argument(
        "--include-redimnet2-b6",
        action="store_true",
        help="Also download and SHA-256 verify ReDimNet2-B6 (~51.2 MB) alongside single-tier GPU installs.",
    )
    args = parser.parse_args(argv)
    tier = args.tier

    download_silero_vad()
    download_pyannote_segmentation()

    if tier == "eco":
        download_speaker_model()
        if args.include_redimnet2_plus:
            download_redimnet2_plus()
        if args.include_redimnet2_b6:
            download_redimnet2_b6()
        print("\nEco tier models ready (CAM++ CPU Speaker ID + Silero VAD + pyannote Segmentation).")
        return 0

    download_redimnet2_plus()
    if args.include_redimnet2_b6:
        download_redimnet2_b6()
    if tier == "best":
        download_cohere_2b()
    elif tier == "fast":
        download_cohere_nano()
    elif tier == "balanced":
        download_refiner("int8")
    else:
        if not args.include_redimnet2_b6:
            download_redimnet2_b6()
        download_speaker_model()
        download_resnet293()
        download_refiner("fp32")
        download_refiner("int8")
        download_tdt_v2()
        download_canary_1b()
        download_cohere_2b()
        download_cohere_nano()

    print(f"\nModels ready for tier '{tier}'.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
