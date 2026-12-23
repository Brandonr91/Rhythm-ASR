"""Standalone streaming ASR CLI for Parakeet-unified 0.6B on onnxruntime-gpu (CUDA/CPU).

Supports:
  - WAV file streaming test (`--file path/to/audio.wav`)
  - Live Windows WASAPI system audio loopback (`--loopback`) via PyAudioWPatch
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from engine import ParakeetUnifiedEngine

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent / "models" / "parakeet-unified-en-0.6b-streaming-240ms"


def list_loopback_devices() -> int:
    import pyaudiowpatch as pyaudio

    with pyaudio.PyAudio() as p:
        wasapi = p.get_host_api_info_by_type(pyaudio.paWASAPI)
        default_out = p.get_device_info_by_index(wasapi["defaultOutputDevice"])
        print(f"Default Windows output: {default_out['name']}\n")
        print("Available WASAPI loopback devices:")
        for dev in p.get_loopback_device_info_generator():
            mark = "*" if default_out["name"] in dev["name"] else " "
            print(
                f" {mark} [{dev['index']}] {dev['name']} "
                f"({int(dev['maxInputChannels'])} ch @ {int(dev['defaultSampleRate'])} Hz)"
            )
    return 0


def _render_live(line_words: list[str], pending: str, last_len: int) -> int:
    parts = [*line_words, pending] if pending else line_words
    text = " ".join(parts)
    pad = " " * max(0, last_len - len(text))
    print(f"\r{text}{pad}", end="", flush=True)
    return len(text)


def stream_wav_file(engine: ParakeetUnifiedEngine, wav_path: Path, realtime: bool) -> int:
    samples, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    mono = samples.mean(axis=1).astype(np.float32, copy=False)
    chunk_samples = int(0.1 * sr)
    line_words: list[str] = []
    last_len = 0

    for start in range(0, len(mono), chunk_samples):
        chunk = mono[start : start + chunk_samples]
        res = engine.feed(chunk, sample_rate=sr)
        if res.new_phrase and line_words:
            if res.committed:
                line_words.extend(res.committed)
                _render_live(line_words, "", last_len)
            print()
            line_words.clear()
            last_len = 0
            if res.pending:
                last_len = _render_live(line_words, res.pending, last_len)
        elif res.committed or res.pending:
            line_words.extend(res.committed)
            last_len = _render_live(line_words, res.pending, last_len)
        if realtime:
            time.sleep(len(chunk) / float(sr))

    res = engine.flush()
    if res.committed:
        line_words.extend(res.committed)
        _render_live(line_words, "", last_len)
    print()
    return 0


def stream_loopback(engine: ParakeetUnifiedEngine, device_filter: str | None) -> int:
    import pyaudiowpatch as pyaudio

    with pyaudio.PyAudio() as p:
        wasapi = p.get_host_api_info_by_type(pyaudio.paWASAPI)
        default_out = p.get_device_info_by_index(wasapi["defaultOutputDevice"])

        target = None
        for dev in p.get_loopback_device_info_generator():
            if device_filter:
                if device_filter.lower() in dev["name"].lower():
                    target = dev
                    break
            elif default_out["name"] in dev["name"]:
                target = dev
                break

        if target is None:
            raise RuntimeError(
                f"No matching WASAPI loopback device found (filter={device_filter!r}). "
                "Run with --list-devices to inspect available devices."
            )

        sr = int(target["defaultSampleRate"])
        channels = max(1, int(target["maxInputChannels"]))
        frames_per_buffer = int(0.1 * sr)  # 100 ms blocks

        print(f"Engine EP : {engine.active_provider}")
        print(f"Listening : {target['name']} ({channels} ch @ {sr} Hz)")
        print("Press Ctrl+C to stop.\n")

        line_words: list[str] = []
        last_len = 0

        audio = p.open(
            format=pyaudio.paFloat32,
            channels=channels,
            rate=sr,
            input=True,
            input_device_index=int(target["index"]),
            frames_per_buffer=frames_per_buffer,
        )
        try:
            while True:
                raw = audio.read(frames_per_buffer, exception_on_overflow=False)
                pcm = np.frombuffer(raw, dtype=np.float32)
                if channels > 1:
                    pcm = pcm.reshape(-1, channels).mean(axis=1)
                res = engine.feed(pcm, sample_rate=sr)
                if res.new_phrase and line_words:
                    if res.committed:
                        line_words.extend(res.committed)
                        _render_live(line_words, "", last_len)
                    print()
                    line_words.clear()
                    last_len = 0
                    if res.pending:
                        last_len = _render_live(line_words, res.pending, last_len)
                elif res.committed or res.pending:
                    line_words.extend(res.committed)
                    last_len = _render_live(line_words, res.pending, last_len)
        except KeyboardInterrupt:
            res = engine.flush()
            if res.committed:
                line_words.extend(res.committed)
                _render_live(line_words, "", last_len)
            print("\nStopped.")
        finally:
            audio.stop_stream()
            audio.close()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Standalone Parakeet-unified 0.6B streaming ASR.")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--provider", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--list-devices", action="store_true", help="List WASAPI loopback audio devices.")
    parser.add_argument("--file", type=Path, default=None, help="Stream a local WAV file.")
    parser.add_argument("--realtime", action="store_true", help="Pace --file playback at 1x real time.")
    parser.add_argument("--loopback", action="store_true", help="Capture Windows WASAPI desktop audio.")
    parser.add_argument("--device", type=str, default=None, help="Substring match for loopback device name.")
    args = parser.parse_args()

    if args.list_devices:
        return list_loopback_devices()

    if not args.file and not args.loopback:
        parser.error("Specify either --file <path.wav>, --loopback, or --list-devices.")

    engine = ParakeetUnifiedEngine(args.model_dir, provider=args.provider)
    load_s = engine.load()
    print(f"Loaded Parakeet-unified 0.6B on {engine.active_provider} in {load_s:.2f}s")

    if args.file:
        return stream_wav_file(engine, args.file, realtime=args.realtime)
    return stream_loopback(engine, device_filter=args.device)


if __name__ == "__main__":
    sys.exit(main())
