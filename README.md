# Parakeet ASR Pro (RTX 5080 Low-Latency + 5K2K OLED Overlay + ResNet293 Speaker ID + TDT v3 Polish)

Isolated Windows 11 Python 3.13 project running NVIDIA's `parakeet-unified-en-0.6b-streaming-240ms` on CUDA (`onnxruntime-gpu==1.23.2` + `nvidia-cudnn-cu12==9.10.2.21`), paired with:
- Configurable low-latency GPU steps (`80 ms` / `160 ms` / `240 ms`) + `50 ms` WASAPI loopback capture + smooth RMS Audio Auto-Gain (AGC)
- Flagship WeSpeaker `ResNet293-LM` (109 MB) Speaker Identification on RTX 5080 CUDA + streaming `Silero VAD v5` neural speech gate + multi-exemplar speaker memory + persistent `voiceprints.json`
- Asynchronous 2nd-pass offline transcript polish using `Parakeet TDT 0.6B v3` (int8 on CUDA, zero added live caption latency)
- Custom vocabulary / proper-noun correction rules + 3-tab PySide6 5K2K OLED Settings UI

## Files
- `overlay_app.py`: 5K2K OLED overlay, 3-tab Settings (`Look`, `Captions & Audio`, `Transcript`), tray icon, hotkeys, single-instance pipe, log (`parakeet-asr.log`).
- `engine.py`: `ParakeetUnifiedEngine` (`80/160/240 ms` CUDA encoder + CPU decoder/joiner + `AudioLeveler` AGC).
- `speaker_id.py`: `SileroStreamVad` + `SpeakerDiarizer` (`ResNet293-LM` CUDA / `CAM++` CPU fallback + multi-exemplar memory + `voiceprints.json`).
- `refiner.py`: `TranscriptRefiner` (background `Parakeet TDT 0.6B v3` int8 GPU pass for finished utterances).
- `text_format.py`: Smart formatting, custom vocabulary (`heard => Replacement`), speaker-aware roll-up / pop-on wrapper, and UTF-8 `.txt` transcript logger.
- `gui_config.py`: Persistent JSON config (`config.json`) + 6 built-in Look presets.
- `download_model.py`, `download_speaker_model.py`, `download_pro_models.py`: Resumable model downloaders.
- `verify_cuda.py`, `transcribe_stream.py`: CUDA benchmark and terminal CLI.

## Hotkeys & Shortcuts
- **Start Menu:** `Parakeet ASR` (opens Settings visibly, or brings it to front if already running).
- **Windows Startup:** `Parakeet ASR` (auto-starts quietly in system tray at Windows sign-in).
- **Global Hotkeys:**
  - `Ctrl+Alt+S`: Pause / Resume live captions
  - `Ctrl+Alt+L`: Lock / Unlock click-through overlay (flashes guide frame on unlock)
  - `Ctrl+Alt+H`: Hide / Show overlay
  - `Ctrl+Alt+C`: Copy recent transcript lines to clipboard

## Rollback / Removal
```powershell
Remove-Item -LiteralPath "C:\Users\natan\AppData\Roaming\Microsoft\Windows\Start Menu\Programs\Parakeet ASR.lnk" -ErrorAction SilentlyContinue
Remove-Item -LiteralPath "C:\Users\natan\AppData\Roaming\Microsoft\Windows\Start Menu\Programs\Startup\Parakeet ASR.lnk" -ErrorAction SilentlyContinue
Remove-Item -LiteralPath "D:\AntiGravity\projects\parakeet-asr" -Recurse -Force
```
