# Rhythm-ASR: AI Agent Install Guide

Point any coding agent (Antigravity, Claude Code, Cursor, Codex, or Gemini CLI) at `Brandonr91/Rhythm-ASR` and instruct it to execute this file step by step on Windows 10/11.

> **Copy-Paste Prompt for Users:**
> *"Clone `https://github.com/Brandonr91/Rhythm-ASR.git` into a local folder, read `AGENT_INSTALL.md`, detect my GPU/CPU hardware, set up the isolated `.venv`, verify CUDA (if NVIDIA) or CPU runtime, download the right model tier, and confirm the app is ready to launch."*

---

## Pre-Flight Checks (Read-Only)
1. **OS Check:** Confirm Windows 10 or 11 x64 (Rhythm-ASR uses native Windows WASAPI loopback via `PyAudioWPatch`).
2. **Python Check:** Locate Python `3.11`, `3.12`, or `3.13` (`py -3.13 --version`, `py -3.12 --version`, `py -3.11 --version`, or `python --version`). Stop and ask the user to install Python 3.13 from `python.org` if none is present.
3. **Hardware Detection:** Query NVIDIA GPU VRAM via `nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits`:
   - `>= 11500 MiB`: tier `best` (`Best · Cohere 2B (Multi)` + `ReDimNet2-B6`, CUDA)
   - `>= 7500 MiB`: tier `balanced` (`Balanced · TDT v3 INT8 (Multi)` + `ReDimNet2-B6`, CUDA)
   - `>= 3500 MiB`: tier `eco` (`Eco · Low VRAM (EN)` + `CAM++` CPU Speaker ID, CUDA Pass 1)
   - `< 3500 MiB` or no NVIDIA GPU: tier `cpu` (`Eco · Low VRAM (EN)`, `onnxruntime` CPU-only)
4. **Optional Ollama Check:** Probe `http://127.0.0.1:11434/api/tags` (`0.5 s` timeout). If Ollama is absent, continue cleanly (live captions, Speaker ID, Pass 2 refiner, and `$0` Speaker Talk Stats do not require Ollama).
5. **Approval Gate:** Report detected Python, GPU/VRAM, chosen tier, and estimated disk download (`1 to 4 GB`) to the user and confirm before installing.

---

## Automated Install Path (Recommended, PowerShell 5.1+)
Run sequentially from the cloned `Rhythm-ASR` repo root:

```powershell
# Auto-detects GPU VRAM (or CPU fallback), builds .venv, installs deps, verifies CUDA, downloads tier models
powershell -ExecutionPolicy Bypass -File .\setup.ps1

# Optional flags: -Tier best|fast|balanced|eco|cpu|all  and  -Shortcut (creates Start Menu Rhythm-ASR.lnk)
# powershell -ExecutionPolicy Bypass -File .\setup.ps1 -Tier fast -Shortcut
```

## Manual Install Path (If Running Steps Individually)
```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt      # NVIDIA CUDA GPUs
# .\.venv\Scripts\python.exe -m pip install -r requirements-cpu.txt # Non-NVIDIA / CPU-only laptops

# Verify CUDA 12 / cuDNN 9 runtime (NVIDIA GPUs only)
.\.venv\Scripts\python.exe verify_cuda.py

# Download Pass 1 streaming ASR + matched tier models (HF_HUB_DISABLE_XET=1 avoids Windows hf-xet stalls)
$env:HF_HUB_DISABLE_XET = "1"
.\.venv\Scripts\python.exe download_model.py
.\.venv\Scripts\python.exe download_pro_models.py --tier best  # or fast | balanced | eco | all
```

---

## Post-Install Verification Checklist
1. Run deterministic local verification gates (Stages 1 to 6):
   ```powershell
   .\.venv\Scripts\python.exe scripts\verify_release.py
   ```
2. On NVIDIA GPUs, confirm `verify_cuda.py` reports `Active encoder EP : CUDAExecutionProvider`.
3. Confirm `config.json` is NOT committed (`git status --short` stays clean; first launch auto-selects an OOM-free preset matched to VRAM via `gui_config.default_config_for_hardware()`).
4. Launch Rhythm-ASR via `.\launch.bat` or:
   ```powershell
   .\.venv\Scripts\pythonw.exe overlay_app.py --settings
   ```
5. Report exact verification results (Python version, detected GPU/VRAM, selected tier, `verify_release.py` pass count, and optional Ollama status) back to the user.
