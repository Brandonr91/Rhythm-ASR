<#
.SYNOPSIS
  One-command Windows 10/11 setup for Rhythm-ASR (PowerShell 5.1+ compatible).
.DESCRIPTION
  Creates an isolated .venv, auto-detects NVIDIA GPU VRAM (or CPU-only fallback),
  installs matching onnxruntime dependencies, and downloads only the models needed
  for your hardware tier (or a chosen -Tier).
.EXAMPLE
  powershell -ExecutionPolicy Bypass -File .\setup.ps1
  powershell -ExecutionPolicy Bypass -File .\setup.ps1 -Tier fast
  powershell -ExecutionPolicy Bypass -File .\setup.ps1 -Tier cpu -Shortcut
#>

param(
    [ValidateSet("auto", "best", "fast", "balanced", "eco", "cpu", "all")]
    [string]$Tier = "auto",
    [ValidateSet("", "native_gui", "local_web", "hosted_pwa")]
    [string]$UiMode = "",
    [string]$PythonExe = "",
    [switch]$Shortcut,
    [switch]$DesktopShortcut,
    [switch]$SkipModels
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $Root
$ExplicitTier = $Tier

Write-Host "=== Rhythm-ASR Setup ===" -ForegroundColor Cyan

# 1. Detect Python 3.11 - 3.13 (ignoring WindowsApps Microsoft Store execution-alias stubs)
$PyCmd = $null
$Candidates = @()
if ($PythonExe -and (Test-Path -LiteralPath $PythonExe)) {
    $Candidates += @{ Exe = $PythonExe; Args = @() }
}
$LocalPortablePy = Join-Path $Root "runtime\python\python.exe"
if (Test-Path -LiteralPath $LocalPortablePy) {
    $Candidates += @{ Exe = $LocalPortablePy; Args = @() }
}
$Candidates += @(
    @{ Exe = "py"; Args = @("-3.13") },
    @{ Exe = "py"; Args = @("-3.12") },
    @{ Exe = "py"; Args = @("-3.11") },
    @{ Exe = "python"; Args = @() }
)
foreach ($cand in $Candidates) {
    try {
        $probe = & $cand.Exe @($cand.Args + @("-c", "import sys, venv; print(f'{sys.version_info.major}.{sys.version_info.minor}|{sys.executable}')")) 2>$null
        if ($LASTEXITCODE -eq 0 -and $probe) {
            $parts = $probe.ToString().Trim().Split("|")
            if ($parts.Count -ge 2 -and $parts[0] -match "^3\.(11|12|13)$" -and ($parts[1] -notlike "*\Microsoft\WindowsApps\*")) {
                $PyCmd = @{ Exe = $parts[1].Trim(); Args = @() }
                Write-Host "[ok] Found Python $($parts[0]) ($($PyCmd.Exe))" -ForegroundColor Green
                break
            }
        }
    } catch {}
}
if ($null -eq $PyCmd) {
    Write-Error "Python 3.11, 3.12, or 3.13 is required. Install Python 3.13 from https://www.python.org/downloads/windows/ and re-run setup.ps1."
    exit 1
}

# 2. Detect NVIDIA GPU & VRAM via nvidia-smi
$GpuName = ""
$VramMB = 0
try {
    $smi = & nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits 2>$null
    if ($LASTEXITCODE -eq 0 -and $smi) {
        $first = ($smi | Select-Object -First 1).ToString().Split(",")
        if ($first.Count -ge 2) {
            $GpuName = $first[0].Trim()
            $VramMB = [int][double]$first[1].Trim()
        }
    }
} catch {}

if ($Tier -eq "auto") {
    if ($VramMB -ge 11500) {
        $Tier = "best"
    } elseif ($VramMB -ge 7500) {
        $Tier = "balanced"
    } elseif ($VramMB -ge 3500) {
        $Tier = "eco"
    } else {
        $Tier = "cpu"
    }
}

$UseCuda = ($Tier -ne "cpu") -and ($VramMB -ge 3500)
if ($UseCuda) {
    Write-Host "[ok] Detected NVIDIA GPU: $GpuName ($VramMB MiB VRAM) -> Tier: $Tier" -ForegroundColor Green
} else {
    Write-Host "[info] No compatible NVIDIA CUDA GPU detected (or CPU tier requested) -> Tier: cpu" -ForegroundColor Yellow
    $Tier = "cpu"
}

# 3. Create .venv if missing
$VenvPy = Join-Path $Root ".venv\Scripts\python.exe"
$VenvPyw = Join-Path $Root ".venv\Scripts\pythonw.exe"
if (-not (Test-Path -LiteralPath $VenvPy)) {
    Write-Host "[step] Creating virtual environment in .venv ..."
    & $PyCmd.Exe @($PyCmd.Args + @("-m", "venv", ".venv"))
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

# 4. Install dependencies
$ReqFile = if ($UseCuda) { "requirements.txt" } else { "requirements-cpu.txt" }
Write-Host "[step] Installing dependencies from $ReqFile ..."
& $VenvPy -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $VenvPy -m pip install -r $ReqFile
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if (-not $SkipModels) {
    if ($UseCuda) {
        Write-Host "[step] Verifying CUDA 12 / cuDNN 9 runtime ..."
        & $VenvPy verify_cuda.py
        if ($LASTEXITCODE -ne 0) {
            Write-Warning "CUDA verification returned a non-zero exit code. You can still run in CPU mode if needed."
        }
    }

    # 5. Download models for selected tier
    $env:HF_HUB_DISABLE_XET = "1"
    Write-Host "[step] Downloading Pass 1 streaming ASR model ..."
    & $VenvPy download_model.py
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    $ProTier = if ($Tier -eq "cpu") { "eco" } else { $Tier }
    Write-Host "[step] Downloading Pro models for tier '$ProTier' ..."
    & $VenvPy download_pro_models.py --tier $ProTier
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} else {
    Write-Host "[info] -SkipModels specified; skipping CUDA smoke & model weight downloads." -ForegroundColor Yellow
}

# 5b. Seed initial config.json ONLY when config.json does not already exist (never overwrites user config)
$CfgPath = Join-Path $Root "config.json"
$WantTierSeed = $ExplicitTier -in @("best", "fast", "balanced", "eco", "cpu")
$WantUiSeed = $UiMode -in @("native_gui", "local_web", "hosted_pwa")
if ((-not (Test-Path -LiteralPath $CfgPath)) -and ($WantTierSeed -or $WantUiSeed)) {
    Write-Host "[step] Creating initial config.json (tier='$Tier', ui_mode='$UiMode') ..."
    $env:PARAKEET_SEED_TIER = if ($WantTierSeed) { $Tier } else { "" }
    $env:PARAKEET_SEED_UI_MODE = $UiMode
    $SeedPy = @'
import os
import gui_config

tier = os.environ.get("PARAKEET_SEED_TIER", "").strip()
ui_mode = os.environ.get("PARAKEET_SEED_UI_MODE", "").strip()
preset_map = {
    "best": "Best \u00b7 Cohere 2B (Multi)",
    "fast": "Fast \u00b7 Cohere Nano (Multi)",
    "balanced": "Balanced \u00b7 TDT v3 INT8 (Multi)",
    "eco": "Eco \u00b7 Low VRAM (EN)",
    "cpu": "Eco \u00b7 Low VRAM (EN)",
}
cfg = gui_config.default_config_for_hardware()
if tier in preset_map:
    gui_config.apply_model_preset(cfg, preset_map[tier])
    if tier == "cpu":
        cfg.provider = "cpu"
if ui_mode in gui_config.VALID_UI_MODES:
    cfg.ui_mode = ui_mode
gui_config.save_config(cfg)
'@
    $SeedPy | & $VenvPy -
    $SeedCode = $LASTEXITCODE
    Remove-Item Env:PARAKEET_SEED_TIER -ErrorAction SilentlyContinue
    Remove-Item Env:PARAKEET_SEED_UI_MODE -ErrorAction SilentlyContinue
    if ($SeedCode -ne 0) { exit $SeedCode }
}

# 6. Optional Start Menu and Desktop shortcuts
if ($Shortcut -or $DesktopShortcut) {
    $Wsh = New-Object -ComObject WScript.Shell
    $IcoCand = Join-Path $Root "rhythm-asr.ico"
    if (-not (Test-Path -LiteralPath $IcoCand)) {
        $IcoCand = Join-Path $Root "installer\WebSetup\rhythm-asr.ico"
    }
    $ShortcutDirs = @()
    if ($Shortcut) {
        $ShortcutDirs += (Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs")
    }
    if ($DesktopShortcut) {
        $ShortcutDirs += ([Environment]::GetFolderPath("Desktop"))
    }
    foreach ($Dir in $ShortcutDirs) {
        if (-not (Test-Path -LiteralPath $Dir)) { continue }
        $LnkPath = Join-Path $Dir "Rhythm-ASR.lnk"
        $Sc = $Wsh.CreateShortcut($LnkPath)
        $Sc.TargetPath = $VenvPyw
        $Sc.Arguments = "`"$(Join-Path $Root 'overlay_app.py')`" --settings"
        $Sc.WorkingDirectory = $Root
        $Sc.Description = "Rhythm-ASR Local Live Captions"
        if (Test-Path -LiteralPath $IcoCand) {
            $Sc.IconLocation = $IcoCand
        }
        $Sc.Save()
        Write-Host "[ok] Created shortcut: $LnkPath" -ForegroundColor Green
    }
}

Write-Host "`n=== Setup Complete ===" -ForegroundColor Cyan
Write-Host "Launch now with: .\launch.bat" -ForegroundColor Green
