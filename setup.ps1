<#
.SYNOPSIS
  One-command Windows 10/11 setup for Parakeet ASR Pro (PowerShell 5.1+ compatible).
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
    [switch]$Shortcut
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $Root
$ExplicitTier = $Tier

Write-Host "=== Parakeet ASR Pro Setup ===" -ForegroundColor Cyan

# 1. Detect Python 3.11 - 3.13
$PyCmd = $null
foreach ($cand in @(
    @{ Exe = "py"; Args = @("-3.13") },
    @{ Exe = "py"; Args = @("-3.12") },
    @{ Exe = "py"; Args = @("-3.11") },
    @{ Exe = "python"; Args = @() }
)) {
    try {
        $ver = & $cand.Exe @($cand.Args + @("-c", "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")) 2>$null
        if ($LASTEXITCODE -eq 0 -and $ver -match "^3\.(11|12|13)$") {
            $PyCmd = $cand
            Write-Host "[ok] Found Python $ver ($($cand.Exe) $($cand.Args -join ' '))" -ForegroundColor Green
            break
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

# 5b. Seed initial config.json if user explicitly requested a non-auto tier on a fresh install
$CfgPath = Join-Path $Root "config.json"
if ((-not (Test-Path -LiteralPath $CfgPath)) -and ($ExplicitTier -in @("best", "fast", "balanced", "eco", "cpu"))) {
    Write-Host "[step] Creating initial config.json for tier '$Tier' ..."
    $env:PARAKEET_SEED_TIER = $Tier
    $SeedPy = @'
import os
import gui_config

tier = os.environ["PARAKEET_SEED_TIER"]
preset_map = {
    "best": "Best \u00b7 Cohere 2B (Multi)",
    "fast": "Fast \u00b7 Cohere Nano (Multi)",
    "balanced": "Balanced \u00b7 TDT v3 INT8 (Multi)",
    "eco": "Eco \u00b7 Low VRAM (EN)",
    "cpu": "Eco \u00b7 Low VRAM (EN)",
}
cfg = gui_config.OverlayConfig()
gui_config.apply_model_preset(cfg, preset_map[tier])
if tier == "cpu":
    cfg.provider = "cpu"
gui_config.save_config(cfg)
'@
    $SeedPy | & $VenvPy -
    $SeedCode = $LASTEXITCODE
    Remove-Item Env:PARAKEET_SEED_TIER -ErrorAction SilentlyContinue
    if ($SeedCode -ne 0) { exit $SeedCode }
}

# 6. Optional Start Menu shortcut
if ($Shortcut) {
    $Wsh = New-Object -ComObject WScript.Shell
    $StartDir = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs"
    $LnkPath = Join-Path $StartDir "Parakeet ASR Pro.lnk"
    $Sc = $Wsh.CreateShortcut($LnkPath)
    $Sc.TargetPath = $VenvPyw
    $Sc.Arguments = "`"$(Join-Path $Root 'overlay_app.py')`" --settings"
    $Sc.WorkingDirectory = $Root
    $Sc.Description = "Parakeet ASR Pro Local Live Captions"
    $Sc.Save()
    Write-Host "[ok] Created Start Menu shortcut: $LnkPath" -ForegroundColor Green
}

Write-Host "`n=== Setup Complete ===" -ForegroundColor Cyan
Write-Host "Launch now with: .\launch.bat" -ForegroundColor Green
