<#
.SYNOPSIS
  SHA-256 verified Windows 10/11 web bootstrapper launcher for Rhythm-ASR (PowerShell 5.1+ compatible).
.DESCRIPTION
  Downloads Rhythm-ASR-WebSetup.exe and SHA256SUMS.txt from the latest official GitHub Release
  using strict HTTPS host pinning across every redirect hop, cross-checks GitHub API asset digests
  against SHA256SUMS.txt, verifies the cryptographic SHA-256 digest fail-closed before executing
  a single instruction, and launches the per-user Rhythm-ASR Web Setup wizard (zero admin UAC).
.EXAMPLE
  irm https://asr.eudaemon.cloud/install.ps1 | iex
#>

$ErrorActionPreference = "Stop"

if ($env:OS -ne "Windows_NT") {
    Write-Error "Rhythm-ASR requires Windows 10 or Windows 11 x64 (native WASAPI loopback audio)."
    exit 1
}

try {
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12 -bor 12288
} catch {
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
}

$TrustedHosts = @(
    "api.github.com",
    "github.com",
    "objects.githubusercontent.com",
    "release-assets.githubusercontent.com",
    "codeload.github.com"
)

function Assert-TrustedHttpsUri {
    param([Uri]$TargetUri)
    if (($null -eq $TargetUri) -or (-not $TargetUri.IsAbsoluteUri) -or ($TargetUri.Scheme -ne "https")) {
        throw "Blocked non-HTTPS URI: $TargetUri"
    }
    $HostLower = $TargetUri.Host.ToLowerInvariant()
    if ($TrustedHosts -notcontains $HostLower) {
        throw "Blocked untrusted download host: $HostLower"
    }
}

function Invoke-PinnedHttpsRequest {
    param(
        [string]$Url,
        [string]$OutFile = "",
        [string]$AcceptHeader = "*/*"
    )
    $CurrentUri = [Uri]$Url
    for ($Hop = 0; $Hop -le 5; $Hop++) {
        Assert-TrustedHttpsUri -TargetUri $CurrentUri
        $Req = [System.Net.HttpWebRequest]::Create($CurrentUri)
        $Req.Method = "GET"
        $Req.AllowAutoRedirect = $false
        $Req.UserAgent = "Rhythm-ASR-InstallPs1/2.0"
        $Req.Accept = $AcceptHeader
        $Req.Timeout = 120000
        $Req.ReadWriteTimeout = 120000

        $Resp = $null
        try {
            $Resp = [System.Net.HttpWebResponse]$Req.GetResponse()
        } catch [System.Net.WebException] {
            if ($null -ne $_.Exception.Response) {
                $Resp = [System.Net.HttpWebResponse]$_.Exception.Response
            } else {
                throw
            }
        }

        try {
            $Code = [int]$Resp.StatusCode
            if ($Code -in @(301, 302, 303, 307, 308)) {
                $Loc = $Resp.Headers["Location"]
                if (-not $Loc) {
                    throw "Redirect response ($Code) missing Location header."
                }
                $NextUri = $null
                if ([Uri]::TryCreate($Loc, [UriKind]::Absolute, [ref]$NextUri)) {
                    $CurrentUri = $NextUri
                } else {
                    $CurrentUri = New-Object System.Uri($CurrentUri, $Loc)
                }
                Assert-TrustedHttpsUri -TargetUri $CurrentUri
                continue
            }
            if (($Code -lt 200) -or ($Code -ge 300)) {
                throw "HTTP request failed with status $Code for $CurrentUri"
            }

            $Stream = $Resp.GetResponseStream()
            try {
                if ($OutFile) {
                    $Fs = New-Object System.IO.FileStream($OutFile, [System.IO.FileMode]::Create, [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
                    try {
                        $Stream.CopyTo($Fs)
                    } finally {
                        $Fs.Dispose()
                    }
                    return ""
                } else {
                    $Reader = New-Object System.IO.StreamReader($Stream, [System.Text.Encoding]::UTF8)
                    try {
                        return $Reader.ReadToEnd()
                    } finally {
                        $Reader.Dispose()
                    }
                }
            } finally {
                if ($null -ne $Stream) { $Stream.Dispose() }
            }
        } finally {
            if ($null -ne $Resp) { $Resp.Close() }
        }
    }
    throw "Too many HTTP redirects (> 5) while fetching $Url"
}

$ApiUrl = "https://api.github.com/repos/Brandonr91/Rhythm-ASR/releases/latest"

Write-Host "=== Rhythm-ASR Live Installer ===" -ForegroundColor Cyan
Write-Host "[step] Fetching latest release metadata from GitHub ..."
$ReleaseJson = Invoke-PinnedHttpsRequest -Url $ApiUrl -AcceptHeader "application/vnd.github+json"
$Release = $ReleaseJson | ConvertFrom-Json

$ExeAsset = $null
$SumsAsset = $null
foreach ($Asset in $Release.assets) {
    if ($Asset.name -eq "Rhythm-ASR-WebSetup.exe") {
        $ExeAsset = $Asset
    } elseif ($Asset.name -eq "SHA256SUMS.txt") {
        $SumsAsset = $Asset
    }
}

if (($null -eq $ExeAsset) -or ($null -eq $SumsAsset)) {
    Write-Error "Latest release does not contain Rhythm-ASR-WebSetup.exe and SHA256SUMS.txt."
    exit 1
}

$WorkDir = Join-Path ([IO.Path]::GetTempPath()) ("rhythm-asr-bootstrap-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $WorkDir -Force | Out-Null

try {
    $SumsPath = Join-Path $WorkDir "SHA256SUMS.txt"
    $ExePartial = Join-Path $WorkDir "Rhythm-ASR-WebSetup.exe.partial"
    $ExePath = Join-Path $WorkDir "Rhythm-ASR-WebSetup.exe"

    [void](Invoke-PinnedHttpsRequest -Url ([string]$SumsAsset.browser_download_url) -OutFile $SumsPath)
    $ExpectedSha = ""
    foreach ($Line in (Get-Content -LiteralPath $SumsPath -Encoding UTF8)) {
        if ($Line -match "^([0-9a-fA-F]{64})\s+\*?Rhythm-ASR-WebSetup\.exe$") {
            $ExpectedSha = $Matches[1].ToLowerInvariant()
            break
        }
    }
    if (-not $ExpectedSha) {
        Write-Error "SHA256SUMS.txt is missing an entry for Rhythm-ASR-WebSetup.exe."
        exit 1
    }

    if ($ExeAsset.PSObject.Properties.Name -contains "digest") {
        $ApiDigest = [string]$ExeAsset.digest
        if ($ApiDigest -match "^sha256:([0-9a-fA-F]{64})$") {
            $ApiSha = $Matches[1].ToLowerInvariant()
            if ($ApiSha -ne $ExpectedSha) {
                Write-Error "Release digest mismatch between GitHub API ($ApiSha) and SHA256SUMS.txt ($ExpectedSha)."
                exit 1
            }
        }
    }

    Write-Host "[step] Downloading Rhythm-ASR-WebSetup.exe ..."
    [void](Invoke-PinnedHttpsRequest -Url ([string]$ExeAsset.browser_download_url) -OutFile $ExePartial)

    $ActualSha = (Get-FileHash -LiteralPath $ExePartial -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($ActualSha -ne $ExpectedSha) {
        Remove-Item -LiteralPath $ExePartial -Force -ErrorAction SilentlyContinue
        Write-Error "SHA-256 verification failed for Rhythm-ASR-WebSetup.exe (expected $ExpectedSha, got $ActualSha)."
        exit 1
    }
    Move-Item -LiteralPath $ExePartial -Destination $ExePath -Force

    Write-Host "[ok] Verified SHA-256 ($ActualSha). Launching Rhythm-ASR Setup ..." -ForegroundColor Green
    $Proc = Start-Process -FilePath $ExePath -PassThru -Wait
    if ($Proc.ExitCode -ne 0) {
        exit $Proc.ExitCode
    }
} finally {
    Remove-Item -LiteralPath $WorkDir -Recurse -Force -ErrorAction SilentlyContinue
}
