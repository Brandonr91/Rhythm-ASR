#!/usr/bin/env python3
"""Deterministic builder for Rhythm-ASR-WebSetup.exe, Rhythm-ASR-App-<ver>.zip, and SHA256SUMS.txt.

Enforces docs/spine/LEDGER.md & INV-CORE.md [RELEASE] contracts:
  - Compiles installer/WebSetup/Program.cs deterministically via Windows built-in .NET Framework 4.8
    csc.exe (zero external dependencies, per-user asInvoker zero-UAC manifest, PerMonitorV2 DPI).
  - Enforces hard <= 5,000,000-byte (5 MB) binary size ceiling on Rhythm-ASR-WebSetup.exe.
  - Packages a reproducible, fixed-timestamp Rhythm-ASR-App-<ver>.zip of tracked runtime files
    (never bundling private config.json, voiceprints.json, bridge_token.secret, models/, or .venv/).
  - Writes UTF-8 LF SHA256SUMS.txt covering all emitted release assets.
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import zipfile

REPO_ROOT = Path(__file__).resolve().parent.parent
WEB_SETUP_DIR = REPO_ROOT / "installer" / "WebSetup"
MAX_WEB_SETUP_BYTES = 5_000_000
FIXED_ZIP_DT = (2026, 1, 1, 0, 0, 0)
VERSION_RE = re.compile(r"^v?[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.]+)?$")

FORBIDDEN_BUNDLE_PREFIXES = (
    ".git/",
    ".github/",
    ".venv/",
    "venv/",
    "models/",
    "transcripts/",
    "telemetry/",
    "backups/",
    "dist/",
    "web/node_modules/",
    "web/.wrangler/",
    "bench_results/",
)
FORBIDDEN_BUNDLE_EXACT = frozenset(
    {
        "config.json",
        "voiceprints.json",
        "bridge_token.secret",
        ".env",
        "rhythm-asr.log",
        "parakeet-asr.log",
    }
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_framework_ref_dir() -> Path:
    if os.name != "nt":
        raise RuntimeError("Rhythm-ASR-WebSetup.exe compilation requires Windows (.NET Framework 4.8).")
    win_dir = Path(os.environ.get("WINDIR", r"C:\Windows"))
    for sub in ("Framework64", "Framework"):
        cand = win_dir / "Microsoft.NET" / sub / "v4.0.30319"
        if (cand / "mscorlib.dll").is_file() and (cand / "csc.exe").is_file():
            return cand
    raise FileNotFoundError("Could not locate .NET Framework v4.0.30319 under C:\\Windows\\Microsoft.NET")


def find_roslyn_csc_dll() -> Path | None:
    prog_files = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
    sdk_root = prog_files / "dotnet" / "sdk"
    if not sdk_root.is_dir():
        return None
    candidates = sorted(sdk_root.glob("*/Roslyn/bincore/csc.dll"))
    return candidates[-1] if candidates else None


def compile_web_setup_exe(out_dir: Path, *, force_legacy_csc: bool = False) -> Path:
    fx_dir = find_framework_ref_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    exe_path = out_dir / "Rhythm-ASR-WebSetup.exe"
    cs_path = WEB_SETUP_DIR / "Program.cs"
    manifest_path = WEB_SETUP_DIR / "app.manifest"
    ico_path = WEB_SETUP_DIR / "rhythm-asr.ico"

    for req in (cs_path, manifest_path, ico_path):
        if not req.is_file():
            raise FileNotFoundError(f"Missing installer source asset: {req}")

    refs = [
        "mscorlib.dll",
        "System.dll",
        "System.Core.dll",
        "System.Drawing.dll",
        "System.Net.Http.dll",
        "System.IO.Compression.dll",
        "System.IO.Compression.FileSystem.dll",
        "System.Web.Extensions.dll",
        "System.Windows.Forms.dll",
    ]
    roslyn_dll = None if force_legacy_csc else find_roslyn_csc_dll()
    dotnet_exe = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "dotnet" / "dotnet.exe"

    if roslyn_dll is not None and dotnet_exe.is_file():
        cmd = [
            str(dotnet_exe),
            "exec",
            str(roslyn_dll),
            "-nologo",
            "-target:winexe",
            "-platform:x64",
            "-optimize+",
            "-deterministic",
            "-langversion:5",
            "-warnaserror+",
            "-nostdlib+",
            f"-win32manifest:{manifest_path}",
            f"-win32icon:{ico_path}",
            *[f"-r:{fx_dir / r}" for r in refs],
            f"-out:{exe_path}",
            str(cs_path),
        ]
    else:
        cmd = [
            str(fx_dir / "csc.exe"),
            "/nologo",
            "/target:winexe",
            "/platform:x64",
            "/optimize+",
            "/warnaserror+",
            f"/win32manifest:{manifest_path}",
            f"/win32icon:{ico_path}",
            *[f"/r:{fx_dir / r}" for r in refs if r != "mscorlib.dll"],
            f"/out:{exe_path}",
            str(cs_path),
        ]
    res = subprocess.run(cmd, cwd=WEB_SETUP_DIR, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"C# compiler failed (exit {res.returncode}):\n{res.stdout}\n{res.stderr}")

    size_b = exe_path.stat().st_size
    if size_b <= 0 or size_b > MAX_WEB_SETUP_BYTES:
        raise ValueError(
            f"Rhythm-ASR-WebSetup.exe size {size_b:,} B violates 1..{MAX_WEB_SETUP_BYTES:,} B ceiling"
        )
    return exe_path


def collect_app_bundle_files() -> list[str]:
    out = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=REPO_ROOT,
        text=True,
    )
    candidates = sorted({ln.strip().replace("\\", "/") for ln in out.splitlines() if ln.strip()})
    selected: list[str] = []
    for rel in candidates:
        if rel in FORBIDDEN_BUNDLE_EXACT or Path(rel).name.endswith((".secret", ".key", ".pem")):
            raise ValueError(f"Forbidden secret/private file present in workspace: {rel}")
        if any(rel.startswith(pfx) for pfx in FORBIDDEN_BUNDLE_PREFIXES):
            continue
        # Omit web TypeScript source & lockfile when pre-built web/dist/ is bundled
        if rel.startswith("web/") and not rel.startswith("web/dist/"):
            continue
        if (REPO_ROOT / rel).is_file():
            selected.append(rel)
    for required in (
        "overlay_app.py",
        "setup.ps1",
        "installer/WebSetup/rhythm-asr.ico",
        "web/dist/index.html",
        "web/dist/obs.html",
        "web/dist/install.ps1",
    ):
        if required not in selected:
            raise RuntimeError(f"App bundle missing required runtime entrypoint: {required}")
    return selected


def build_app_bundle_zip(out_dir: Path, version_tag: str) -> Path:
    if not VERSION_RE.match(version_tag):
        raise ValueError(f"Invalid version tag {version_tag!r}")
    norm_tag = version_tag if version_tag.startswith("v") else f"v{version_tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / f"Rhythm-ASR-App-{norm_tag}.zip"

    files = collect_app_bundle_files()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for rel in files:
            data = (REPO_ROOT / rel).read_bytes()
            zi = zipfile.ZipInfo(filename=rel, date_time=FIXED_ZIP_DT)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            zf.writestr(zi, data)
    return zip_path


def write_sha256_sums(out_dir: Path, artifacts: list[Path]) -> Path:
    sums_path = out_dir / "SHA256SUMS.txt"
    lines = [f"{sha256_file(p)}  {p.name}" for p in artifacts]
    sums_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return sums_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Rhythm-ASR WebSetup installer and deterministic app zip.")
    parser.add_argument("--version", default="v2.0.0", help="Release version tag (e.g. v2.0.0).")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "dist" / "release",
        help="Output directory for release artifacts.",
    )
    parser.add_argument(
        "--zip-only",
        action="store_true",
        help="Build only the cross-platform Rhythm-ASR-App-<ver>.zip + SHA256SUMS.txt (for Linux CI tests).",
    )
    args = parser.parse_args(argv)

    out_dir = args.out_dir.resolve()
    artifacts: list[Path] = []
    if not args.zip_only:
        exe = compile_web_setup_exe(out_dir)
        artifacts.append(exe)
        print(f"[ok] Compiled {exe.name} ({exe.stat().st_size:,} bytes, SHA-256={sha256_file(exe)})")

    app_zip = build_app_bundle_zip(out_dir, args.version)
    artifacts.append(app_zip)
    print(f"[ok] Packaged {app_zip.name} ({app_zip.stat().st_size:,} bytes, SHA-256={sha256_file(app_zip)})")

    sums = write_sha256_sums(out_dir, artifacts)
    print(f"[ok] Wrote {sums.name} ({len(artifacts)} artifact(s))")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
