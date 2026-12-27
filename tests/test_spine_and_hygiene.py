"""Stages 1, 2, 5, and 6: spine manifest, syntax/PS 5.1/hygiene, audit stamps, privacy & deps."""

from __future__ import annotations

import ast
import os
import py_compile
import re
import shutil
import subprocess
import sys
from pathlib import Path

from tests._helpers import REPO_ROOT, git_ls_files


def test_stage_1_spine_manifest() -> None:
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "sync_spine_manifest.py"), "--verify-only"],
        cwd=REPO_ROOT,
        check=True,
    )


def test_stage_2_syntax_ps51_hygiene() -> None:
    py_files = sorted(
        list(REPO_ROOT.glob("*.py"))
        + list((REPO_ROOT / "src").rglob("*.py"))
        + list((REPO_ROOT / "scripts").glob("*.py"))
        + list((REPO_ROOT / "tests").rglob("*.py"))
    )
    assert py_files, "No Python files found"
    for p in py_files:
        raw = p.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"UTF-8 BOM in {p.relative_to(REPO_ROOT)}"
        assert b"\r\n" not in raw, f"CRLF line ending in {p.relative_to(REPO_ROOT)}"
        text = raw.decode("utf-8")
        assert "\u2014" not in text, f"Em dash (U+2014) in {p.relative_to(REPO_ROOT)}"
        ast.parse(text, filename=str(p))
        py_compile.compile(str(p), doraise=True)

    # Check Markdown, JSON, JSONL, YAML, PS1, BAT, TXT governance/config files
    extra_globs = [
        "AGENTS.md", "AGENT_INSTALL.md", "README.md", "OPTIMIZATION_LOG.md", "LICENSE",
        ".gitignore", ".gitattributes", "config.example.json", "pyproject.toml", "requirements.txt", "requirements-cpu.txt", "requirements-dev.txt",
        "setup.ps1", "launch.bat",
        "docs/spine/*.md", "docs/spine/*.json", "docs/schemas/*.json",
        "docs/*.jsonl", ".github/*.md", ".github/ISSUE_TEMPLATE/*.yml", ".github/workflows/*.yml",
        "vocab_packs/*.vocab",
        "installer/WebSetup/*.cs", "installer/WebSetup/*.csproj", "installer/WebSetup/*.manifest",
        "web/package.json", "web/tsconfig.json", "web/vite.config.ts", "web/wrangler.jsonc",
        "web/*.html", "web/public/manifest.webmanifest", "web/public/sw.js", "web/public/icon.svg", "web/public/install.ps1",
        "web/src/*.ts", "web/src/*.tsx", "web/src/*.css",
        "web/src/lib/*.ts", "web/src/lib/*.tsx", "web/src/components/*.tsx",
    ]
    checked_extra = 0
    for pattern in extra_globs:
        for p in sorted(REPO_ROOT.glob(pattern)):
            if not p.is_file():
                continue
            raw = p.read_bytes()
            rel = p.relative_to(REPO_ROOT)
            assert not raw.startswith(b"\xef\xbb\xbf"), f"UTF-8 BOM in {rel}"
            assert b"\r\n" not in raw, f"CRLF line ending in {rel}"
            text = raw.decode("utf-8")
            assert "\u2014" not in text, f"Em dash (U+2014) in {rel}"
            checked_extra += 1

    # Hardware-agnostic & personal-path scrub on live UI / config / setup / installer / PWA files
    scrub_paths = [
        REPO_ROOT / rel
        for rel in (
            "overlay_app.py",
            "settings_window.py",
            "gui_config.py",
            "web_bridge.py",
            "replay_clip.py",
            "pass3_refiner.py",
            "setup.ps1",
            "launch.bat",
            "config.example.json",
            "installer/WebSetup/Program.cs",
            "scripts/build_installer.py",
            "web/public/install.ps1",
        )
    ]
    for src_py in sorted((REPO_ROOT / "src").rglob("*.py")):
        if src_py.is_file():
            scrub_paths.append(src_py)
    for web_glob in ("web/src/**/*.ts", "web/src/**/*.tsx", "web/src/**/*.css", "web/dist/**/*"):
        for wp in sorted(REPO_ROOT.glob(web_glob)):
            if wp.is_file():
                scrub_paths.append(wp)
    for sp in scrub_paths:
        rel = sp.relative_to(REPO_ROOT)
        txt = sp.read_text(encoding="utf-8")
        assert "5080" not in txt, f"Hardcoded '5080' found in {rel}"
        assert not re.search(r"[A-Za-z]:\\Users\\(?!<)[A-Za-z0-9._-]+", txt, re.IGNORECASE), f"Hardcoded personal user path in {rel}"

    # Enforce 40-char commit SHA pinning on every GitHub Action in .github/workflows/*.yml (INV-CORE [RELEASE])
    uses_re = re.compile(r"^\s*(?:-\s*)?uses:\s*([^\s#]+)")
    pinned_re = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*@[0-9a-f]{40}$")
    for wf in sorted((REPO_ROOT / ".github" / "workflows").glob("*.yml")):
        for lineno, ln in enumerate(wf.read_text(encoding="utf-8").splitlines(), 1):
            m = uses_re.match(ln)
            if m:
                ref_val = m.group(1).strip().strip("'\"")
                assert pinned_re.match(ref_val), f"Unpinned GitHub Action in {wf.name}:{lineno} -> {ref_val}"

    # Windows PowerShell 5.1 AST syntax check on setup.ps1 & web/public/install.ps1 (when powershell.exe exists)
    ps_exe = shutil.which("powershell.exe") if os.name == "nt" else None
    ps_status = "skipped (non-Windows)"
    if ps_exe:
        for ps_file in (REPO_ROOT / "setup.ps1", REPO_ROOT / "web" / "public" / "install.ps1"):
            ps_path = str(ps_file).replace("'", "''")
            ps_cmd = (
                "$t=$null; $e=$null; "
                f"[void][System.Management.Automation.Language.Parser]::ParseFile('{ps_path}', [ref]$t, [ref]$e); "
                "if ($e.Count -gt 0) { $e | ForEach-Object { Write-Error $_.ToString() }; exit 1 }"
            )
            subprocess.run([ps_exe, "-NoProfile", "-Command", ps_cmd], check=True)
        ps_status = "PS 5.1 AST 0 errors (setup.ps1 + install.ps1)"

    print(f"[ok] Checked {len(py_files)} .py files + {checked_extra} docs/configs ({ps_status})")


def test_stage_5_audit_stamps() -> None:
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "verify_audit_stamps.py")],
        cwd=REPO_ROOT,
        check=True,
    )


def test_stage_6_privacy_and_deps() -> None:
    tracked = set(git_ls_files())
    forbidden_tracked = [
        "config.json", "voiceprints.json", "bridge_token.secret", "rhythm-asr.log", "parakeet-asr.log", ".env",
    ]
    for f in forbidden_tracked:
        assert f not in tracked, f"Private runtime file is tracked in Git: {f}"
    for t in tracked:
        assert not t.startswith(("models/", "transcripts/", "telemetry/", "backups/", "dist/", ".venv/", "web/node_modules/", "web/.wrangler/")), f"Ignored dir tracked: {t}"

    # Verify .gitignore rules work via git check-ignore (anchoring /dist/ at root while keeping web/dist/ tracked)
    for ignored in ("config.json", "voiceprints.json", "bridge_token.secret", "rhythm-asr.log", "models/test.onnx", ".env", "dist/Rhythm-ASR-WebSetup.exe", "web/node_modules/x.js", "web/.wrangler/state"):
        res = subprocess.run(["git", "check-ignore", "-q", ignored], cwd=REPO_ROOT, check=False)
        assert res.returncode == 0, f"Expected .gitignore to ignore {ignored}"
    for not_ignored in ("config.example.json", "web/dist/index.html", "web/dist/obs.html"):
        res_ex = subprocess.run(["git", "check-ignore", "-q", not_ignored], cwd=REPO_ROOT, check=False)
        assert res_ex.returncode == 1, f"{not_ignored} must NOT be ignored by .gitignore"

    # Verify requirements.txt <-> requirements-cpu.txt exact non-CUDA package parity
    def _parse_reqs(path: Path) -> set[str]:
        pkgs = set()
        for ln in path.read_text(encoding="utf-8").splitlines():
            s = ln.strip()
            if not s or s.startswith("#"):
                continue
            pkgs.add(s)
        return pkgs

    gpu_reqs = _parse_reqs(REPO_ROOT / "requirements.txt")
    cpu_reqs = _parse_reqs(REPO_ROOT / "requirements-cpu.txt")
    dev_reqs = _parse_reqs(REPO_ROOT / "requirements-dev.txt")
    gpu_non_cuda = {p for p in gpu_reqs if not p.startswith(("onnxruntime-gpu", "nvidia-"))}
    cpu_non_ort = {p for p in cpu_reqs if not p.startswith("onnxruntime==")}
    assert gpu_non_cuda == cpu_non_ort, f"requirements.txt vs requirements-cpu.txt drift: {gpu_non_cuda ^ cpu_non_ort}"
    assert any(p.startswith("onnxruntime==") for p in cpu_reqs), "requirements-cpu.txt missing onnxruntime"
    assert any(p.startswith("pytest==") for p in dev_reqs), "requirements-dev.txt missing pinned pytest"
    unpinned = sorted(p for p in (gpu_reqs | cpu_reqs | dev_reqs) if "==" not in p)
    assert not unpinned, f"Unpinned packages in requirements*.txt: {unpinned}"

    # Verify .github/workflows/ci.yml includes pytest + Web PWA typecheck + build gates
    ci_txt = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "pytest" in ci_txt, ".github/workflows/ci.yml must run pytest"
    assert "npm run typecheck" in ci_txt and "npm run build" in ci_txt, (
        ".github/workflows/ci.yml must run web npm run typecheck and npm run build"
    )

    # Verify public docs & scripts contain zero personal/internal machine strings
    banned_personal = (
        "torahcloud" + "-memory",
        "laptop" + "_hindsight",
        "Office-" + "2707",
        "D:\\" + "dev-tools",
        "D:\\" + "dev-cache",
    )
    personal_hits: list[str] = []
    for rel in tracked:
        if rel in ("docs/audit-stamps.jsonl", "docs/release-ledger.jsonl"):
            continue
        p = REPO_ROOT / rel
        if p.suffix.lower() not in (".md", ".py", ".ps1", ".yml", ".yaml", ".txt", ".json"):
            continue
        if not p.is_file():
            continue
        body = p.read_text(encoding="utf-8", errors="ignore")
        for needle in banned_personal:
            if needle in body:
                personal_hits.append(f"{rel}: {needle}")
    assert not personal_hits, f"Personal/internal strings leaked in public repo files: {personal_hits[:8]}"

    print(f"[ok] Privacy, Git index ({len(tracked)} tracked files), pinned requirements, Web CI, and public-doc hygiene verified")
