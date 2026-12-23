# Rhythm-ASR Agent Instructions

## 1. Source of Truth & Scope
- **Task & Roadmap Source of Truth:** GitHub Issues on `Brandonr91/Rhythm-ASR` (native Issue Types, Sub-Issues, `blocked-by` dependencies, Milestones, and Projects v2). Never touch Linear (`RHY`) for Rhythm-ASR work.
- **Canonical Governance Spine (Active Write Layer):** `docs/spine/LEDGER.md`, `docs/spine/INV-CORE.md`, and `docs/spine/CONTRACTS.md`, integrity-locked by `docs/spine/manifest.json` (SHA-256 verified).
- **Derived Memory (Optional, Non-Blocking):** If `laptop_hindsight` is available, read/retain concise 1-to-3 line Windows/WASAPI/ORT/CUDA gotchas strictly in `bank_id: "rhythm-asr-memory"` (isolated from `torahcloud-memory`). Never duplicate spine docs into memory.

## 2. Turn-1 Mandatory Read-Only Boot (STOP Before Editing)
1. Read `docs/spine/LEDGER.md` first (current baseline SHA, metering ceilings, active versions, Gate A/B/C rules).
2. Read `docs/spine/INV-CORE.md` `[GLOBAL]` plus ONLY the scope tag(s) matching your issue (`[AUDIO-ASR]`, `[SPEAKER-ID]`, `[VOCAB-TEXT]`, `[UI-PARITY]`, `[RELEASE]`). Load `docs/spine/CONTRACTS.md` when touching shared schemas, config, models, or v2 Web/PWA protocols.
3. Inspect open GitHub issues (`gh issue list -R Brandonr91/Rhythm-ASR --search "is:open -is:blocked"`) and comments on the target issue (`gh issue view <N> --comments`).
4. Check local `git status --short`, active `overlay_app.py` processes, and emit a compact 4-column **Module Triage Table** (`Doc/Contract ID | Version | ENGAGE/SKIP | Reason`), then **STOP for explicit user approval** before editing.

## 3. Hard Execution & Shell Rules
- **Windows PowerShell 5.1 Safe:** Run commands sequentially without `&&` or POSIX flags; prepend `D:\dev-tools\Git\cmd;C:\Program Files\GitHub CLI;` to `$env:PATH`; set `$env:GIT_TERMINAL_PROMPT="0"` and `$env:GCM_INTERACTIVE="never"`; check `$LASTEXITCODE`.
- **Encoding & Prose Hygiene:** UTF-8 without BOM, LF line endings (write JSON/JSONL via Python `encoding="utf-8"`), and zero em dashes (`U+2014`) anywhere in code, docs, or comments.
- **Backup-Before-Write & Privacy:** Back up target files to gitignored `backups/` before destructive or config edits and print rollback commands. Never commit `config.json`, `voiceprints.json`, `transcripts/`, `telemetry/`, `models/`, `*.log`, or `.env*`.
- **Separation of Duties (`SELF_VERIFY = []`):** Never self-verify builder edits; run an independent read-only auditor against diffs and `INV-CORE.md` before Gate C.

## 4. Verification & Closeout Commands
```powershell
# Fast deterministic CI gates (Stages 1-6, < 10 s, zero GPU)
.\.venv\Scripts\python.exe scripts\run_quiet.py .\.venv\Scripts\python.exe scripts\verify_release.py

# Include local NVIDIA CUDA smoke check (Stage 7)
.\.venv\Scripts\python.exe scripts\verify_release.py --gpu

# Refresh docs/spine/manifest.json after any spine/schema edit
.\.venv\Scripts\python.exe scripts\sync_spine_manifest.py --write

# Capture exact Gate C baseline line for LEDGER.md
.\.venv\Scripts\python.exe scripts\print_ledger_snapshot.py
```

At Gate C closeout (after explicit push/merge approval): update `docs/audit-stamps.jsonl` and `docs/release-ledger.jsonl` when applicable, update `docs/spine/LEDGER.md` + `docs/spine/manifest.json`, and post a structured `### Closeout Provenance` comment on the closed GitHub Issue.
