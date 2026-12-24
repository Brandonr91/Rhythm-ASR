# Rhythm-ASR Operating Invariants & Templates

**Canonical Stamp:** `doc_id=INV-CORE | version=v1.1 | updated=2026-12-24 | authority=git-main-canonical`

*Agents MUST load `[GLOBAL]` plus ONLY the scope tag(s) matching the active GitHub Issue (`[AUDIO-ASR]`, `[SPEAKER-ID]`, `[VOCAB-TEXT]`, `[UI-PARITY]`, `[RELEASE]`). Always read `docs/spine/LEDGER.md` first for live baselines, metering ceilings, and Gate A/B/C rules.*

---

## `[GLOBAL]` Core Engineering, Hygiene & Governance Laws

* **Platform & Dependency Discipline:** Windows 10/11 x64, Python `3.11` to `3.13` isolated inside `.venv/`, zero PyTorch runtime dependencies (`onnxruntime-gpu` CUDA 12 / cuDNN 9 on NVIDIA GPUs; `onnxruntime` CPU-only fallback on non-NVIDIA PCs). Keep `requirements.txt` and `requirements-cpu.txt` in exact package parity except for CUDA packages.
* **Windows PowerShell 5.1 Compatibility:** Every repo `.ps1` script and agent shell command must parse cleanly in Windows PowerShell 5.1 (`Parser::ParseFile` 0 errors): no `&&`, `||`, ternary `?:`, or `??`; use `-LiteralPath` on path checks; prepend `D:\dev-tools\Git\cmd;C:\Program Files\GitHub CLI;` and set `GIT_TERMINAL_PROMPT=0` / `GCM_INTERACTIVE=never`; check `$LASTEXITCODE` after native calls.
* **Encoding, Line Endings & Zero Em Dashes:** All source, script, schema, JSON, JSONL, and Markdown files MUST be UTF-8 without BOM, LF line endings (write JSON/JSONL via Python `encoding="utf-8"`), and contain zero `U+2014` em dashes.
* **Code-Over-Prose & Quiet Gates:** Enforce every mechanical check (manifest SHA-256, syntax, PS 5.1 AST, config schema parity, vocab collisions, privacy ignore checks, audit stamps) via deterministic exit codes in `scripts/verify_release.py`. Run verbose suites through `scripts/run_quiet.py` with a hard `max_retries = 2` circuit breaker.
* **Privacy & Hardware-Agnostic Branding:** Never commit `config.json`, `voiceprints.json`, `transcripts/`, `telemetry/`, `models/`, `*.log`, raw audio captures, or `.env*`. Never hardcode personal paths (`C:\Users\...`) or machine-specific GPU labels (`RTX 5080`) into live UI strings, configs, or setup scripts.
* **Separation of Duties (`SELF_VERIFY = []`):** Every code or governance edit requires an independent read-only verification pass before Gate C.
* **Derived Memory Isolation:** Optional `laptop_hindsight` retention uses strictly `bank_id: "rhythm-asr-memory"` (1 to 3 line verified gotchas only; never duplicate spine docs or touch `torahcloud-memory`).

---

## `[AUDIO-ASR]` Streaming Pass 1, Pass 2 Refiner & Memory Laws

* **Pass 1 Real-Time Budget:** Keep Pass 1 streaming step `p95 <= 40 ms` (well inside the 80 ms step budget) and preserve dynamic dummy warmup inside `ParakeetUnifiedEngine.load()` across all step/lookahead combinations (`1/2/3` chunks, `8/16` lookahead).
* **WASAPI Sleep & Idle Resilience:** Preserve `IdleSilenceGate` pre-roll (`0.35 s`) and `CaptureWorker` auto-reconnect (open `stream = p.open(...)` BEFORE emitting `"live"` so sleeping HDMI/DP monitors never flicker `live -> loading`).
* **Dynamic-Shape ORT Memory Hygiene (`cohere_refiner.py`):** Keep `enable_mem_pattern=False`, `enable_cpu_mem_arena=False`, and `"gpu:0"` arena shrinkage (`io_prefill` + periodic 8-call + post-long-utterance shrink) so multi-hour sessions never bloat RSS or VRAM.
* **Generation-Guarded Async Loads:** Both Pass 2 `TranscriptRefiner.prewarm_async()` and background `SpeakerDiarizer` loads MUST validate `_gen` / `_load_gen` to discard stale loads if the user unloads or switches presets mid-load.
* **Zero Win32 `ctypes` Leak Invariant:** Never define `ctypes.Structure` or `ctypes.POINTER(...)` inside hot event handlers (`HotkeyFilter.nativeEventFilter()` MUST keep `_WIN_MSG` and `_WIN_MSG_PTR` at module scope; verified `0` leaked pointer classes over 50k calls).
* **Clean Split-Boundary Slicing:** Preserve `PRE_ROLL_S = 0.22`, `MID_STREAM_TRIM_TAIL_S = 0.14` (with `>= 1.0 s` minimum utterance floor), and cross-speaker `k >= 2` overlap dedupe (`allow_single_word` guard).

---

## `[SPEAKER-ID]` Diarization, Voiceprints & Multi-Hour Scaling Laws

* **Fixed-Shape GPU Embedding Stability:** `ReDimNet2-B6` runs fixed `6.0 s` input on CUDA (`~18.5 to 21 ms` flat, `0 ms` drift) with SHA-256 verification on download (`download_pro_models.py`).
* **Anti-Fragmentation Guards:** Preserve Silero VAD v5 + pyannote-segmentation-3.0 overlap masking (`> 25%` skipped), `threshold - 0.05` new-speaker deadband, 2-hit phantom guard, and `MAX_EXEMPLARS = 8` farthest-first diversity pruning.
* **Multi-Hour LRU Stale-Guest Recycling:** Support `2..50` session speakers (16-color OLED-safe palette) with tiered unnamed-guest recycling (brief `1-2`-turn unnamed glitches idle `>= 900 s` evict first; established `3+`-turn unnamed guests retain `>= 3600 s`) using monotonic guest IDs; NEVER evict saved voiceprints, user-named speakers, or active speakers.
* **Offline Audit Safety:** `audit_voiceprints.py` stays read-only by default; all mutations require `--apply` and create a timestamped backup first.

---

## `[VOCAB-TEXT]` Custom Vocab, Formatting & Analyzer Laws

* **Single-Pass Prefix-Trie Matcher (`text_format.py`):** Keep `_trie_to_regex()` strictly iterative (explicit stack + single-child chain compression) with a `(re.error, RecursionError)` flat depth-1 longest-first fallback so pasted 2,000-char keys or 1,500-deep nested prefixes can NEVER raise `RecursionError`.
* **Capitalization & Collision Hygiene:** Preserve sentence-initial capitalization when replacing lowercase `dst` (`matched[0].isupper() and dst == dst.lower()`). Bundled vocab packs (`vocab_packs/*.vocab`) MUST have `0` duplicate keys, `0` lowercase identity rules (`src.lower() == dst == dst.lower()`), and `0` common English homophone collisions (`school`, `sure`, `spiel`, `benching`, `tish`, `tisch`, `barack`, `gomorrah`, `nissan`).
* **Analyzer Privacy & VRAM Law (`transcript_analyzer.py`):** All 10 analysis modules remain freely toggle-able (none locked). Local Ollama calls MUST send `"keep_alive": 0` on final request to release VRAM immediately. Custom OpenAI-compatible endpoints store ONLY an environment variable name (`summary_api_key_env`), never raw API keys.

---

## `[UI-PARITY]` Desktop Overlay, Settings & v2 Web/PWA Laws

* **Overlay Rendering Performance:** Preserve cached vector-outlined + shadow pixmaps, completed-turn `custom_vocab` caching (`_items_ver`), pixel-snapped roll-up (`SCROLL_MS = 160`, `SmoothPixmapTransform = False`), and DPI-safe minimum window widths (`_ensure_content_fits`).
* **Optional Local GUI Mandate (v2):** Users MUST always retain a first-class 100% local GUI option (`native_gui` or local-only `http://127.0.0.1:8765`), never forced onto an external hosted site.
* **v2 Cross-Surface Parity (`Native GUI` <-> `Local PWA` <-> `Hosted PWA` <-> `/obs`):**
  1. **Theme & A11y Parity:** Dark, `#000000` True OLED, and Light themes with WCAG 2.2 AA contrast (`>= 4.5:1`), `0px` horizontal overflow at `375px` mobile and desktop widths, and `0` console errors.
  2. **State & Sync Parity:** Config edits, speaker renames/merges, vocab imports, and live transcript lines stay synchronized over the single local WebSocket without losing `_pre_filter_follow_log` or overwriting disk edits.
  3. **Security & Loopback Parity:** `web_bridge.py` binds strictly to `127.0.0.1` by default, rejects wildcard CORS (`*`), strictly allowlists only configured origins, enforces per-install random bearer token auth, sets `Access-Control-Allow-Private-Network: true`, and proxies all Ollama requests locally (browser NEVER calls Ollama port `11434` directly).
  4. **Zero-Regression Overlay & Teardown:** Closing Rhythm-ASR cleanly shuts down the web bridge with `0` stray listening ports.

---

## `[RELEASE]` Verification, Supply Chain & Provenance Laws

* **Fail-Closed Gates:** Stages 1 to 6 of `scripts/verify_release.py` MUST pass on every PR and push (`ci.yml`); Stages 7 to 10 (CUDA smoke, live UI QA, soak telemetry check, independent read-only audit) MUST pass before tagging any release (`v*.*.*`).
* **Immutable Releases & Pinned CI:** Pin every GitHub Action to its full 40-character commit SHA with minimal `permissions`. Publish binary releases strictly via **Draft Release -> SignPath Foundation OSS signing -> SHA256SUMS + Sigstore Attestation -> Immutable Release**.
* **Append-Only Ledgers:** Record every formal audit in `docs/audit-stamps.jsonl` and every closed release milestone in `docs/release-ledger.jsonl`, then update `docs/spine/LEDGER.md` and `docs/spine/manifest.json`.

---

## Templates

### AI-Ready GitHub Issue Template (Body Skeleton)
```markdown
## Goal
<1-2 sentence observable outcome>

## Scope & Contracts
- **Scope Tags:** `[GLOBAL]` + `[AUDIO-ASR]` / `[SPEAKER-ID]` / `[VOCAB-TEXT]` / `[UI-PARITY]` / `[RELEASE]`
- **Target Files:** `<exact/paths>`
- **Blocked By:** `#<N>` (or `None`)

## Acceptance Criteria
- [ ] <Objective verifiable criterion 1>
- [ ] <Objective verifiable criterion 2>
- [ ] `scripts/verify_release.py` green + independent read-only audit `PASS`
```

### Mandatory Closeout Provenance Comment (Post on GitHub Issue on Close)
```markdown
### Closeout Provenance
- **Commit / PR:** `<short-sha>` on `main` (PR `#<N>` or direct approved push)
- **Files Changed:** `path/to/file1`, `path/to/file2`
- **Verification Gates:** `scripts/verify_release.py` (Stages 1-6 PASS; Stage 7 CUDA: PASS/N/A)
- **Independent Audit (`SELF_VERIFY = []`):** `PASS` (`<auditor model/role>`, 0 critical, 0 warnings)
- **Audit Stamp / Spine Updated:** `stampId` in `docs/audit-stamps.jsonl` | `LEDGER vX.Y` / `None`
- **Unverified Boundaries / Follow-Ups:** `None` (or explicit boundary / linked `#<N>`)
```
