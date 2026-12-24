# Rhythm-ASR Master Schema Ledger

**Canonical Stamp:** `doc_id=LEDGER | version=v1.10 | updated=2026-12-24 | authority=git-main-canonical`

**Canonical Source-of-Truth Policy (Git-Native Canonical Spine + GitHub Issues):**
`docs/spine/` on `main` (`LEDGER.md`, `INV-CORE.md`, `CONTRACTS.md`, integrity-locked by `docs/spine/manifest.json`) is the sole active write layer for enforceable engineering rules, baselines, performance ceilings, and interface contracts. GitHub Issues on `Brandonr91/Rhythm-ASR` is the sole task and roadmap tracker (native Issue Types, Sub-Issues, `blocked-by` dependencies, Milestones, and Projects v2; never use Linear `RHY` for Rhythm-ASR). Self-hosted Hindsight (`laptop_hindsight`, bank `rhythm-asr-memory`) serves strictly as optional, non-blocking derived memory for 1-to-3 line Windows/WASAPI/ORT/CUDA gotchas; on any conflict, Git `docs/spine/` and live repo code always win.

**Current Production Baseline (Sole Canonical Home - 1x Write):**
`main @ c10936f` | Release: `v2.0.0` (`#10` Bridge + `#11` Hosted/Local PWA + `#7` OBS `/obs` Browser Source + `#12` Live Web-Bootstrapper `Rhythm-ASR-WebSetup.exe` + Optional Local GUI Complete, `https://asr.eudaemon.cloud`) | Hardware Ref: Windows 11 + RTX 5080 16 GB (scales to CPU-only laptops & 8-24+ GB RTX) | Soak Verified: `60.2 min` (`9aeedce`, `0` drops, `0` errors, Pass 1 `p95 = 20.71 ms`, Pass 2 `p50 = 136.1 ms`, `ReDimNet2-B6` `21.1 ms` flat, steady RSS `1,650.9 -> 597.8 MB`) | Vocab Engine: `0.0030 ms/call` (`6` packs, `746` rules) | Web Bridge, PWA, OBS & Installer: `web_bridge.py` (`0` extra Python deps) + `web/dist/` (`347.0 KiB` raw / `105.7 KiB` gzip, `85/85` config parity) + `Rhythm-ASR-WebSetup.exe` (`59.0 KiB` deterministic `net48` zero-UAC GUI/CLI bootstrapper)

---

## 1. Active Spine & Schema Registry (Sole Canonical Revision Table)

*All agent boot prompts and audit stamps MUST resolve active versions from this table and `docs/spine/manifest.json`.*

| ID | Document / Schema | Path | Scope Tag | Version | Last Updated | Status |
|---|---|---|---|---|---|---|
| `LEDGER` | Master Schema Ledger | `docs/spine/LEDGER.md` | `[GLOBAL]` | `v1.10` | `2026-12-24` | Active |
| `INV-CORE` | Operating Invariants & Issue/Closeout Templates | `docs/spine/INV-CORE.md` | `[GLOBAL]` + Scoped | `v1.1` | `2026-12-24` | Active |
| `CONTRACTS` | Config, Voiceprint, Telemetry, Models & v2 API Contracts | `docs/spine/CONTRACTS.md` | `[GLOBAL]` + `[UI-PARITY]` | `v1.8` | `2026-12-24` | Active |
| `SCH-STAMP` | Append-Only Audit Stamp JSON Schema | `docs/schemas/audit-stamp.schema.json` | `[RELEASE]` | `v1.0` | `2026-12-23` | Active |
| `SCH-REL` | Append-Only Release Ledger JSON Schema | `docs/schemas/release-ledger.schema.json` | `[RELEASE]` | `v1.0` | `2026-12-23` | Active |
| `SCH-MODEL` | ONNX Model Manifest JSON Schema | `docs/schemas/model-manifest.schema.json` | `[AUDIO-ASR]` | `v1.0` | `2026-12-23` | Active |

### 1B. Subsystem Metering & Regression Ceiling Matrix

| Subsystem | Scope Tag | Automated Metering Gate | Hard Regression Ceiling |
|---|---|---|---|
| **Pass 1 Streaming ASR** | `[AUDIO-ASR]` | `verify_cuda.py`, `soak_telemetry_gate` | Step `p95 <= 40 ms` (80 ms budget), `clip_frames <= 10`, cold live `<= 5.0 s`, `RTF <= 0.35` |
| **Pass 2 Async Refiner** | `[AUDIO-ASR]` | `bench_config.py`, `soak_telemetry_gate` | `dropped == 0`, `errors == 0`, `avg_rtf <= 0.15`, dynamic-shape CUDA arena shrink active |
| **Speaker Diarization** | `[SPEAKER-ID]` | `bench_speaker_accuracy.py`, `audit_voiceprints.py` | `ReDimNet2-B6` `p95 <= 40 ms` (`0 ms` drift), X Spaces EER `<= 1.2%`, `<= 50` slots + tiered LRU recycling |
| **Memory & Win32 Stability** | `[AUDIO-ASR]`, `[UI-PARITY]` | `verify_release.py` Stage 4 + soak | `0` `ctypes` leaks over 50k `HotkeyFilter` calls, steady RSS drift `<= +150 MB/hr`, GC `<= +5,000/hr` |
| **Vocab & Text Pipeline** | `[VOCAB-TEXT]` | `verify_release.py` Stage 3 & 4 | `0` duplicates, `0` lowercase identities, `0` banned collisions in `vocab_packs/*.vocab`, `<= 0.05 ms/call` all packs combined, `0` `RecursionError` at 2k chars / 1.5k depth |
| **Config, Tiers & Setup** | `[GLOBAL]`, `[RELEASE]` | `verify_release.py` Stage 2, 3 & 6 | `1:1` `OverlayConfig` <-> `config.example.json`, 6/6 VRAM cases, 5/5 `--tier` graphs, `0` PS 5.1 AST errors |
| **v2 Web/PWA & Installer** | `[UI-PARITY]`, `[RELEASE]` | `ci.yml`, `pwa_parity_audit` | PWA static bundle `<= 500 KB`, strict origin CORS (zero `*`), bearer token auth, web-bootstrapper `<= 5 MB` |

---

## 2. GitHub Workspace & Planning Structure (`Brandonr91/Rhythm-ASR`)

* **Milestones (Release Targets):**
  * `v1.1 Core Polish`: `#1` (Live Log full-session search), `#2` (5-min inactivity auto-stop + 15s standby reminder), `#8` (Toggle-able community vocab packs).
  * `v2.0 Web/PWA & Live Installer`: `#3` (Parent Epic with native sub-issues `#10` Wave 0 `web_bridge.py`, `#11` Hosted/Local PWA + Local GUI toggle blocked-by `#10`, `#12` Chrome-style live web-bootstrapper + Immutable Releases blocked-by `#10`), and `#7` (OBS `/obs` Browser Source, `blocked-by: #10`).
  * `v2.1 Live Power Features`: `#4` (ShadowPlay 60s RAM replay + Quote Card), `#5` (`Catch Me Up` local LLM recap), `#6` (Keyword Watch & Mention Pings), `#9` (Live Dual-Language Subtitles).
* **Native Planning Primitives (`gh v2.104.0`):** Use native Issue Types (`Epic`, `Feature`, `Bug`, `Task`, `Audit`), Sub-Issues (`--parent`), Dependencies (`--blocked-by` / `--blocking`), and thin orthogonal labels (`p1-high`, `p2-medium`, `p3-low`, `needs-human-gate`, `deferred`, `regression`, `vocab-pack`).
* **1-Click Runnable Agent Queue:** `gh issue list -R Brandonr91/Rhythm-ASR --search "is:open -is:blocked -label:deferred"`.

---

## 3. Mandatory 3-Phase Session Boot & Closeout Protocol

**Approval Gates:**
* **Gate A (Contract & Scope Lock):** Turn-1 read-only inspection + Module Triage Table + explicit approval via `ask_question` before modifying any file or touching Wave 0 contracts (`docs/spine/CONTRACTS.md`, `gui_config.py`, `web_bridge.py`).
* **Gate B (Verified Implementation & Independent Audit):** Sequential `scripts/verify_release.py` Stages 1 to 6 green (plus `--gpu` Stage 7 / live UI Stage 8 when touching ASR/CUDA/UI) + independent read-only auditor (`SELF_VERIFY = []`) sign-off `PASS`.
* **Gate C (Push / Merge / Release Sign-Off):** Explicit user approval before pushing to `origin/main` or tagging a release.

**Lifecycle:**
1. **Turn 1 (Read-Only Boot, STOP Before Editing):** Read `LEDGER.md`, load `[GLOBAL]` + matching `[SCOPE]` sections from `INV-CORE.md`, check `CONTRACTS.md` if relevant, inspect target GitHub issue + comments (`gh issue view <N> --comments`), optionally recall `rhythm-asr-memory` gotchas, verify clean `git status` and contending processes, emit the 4-column **Module Triage Table**, and stop for approval.
2. **Mid-Session (Execution & Audit):** Back up touched files to `backups/`, implement within locked scope, run `scripts/run_quiet.py` (`max_retries = 2`), run `scripts/verify_release.py`, and obtain fresh read-only auditor `PASS`.
3. **Closeout (After Gate C Approval):** Run `scripts/print_ledger_snapshot.py`, append validated entries to `docs/audit-stamps.jsonl` and `docs/release-ledger.jsonl` (when closing an issue or release), update `LEDGER.md` + `scripts/sync_spine_manifest.py --write`, post `### Closeout Provenance` comment on the GitHub Issue, optionally retain 1-to-3 line verified gotchas in `rhythm-asr-memory` (non-blocking), and confirm clean `git status --short`.

---

## 4. Ledger Version Changelog (Rolling 10-Version Window)

* `2026-12-24 (v1.9):` Implemented `ShadowPlay for Audio` (`#4`, `CONTRACTS@v1.7`, `84/84` config parity): added zero-VRAM opt-in circular int16 RAM audio buffer (`replay_clip.py`, `~1.83 MB` at `60 s`, `0` bytes when OFF, `< 0.02 ms` capture push, cleared on stop/exit), global `Ctrl+Alt+K` hotkey + tray `More Tools -> Save replay clip` + live `POST /api/action` `save_replay_clip` saving atomic `transcripts/clips/clip-YYYYMMDD-HHMMSS.{wav,txt}` pairs via midnight-safe `TranscriptLogger.entries_since()`, Settings toggles in Native GUI and Web `SettingsTab.tsx`, and 1-click **Save clip** + per-turn **Copy Quote** & `1200 x 630` OLED **Quote Card PNG** export (`web/src/lib/quoteCard.ts`, `web/dist/` `341.5 KiB` raw / `104.5 KiB` gzip).
* `2026-12-24 (v1.8):` Implemented `v2 Live Web-Bootstrapper & Immutable Release Pipeline` (`#12`, closing `v2.0` Epic `#3`, `CONTRACTS@v1.6`): added deterministic `59.0 KiB` `.NET Framework 4.8` Dark/OLED GUI + `--headless` bootstrapper (`installer/WebSetup/Program.cs`, `app.manifest` `asInvoker` zero-UAC, `PerMonitorV2` DPI, `scripts/build_installer.py`) with automatic NVIDIA VRAM detection, Model Tier & UI Mode (`hosted_pwa` / `local_web` / `native_gui`) pickers, SHA-256 verified release zip extraction, Zip-Slip path-traversal blocking, SHA-512 verified portable PSF Python `3.13.17` auto-bootstrap, upgrade-safe preservation of `config.json` / `voiceprints.json` / `bridge_token.secret` / `transcripts/`, per-user Windows Installed Apps (`HKCU`) + `--uninstall`, `-UiMode` / `-PythonExe` support in `setup.ps1`, 1-line `web/public/install.ps1` (`335.6 KiB` total `web/dist/` raw / `102.6 KiB` gzip), direct `Rhythm-ASR-WebSetup.exe` download button in `LandingPairView.tsx`, and 40-char SHA-pinned `.github/workflows/release.yml` (SignPath Foundation v2 + `SHA256SUMS.txt` + Sigstore `actions/attest-build-provenance` + Draft-to-Immutable GitHub Releases).
* `2026-12-24 (v1.7):` Implemented `OBS Studio Transparent Browser Source` (`#7`, `CONTRACTS@v1.5`, `INV-CORE@v1.1`): added zero-React Vite multi-page entry (`web/obs.html`, `web/src/obs.ts`, `web/src/obs.css`, `328.4 KiB` total `web/dist/` raw / `100.1 KiB` gzip) with `rgba(0,0,0,0)` alpha canvas, `#token=` fragment pairing (stripped via `history.replaceState` and cached per-origin in OBS CEF `localStorage`), Qt `#AARRGGBB` color conversion, behind-fill `paint-order: stroke fill` outline + Gaussian drop shadow, `160 ms` roll-up without Pass 2 retroactive polish bounce, `fade_ms` silence fade-out, URL query overrides (`?lines=&size=&align=&speakers=&colors=&bg=&bg_opacity=&outline=&shadow=&fade=&rollup=&uppercase=&font=`), additive `speaker_label`/`speaker_color` wire fields + 1-click `Copy OBS URL` across Web `SettingsTab.tsx`, Native `settings_window.py`, and tray `More Tools`, and 3-step OBS setup guide in `README.md`.
* `2026-12-24 (v1.6):` Upgraded speaker retention and merge UX for long multi-speaker X Spaces: raised `speaker_max_count` cap to `50` across `gui_config.py`, `web_bridge.py`, `settings_window.py`, and `SpeakersTab.tsx`; upgraded `speaker_id.py` LRU eviction to retain established `3+`-turn unnamed speakers for `60 min` (`3600s`) while recycling brief `1-2`-turn glitches after `15 min` (`900s`) first; exposed every saved voiceprint from `voiceprints.json` in `rank_merge_targets()` so any speaker can always be merged into an existing voiceprint; filtered `Suggested merges` to `>= 50%` and added persistent `Ignore` + `Reset ignored` controls in `SpeakersTab.tsx`.
* `2026-12-24 (v1.5):` Added ranked speaker merge confidence (`CONTRACTS@v1.4`), live-cc card settings parity, and wrapped Live Log virtualization: exposed `merge_candidates` (`[{id, label, similarity, is_saved}]`) from `SpeakerDiarizer.rank_merge_targets()` on `GET /api/state` and WS `speaker_update` in `overlay_app.py`, added a deduplicated threshold-calibrated Suggested Merges strip (with color-coded High/Possible pills, Swap, and 1-click Merge) plus wider `%`-first ranked dropdowns with live confidence pills and `(saved)` voiceprint support in `SpeakersTab.tsx`, wired live-cc card typography/align/flow/width and steady `max_lines` reserved height in `App.tsx`, and upgraded `VirtualLog.tsx` to flow-layout variable-height wrapped rows with zero ellipsis truncation.
* `2026-12-24 (v1.4):` Upgraded Web/PWA onboarding to consumer 1-click desktop pairing (`CONTRACTS@v1.3`): added origin-gated `POST /api/pair/request`, `POST /api/pair/poll`, and `POST /api/pair/cancel` in `web_bridge.py` (single-active `409`, 5s deny cooldown `429`, 60s expiry, single-use token delivery with `404` replay rejection), themed non-blocking `PairApprovalDialog` in `settings_window.py` + `overlay_app.py`, scrubbed developer IP/token/secret-file jargon from `web/src/components/LandingPairView.tsx`, tucked Tailscale remote manual connect behind a collapsed disclosure, and added quiet 3s auto-detection on offline landing.
* `2026-12-23 (v1.3):` Implemented `v2 Frontend` (`#11` dual-mode Vite + React 19 + TypeScript strict installable PWA in `web/`, `297.4 KiB` raw / `88.9 KiB` gzip pre-built in `web/dist/` for zero-Node local fallback at `http://127.0.0.1:8765`, Cloudflare Workers Static Assets config `web/wrangler.jsonc` targeting `https://asr.eudaemon.cloud`, 1-click `#pair=<token>&bridge=<origin>` hash pairing, Dark / True OLED `#000000` / Light WCAG 2.2 AA themes, virtualized 60 fps Live Log with full-session search, Speaker Manager, local-proxied Ollama Analyzer with XSS-safe Markdown renderer, First-Run Setup Wizard, Optional Local GUI toggle wired into system tray and `settings_window.py`, and RFC 6455 `_WS_MAGIC_GUID` golden-vector verification in `web_bridge.py`).
* `2026-12-23 (v1.2):` Implemented `v2 Wave 0` (`#10` pure-stdlib `asyncio` HTTP/1.1 + RFC 6455 WebSocket local control bridge `web_bridge.py` with strict `127.0.0.1:8765` bind, gitignored 256-bit `bridge_token.secret` bearer auth, DNS-rebinding Host + strict Origin/CORS/CSWSH + LNA guards, local Ollama/LM Studio proxy with VRAM-matched model suggestion and streaming WS analyzer, `/obs` transparent hook, safe `web/dist/` static serving, `QtBridgeAdapter` main-thread marshaling in `overlay_app.py`, `82/82` `OverlayConfig` parity, and live loopback integration tests in `verify_release.py`).
* `2026-12-23 (v1.1):` Implemented `v1.1 Core Polish` batch (`#8` 6 toggle-able community `.vocab` packs + personal last-wins merger + Settings UI import/export, `#1` full-session Live Log search + inline match highlighting + Prev/Next jump + Context/Filter toggle + `Ctrl+F`/`Enter`/`Esc`, `#2` 5-min inactivity auto-stop with optional GPU unload + 15-s 0-VRAM standby WASAPI audio reminder with clickable tray toast), expanded `OverlayConfig` to `77/77` parity, and extended `verify_release.py` Stages 2-4 with deterministic CI tests.
* `2026-12-23 (v1.0):` Initialized Rhythm-ASR Git-native Governance Kernel (`main @ be321c2`, 3 canonical spine docs + SHA-256 `manifest.json`, Draft 2020-12 JSON schemas, `verify_release.py` 10-stage framework, GitHub Issues `#1`-`#12` organized under `v1.1` / `v2.0` / `v2.1` with native sub-issues `#10`-`#12` under `#3` and `blocked-by` dependencies).
