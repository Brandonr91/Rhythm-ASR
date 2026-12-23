#!/usr/bin/env python3
"""Fail-closed validator and staleness reporter for Rhythm-ASR JSONL ledgers.

Validates:
  - docs/audit-stamps.jsonl against docs/schemas/audit-stamp.schema.json rules
  - docs/release-ledger.jsonl against docs/schemas/release-ledger.schema.json rules

Usage:
  python scripts/verify_audit_stamps.py
  python scripts/verify_audit_stamps.py --stale-report
  python scripts/verify_audit_stamps.py --compute-files-sha text_format.py gui_config.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
AUDIT_STAMPS_PATH = REPO_ROOT / "docs" / "audit-stamps.jsonl"
RELEASE_LEDGER_PATH = REPO_ROOT / "docs" / "release-ledger.jsonl"
MANIFEST_PATH = REPO_ROOT / "docs" / "spine" / "manifest.json"

ALLOWED_SUBSYSTEMS = frozenset(
    {"audio-asr", "speaker-id", "vocab-text", "ui-overlay", "web-pwa", "installer", "governance"}
)
ALLOWED_AUDIT_TYPES = frozenset(
    {
        "deterministic_gate",
        "cuda_smoke",
        "speaker_eer_bench",
        "asr_config_bench",
        "soak_telemetry_gate",
        "live_ui_smoke",
        "pwa_parity_audit",
        "vocab_collision_audit",
        "independent_diff_audit",
        "release_attestation",
    }
)
ALLOWED_RESULTS = frozenset({"pass", "fail"})
ALLOWED_RELEASE_KINDS = frozenset({"milestone", "release", "optimization", "governance"})

_ID_RE = re.compile(r"^[a-z0-9][a-zA-Z0-9._-]*$")
_HEX_RE = re.compile(r"^[a-f0-9]+$")
_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
_SCHEMA_TAG_RE = re.compile(r"^[A-Z0-9-]+@v\d+\.\d+$")

AUDIT_REQUIRED = frozenset(
    {
        "stampId", "scope", "subsystem", "files", "contentSha256", "auditType",
        "auditedAt", "auditor", "schemas", "result", "issueNumber", "commitSha",
    }
)
AUDIT_ALLOWED = AUDIT_REQUIRED | {"metrics"}

RELEASE_REQUIRED = frozenset(
    {
        "entryId", "kind", "title", "commitSha", "tag", "issueNumbers",
        "citedSpine", "gatesPassed", "verifier", "recordedAt", "summary",
    }
)
RELEASE_ALLOWED = RELEASE_REQUIRED | {"assetSha256"}


def compute_composite_sha256(rel_files: list[str]) -> str:
    """Compute a deterministic composite SHA-256 across sorted relative repo file paths."""
    h = hashlib.sha256()
    for rel in sorted(rel_files):
        p = REPO_ROOT / rel
        if not p.is_file():
            return ""
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        h.update(p.read_bytes())
        h.update(b"\x00")
    return h.hexdigest().lower()


def _read_jsonl(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    errors: list[str] = []
    if not path.is_file():
        return [], [f"Missing ledger file: {path.relative_to(REPO_ROOT)}"]
    raw = path.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        errors.append(f"UTF-8 BOM detected in {path.name}")
    if b"\r\n" in raw:
        errors.append(f"CRLF detected in {path.name} (expected LF)")
    text = raw.decode("utf-8")
    if "\u2014" in text:
        errors.append(f"Em dash (U+2014) detected in {path.name}")
    records: list[dict[str, Any]] = []
    for idx, line in enumerate(text.splitlines(), start=1):
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError as exc:
            errors.append(f"{path.name}:{idx}: invalid JSON ({exc})")
            continue
        if not isinstance(obj, dict):
            errors.append(f"{path.name}:{idx}: expected JSON object")
            continue
        records.append(obj)
    return records, errors


def validate_audit_stamps(path: Path = AUDIT_STAMPS_PATH) -> tuple[list[dict[str, Any]], list[str]]:
    records, errors = _read_jsonl(path)
    seen_ids: set[str] = set()
    for idx, rec in enumerate(records, start=1):
        keys = set(rec.keys())
        missing = sorted(AUDIT_REQUIRED - keys)
        extra = sorted(keys - AUDIT_ALLOWED)
        if missing:
            errors.append(f"{path.name}:{idx}: missing required keys {missing}")
        if extra:
            errors.append(f"{path.name}:{idx}: disallowed extra keys {extra}")
        sid = rec.get("stampId")
        if not isinstance(sid, str) or len(sid) < 8 or not _ID_RE.match(sid):
            errors.append(f"{path.name}:{idx}: invalid stampId {sid!r}")
        elif sid in seen_ids:
            errors.append(f"{path.name}:{idx}: duplicate stampId {sid!r}")
        else:
            seen_ids.add(sid)
        if rec.get("subsystem") not in ALLOWED_SUBSYSTEMS:
            errors.append(f"{path.name}:{idx}: invalid subsystem {rec.get('subsystem')!r}")
        if rec.get("auditType") not in ALLOWED_AUDIT_TYPES:
            errors.append(f"{path.name}:{idx}: invalid auditType {rec.get('auditType')!r}")
        if rec.get("result") not in ALLOWED_RESULTS:
            errors.append(f"{path.name}:{idx}: invalid result {rec.get('result')!r}")
        scope = rec.get("scope")
        if not isinstance(scope, str) or not (3 <= len(scope) <= 200):
            errors.append(f"{path.name}:{idx}: invalid scope")
        auditor = rec.get("auditor")
        if not isinstance(auditor, str) or not (2 <= len(auditor) <= 120):
            errors.append(f"{path.name}:{idx}: invalid auditor")
        if "metrics" in rec:
            m = rec["metrics"]
            if not isinstance(m, dict) or not all(
                isinstance(k, str) and (v is None or isinstance(v, (int, float, str, bool)))
                for k, v in m.items()
            ):
                errors.append(f"{path.name}:{idx}: invalid metrics object")
        files = rec.get("files")
        if not isinstance(files, list) or not files or not all(isinstance(f, str) and f for f in files):
            errors.append(f"{path.name}:{idx}: files must be non-empty list[str]")
        sha = rec.get("contentSha256")
        if not isinstance(sha, str) or len(sha) < 8 or not _HEX_RE.match(sha):
            errors.append(f"{path.name}:{idx}: invalid contentSha256 {sha!r}")
        ts = rec.get("auditedAt")
        if not isinstance(ts, str) or not _UTC_RE.match(ts):
            errors.append(f"{path.name}:{idx}: invalid auditedAt {ts!r}")
        schemas = rec.get("schemas")
        if not isinstance(schemas, list) or not schemas or not all(isinstance(s, str) and _SCHEMA_TAG_RE.match(s) for s in schemas):
            errors.append(f"{path.name}:{idx}: invalid schemas {schemas!r}")
        inum = rec.get("issueNumber")
        if inum is not None and (isinstance(inum, bool) or not isinstance(inum, int) or inum < 1):
            errors.append(f"{path.name}:{idx}: invalid issueNumber {inum!r}")
        csha = rec.get("commitSha")
        if not isinstance(csha, str) or len(csha) < 7 or not _HEX_RE.match(csha):
            errors.append(f"{path.name}:{idx}: invalid commitSha {csha!r}")
    return records, errors


def validate_release_ledger(path: Path = RELEASE_LEDGER_PATH) -> tuple[list[dict[str, Any]], list[str]]:
    records, errors = _read_jsonl(path)
    seen_ids: set[str] = set()
    for idx, rec in enumerate(records, start=1):
        keys = set(rec.keys())
        missing = sorted(RELEASE_REQUIRED - keys)
        extra = sorted(keys - RELEASE_ALLOWED)
        if missing:
            errors.append(f"{path.name}:{idx}: missing required keys {missing}")
        if extra:
            errors.append(f"{path.name}:{idx}: disallowed extra keys {extra}")
        eid = rec.get("entryId")
        if not isinstance(eid, str) or len(eid) < 6 or not _ID_RE.match(eid):
            errors.append(f"{path.name}:{idx}: invalid entryId {eid!r}")
        elif eid in seen_ids:
            errors.append(f"{path.name}:{idx}: duplicate entryId {eid!r}")
        else:
            seen_ids.add(eid)
        if rec.get("kind") not in ALLOWED_RELEASE_KINDS:
            errors.append(f"{path.name}:{idx}: invalid kind {rec.get('kind')!r}")
        title = rec.get("title")
        if not isinstance(title, str) or not (3 <= len(title) <= 200):
            errors.append(f"{path.name}:{idx}: invalid title")
        tag = rec.get("tag")
        if tag is not None and (not isinstance(tag, str) or len(tag) > 64):
            errors.append(f"{path.name}:{idx}: invalid tag {tag!r}")
        gp = rec.get("gatesPassed")
        if not isinstance(gp, str) or not (2 <= len(gp) <= 120):
            errors.append(f"{path.name}:{idx}: invalid gatesPassed")
        ver = rec.get("verifier")
        if not isinstance(ver, str) or not (2 <= len(ver) <= 120):
            errors.append(f"{path.name}:{idx}: invalid verifier")
        asha = rec.get("assetSha256")
        if asha is not None and (not isinstance(asha, str) or len(asha) != 64 or not _HEX_RE.match(asha)):
            errors.append(f"{path.name}:{idx}: invalid assetSha256 {asha!r}")
        summ = rec.get("summary")
        if not isinstance(summ, str) or not (5 <= len(summ) <= 400):
            errors.append(f"{path.name}:{idx}: invalid summary")
        csha = rec.get("commitSha")
        if not isinstance(csha, str) or len(csha) < 7 or not _HEX_RE.match(csha):
            errors.append(f"{path.name}:{idx}: invalid commitSha {csha!r}")
        inums = rec.get("issueNumbers")
        if not isinstance(inums, list) or not all(not isinstance(x, bool) and isinstance(x, int) and x >= 1 for x in inums):
            errors.append(f"{path.name}:{idx}: invalid issueNumbers {inums!r}")
        cited = rec.get("citedSpine")
        if not isinstance(cited, list) or not cited or not all(isinstance(s, str) and _SCHEMA_TAG_RE.match(s) for s in cited):
            errors.append(f"{path.name}:{idx}: invalid citedSpine {cited!r}")
        ts = rec.get("recordedAt")
        if not isinstance(ts, str) or not _UTC_RE.match(ts):
            errors.append(f"{path.name}:{idx}: invalid recordedAt {ts!r}")
    return records, errors


def _load_active_versions() -> dict[str, str]:
    if not MANIFEST_PATH.is_file():
        return {}
    data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return {d["doc_id"]: d["version"] for d in data.get("documents", [])}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate Rhythm-ASR audit-stamps.jsonl and release-ledger.jsonl.")
    parser.add_argument("--stale-report", action="store_true", help="Report stamps whose target files or spine versions changed.")
    parser.add_argument("--compute-files-sha", nargs="+", help="Compute composite SHA-256 for given repo-relative paths.")
    args = parser.parse_args(argv)

    if args.compute_files_sha:
        digest = compute_composite_sha256(args.compute_files_sha)
        if not digest:
            print("[FAIL] One or more files not found.", file=sys.stderr)
            return 1
        print(digest)
        return 0

    stamps, errs1 = validate_audit_stamps()
    releases, errs2 = validate_release_ledger()
    all_errors = errs1 + errs2
    if all_errors:
        for e in all_errors:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1

    print(f"[ok] Validated {len(stamps)} audit stamp(s) and {len(releases)} release-ledger entry/entries (0 errors)")

    if args.stale_report:
        active = _load_active_versions()
        stale = 0
        for s in stamps:
            reasons: list[str] = []
            cur_sha = compute_composite_sha256(s["files"])
            if not cur_sha:
                reasons.append("missing-file")
            elif cur_sha != s["contentSha256"]:
                reasons.append("file-sha-changed")
            for tag in s["schemas"]:
                doc_id, ver = tag.split("@", 1)
                if doc_id in active and active[doc_id] != ver:
                    reasons.append(f"schema-drift:{doc_id}({ver}->{active[doc_id]})")
            if reasons:
                stale += 1
                print(f"  [stale] {s['stampId']}: {', '.join(reasons)}")
        print(f"Staleness summary: {stale}/{len(stamps)} stale")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
