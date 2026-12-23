#!/usr/bin/env python3
"""Generate and verify docs/spine/manifest.json SHA-256 digests for Rhythm-ASR.

Usage:
  python scripts/sync_spine_manifest.py --verify-only   # fail-closed CI & local gate (default)
  python scripts/sync_spine_manifest.py --write         # regenerate docs/spine/manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = REPO_ROOT / "docs" / "spine" / "manifest.json"

SPINE_DOCS: tuple[tuple[str, str], ...] = (
    ("LEDGER", "docs/spine/LEDGER.md"),
    ("INV-CORE", "docs/spine/INV-CORE.md"),
    ("CONTRACTS", "docs/spine/CONTRACTS.md"),
)

SCHEMA_FILES: tuple[tuple[str, str], ...] = (
    ("SCH-STAMP", "docs/schemas/audit-stamp.schema.json"),
    ("SCH-REL", "docs/schemas/release-ledger.schema.json"),
    ("SCH-MODEL", "docs/schemas/model-manifest.schema.json"),
)

_STAMP_RE = re.compile(
    r"\*\*Canonical Stamp:\*\*\s*`doc_id=([A-Z0-9-]+)\s*\|\s*version=(v\d+\.\d+)\s*\|\s*updated=(\d{4}-\d{2}-\d{2})\s*\|\s*authority=([a-z0-9-]+)`"
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest().lower()


def _inspect_doc(doc_id: str, rel_path: str) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    full = REPO_ROOT / rel_path
    if not full.is_file():
        return {}, [f"Missing spine document: {rel_path}"]
    raw = full.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        errors.append(f"UTF-8 BOM detected in {rel_path}")
    if b"\r\n" in raw:
        errors.append(f"CRLF line endings detected in {rel_path} (expected LF)")
    text = unicodedata.normalize("NFC", raw.decode("utf-8"))
    em_count = text.count("\u2014")
    if em_count > 0:
        errors.append(f"Found {em_count} em dash(es) (U+2014) in {rel_path}")

    m = _STAMP_RE.search(text)
    if not m:
        errors.append(f"Missing or malformed Canonical Stamp in {rel_path}")
        stamp_doc_id, version, updated = doc_id, "unknown", "unknown"
        has_stamp = False
    else:
        stamp_doc_id, version, updated, _auth = m.groups()
        has_stamp = True
        if stamp_doc_id != doc_id:
            errors.append(f"Canonical Stamp doc_id mismatch in {rel_path}: got {stamp_doc_id}, expected {doc_id}")

    entry = {
        "doc_id": doc_id,
        "path": rel_path,
        "version": version,
        "updated": updated,
        "sha256": _sha256_bytes(raw),
        "lineCount": len(text.splitlines()),
        "hasCanonicalStamp": has_stamp,
        "emDashCount": em_count,
    }
    return entry, errors


def _inspect_schema(schema_id: str, rel_path: str) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    full = REPO_ROOT / rel_path
    if not full.is_file():
        return {}, [f"Missing schema file: {rel_path}"]
    raw = full.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        errors.append(f"UTF-8 BOM detected in {rel_path}")
    if b"\r\n" in raw:
        errors.append(f"CRLF line endings detected in {rel_path} (expected LF)")
    text = raw.decode("utf-8")
    if "\u2014" in text:
        errors.append(f"Em dash (U+2014) detected in {rel_path}")
    try:
        json.loads(text)
    except json.JSONDecodeError as exc:
        errors.append(f"Invalid JSON in {rel_path}: {exc}")
    entry = {
        "schema_id": schema_id,
        "path": rel_path,
        "sha256": _sha256_bytes(raw),
    }
    return entry, errors


def build_manifest(existing_generated_at: str | None = None) -> tuple[dict[str, Any], list[str]]:
    all_errors: list[str] = []
    docs: list[dict[str, Any]] = []
    for doc_id, rel in SPINE_DOCS:
        entry, errs = _inspect_doc(doc_id, rel)
        all_errors.extend(errs)
        if entry:
            docs.append(entry)

    schemas: list[dict[str, Any]] = []
    for sch_id, rel in SCHEMA_FILES:
        entry, errs = _inspect_schema(sch_id, rel)
        all_errors.extend(errs)
        if entry:
            schemas.append(entry)

    manifest = {
        "schemaVersion": 1,
        "authority": "git-main-canonical",
        "generatedBy": "scripts/sync_spine_manifest.py",
        "generatedAt": existing_generated_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "documents": docs,
        "schemas": schemas,
    }
    return manifest, all_errors


def verify_manifest() -> int:
    if not MANIFEST_PATH.is_file():
        print(f"[FAIL] Missing manifest: {MANIFEST_PATH} (run with --write first)", file=sys.stderr)
        return 1
    raw = MANIFEST_PATH.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf") or b"\r\n" in raw:
        print("[FAIL] docs/spine/manifest.json must be UTF-8 without BOM and LF endings", file=sys.stderr)
        return 1
    try:
        stored = json.loads(raw.decode("utf-8"))
    except json.JSONDecodeError as exc:
        print(f"[FAIL] Invalid JSON in docs/spine/manifest.json: {exc}", file=sys.stderr)
        return 1

    live, errors = build_manifest(existing_generated_at=stored.get("generatedAt"))
    if errors:
        for e in errors:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1

    if stored.get("documents") != live["documents"] or stored.get("schemas") != live["schemas"]:
        print(
            "[FAIL] Spine manifest digest drift detected! Run: python scripts/sync_spine_manifest.py --write",
            file=sys.stderr,
        )
        return 1

    summary = ", ".join(f"{d['doc_id']}@{d['version']}" for d in live["documents"])
    print(f"[ok] Spine manifest verified ({len(live['documents'])} docs, {len(live['schemas'])} schemas): {summary}")
    return 0


def write_manifest() -> int:
    live, errors = build_manifest()
    if errors:
        for e in errors:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(live, indent=2, ensure_ascii=False) + "\n"
    MANIFEST_PATH.write_bytes(payload.encode("utf-8"))
    summary = ", ".join(f"{d['doc_id']}@{d['version']}" for d in live["documents"])
    print(f"[ok] Wrote {MANIFEST_PATH.relative_to(REPO_ROOT)} ({summary})")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate or verify Rhythm-ASR spine manifest-digest.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--verify-only", action="store_true", help="Verify live docs match manifest.json (default).")
    group.add_argument("--write", action="store_true", help="Regenerate docs/spine/manifest.json from live files.")
    args = parser.parse_args(argv)
    if args.write:
        return write_manifest()
    return verify_manifest()


if __name__ == "__main__":
    raise SystemExit(main())
