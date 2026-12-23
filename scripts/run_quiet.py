#!/usr/bin/env python3
"""Failure-only quiet command wrapper for Rhythm-ASR verification gates.

Prints a single PASS summary line on exit code 0, or the failing assertions and
last 25 lines of output on non-zero exit (keeps agent/CI logs compact).

Usage:
  python scripts/run_quiet.py python scripts/verify_release.py
"""

from __future__ import annotations

import subprocess
import sys
import time


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if not args:
        print("Usage: python scripts/run_quiet.py <command> [args...]", file=sys.stderr)
        return 2

    label = " ".join(args)
    t0 = time.monotonic()
    proc = subprocess.run(
        args,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    elapsed = time.monotonic() - t0
    if proc.returncode == 0:
        print(f"[PASS] {label} ({elapsed:.2f}s)")
        return 0

    lines = (proc.stdout or "").splitlines()
    print(f"[FAIL] {label} (exit={proc.returncode}, {elapsed:.2f}s)", file=sys.stderr)
    interesting = [
        ln for ln in lines
        if any(tok in ln for tok in ("FAIL", "ERROR", "AssertionError", "Traceback", "Mismatch"))
    ]
    if interesting:
        print("--- Failing highlights ---", file=sys.stderr)
        for ln in interesting[-15:]:
            print(ln, file=sys.stderr)
    print("--- Tail output (last 25 lines) ---", file=sys.stderr)
    for ln in lines[-25:]:
        print(ln, file=sys.stderr)
    return int(proc.returncode or 1)


if __name__ == "__main__":
    raise SystemExit(main())
