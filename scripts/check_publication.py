#!/usr/bin/env python3
"""Fail if a tracked file carries a deployment fact that must not be public.

This repository is public and is populated from a private deployment. The
check is deliberately generic: cloud account identifiers and resource names,
access-key shapes and private key blocks. It names no private system.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

PATTERNS: dict[str, re.Pattern[str]] = {
    "cloud resource name": re.compile(r"arn:aws[a-z-]*:[a-z0-9-]*:[a-z0-9-]*:\d{12}:"),
    "cloud account id": re.compile(r"(?i)account[^\n]{0,20}\b\d{12}\b"),
    "access key id": re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    "private key block": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "instance id": re.compile(r"\bi-[0-9a-f]{17}\b"),
}
SKIP = {"scripts/check_publication.py", "tests/test_check_publication.py", "LICENSE"}


def findings(text: str) -> list[str]:
    """Pure. The names of the patterns `text` matches."""
    return [name for name, pat in PATTERNS.items() if pat.search(text)]


def tracked() -> list[str]:
    out = subprocess.run(["git", "ls-files"], capture_output=True, text=True, check=True).stdout
    return [p for p in out.splitlines() if p and p not in SKIP]


def main() -> int:
    bad = 0
    for path in tracked():
        try:
            text = Path(path).read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for name in findings(text):
            print(f"{path}: {name}")
            bad += 1
    if bad:
        print(f"publication check: {bad} finding(s)")
        return 1
    print("publication check: clean")
    return 0


if __name__ == "__main__":
    sys.exit(main())
