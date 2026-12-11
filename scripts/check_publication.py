#!/usr/bin/env python3
"""Fail if a tracked file carries a deployment fact that must not be public.

This repository is public and is populated from a private deployment. The
check is deliberately generic: cloud account identifiers and resource names,
access-key shapes and private key blocks. It names no private system.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

#: The patterns' one home is the package: they also guard the issue text a public-only model reads.
from praxis import publication

SKIP = {"scripts/check_publication.py", "tests/test_check_publication.py", "LICENSE"}


def findings(text: str) -> list[str]:
    """Pure. The names of the patterns `text` matches."""
    return publication.findings(text, publication.PATTERNS)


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
