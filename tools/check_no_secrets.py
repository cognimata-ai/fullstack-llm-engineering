#!/usr/bin/env python3
"""Pre-commit guard: no API key may reach the repository.

Notebook outputs are committed on purpose in this curriculum, which makes the
usual `nbstripout` safety net absent. A key printed by an `os.environ` cell, or
pasted into a `client = Anthropic(api_key=...)` line, would otherwise be
committed with the notebook's output and be public forever.

Scans the *whole* file, source and outputs alike, for provider key shapes.
Exits non-zero and names the file and line on the first hit.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

# Provider key prefixes, written so this file does not itself trip the scan.
PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("Anthropic API key", re.compile(r"sk-ant-[A-Za-z0-9_\-]{20,}")),
    ("OpenAI API key", re.compile(r"sk-(?!ant-)[A-Za-z0-9_\-]{32,}")),
    ("Hugging Face token", re.compile(r"hf_[A-Za-z0-9]{30,}")),
    ("AWS access key id", re.compile(r"AKIA[0-9A-Z]{16}")),
    ("Google API key", re.compile(r"AIza[0-9A-Za-z_\-]{35}")),
]

# `.env.example` documents variable names with empty values, by design.
SKIP = {".env.example"}


def scan(path: Path) -> list[str]:
    if path.name in SKIP:
        return []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    findings = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        for label, pattern in PATTERNS:
            if pattern.search(line):
                findings.append(f"{path}:{lineno}: {label}")
    return findings


def main(argv: list[str]) -> int:
    findings: list[str] = []
    for name in argv:
        findings.extend(scan(Path(name)))
    if findings:
        print("refusing to commit: credentials found", file=sys.stderr)
        for finding in findings:
            print(f"  {finding}", file=sys.stderr)
        print(
            "\nrotate the key, then remove it from the file. If it is already "
            "committed, rotating is the only real fix.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
