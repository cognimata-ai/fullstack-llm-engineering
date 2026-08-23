#!/usr/bin/env python3
"""Verify every built document renders correctly.

Three checks, all of which have caught a real defect in this repository:

* **Text outside the canvas.** Pandoc's default deck is 10 x 5.625in; dense
  slides overflowed it and LibreOffice clipped the last line at the bottom edge
  without a warning. The deck is now standard widescreen, and this fails the
  build if anything still lands off-canvas.
* **Text present in the source but absent from the render.** Catches content the
  renderer dropped rather than merely moved.
* **A PDF that does not embed DM Sans.** LibreOffice substitutes a missing font
  silently, so a document can build, look plausible, and no longer be branded.

Structural slide checks (titleless slides, cramped layouts, dropped display
math) run inside the build itself -- see ``build_docs.check_slides``.
"""

from __future__ import annotations

import html
import re
import subprocess
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

REPO = Path(__file__).resolve().parent.parent
BUILD = REPO / "build-artifacts"
XHTML = "{http://www.w3.org/1999/xhtml}"


def _pages(pdf: Path) -> list[tuple[int, float, float, list[tuple[float, float, str]]]]:
    xml = subprocess.run(
        ["pdftotext", "-bbox", str(pdf), "-"], capture_output=True, text=True, check=True
    ).stdout
    root = ET.fromstring(xml)
    out = []
    for index, page in enumerate(root.iter(f"{XHTML}page"), start=1):
        words = [
            (float(w.get("xMax", 0)), float(w.get("yMax", 0)), w.text or "")
            for w in page.iter(f"{XHTML}word")
        ]
        out.append((index, float(page.get("width", 0)), float(page.get("height", 0)), words))
    return out


def check_on_canvas(pdf: Path) -> list[str]:
    """Nothing may render past the page edge."""
    problems = []
    for page, width, height, words in _pages(pdf):
        for x, y, text in words:
            if y > height + 0.5 or x > width + 0.5:
                problems.append(f"  {pdf.name} p{page}: {text!r} is off-canvas ({x:.0f},{y:.0f})")
    return problems


def check_nothing_lost(pptx: Path) -> list[str]:
    """Every run in the deck must appear in the rendered PDF."""
    pdf = pptx.with_suffix(".pdf")
    if not pdf.exists():
        return []
    rendered = subprocess.run(
        ["pdftotext", "-layout", str(pdf), "-"], capture_output=True, text=True, check=True
    ).stdout
    # The renderer wraps long runs and section layouts upper-case their titles,
    # so compare word-wise and case-insensitively rather than by substring.
    haystack = set(re.findall(r"\w+", rendered.lower()))
    problems = []
    with zipfile.ZipFile(pptx) as z:
        for name in sorted(n for n in z.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)):
            for raw in re.findall(r"<a:t>(.*?)</a:t>", z.read(name).decode("utf-8"), re.S):
                # Unescape first: &quot; and &amp; are XML syntax, not content,
                # and would otherwise read as words missing from the render.
                run = html.unescape(raw)
                missing = [w for w in re.findall(r"\w{3,}", run.lower()) if w not in haystack]
                if missing:
                    problems.append(f"  {pptx.name} {name.split('/')[-1]}: not rendered: {missing}")
    return problems


def check_font(pdf: Path) -> list[str]:
    fonts = subprocess.run(
        ["pdffonts", str(pdf)], capture_output=True, text=True, check=True
    ).stdout
    if "DMSans" not in fonts:
        return [f"  {pdf.name}: DM Sans is not embedded -- the font was substituted"]
    return []


def main() -> int:
    pdfs = sorted(BUILD.glob("*.pdf"))
    if not pdfs:
        print("no documents in build-artifacts -- run `make artifacts PART=...` first")
        return 1

    problems: list[str] = []
    for pdf in pdfs:
        problems += check_on_canvas(pdf)
        problems += check_font(pdf)
    for pptx in sorted(BUILD.glob("*.pptx")):
        problems += check_nothing_lost(pptx)

    if problems:
        print(f"{len(problems)} document defect(s):")
        for problem in problems:
            print(problem)
        return 1
    print(f"{len(pdfs)} documents: on-canvas, nothing lost, DM Sans embedded")
    return 0


if __name__ == "__main__":
    sys.exit(main())
