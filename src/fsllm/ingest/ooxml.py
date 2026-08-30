"""DOCX, PPTX and XLSX -- which are all one format wearing three hats.

An Office file is a zip archive of XML parts. There is no parser to install and
no service to call: ``zipfile`` opens it, ``ElementTree`` reads it, and the text
is in elements whose names are the only thing that differs between the three.

That is worth knowing for its own sake, and it is worth knowing because it
changes what the ladder looks like. There is no *cheap rung* and *expensive
rung* here. Either the archive has the part you need or the file is not what it
claimed to be, and no amount of escalation invents a ``word/document.xml``. A
ladder is the right shape for PDFs, where extraction is a reconstruction; for
OOXML it is one rung, and pretending otherwise wastes money.

Two things this deliberately does not do:

* **It does not read styles.** A heading is a paragraph whose style name starts
  with ``Heading``, which is what the format says and what every writer emits.
  Resolving the style hierarchy to find headings that were formatted by hand is
  a rabbit hole with no bottom.
* **It does not defend against a hostile archive.** ``ElementTree`` does not
  expand external entities, so the classic billion-laughs attack does not land,
  but a zip bomb still decompresses. Ingesting files that arrive from outside
  your organisation is Part 30's problem, and the answer there is a limit on
  decompressed size before the parse, not a cleverer parser.
"""

from __future__ import annotations

import zipfile
from io import BytesIO
from xml.etree import ElementTree

from fsllm.errors import ExtractError
from fsllm.ingest.types import Block, BlockKind, Reading

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
S = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def _archive(data: bytes) -> zipfile.ZipFile:
    try:
        return zipfile.ZipFile(BytesIO(data))
    except zipfile.BadZipFile as error:
        raise ExtractError(f"not an Office file: {error}") from error


def _part(archive: zipfile.ZipFile, name: str) -> bytes:
    try:
        return archive.read(name)
    except KeyError as error:
        raise ExtractError(
            f"the archive has no {name}, so it is not the format it claims"
        ) from error


def kind_of(data: bytes) -> str:
    """Which of the three an archive is, read from the parts it contains.

    The extension is a claim. A ``.docx`` that is really a spreadsheet is not
    exotic -- it is what happens when somebody renames a file so a form will
    accept it -- and the archive says which it is without being asked.
    """
    try:
        names = set(_archive(data).namelist())
    except ExtractError:
        return "unknown"
    if "word/document.xml" in names:
        return "docx"
    if any(n.startswith("ppt/slides/slide") for n in names):
        return "pptx"
    if any(n.startswith("xl/worksheets/sheet") for n in names):
        return "xlsx"
    return "unknown"


def _text_of(element: ElementTree.Element, tag: str) -> str:
    return "".join(node.text or "" for node in element.iter(tag))


def docx(data: bytes) -> Reading:
    """A Word document. One page, because a .docx has no pages until it is laid out.

    Pagination is a rendering decision -- it depends on the printer, the font
    substitutions and the page size -- so a document that is nine pages in Word
    is one page here. Saying ``page 1`` for everything is honest; inventing page
    numbers a reader could not verify is not, and Part 09 will cite these.
    """
    archive = _archive(data)
    root = ElementTree.fromstring(_part(archive, "word/document.xml"))
    blocks: list[Block] = []
    for paragraph in root.iter(f"{W}p"):
        text = _text_of(paragraph, f"{W}t").strip()
        if not text:
            continue
        style = ""
        for node in paragraph.iter(f"{W}pStyle"):
            style = node.get(f"{W}val", "")
            break
        kind: BlockKind = (
            "heading" if style.startswith("Heading") or style == "Title" else "paragraph"
        )
        if style.startswith("List"):
            kind = "list"
        blocks.append(Block(text, kind=kind, page=1, label=style))
    return Reading(tuple(blocks), pages=1, rung="ooxml-docx")


def pptx(data: bytes) -> Reading:
    """A deck. One slide is one page, which is the one format where that is exact."""
    archive = _archive(data)
    slides = sorted(
        (n for n in archive.namelist() if n.startswith("ppt/slides/slide") and n.endswith(".xml")),
        key=lambda n: int("".join(c for c in n.rsplit("/", 1)[-1] if c.isdigit()) or 0),
    )
    if not slides:
        raise ExtractError("the archive has no slides, so it is not a .pptx")
    blocks: list[Block] = []
    for number, name in enumerate(slides, start=1):
        root = ElementTree.fromstring(archive.read(name))
        first = True
        for paragraph in root.iter(f"{A}p"):
            text = _text_of(paragraph, f"{A}t").strip()
            if not text:
                continue
            blocks.append(
                Block(
                    text,
                    kind="heading" if first else "paragraph",
                    page=number,
                    label=f"slide {number}",
                )
            )
            first = False
    return Reading(tuple(blocks), pages=len(slides), rung="ooxml-pptx")


def xlsx(data: bytes) -> Reading:
    """A workbook, one sheet per page, one row per line.

    A spreadsheet is the format where extraction is least like reading. The
    cells come out; the formulas, the merges and the meaning do not. What this
    produces is good enough to retrieve over and nowhere near good enough to
    compute with, and treating it as the latter is how a RAG system starts
    quoting the wrong quarter.
    """
    archive = _archive(data)
    shared: list[str] = []
    if "xl/sharedStrings.xml" in archive.namelist():
        root = ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))
        shared = [_text_of(item, f"{S}t") for item in root.iter(f"{S}si")]
    sheets = sorted(n for n in archive.namelist() if n.startswith("xl/worksheets/sheet"))
    if not sheets:
        raise ExtractError("the archive has no worksheets, so it is not a .xlsx")
    blocks: list[Block] = []
    for number, name in enumerate(sheets, start=1):
        root = ElementTree.fromstring(archive.read(name))
        rows: list[str] = []
        for row in root.iter(f"{S}row"):
            cells: list[str] = []
            for cell in row.iter(f"{S}c"):
                value = cell.find(f"{S}v")
                raw = "" if value is None or value.text is None else value.text
                if cell.get("t") == "s" and raw.isdigit() and int(raw) < len(shared):
                    raw = shared[int(raw)]
                cells.append(raw)
            if any(c.strip() for c in cells):
                rows.append("\t".join(cells))
        if rows:
            blocks.append(
                Block("\n".join(rows), kind="table", page=number, label=f"sheet {number}")
            )
    return Reading(tuple(blocks), pages=len(sheets), rung="ooxml-xlsx")


__all__ = ["docx", "kind_of", "pptx", "xlsx"]
