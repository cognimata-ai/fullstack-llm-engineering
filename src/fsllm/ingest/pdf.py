"""Two rungs over the same PDF: the cheap one, and the one that reads columns.

A PDF does not contain paragraphs. It contains instructions for painting glyphs
at coordinates, and any text you get out of one is a *reconstruction*. That is
the whole reason this part exists: the reconstruction is a guess, the guess is
usually right, and when it is wrong it is wrong silently.

Both rungs here read the same file with the same parser and differ only in how
they order what they found:

* :func:`text_layer` sorts by descending ``y`` then ascending ``x``. It is what
  every cheap extractor does, it is free, and on a single-column page it is
  exactly right.
* :func:`layout` clusters the runs into columns first and reads each column
  top to bottom. It costs a little more arithmetic and it is what a layout model
  such as Docling does properly, with a trained detector instead of a gutter
  heuristic.

**What this parser does not do**, said plainly because a parser that overstates
its coverage is worse than one that fails loudly: it does not read font programs,
so it cannot resolve a subset font's custom encoding through a ``/Differences``
array or a ``/ToUnicode`` map; it ignores the graphics matrix, so text placed by
``cm`` rather than ``Tm`` lands at the wrong coordinate; it does not follow
nested page trees; and it does not decrypt. Every one of those produces a
*measurably* bad reading rather than a wrong one that looks fine -- which is the
contract the quality gate depends on, and the reason the gate is not optional.
"""

from __future__ import annotations

import re
import zlib
from itertools import pairwise
from statistics import median
from typing import Any

from fsllm.errors import ExtractError
from fsllm.ingest.quality import columns_of, group_lines
from fsllm.ingest.types import Block, Reading, Span

_OBJECT = re.compile(rb"(\d+)\s+0\s+obj\b(.*?)\bendobj", re.S)
_STREAM = re.compile(rb"stream\r?\n(.*?)\r?\nendstream", re.S)
_KIDS = re.compile(rb"/Kids\s*\[(.*?)\]", re.S)
_REF = re.compile(rb"(\d+)\s+0\s+R")
_CONTENTS = re.compile(rb"/Contents\s*(\[.*?\]|\d+\s+0\s+R)", re.S)
_NUMBER = re.compile(rb"[+-]?(?:\d+\.?\d*|\.\d+)")
_NAME = re.compile(rb"/([^\s/\[\]()<>]*)")
_OPERATOR = re.compile(rb"[A-Za-z*'\"]+")
_DIGITS = re.compile(r"\d+")

HEADING_RATIO = 1.15
"""A line this much larger than the page's body size is a heading."""

PARAGRAPH_GAP = 1.7
"""A vertical gap this much larger than the usual line gap starts a paragraph."""


# --- the file ---------------------------------------------------------------


def _objects(data: bytes) -> dict[int, bytes]:
    return {int(number): body for number, body in _OBJECT.findall(data)}


def _stream_of(body: bytes) -> bytes:
    """The decoded content of an object's stream, or empty if it has none."""
    match = _STREAM.search(body)
    if match is None:
        return b""
    payload = match.group(1)
    if b"/FlateDecode" in body.split(b"stream", 1)[0]:
        try:
            return zlib.decompress(payload)
        except zlib.error:
            # A damaged stream is a real thing and not a reason to lose the
            # other twenty pages. The gate will see the shortfall.
            return b""
    return payload


def _page_objects(objects: dict[int, bytes]) -> list[int]:
    """Page object numbers, in reading order.

    Taken from the page tree's ``/Kids`` array, because the order pages appear
    in the file is not the order they appear in the document. Falls back to
    every ``/Type /Page`` object in numeric order, which is right often enough
    to be worth trying and wrong quietly enough to be worth saying so.
    """
    for body in objects.values():
        if b"/Type" not in body or b"/Pages" not in body:
            continue
        kids = _KIDS.search(body)
        if kids is None:
            continue
        found = [int(ref) for ref in _REF.findall(kids.group(1))]
        if found:
            return found
    return sorted(
        number
        for number, body in objects.items()
        if b"/Type" in body and b"/Page" in body and b"/Kids" not in body
    )


def _contents_of(page_body: bytes, objects: dict[int, bytes]) -> bytes:
    match = _CONTENTS.search(page_body)
    if match is None:
        return b""
    return b"\n".join(
        _stream_of(objects.get(int(ref), b"")) for ref in _REF.findall(match.group(1))
    )


# --- the content stream -----------------------------------------------------


def _literal(stream: bytes, start: int) -> tuple[str, int]:
    """Decode a ``(...)`` string, honouring nesting and backslash escapes."""
    out = bytearray()
    depth = 1
    index = start + 1
    escapes = {ord("n"): 10, ord("r"): 13, ord("t"): 9, ord("b"): 8, ord("f"): 12}
    while index < len(stream) and depth:
        byte = stream[index]
        if byte == 0x5C:  # backslash
            index += 1
            if index >= len(stream):
                break
            nxt = stream[index]
            if nxt in escapes:
                out.append(escapes[nxt])
                index += 1
            elif 0x30 <= nxt <= 0x37:  # octal, up to three digits
                digits = bytes(stream[index : index + 3]).split(b"\n")[0]
                digits = bytes(d for d in digits if 0x30 <= d <= 0x37)[:3]
                out.append(int(digits, 8) & 0xFF)
                index += len(digits)
            elif nxt in (10, 13):  # line continuation
                index += 1
            else:
                out.append(nxt)
                index += 1
            continue
        if byte == 0x28:
            depth += 1
        elif byte == 0x29:
            depth -= 1
            if not depth:
                index += 1
                break
        out.append(byte)
        index += 1
    return out.decode("latin-1"), index


def _tokenize(stream: bytes) -> list[tuple[str, Any]]:
    """Content-stream tokens as ``(kind, value)``: ``str``, ``num``, ``name``, ``op``."""
    tokens: list[tuple[str, Any]] = []
    index, size = 0, len(stream)
    while index < size:
        byte = stream[index : index + 1]
        if byte.isspace():
            index += 1
        elif byte == b"%":
            newline = stream.find(b"\n", index)
            index = size if newline < 0 else newline + 1
        elif byte == b"(":
            text, index = _literal(stream, index)
            tokens.append(("str", text))
        elif stream[index : index + 2] in (b"<<", b">>"):
            tokens.append(("op", stream[index : index + 2].decode()))
            index += 2
        elif byte == b"<":
            close = stream.find(b">", index)
            close = size if close < 0 else close
            digits = re.sub(rb"[^0-9A-Fa-f]", b"", stream[index + 1 : close])
            if len(digits) % 2:
                digits += b"0"
            tokens.append(("str", bytes.fromhex(digits.decode()).decode("latin-1")))
            index = close + 1
        elif byte in (b"[", b"]"):
            tokens.append(("op", byte.decode()))
            index += 1
        elif byte == b"/":
            match = _NAME.match(stream, index)
            assert match is not None
            tokens.append(("name", match.group(1).decode("latin-1")))
            index = match.end()
        elif (number := _NUMBER.match(stream, index)) is not None:
            tokens.append(("num", float(number.group())))
            index = number.end()
        elif (operator := _OPERATOR.match(stream, index)) is not None:
            tokens.append(("op", operator.group().decode("latin-1")))
            index = operator.end()
        else:
            index += 1
    return tokens


class _TextState:
    """The text-positioning subset of the PDF graphics state.

    Enough of it to place a run on a page, and no more: leading, size, the text
    matrix, the line matrix and the render mode. Everything else a content
    stream can say is about ink, and ink is not what we are reading.
    """

    def __init__(self) -> None:
        self.x = 0.0
        self.y = 0.0
        self.line_x = 0.0
        self.line_y = 0.0
        self.size = 10.0
        self.scale = 1.0
        self.leading = 0.0
        self.render = 0

    def newline(self, dx: float = 0.0, dy: float | None = None) -> None:
        self.line_x += dx
        self.line_y += dy if dy is not None else -self.leading
        self.x, self.y = self.line_x, self.line_y


def read_spans(data: bytes) -> tuple[tuple[Span, ...], int]:
    """Every positioned run of text in the file, and how many pages there were.

    Args:
        data: The whole PDF.

    Returns:
        ``(spans, pages)``. ``pages`` counts pages that exist, not pages that
        produced text -- an empty page is the signal, not an absence.

    Raises:
        ExtractError: The bytes are not a PDF.
    """
    if not data.startswith(b"%PDF"):
        raise ExtractError("not a PDF: the file does not begin with %PDF")
    objects = _objects(data)
    pages = _page_objects(objects)
    if not pages:
        raise ExtractError("no page tree: the PDF has no pages we can find")

    spans: list[Span] = []
    for number, page_object in enumerate(pages, start=1):
        content = _contents_of(objects.get(page_object, b""), objects)
        spans.extend(_spans_in(content, page=number))
    return tuple(spans), len(pages)


def _spans_in(content: bytes, *, page: int) -> list[Span]:
    state = _TextState()
    operands: list[Any] = []
    array: list[Any] | None = None
    spans: list[Span] = []

    def show(text: str) -> None:
        if text:
            spans.append(
                Span(
                    page=page,
                    x=round(state.x, 2),
                    y=round(state.y, 2),
                    text=text,
                    size=round(state.size * state.scale, 2),
                    invisible=state.render == 3,
                )
            )
            state.x += len(text) * state.size * state.scale * 0.5

    for kind, value in _tokenize(content):
        if kind in ("num", "str", "name"):
            (array if array is not None else operands).append(value)
            continue
        if value == "[":
            array = []
            continue
        if value == "]":
            operands.append(array or [])
            array = None
            continue

        numbers = [v for v in operands if isinstance(v, float)]
        strings = [v for v in operands if isinstance(v, str)]
        if value == "BT":
            state.x = state.y = state.line_x = state.line_y = 0.0
        elif value == "Tf" and numbers:
            state.size = numbers[-1]
        elif value == "TL" and numbers:
            state.leading = numbers[-1]
        elif value == "Tr" and numbers:
            state.render = int(numbers[-1])
        elif value == "Td" and len(numbers) >= 2:
            state.newline(numbers[-2], numbers[-1])
        elif value == "TD" and len(numbers) >= 2:
            state.leading = -numbers[-1]
            state.newline(numbers[-2], numbers[-1])
        elif value == "Tm" and len(numbers) >= 6:
            state.line_x, state.line_y = numbers[-2], numbers[-1]
            state.scale = abs(numbers[-3]) or 1.0
            state.x, state.y = state.line_x, state.line_y
        elif value == "T*":
            state.newline()
        elif value == "Tj" and strings:
            show(strings[-1])
        elif value in ("'", '"') and strings:
            # Both move to the next line and show; the quote form also sets word
            # and character spacing, which changes ink and not position.
            state.newline()
            show(strings[-1])
        elif value == "TJ" and operands:
            parts = operands[-1] if isinstance(operands[-1], list) else []
            # A large negative kern is how a PDF writes a space between runs.
            show("".join(p if isinstance(p, str) else (" " if p < -140 else "") for p in parts))
        operands = []
    return spans


# --- turning runs into blocks -----------------------------------------------


def _normalise(text: str) -> str:
    """Collapse digits so ``Page 3 of 9`` and ``Page 4 of 9`` compare equal."""
    return _DIGITS.sub("#", text.strip().lower())


def _line_gap(spans: tuple[Span, ...], pages: int) -> float:
    """The document's usual line spacing, measured once over every page.

    Per page is not enough. A page with three lines on it -- a running head, one
    paragraph and a footer -- has no line spacing to compare against, so its own
    median gap *is* the paragraph gap and the header merges into the body. The
    rest of the document knows what a line looks like.
    """
    gaps: list[float] = []
    for number in range(1, pages + 1):
        ys = [group[0].y for group in group_lines(spans, page=number)]
        gaps.extend(abs(a - b) for a, b in pairwise(ys) if abs(a - b) > 0)
    return median(gaps) if gaps else 12.0


def _blocks_for_page(
    ordered: list[list[Span]],
    *,
    page: int,
    body_size: float,
    typical: float,
) -> list[Block]:
    """Assemble ordered lines into headings and paragraphs."""
    if not ordered:
        return []
    lines = [
        (max(s.size for s in group), " ".join(s.text.strip() for s in group), group[0].y)
        for group in ordered
    ]
    blocks: list[Block] = []
    buffer: list[str] = []

    def flush() -> None:
        if buffer:
            blocks.append(Block(" ".join(buffer), kind="paragraph", page=page))
            buffer.clear()

    previous_y: float | None = None
    for size, text, y in lines:
        if not text.strip():
            continue
        heading = size > body_size * HEADING_RATIO and len(text) < 90
        far = previous_y is not None and abs(previous_y - y) > typical * PARAGRAPH_GAP
        if heading or far:
            flush()
        if heading:
            blocks.append(Block(text, kind="heading", page=page))
        else:
            buffer.append(text)
        previous_y = y
    flush()
    return blocks


def _mark_boilerplate(blocks: list[Block], *, pages: int) -> list[Block]:
    """Re-label running heads and feet.

    A line that appears in the same shape on most pages is furniture, not
    content. Nobody reading the report notices it; every chunker does, and a
    chunk that is one third running head retrieves for the wrong queries.
    """
    if pages < 3:
        return blocks
    seen: dict[str, set[int]] = {}
    for block in blocks:
        seen.setdefault(_normalise(block.text), set()).add(block.page)
    threshold = max(3, int(pages * 0.6))
    repeated = {key for key, on in seen.items() if len(on) >= threshold}
    return [
        Block(b.text, kind="boilerplate", page=b.page, label="running head/foot")
        if _normalise(b.text) in repeated and len(b.text) < 120
        else b
        for b in blocks
    ]


def _reading(
    spans: tuple[Span, ...],
    pages: int,
    *,
    rung: str,
    order: str,
) -> Reading:
    body = median([s.size for s in spans]) if spans else 10.0
    typical = _line_gap(spans, pages)
    blocks: list[Block] = []
    ordered_spans: list[Span] = []
    for page in range(1, pages + 1):
        grouped = group_lines(spans, page=page)
        if order == "columns":
            grouped = _by_column(grouped)
        ordered_spans.extend(span for group in grouped for span in group)
        blocks.extend(_blocks_for_page(grouped, page=page, body_size=body, typical=typical))
    marked = _mark_boilerplate(blocks, pages=pages)
    # The spans go back in the order this rung *read* them, not the order the
    # file happened to store them. That is what makes the reading auditable:
    # the interleave metric is measuring this rung's decision, not the file's.
    return Reading(tuple(marked), pages=pages, spans=tuple(ordered_spans), rung=rung)


def _by_column(groups: list[list[Span]]) -> list[list[Span]]:
    """Re-order one page's runs column by column, if it has columns.

    Note what this has to split. The naive grouping has already *merged* the two
    columns: a run from the left and a run from the right sit at the same
    baseline, so they are on the same line, and the cheap rung joins them into
    one sentence made of two. Re-ordering lines cannot undo that. The columns
    have to be separated at the run level and the lines rebuilt from the pieces.
    """
    columns, edge = columns_of(groups)
    if columns < 2:
        return groups
    left = [[s for s in group if s.x <= edge] for group in groups]
    right = [[s for s in group if s.x > edge] for group in groups]
    ordered = [g for g in left if g] + [g for g in right if g]
    return [g for g in ordered if g]


# --- the two rungs ----------------------------------------------------------


def text_layer(data: bytes) -> Reading:
    """The cheap rung: whatever the text layer says, in naive reading order.

    Free, instant, and correct on the large majority of born-digital documents.
    Its two failure modes are the reason the ladder exists -- a scanned page
    yields nothing, and a multi-column page yields everything in the wrong
    order.
    """
    spans, pages = read_spans(data)
    return _reading(spans, pages, rung="pdf-text-layer", order="naive")


def layout(data: bytes) -> Reading:
    """The layout rung: cluster runs into columns, then read each column.

    In production this is where a layout model goes -- Docling's detector plus
    TableFormer, which run on CPU and get tables right, where the gutter
    heuristic here only gets *columns* right. The interface is the same either
    way: bytes in, :class:`~fsllm.ingest.types.Reading` out, so swapping the
    implementation is one line in the ladder.
    """
    spans, pages = read_spans(data)
    return _reading(spans, pages, rung="pdf-layout", order="columns")


def visible_ratio(data: bytes) -> float:
    """Share of runs painted with ink.

    A file whose text is entirely invisible is a scan with an OCR layer behind
    it. That is not a defect -- it is the most common shape of digitised
    archive there is -- but it does mean the text you are reading is somebody
    else's OCR output, of unknown vintage and quality, and should be checked
    rather than trusted.
    """
    spans, _ = read_spans(data)
    if not spans:
        return 0.0
    return round(sum(1 for s in spans if not s.invisible) / len(spans), 4)


__all__ = ["layout", "read_spans", "text_layer", "visible_ratio"]
