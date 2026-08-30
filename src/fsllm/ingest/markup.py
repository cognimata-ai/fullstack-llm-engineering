"""HTML, Markdown and plain text -- the formats that are already characters.

None of these needs a ladder. The characters are right there, correctly encoded,
in the right order. What they need is the *fourth* failure mode from the quality
gate: correct extraction of the wrong content.

A web page is mostly not the article. Navigation, a cookie banner, a related-
articles rail, a footer with the company registration number -- all of it real
text, all of it extracted perfectly, and none of it what the reader came for. A
chunk of navigation retrieves for every query that mentions "home" or "contact"
and answers none of them.

So the HTML reader drops boilerplate by *tag* -- which is crude, and which is
also the technique that survives contact with real pages, because ``<nav>`` and
``<footer>`` mean what they say far more reliably than any heuristic over text
length. It keeps what it dropped, marked as boilerplate, so a caller can see the
judgement rather than discover it.

Everything here is ``html.parser`` from the standard library. A real crawler
wants a tolerant parser and a readability-style extractor; what it must not
want is a regex over tags, which fails on the first attribute containing a
``>``.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser

from fsllm.ingest.types import Block, BlockKind, Reading

DROP: frozenset[str] = frozenset(
    {"script", "style", "noscript", "template", "svg", "head", "iframe"}
)
"""Tags whose content is never text a reader wanted. Discarded outright."""

BOILERPLATE: frozenset[str] = frozenset({"nav", "footer", "aside", "form", "menu"})
"""Tags whose content is real text and is not the document. Kept, and labelled."""

HEADINGS: frozenset[str] = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})

BLOCKS: dict[str, BlockKind] = {
    "p": "paragraph",
    "li": "list",
    "blockquote": "paragraph",
    "figcaption": "caption",
    "td": "table",
    "th": "table",
    "pre": "paragraph",
    "dd": "paragraph",
    "dt": "paragraph",
}

_SPACE = re.compile(r"\s+")
_MD_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")


class _Reader(HTMLParser):
    """Collects one block per block-level element, tracking what it is inside.

    One open block at a time rather than a stack. A stack sounds more correct
    and is not: HTML nests block elements freely, real pages close them in the
    wrong order, and a stack that gets out of step drops content silently. One
    slot degrades into "the text landed in the previous block", which is
    visible.
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[Block] = []
        self.title = ""
        self._drop = 0
        self._boilerplate = 0
        self._current: tuple[str, BlockKind] | None = None
        self._buffer: list[str] = []
        self._in_title = False

    def _emit(self) -> None:
        text = _SPACE.sub(" ", "".join(self._buffer)).strip()
        self._buffer = []
        current, self._current = self._current, None
        if not text:
            return
        kind: BlockKind = current[1] if current else "paragraph"
        if self._boilerplate:
            kind = "boilerplate"
        self.blocks.append(Block(text, kind=kind, page=1, label=current[0] if current else ""))

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in DROP:
            self._drop += 1
        elif tag == "title":
            self._in_title = True
        elif tag in BOILERPLATE:
            self._emit()
            self._boilerplate += 1
        elif tag in HEADINGS or tag in BLOCKS:
            self._emit()
            self._current = (tag, "heading" if tag in HEADINGS else BLOCKS[tag])

    def handle_endtag(self, tag: str) -> None:
        if tag in DROP:
            self._drop = max(0, self._drop - 1)
        elif tag == "title":
            self._in_title = False
        elif tag in BOILERPLATE:
            self._emit()
            self._boilerplate = max(0, self._boilerplate - 1)
        elif self._current is not None and self._current[0] == tag:
            self._emit()

    def handle_data(self, data: str) -> None:
        # Title first: <title> lives inside <head>, which is dropped, so a
        # check on the drop counter first loses the one useful thing in there.
        if self._in_title:
            self.title += data.strip()
        elif not self._drop:
            self._buffer.append(data)

    def close(self) -> None:
        super().close()
        self._emit()


def html(data: bytes) -> Reading:
    """A web page, with navigation and footers kept but marked as boilerplate.

    Args:
        data: The page. Decoded as UTF-8 with replacement, because a page that
            lies about its encoding is common and is not a reason to fail --
            the replacement characters it produces raise ``junk_rate``, which is
            the gate's job to notice and not this function's.
    """
    reader = _Reader()
    reader.feed(data.decode("utf-8", "replace"))
    reader.close()
    meta = {"title": reader.title} if reader.title else {}
    return Reading(tuple(reader.blocks), pages=1, rung="html", meta=meta)


def markdown(data: bytes) -> Reading:
    """Markdown, split on blank lines, with ATX headings recognised."""
    blocks: list[Block] = []
    for chunk in re.split(r"\n\s*\n", data.decode("utf-8", "replace")):
        text = chunk.strip()
        if not text:
            continue
        heading = _MD_HEADING.match(text)
        if heading and "\n" not in text:
            blocks.append(Block(heading.group(2).strip(), kind="heading", page=1))
        elif text.lstrip().startswith(("- ", "* ", "1. ")):
            blocks.append(Block(text, kind="list", page=1))
        else:
            blocks.append(Block(_SPACE.sub(" ", text), kind="paragraph", page=1))
    return Reading(tuple(blocks), pages=1, rung="markdown")


def plain(data: bytes) -> Reading:
    """Plain text, split on blank lines. The one format with nothing to get wrong."""
    blocks = [
        Block(_SPACE.sub(" ", chunk.strip()), kind="paragraph", page=1)
        for chunk in re.split(r"\n\s*\n", data.decode("utf-8", "replace"))
        if chunk.strip()
    ]
    return Reading(tuple(blocks), pages=1, rung="text")


__all__ = ["html", "markdown", "plain"]
