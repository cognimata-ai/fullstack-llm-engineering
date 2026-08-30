"""The records every extractor produces, whatever it read.

The point of this package is the same as the point of :mod:`fsllm.types`: a
scanned receipt, a two-column paper and a DOCX come back wearing one shape, so
everything downstream in Stage 2 -- the chunker in Part 07, the retriever in
Part 08, the citation trail in Part 09 -- reads these records and never a
parser's native output.

One decision here is load-bearing and worth stating before the fields:
**an extractor returns where it found the text, not only the text.** A string
cannot be audited. Every failure this part is about except "there is no text at
all" is invisible in the string and obvious in the geometry -- a two-column page
extracts every character correctly and reads as nonsense, and nothing that
receives only the nonsense can tell it from prose.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Format = Literal[
    "pdf",
    "html",
    "docx",
    "pptx",
    "xlsx",
    "markdown",
    "text",
    "image",
    "unknown",
]
"""What the bytes actually are. The file extension is a claim, not evidence."""

BlockKind = Literal["heading", "paragraph", "list", "table", "caption", "boilerplate"]
"""What a block is for.

``boilerplate`` is the interesting one: navigation, cookie banners, running
heads and footers are *kept* rather than discarded, marked as what they are, and
excluded from :meth:`Reading.text`. Discarding them loses the evidence that the
extractor made a judgement; keeping them unmarked poisons every chunk.
"""


@dataclass(frozen=True, slots=True)
class Span:
    """One positioned run of text on a page.

    Attributes:
        page: 1-based page number.
        x: Left edge, in PDF points from the left of the page.
        y: Baseline, in points from the *bottom* of the page. PDF's origin is
            bottom-left, so a larger ``y`` is higher up the page and reading
            order is descending ``y``.
        text: The run itself.
        size: Font size in points, used to tell a heading from a body line.
        invisible: Text render mode 3 -- painted with no ink. This is how every
            OCR-over-scan PDF carries a searchable layer behind a page image,
            so an invisible span is a strong hint that what you are reading is
            somebody's OCR output rather than the author's text.
    """

    page: int
    x: float
    y: float
    text: str
    size: float = 10.0
    invisible: bool = False

    @property
    def width(self) -> float:
        """Estimated width in points.

        Character widths live in the font program, which we do not read. Half
        the point size per character is right to within about 15% for the
        proportional faces documents actually use, and the only thing this
        number decides is where one run ends and the next begins.
        """
        return len(self.text) * self.size * 0.5


@dataclass(frozen=True, slots=True)
class Block:
    """A unit of extracted content, with enough provenance to cite it.

    Attributes:
        text: The content.
        kind: What it is. See :data:`BlockKind`.
        page: Where it came from, 1-based. Part 09 turns this into a citation;
            a chunk that cannot say which page it came from cannot be checked.
        label: Optional extra provenance -- a slide number, a sheet name, an
            HTML tag. Free text, because it differs per format and inventing a
            union of every format's idea of location helps nobody.
    """

    text: str
    kind: BlockKind = "paragraph"
    page: int = 1
    label: str = ""

    def __str__(self) -> str:
        return self.text


@dataclass(frozen=True, slots=True)
class Reading:
    """What one rung of the ladder returned.

    Attributes:
        blocks: The content, in reading order as that rung understood it.
        pages: How many pages, slides or sheets were seen. A page that yielded
            nothing still counts -- an empty page is the single most important
            signal there is, and dropping it hides the scan.
        spans: Positioned runs, where the extractor knows them. Empty for
            formats that have no geometry, which is why the quality gate treats
            a missing geometry signal as *unknown* rather than as *fine*.
        rung: Name of the extractor that produced this.
        meta: Anything format-specific worth keeping -- a title, a page size.
    """

    blocks: tuple[Block, ...]
    pages: int
    spans: tuple[Span, ...] = ()
    rung: str = ""
    meta: dict[str, str] = field(default_factory=dict)

    def text(self) -> str:
        """The document as text, with boilerplate left out."""
        return "\n\n".join(b.text for b in self.blocks if b.kind != "boilerplate")

    def page_texts(self) -> list[str]:
        """Text per page, boilerplate excluded. Index 0 is page 1."""
        out = ["" for _ in range(self.pages)]
        for block in self.blocks:
            if block.kind == "boilerplate":
                continue
            index = min(max(block.page, 1), self.pages) - 1
            out[index] = f"{out[index]}\n\n{block.text}".strip()
        return out


@dataclass(frozen=True, slots=True)
class Source:
    """Bytes plus what they turned out to be.

    Rungs take this and nothing else. No path, no network, no environment: an
    extractor is a pure function from bytes to a :class:`Reading`, which is what
    makes the ladder testable offline and what keeps the grader honest.
    """

    name: str
    data: bytes
    format: Format = "unknown"

    @property
    def kilobytes(self) -> float:
        return len(self.data) / 1024
