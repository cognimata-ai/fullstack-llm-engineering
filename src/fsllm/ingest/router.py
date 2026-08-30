"""``ingest(path_or_url) -> Document`` -- the front door for everything downstream.

Nothing in the audited pool has this. Every repository in the pool either
assumes PDFs or assumes text, picks its parser from the file extension, and
returns a string. Three mistakes, and this module is the three fixes:

**The extension is a claim; the bytes are evidence.** :func:`sniff` reads magic
bytes and, for zip-based Office files, the parts inside the archive. A ``.pdf``
that is really an HTML error page is what you get when a download failed and
nobody checked the status code, and it is a file that produces zero characters
and no exception from every PDF library there is.

**One interface, many formats.** A router that dispatches to the right extractor
means the chunker in Part 07 has one input shape, not six.

**A string is not enough.** :class:`Document` carries the blocks, their pages,
which rung produced them, what every rung was measured at, what it cost, and
whether the result is trustworthy. The last one is the difference between a
pipeline that indexes a bad extraction and one that quarantines it.

    >>> from fsllm.ingest import ingest
    >>> doc = ingest("handbook.docx")               # doctest: +SKIP
    >>> doc.ok, doc.extractor, doc.text()[:40]      # doctest: +SKIP
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from fsllm.errors import ConfigError, ExtractError
from fsllm.ingest import markup, ooxml, pdf
from fsllm.ingest.ladder import (
    LAYOUT_FIXES,
    Attempt,
    LadderRun,
    Rung,
    recorded_ocr,
    run_ladder,
)
from fsllm.ingest.quality import ExtractPolicy, Quality, assess, decide
from fsllm.ingest.types import Block, Format, Reading, Source

_MAGIC: tuple[tuple[bytes, Format], ...] = (
    (b"%PDF", "pdf"),
    (b"\x89PNG\r\n\x1a\n", "image"),
    (b"\xff\xd8\xff", "image"),
    (b"GIF87a", "image"),
    (b"GIF89a", "image"),
    (b"BM", "image"),
    (b"II*\x00", "image"),
    (b"MM\x00*", "image"),
)

_HTML_HINTS = (b"<!doctype html", b"<html", b"<head", b"<body", b"<?xml-stylesheet")

_TEXT_EXTENSIONS: dict[str, Format] = {
    ".md": "markdown",
    ".markdown": "markdown",
    ".txt": "text",
    ".text": "text",
    ".log": "text",
    ".csv": "text",
}


def sniff(name: str, data: bytes) -> Format:
    """What the bytes actually are.

    Args:
        name: File name or URL. Used only where the bytes genuinely cannot
            decide -- Markdown and plain text are the same bytes.
        data: The file. The first few hundred bytes settle almost everything;
            the whole thing is needed only for zip archives, whose type is a
            property of what is inside them.

    Returns:
        A :data:`~fsllm.ingest.types.Format`. ``"unknown"`` when the bytes are
        not text and match nothing -- which is a fine answer and much better
        than guessing from ``.dat``.

    Note:
        A zip archive is where the extension is least trustworthy and least
        necessary: ``docx``, ``pptx`` and ``xlsx`` are the same container and
        differ by which parts they hold, so the archive can simply be asked.
    """
    head = data[:2048]
    for magic, fmt in _MAGIC:
        if data.startswith(magic):
            return fmt
    if data.startswith(b"PK\x03\x04"):
        kind = ooxml.kind_of(data)
        if kind in ("docx", "pptx", "xlsx"):
            return kind  # type: ignore[return-value]
        return "unknown"
    lowered = head.lstrip().lower()
    if any(lowered.startswith(hint) for hint in _HTML_HINTS) or b"<html" in lowered:
        return "html"
    try:
        head.decode("utf-8")
    except UnicodeDecodeError:
        return "unknown"
    suffix = Path(name.split("?", 1)[0]).suffix.lower()
    if suffix in (".html", ".htm", ".xhtml"):
        return "html"
    return _TEXT_EXTENSIONS.get(suffix, "text")


def _pdf_text_layer(source: Source) -> Reading:
    return pdf.text_layer(source.data)


def _pdf_layout(source: Source) -> Reading:
    return pdf.layout(source.data)


def _by_format(fmt: Format) -> Callable[[Source], Reading]:
    table: dict[Format, Callable[[bytes], Reading]] = {
        "docx": ooxml.docx,
        "pptx": ooxml.pptx,
        "xlsx": ooxml.xlsx,
        "html": markup.html,
        "markdown": markup.markdown,
        "text": markup.plain,
    }
    reader = table[fmt]

    def extract(source: Source) -> Reading:
        return reader(source.data)

    return extract


LAYOUT_PAGE_USD = 0.0
"""The layout rung costs CPU, not money. Ordering by price still puts it second.

Two rungs at the same price sort stably, so declaration order decides -- which
is why :func:`default_rungs` declares the text layer first. A ladder that put
them the other way round would run the expensive-in-CPU rung on every clean
page and never notice, because nothing would be billed for it. Cost is not the
only resource, and price is the only one the ladder can see.
"""


def default_rungs(
    fmt: Format,
    *,
    recordings: Mapping[str, Sequence[str]] | None = None,
    extra: Sequence[Rung] = (),
) -> list[Rung]:
    """The rungs that apply to one format, cheapest first.

    PDFs get the full ladder -- text layer, layout, then OCR if a recording or
    another top rung is supplied. Every other format gets exactly one rung,
    because for them extraction is not a reconstruction: either the archive has
    the part or the file is not what it claimed, and escalating cannot conjure
    a ``word/document.xml``.
    """
    rungs: list[Rung] = []
    if fmt == "pdf":
        rungs = [
            Rung(
                "pdf-text-layer",
                _pdf_text_layer,
                cost_per_page_usd=0.0,
                formats=("pdf",),
                note="whatever the text layer says, in naive reading order",
            ),
            Rung(
                "pdf-layout",
                _pdf_layout,
                cost_per_page_usd=LAYOUT_PAGE_USD,
                formats=("pdf",),
                fixes=LAYOUT_FIXES,
                note="cluster runs into columns, then read each column",
            ),
        ]
    elif fmt in ("docx", "pptx", "xlsx", "html", "markdown", "text"):
        rungs = [Rung(fmt, _by_format(fmt), formats=(fmt,), note=f"the one {fmt} reader")]
    if recordings:
        rungs.append(recorded_ocr(recordings))
    rungs.extend(extra)
    return rungs


@dataclass(frozen=True, slots=True)
class Document:
    """What ``ingest`` returns: the text, where it came from, and whether to trust it.

    Attributes:
        source: The path or URL it was read from.
        format: What the bytes turned out to be, which is not always what the
            name said.
        blocks: The content, in reading order, with page provenance.
        pages: Pages, slides or sheets.
        extractor: Which rung produced the accepted reading.
        quality: The measurement the gate acted on.
        ok: **Whether this document is safe to index.** ``False`` means every
            rung failed the gate and this is the best of a bad set. A pipeline
            that ignores this field is a pipeline that will answer questions
            from OCR garbage, confidently, with a citation.
        attempts: Every rung the ladder considered, and what happened.
        cost_usd: What reading this document cost.
        meta: Format-specific extras -- an HTML title, for instance.
    """

    source: str
    format: Format
    blocks: tuple[Block, ...]
    pages: int
    extractor: str
    quality: Quality
    ok: bool
    attempts: tuple[Attempt, ...] = ()
    cost_usd: float = 0.0
    meta: dict[str, str] = field(default_factory=dict)

    def text(self) -> str:
        """The document as text, boilerplate excluded."""
        return "\n\n".join(b.text for b in self.blocks if b.kind != "boilerplate")

    @property
    def boilerplate(self) -> tuple[Block, ...]:
        """What was extracted correctly and is not the document."""
        return tuple(b for b in self.blocks if b.kind == "boilerplate")

    def summarise(self) -> str:
        state = "ok" if self.ok else "UNRESOLVED"
        return (
            f"{Path(self.source).name:24} {self.format:9} {self.extractor or '-':16} "
            f"{state:11} {self.pages:>2}p {len(self.text()):>6} chars ${self.cost_usd:.4f}"
        )


def _empty_quality() -> Quality:
    return assess(Reading((), pages=0))


def ingest(
    source: str | Path,
    *,
    policy: ExtractPolicy | None = None,
    rungs: Sequence[Rung] | None = None,
    recordings: Mapping[str, Sequence[str]] | None = None,
    fetch: Callable[[str], bytes] | None = None,
    data: bytes | None = None,
) -> Document:
    """Read a document from a path or a URL, whatever format it turns out to be.

    Args:
        source: A filesystem path, or an ``http``/``https`` URL.
        policy: Gate thresholds and the per-document cost ceiling.
        rungs: Override the ladder entirely. Defaults to
            :func:`default_rungs` for the sniffed format.
        recordings: Source name to page texts, for the recorded OCR rung. See
            :func:`~fsllm.ingest.ladder.recorded_ocr`.
        fetch: ``url -> bytes``. **Required for a URL**, and deliberately not
            defaulted to a real HTTP client: a library that reaches the network
            because a string began with ``https`` is a library you cannot test
            offline, and Part 30 will have things to say about one that follows
            a URL a document handed it.
        data: Skip reading entirely and ingest these bytes, using ``source`` as
            the name. For tests, and for bytes you already have in hand.

    Returns:
        A :class:`Document`. Check ``ok`` before indexing it.

    Raises:
        ConfigError: A URL was given with no ``fetch``.
        ExtractError: The file does not exist, or nothing can read it at all.
    """
    name = str(source)
    if data is None:
        if name.startswith(("http://", "https://")):
            if fetch is None:
                raise ConfigError(
                    "ingest() was given a URL but no fetch= callable. Network access is "
                    "opt-in here: pass the client you want used."
                )
            data = fetch(name)
        else:
            path = Path(source)
            if not path.is_file():
                raise ExtractError(f"no such file: {path}")
            data = path.read_bytes()

    fmt = sniff(name, data)
    key = Path(name).name
    ladder = list(rungs) if rungs is not None else default_rungs(fmt, recordings=recordings)
    if not ladder:
        raise ExtractError(
            f"{key} sniffed as {fmt!r} and no rung handles that format. "
            "Pass rungs= if you have a reader for it."
        )
    run: LadderRun = run_ladder(Source(key, data, fmt), ladder, policy)
    reading = run.reading
    if reading is None:
        quality = _empty_quality()
        return Document(
            source=name,
            format=fmt,
            blocks=(),
            pages=0,
            extractor="",
            quality=quality,
            ok=False,
            attempts=run.attempts,
            cost_usd=run.cost_usd,
        )
    quality = assess(reading)
    return Document(
        source=name,
        format=fmt,
        blocks=reading.blocks,
        pages=reading.pages,
        extractor=reading.rung,
        quality=quality,
        ok=run.accepted,
        attempts=run.attempts,
        cost_usd=run.cost_usd,
        meta=dict(reading.meta),
    )


def why(document: Document, policy: ExtractPolicy | None = None) -> str:
    """One line saying whether to trust this document, and why not if not."""
    verdict = decide(document.quality, policy)
    if document.ok:
        return f"accepted by {document.extractor}: {verdict.reason}"
    return f"UNRESOLVED after {len(document.attempts)} attempt(s): {verdict.reason}"


__all__ = ["Document", "default_rungs", "ingest", "sniff", "why"]
