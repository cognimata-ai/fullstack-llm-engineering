"""Generate the fixture corpus Part 06 ingests -- eight documents, from committed text.

**Synthetic, and saying so is the point.** Parts 03 and 05 committed a generator
plus its deterministic output rather than an opaque artefact, for one reason: a
reader with no key, no model and no network has to be able to re-derive every
number the chapter quotes. A folder of binary PDFs dropped into `data/` is not
re-derivable. A script that writes them from text in this file is.

Everything here is stdlib. There is no PDF library, no imaging library and no
office suite in the loop, so the bytes are byte-identical on every machine and
in CI. Regenerate with:

    uv run python parts/part-06-ingestion/data/make_fixtures.py

The corpus is the one the ToC names -- three born-digital PDFs, two scanned
receipts, one two-column paper page, one DOCX -- plus an HTML article, because a
format router that never sees HTML is not a format router.

Each file exists to make one rung of the extraction ladder necessary:

| File | Text layer | What it forces |
|---|---|---|
| `memo.pdf` | clean prose | nothing -- the cheap rung is correct and must be *accepted* |
| `invoice.pdf` | clean, numeric | the gate must not escalate a document that is legitimately number-heavy |
| `report.pdf` | clean, 4 pages | repeated running heads, which chunking hates |
| `receipt-01.pdf` | **none** | escalation to OCR; the page is an image and nothing else |
| `receipt-02.pdf` | present and **wrong** | a bad OCR layer beats no layer at nothing; the gate has to catch garbage that looks like text |
| `paper-two-column.pdf` | clean, wrong **order** | the failure a character-counting gate cannot see |
| `handbook.docx` | n/a | a different extractor entirely -- OOXML is a zip of XML |
| `article.html` | n/a | boilerplate: nav, aside and footer are not the article |

The two receipts also ship a `.ocr.json` **recording** -- the text a working OCR
rung would return, written down at generation time from the same strings that
were rasterised. It is a recording and is labelled as one in its own metadata.
Nothing in this repository claims it is live OCR output; it is what makes the
ladder demonstrable offline, and `REFERENCES.md` says so.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from random import Random

HERE = Path(__file__).parent

A4 = (595, 842)
"""Points. 72 to the inch, so 8.27in x 11.69in."""

MARGIN = 56.0
LEADING = 13.0

ORDER_ID = "ORD-4417"
"""The same order the Part 05 session is about. The corpus is that shop's."""


# --- PDF primitives ---------------------------------------------------------
# A PDF is a header, a list of numbered objects, a cross-reference table of
# their byte offsets, and a trailer pointing at the catalogue. Nothing here is
# clever; it is the smallest thing that produces a file every reader accepts.


def _escape(text: str) -> bytes:
    """A PDF literal string. Backslash first, or the escapes escape each other."""
    raw = text.encode("latin-1", "replace")
    raw = raw.replace(b"\\", b"\\\\")
    raw = raw.replace(b"(", b"\\(").replace(b")", b"\\)")
    return raw


def _stream(extra: bytes, data: bytes) -> bytes:
    """A dictionary plus a Flate-compressed stream, with the length it needs."""
    payload = zlib.compress(data, 9)
    return (
        b"<< "
        + extra
        + b" /Filter /FlateDecode /Length "
        + str(len(payload)).encode()
        + b" >>\nstream\n"
        + payload
        + b"\nendstream"
    )


@dataclass(frozen=True, slots=True)
class Line:
    """One positioned run of text, as the content stream will carry it.

    ``invisible`` emits text render mode 3, which is how every OCR-over-scan
    PDF in the world puts a searchable text layer behind a page image: the
    glyphs are painted with no ink, so the page looks like a photograph and
    still yields text to an extractor.
    """

    x: float
    y: float
    text: str
    font: str = "F1"
    size: float = 10.0
    invisible: bool = False


class Pdf:
    """The smallest PDF writer that produces a file a reader will open."""

    def __init__(self) -> None:
        # 1 is the catalogue and 2 is the page tree; both are patched at the end
        # because they have to name objects that do not exist yet.
        self._objects: list[bytes | None] = [None, None]
        self._pages: list[int] = []

    def reserve(self) -> int:
        self._objects.append(None)
        return len(self._objects)

    def put(self, number: int, body: bytes) -> None:
        self._objects[number - 1] = body

    def add(self, body: bytes) -> int:
        number = self.reserve()
        self.put(number, body)
        return number

    def add_page(self, *, content: bytes, resources: bytes, box: tuple[int, int] = A4) -> int:
        stream = self.add(_stream(b"", content))
        page = self.reserve()
        self._pages.append(page)
        self.put(
            page,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 "
            + f"{box[0]} {box[1]}".encode()
            + b"] /Resources << "
            + resources
            + b" >> /Contents "
            + f"{stream} 0 R".encode()
            + b" >>",
        )
        return page

    def render(self) -> bytes:
        kids = b" ".join(f"{p} 0 R".encode() for p in self._pages)
        self.put(1, b"<< /Type /Catalog /Pages 2 0 R >>")
        self.put(
            2,
            b"<< /Type /Pages /Kids ["
            + kids
            + b"] /Count "
            + str(len(self._pages)).encode()
            + b" >>",
        )
        out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets: list[int] = []
        for number, body in enumerate(self._objects, start=1):
            if body is None:
                raise AssertionError(f"object {number} was reserved and never written")
            offsets.append(len(out))
            out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
        start = len(out)
        out += f"xref\n0 {len(self._objects) + 1}\n".encode()
        out += b"0000000000 65535 f \n"
        for offset in offsets:
            out += f"{offset:010d} 00000 n \n".encode()
        out += b"trailer\n<< /Size " + str(len(self._objects) + 1).encode() + b" /Root 1 0 R >>\n"
        out += f"startxref\n{start}\n%%EOF\n".encode()
        return bytes(out)


def text_ops(lines: list[Line]) -> bytes:
    """Content-stream operators for a list of positioned lines.

    One ``BT``/``ET`` block per line with an explicit text matrix. Real writers
    are cleverer -- they set a leading and emit ``T*`` -- and an extractor has
    to handle both, which is why the reader in ``fsllm.ingest.pdf`` does.
    """
    out = bytearray()
    for line in lines:
        out += b"BT\n"
        if line.invisible:
            out += b"3 Tr\n"
        out += f"/{line.font} {line.size:g} Tf\n".encode()
        out += f"1 0 0 1 {line.x:g} {line.y:g} Tm\n".encode()
        out += b"(" + _escape(line.text) + b") Tj\nET\n"
    return bytes(out)


def wrap(text: str, *, width_pt: float, size: float) -> list[str]:
    """Greedy wrap at the character count Helvetica fits in ``width_pt``.

    Helvetica averages about half its point size per character in running prose.
    That is an approximation and it does not need to be more than one: the
    fixture only has to look like a document, and the extractor never sees it.
    """
    limit = max(8, int(width_pt / (size * 0.5)))
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if len(candidate) > limit and current:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def flow(
    blocks: list[tuple[str, str]],
    *,
    top: float = A4[1] - MARGIN,
    left: float = MARGIN,
    width_pt: float = A4[0] - 2 * MARGIN,
) -> list[Line]:
    """Lay ``(kind, text)`` blocks down the page. Kinds: ``h``, ``p``, ``pre``."""
    lines: list[Line] = []
    y = top
    for kind, text in blocks:
        if kind == "h":
            y -= 6
            lines.append(Line(left, y, text, font="F2", size=13))
            y -= LEADING + 4
        elif kind == "pre":
            for raw in text.splitlines():
                lines.append(Line(left, y, raw, font="F3", size=9))
                y -= 11
            y -= 6
        else:
            for wrapped in wrap(text, width_pt=width_pt, size=10):
                lines.append(Line(left, y, wrapped))
                y -= LEADING
            y -= 6
    return lines


FONTS = b"/Font << /F1 3 0 R /F2 4 0 R /F3 5 0 R >>"
"""Every text page shares three base-14 fonts, which need no embedding."""


def add_base_fonts(pdf: Pdf) -> None:
    """Objects 3, 4 and 5. Reserved in this order so ``FONTS`` can name them."""
    for base in (b"/Helvetica", b"/Helvetica-Bold", b"/Courier"):
        pdf.add(
            b"<< /Type /Font /Subtype /Type1 /BaseFont " + base + b" /Encoding /WinAnsiEncoding >>"
        )


# --- a bitmap font, for the pages that are photographs ----------------------
# The scanned fixtures have to contain an actual raster of actual words, or the
# OCR rung is being asked to read something nobody wrote. Five by seven is the
# smallest grid that is legible, and it fits on one line per glyph.

GLYPHS: dict[str, str] = {
    "A": ".###./#...#/#...#/#####/#...#/#...#/#...#",
    "B": "####./#...#/#...#/####./#...#/#...#/####.",
    "C": ".###./#...#/#..../#..../#..../#...#/.###.",
    "D": "####./#...#/#...#/#...#/#...#/#...#/####.",
    "E": "#####/#..../#..../####./#..../#..../#####",
    "F": "#####/#..../#..../####./#..../#..../#....",
    "G": ".###./#...#/#..../#.###/#...#/#...#/.###.",
    "H": "#...#/#...#/#...#/#####/#...#/#...#/#...#",
    "I": ".###./..#../..#../..#../..#../..#../.###.",
    "J": "..###/...#./...#./...#./...#./#..#./.##..",
    "K": "#...#/#..#./#.#../##.../#.#../#..#./#...#",
    "L": "#..../#..../#..../#..../#..../#..../#####",
    "M": "#...#/##.##/#.#.#/#...#/#...#/#...#/#...#",
    "N": "#...#/##..#/#.#.#/#..##/#...#/#...#/#...#",
    "O": ".###./#...#/#...#/#...#/#...#/#...#/.###.",
    "P": "####./#...#/#...#/####./#..../#..../#....",
    "Q": ".###./#...#/#...#/#...#/#.#.#/#..#./.##.#",
    "R": "####./#...#/#...#/####./#.#../#..#./#...#",
    "S": ".###./#...#/#..../.###./....#/#...#/.###.",
    "T": "#####/..#../..#../..#../..#../..#../..#..",
    "U": "#...#/#...#/#...#/#...#/#...#/#...#/.###.",
    "V": "#...#/#...#/#...#/#...#/#...#/.#.#./..#..",
    "W": "#...#/#...#/#...#/#...#/#.#.#/##.##/#...#",
    "X": "#...#/#...#/.#.#./..#../.#.#./#...#/#...#",
    "Y": "#...#/#...#/.#.#./..#../..#../..#../..#..",
    "Z": "#####/....#/...#./..#../.#.../#..../#####",
    "0": ".###./#...#/#..##/#.#.#/##..#/#...#/.###.",
    "1": "..#../.##../..#../..#../..#../..#../.###.",
    "2": ".###./#...#/....#/...#./..#../.#.../#####",
    "3": "#####/...#./..#../...#./....#/#...#/.###.",
    "4": "...#./..##./.#.#./#..#./#####/...#./...#.",
    "5": "#####/#..../####./....#/....#/#...#/.###.",
    "6": ".###./#..../#..../####./#...#/#...#/.###.",
    "7": "#####/....#/...#./..#../.#.../.#.../.#...",
    "8": ".###./#...#/#...#/.###./#...#/#...#/.###.",
    "9": ".###./#...#/#...#/.####/....#/....#/.###.",
    " ": "...../...../...../...../...../...../.....",
    ".": "...../...../...../...../...../.##../.##..",
    ",": "...../...../...../...../.##../.##../#....",
    ":": "...../.##../.##../...../.##../.##../.....",
    "-": "...../...../...../.###./...../...../.....",
    "/": "....#/....#/...#./..#../.#.../#..../#....",
    "#": ".#.#./.#.#./#####/.#.#./#####/.#.#./.#.#.",
    "*": "...../#.#.#/.###./#####/.###./#.#.#/.....",
    "%": "##..#/##..#/...#./..#../.#.../#..##/#..##",
    "(": "...#./..#../.#.../.#.../.#.../..#../...#.",
    ")": ".#.../..#../...#./...#./...#./..#../.#...",
    "+": "...../..#../..#../#####/..#../..#../.....",
    "=": "...../...../#####/...../#####/...../.....",
    "$": "..#../.####/#.#../.###./..#.#/####./..#..",
}

GLYPH_W, GLYPH_H = 5, 7


class Raster:
    """An 8-bit greyscale page, written a glyph at a time."""

    def __init__(self, width: int, height: int, *, background: int = 238) -> None:
        self.width = width
        self.height = height
        self.pixels = bytearray([background]) * (width * height)

    def dot(self, x: int, y: int, value: int) -> None:
        if 0 <= x < self.width and 0 <= y < self.height:
            self.pixels[y * self.width + x] = value

    def glyph(self, char: str, x: int, y: int, *, scale: int, ink: int) -> None:
        rows = GLYPHS.get(char.upper(), GLYPHS[" "]).split("/")
        for row, bits in enumerate(rows):
            for column, bit in enumerate(bits):
                if bit != "#":
                    continue
                for dy in range(scale):
                    for dx in range(scale):
                        self.dot(x + column * scale + dx, y + row * scale + dy, ink)

    def line(self, text: str, x: int, y: int, *, scale: int = 2, ink: int = 40) -> None:
        for index, char in enumerate(text):
            self.glyph(char, x + index * (GLYPH_W + 1) * scale, y, scale=scale, ink=ink)

    def speckle(self, rng: Random, *, rate: float = 0.004) -> None:
        """What a scanner adds. Seeded, so the bytes are the same every run."""
        for _ in range(int(self.width * self.height * rate)):
            x = rng.randrange(self.width)
            y = rng.randrange(self.height)
            self.dot(x, y, rng.choice((60, 90, 200, 255)))

    def edge_shadow(self, *, depth: int = 26) -> None:
        """The dark band a flatbed leaves down the binding edge."""
        for x in range(depth):
            value = 150 + int(88 * x / depth)
            for y in range(self.height):
                current = self.pixels[y * self.width + x]
                self.pixels[y * self.width + x] = min(current, value)

    def png(self) -> bytes:
        raw = bytearray()
        for y in range(self.height):
            raw.append(0)  # filter type 0, none
            raw += self.pixels[y * self.width : (y + 1) * self.width]
        return _png(self.width, self.height, bytes(raw))

    def image_object(self) -> bytes:
        return _stream(
            b"/Type /XObject /Subtype /Image /Width "
            + str(self.width).encode()
            + b" /Height "
            + str(self.height).encode()
            + b" /ColorSpace /DeviceGray /BitsPerComponent 8",
            bytes(self.pixels),
        )


def _chunk(kind: bytes, payload: bytes) -> bytes:
    body = kind + payload
    return len(payload).to_bytes(4, "big") + body + zlib.crc32(body).to_bytes(4, "big")


def _png(width: int, height: int, raw: bytes) -> bytes:
    header = width.to_bytes(4, "big") + height.to_bytes(4, "big") + bytes([8, 0, 0, 0, 0])
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", header)
        + _chunk(b"IDAT", zlib.compress(raw, 9))
        + _chunk(b"IEND", b"")
    )


# --- the documents ----------------------------------------------------------

MEMO = [
    ("h", "Northgate Electronics -- returns policy"),
    (
        "p",
        "This memo sets out how the returns desk should handle a customer who "
        "asks to send an item back. It applies to every order placed through "
        "the web shop and to telephone orders taken by the support team.",
    ),
    (
        "p",
        "A customer may return any item within thirty days of delivery for a "
        "full refund, provided the item is unused and in its original "
        "packaging. The thirty days run from the delivery scan, not from the "
        "order date, because a parcel that sat in a depot for a week is not the "
        "customer's problem.",
    ),
    (
        "p",
        "Items that arrive damaged are handled differently. Do not ask the "
        "customer to return a damaged item before a replacement is sent; send "
        "the replacement first and collect the damaged one afterwards. A "
        "refund above two hundred pounds must be approved by a supervisor, and "
        "the approval is recorded against the order.",
    ),
    (
        "p",
        "Cables, adapters and consumables under twenty pounds are not worth "
        "collecting. Refund them and tell the customer to keep or recycle the "
        "item. The postage costs more than the stock is worth, and the "
        "instruction to keep it reliably produces a better review than the "
        "instruction to queue at a post office.",
    ),
    (
        "p",
        "Escalate to a human supervisor whenever the customer asks for one, "
        "whenever a refund exceeds two hundred pounds, and whenever the same "
        "order has already been refunded once. Never promise a delivery date "
        "that the carrier has not confirmed.",
    ),
]

INVOICE_ROWS = [
    ("SKU-2201", "USB-C dock, 4K dual output", "1", "89.99", "89.99"),
    ("SKU-1140", "Monitor arm, dual, clamp", "1", "54.50", "54.50"),
    ("SKU-0907", "HDMI cable 2m, braided", "2", "9.99", "19.98"),
    ("SKU-3382", "Cable management tray", "1", "14.00", "14.00"),
    ("SKU-0455", "Desk grommet, 80mm, black", "4", "3.25", "13.00"),
    ("SKU-7712", "Laptop riser, aluminium", "2", "22.00", "44.00"),
    ("SKU-0111", "Delivery, next working day", "1", "4.95", "4.95"),
]

INVOICE_TERMS = (
    "Late payment interest is charged at eight per cent above base rate under "
    "the Late Payment of Commercial Debts Act."
)
"""The sentence that takes the invoice past sixty words.

Not padding. A real invoice carries its payment terms, and the fixture without
them sits at fifty-nine words -- one short of the floor below which the gate's
language check abstains, which would have made the chapter's claim about
prose-tuned thresholds undemonstrable on the corpus it ships.
"""

REPORT_SECTIONS = [
    (
        "Support volume, week 33",
        "Contacts fell four per cent against week 32 and eleven per cent "
        "against the same week last year. The fall is concentrated in delivery "
        "enquiries, which is what the carrier change was supposed to do, and it "
        "is the first week in which that effect is larger than the noise.",
        "Median first response was eleven minutes against a target of fifteen. "
        "The ninety-fifth percentile was fifty-one minutes, which is outside "
        "target and is entirely accounted for by the Tuesday morning incident.",
    ),
    (
        "Where the contacts came from",
        "Delivery enquiries remain the largest single category at thirty-one "
        "per cent, down from thirty-eight. Returns are twenty-two per cent and "
        "flat. Product questions before purchase are seventeen per cent and "
        "rising, which is a sales signal rather than a support cost.",
        "Nine per cent of contacts were customers who had already contacted us "
        "about the same order. That number has not moved in six months and it "
        "is the one worth attacking, because every one of them is a contact we "
        "caused.",
    ),
    (
        "The Tuesday incident",
        "Between 09:10 and 10:40 the order lookup tool returned stale status "
        "for orders placed in the preceding hour. Agents told fourteen "
        "customers that a parcel had not shipped when it had. All fourteen were "
        "contacted again the same day.",
        "The cause was a cache that was not invalidated when the carrier "
        "webhook fired. The fix shipped Wednesday. The lesson is not about the "
        "cache: it is that an agent had no way to tell a stale answer from a "
        "fresh one, and the tool now shows the age of what it returns.",
    ),
    (
        "What we are changing",
        "First, the order lookup tool now reports the age of its data, and "
        "refuses to answer at all when that age exceeds fifteen minutes. "
        "Second, the returns flow for items under twenty pounds no longer asks "
        "the customer to post anything back.",
        "Third, we are writing down the escalation rule rather than leaving it "
        "to judgement. A refund above two hundred pounds, a second refund on "
        "the same order, or any explicit request for a human goes to a "
        "supervisor immediately.",
    ),
]

PAPER_TITLE = "Reading order is not a solved problem"

PAPER_ABSTRACT = (
    "Extracting text from a document is often treated as a solved problem "
    "because the characters are recoverable. We argue that the characters were "
    "never the difficulty. On a two-column page a naive extractor recovers "
    "every glyph and still returns prose that no reader can follow, because it "
    "sorts by vertical position and interleaves the columns line by line."
)

PAPER_LEFT = (
    "The first section of this paper sets out the problem. A page carries a "
    "reading order that is a property of its layout rather than of its "
    "characters, and a text layer records characters together with their "
    "positions but not the order in which a human would read them. Any "
    "extractor therefore has to reconstruct the order, and the cheapest "
    "reconstruction sorts by descending vertical position and then by "
    "horizontal position within a line. On a single-column page that "
    "reconstruction is exactly right. On a page with two columns it is exactly "
    "wrong, and it is wrong in a way that no character-level quality check can "
    "detect, because every character is present and correctly decoded."
)

PAPER_RIGHT = (
    "The second section proposes a test. Cluster the horizontal start "
    "positions of the runs on a page. If the clusters are well separated and "
    "each holds a substantial share of the runs, the page has columns. Then "
    "walk the naive reading order and count how often it crosses between "
    "clusters within a single band of vertical positions. A single-column page "
    "never crosses. A two-column page crosses on almost every line. The test "
    "needs geometry rather than text, which is the argument for an extractor "
    "that reports where it found each run instead of returning a string."
)

RECEIPT_ONE = [
    "NORTHGATE ELECTRONICS",
    "14 BRIDGE STREET",
    "BRISTOL BS1 4TR",
    "VAT 428 7719 03",
    "----------------------------",
    "2026-08-11          14:32",
    "TILL 03      CASHIER SAM",
    "----------------------------",
    "USB-C DOCK 4K         89.99",
    "MONITOR ARM DUAL      54.50",
    "HDMI CABLE 2M          9.99",
    "----------------------------",
    "SUBTOTAL             154.48",
    "VAT 20%               30.90",
    "TOTAL                185.38",
    "----------------------------",
    "CARD ****4417        185.38",
    "AUTH 083112",
    "----------------------------",
    f"ORDER {ORDER_ID}",
    "RETURNS WITHIN 30 DAYS",
    "THANK YOU",
]

RECEIPT_TWO = [
    "NORTHGATE ELECTRONICS",
    "UNIT 7 CANAL ROAD",
    "BRISTOL BS2 0RA",
    "VAT 428 7719 03",
    "----------------------------",
    "2026-08-19          09:07",
    "TILL 01      CASHIER RAY",
    "----------------------------",
    "CABLE TRAY 600MM      14.00",
    "HDMI CABLE 2M          9.99",
    "----------------------------",
    "SUBTOTAL              23.99",
    "VAT 20%                4.80",
    "TOTAL                 28.79",
    "----------------------------",
    "CASH                  30.00",
    "CHANGE                 1.21",
    "----------------------------",
    "ORDER ORD-4482",
    "RETURNS WITHIN 30 DAYS",
    "THANK YOU",
]

BAD_OCR = {
    "0": "O",
    "1": "l",
    "5": "S",
    "8": "B",
    "O": "0",
    "S": "5",
    "-": "~",
}
"""The substitutions a cheap OCR pass makes, applied to receipt two's text layer.

Every one of these is a confusion between glyphs that look alike at low
resolution. The result reads as text to anything counting characters, and as
nonsense to anything counting words.
"""


def degrade(line: str, rng: Random) -> str:
    """Rewrite a line the way a poor OCR engine would have read it."""
    out: list[str] = []
    for char in line:
        if char in BAD_OCR and rng.random() < 0.55:
            out.append(BAD_OCR[char])
        elif char == " " and rng.random() < 0.06:
            out.append("")
        elif char.isalpha() and rng.random() < 0.07:
            out.append(rng.choice("rnclii"))
        else:
            out.append(char)
    return "".join(out)


# --- builders ---------------------------------------------------------------


def build_memo() -> bytes:
    pdf = Pdf()
    add_base_fonts(pdf)
    pdf.add_page(content=text_ops(flow(MEMO)), resources=FONTS)
    return pdf.render()


def build_invoice() -> bytes:
    columns = (MARGIN, MARGIN + 78, MARGIN + 300, MARGIN + 350, MARGIN + 420)
    lines: list[Line] = [
        Line(MARGIN, 780, "Northgate Electronics Ltd", font="F2", size=14),
        Line(MARGIN, 762, "14 Bridge Street, Bristol BS1 4TR -- VAT 428 7719 03"),
        Line(MARGIN, 726, "INVOICE", font="F2", size=13),
        Line(MARGIN, 708, f"Invoice INV-90114     Order {ORDER_ID}     Issued 2026-08-11"),
        Line(MARGIN, 692, "Terms: 30 days net.  Due 2026-09-10."),
    ]
    y = 656.0
    for label, x in zip(("SKU", "Description", "Qty", "Unit", "Amount"), columns, strict=True):
        lines.append(Line(x, y, label, font="F2", size=10))
    y -= LEADING
    for sku, description, qty, unit, amount in INVOICE_ROWS:
        for value, x in zip((sku, description, qty, unit, amount), columns, strict=True):
            lines.append(Line(x, y, value))
        y -= LEADING
    y -= 8
    for label, amount in (
        ("Subtotal", "240.42"),
        ("VAT at 20%", "48.08"),
        ("Total due", "288.50"),
    ):
        lines.append(Line(columns[3], y, label, font="F2" if label == "Total due" else "F1"))
        lines.append(Line(columns[4], y, amount, font="F2" if label == "Total due" else "F1"))
        y -= LEADING
    lines.append(
        Line(MARGIN, y - 20, "Payment by bank transfer to 20-45-11 / 6640 2288, quoting INV-90114.")
    )
    for offset, wrapped in enumerate(wrap(INVOICE_TERMS, width_pt=A4[0] - 2 * MARGIN, size=10)):
        lines.append(Line(MARGIN, y - 36 - offset * LEADING, wrapped))
    pdf = Pdf()
    add_base_fonts(pdf)
    pdf.add_page(content=text_ops(lines), resources=FONTS)
    return pdf.render()


def build_report() -> bytes:
    pdf = Pdf()
    add_base_fonts(pdf)
    for number, (heading, first, second) in enumerate(REPORT_SECTIONS, start=1):
        lines = [
            # The running head and foot are identical on every page. Nobody
            # reading the report notices them; every chunker does.
            Line(MARGIN, 800, "Northgate Electronics -- Support operations review", size=8),
            Line(MARGIN, 40, "Confidential -- internal circulation only", size=8),
            Line(A4[0] - MARGIN - 40, 40, f"Page {number} of {len(REPORT_SECTIONS)}", size=8),
        ]
        lines += flow([("h", heading), ("p", first), ("p", second)], top=760)
        pdf.add_page(content=text_ops(lines), resources=FONTS)
    return pdf.render()


def build_paper() -> bytes:
    """A two-column page whose content stream is written column by column.

    Which is what a typesetter produces, and it is *not* what makes the naive
    extractor fail. The extractor fails because it sorts the runs by vertical
    position -- so the stream order is irrelevant and the interleave happens
    however the file was written.
    """
    gutter = 26.0
    column_width = (A4[0] - 2 * MARGIN - gutter) / 2
    lines: list[Line] = [
        Line(MARGIN, 780, PAPER_TITLE, font="F2", size=14),
        Line(MARGIN, 760, "A. Okonjo and R. Vasquez -- Northgate Research Note 11", size=9),
    ]
    y = 730.0
    lines.append(Line(MARGIN, y, "Abstract", font="F2", size=10))
    y -= LEADING
    for wrapped in wrap(PAPER_ABSTRACT, width_pt=A4[0] - 2 * MARGIN, size=9):
        lines.append(Line(MARGIN, y, wrapped, size=9))
        y -= 11.5
    body_top = y - 22
    for index, (heading, text) in enumerate(
        (("1  The problem", PAPER_LEFT), ("2  A test", PAPER_RIGHT))
    ):
        x = MARGIN + index * (column_width + gutter)
        cursor = body_top
        lines.append(Line(x, cursor, heading, font="F2", size=10))
        cursor -= LEADING
        for wrapped in wrap(text, width_pt=column_width, size=9):
            lines.append(Line(x, cursor, wrapped, size=9))
            cursor -= 11.5
    pdf = Pdf()
    add_base_fonts(pdf)
    pdf.add_page(content=text_ops(lines), resources=FONTS)
    return pdf.render()


def raster_receipt(rows: list[str], *, seed: int) -> Raster:
    page = Raster(600, 800)
    rng = Random(seed)
    y = 60
    for row in rows:
        page.line(row, 70, y, scale=3, ink=45 if not row.startswith("-") else 110)
        y += 32
    page.edge_shadow()
    page.speckle(rng)
    return page


def build_scan(page: Raster, *, text_layer: list[str] | None = None) -> bytes:
    """A page that is a photograph, optionally with an invisible text layer."""
    pdf = Pdf()
    add_base_fonts(pdf)
    image = pdf.add(page.image_object())
    box = (page.width // 2, page.height // 2)
    content = bytearray(f"q {box[0]} 0 0 {box[1]} 0 0 cm /Im1 Do Q\n".encode())
    if text_layer is not None:
        y = box[1] - 30.0
        content += text_ops(
            [
                Line(35, y - index * 16.0, row, size=9, invisible=True)
                for index, row in enumerate(text_layer)
            ]
        )
    pdf.add_page(
        content=bytes(content),
        resources=FONTS + b" /XObject << /Im1 " + f"{image} 0 R".encode() + b" >>",
        box=box,
    )
    return pdf.render()


DOCX_CONTENT_TYPES = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
<Default Extension="xml" ContentType="application/xml"/>
<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
</Types>"""

DOCX_RELS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>"""

HANDBOOK = [
    ("Heading1", "Support handbook -- escalation"),
    (
        "Normal",
        "This section is the authority on when a support agent must hand a "
        "conversation to a supervisor. It is deliberately short, because a "
        "rule nobody can recall is a rule nobody follows.",
    ),
    ("Heading2", "Always escalate"),
    ("Normal", "The customer asks for a human. There is no second condition; asking is enough."),
    ("Normal", "A refund would exceed two hundred pounds, at any point in the conversation."),
    ("Normal", "The same order has already been refunded once."),
    ("Heading2", "Never do without approval"),
    (
        "Normal",
        "Promise a delivery date the carrier has not confirmed. A date that "
        "slips costs more goodwill than an honest 'I do not know yet'.",
    ),
    (
        "Normal",
        "Cancel an order that has already been picked. Picked stock is out of "
        "the warehouse system and a cancellation strands it.",
    ),
    ("Heading2", "Record it"),
    (
        "Normal",
        f"Every escalation is recorded against the order -- for example {ORDER_ID} "
        "-- with the reason and the supervisor who took it. An escalation that "
        "is not recorded did not happen, and the next agent starts from nothing.",
    ),
]


def build_docx() -> bytes:
    """A .docx is a zip of XML. That is the whole format, for our purposes.

    Written by hand rather than by an office suite because an office suite
    stamps a creation timestamp and a document id into the package, and a
    fixture that changes every time it is regenerated is not a fixture.
    """
    body = []
    for style, text in HANDBOOK:
        escaped = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        body.append(
            f'<w:p><w:pPr><w:pStyle w:val="{style}"/></w:pPr>'
            f'<w:r><w:t xml:space="preserve">{escaped}</w:t></w:r></w:p>'
        )
    document = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:body>" + "".join(body) + "</w:body></w:document>"
    )
    from io import BytesIO

    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, payload in (
            ("[Content_Types].xml", DOCX_CONTENT_TYPES),
            ("_rels/.rels", DOCX_RELS),
            ("word/document.xml", document),
        ):
            info = zipfile.ZipInfo(name, date_time=(2026, 8, 11, 9, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o600 << 16
            archive.writestr(info, payload)
    return buffer.getvalue()


ARTICLE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Why we changed carrier | Northgate Electronics</title>
<style>body { font-family: sans-serif; }</style>
<script>window.analytics = {track: function () {}};</script>
</head>
<body>
<nav><ul><li><a href="/">Home</a></li><li><a href="/blog">Blog</a></li>
<li><a href="/support">Support</a></li><li><a href="/basket">Basket (0)</a></li></ul></nav>
<header><h1>Why we changed carrier</h1>
<p class="byline">Posted 2026-08-14 by the operations team</p></header>
<article>
<p>Nine per cent of our support contacts last quarter were customers asking
where a parcel was. That is not a support problem. It is a delivery problem
arriving at the support desk, and the only durable fix is upstream.</p>
<h2>What we measured</h2>
<p>We tracked every order for six weeks and recorded three numbers: the time
from dispatch to first carrier scan, the number of scans between dispatch and
delivery, and the number of support contacts the order generated. The third
number correlates with the second far more strongly than with the first.</p>
<p>An order with four or more scans generated a contact about twelve per cent
of the time. An order with two generated one about three per cent of the time.
Customers do not mind a parcel taking three days. They mind not knowing.</p>
<h2>What we changed</h2>
<p>The new carrier scans less often and tells us more each time, and the
tracking page now shows an expected window rather than a status word. Delivery
enquiries have fallen by a fifth since the change, and they were already the
largest single category of contact.</p>
<blockquote>We are not promising faster delivery. We are promising that you
will know where your parcel is.</blockquote>
</article>
<aside><h3>Related</h3><ul><li><a href="/blog/returns">Our returns policy</a></li>
<li><a href="/blog/warehouse">Inside the warehouse</a></li></ul></aside>
<footer><p>Northgate Electronics Ltd, 14 Bridge Street, Bristol BS1 4TR.
VAT 428 7719 03. &copy; 2026. All rights reserved.</p>
<p><a href="/privacy">Privacy</a> | <a href="/terms">Terms</a></p></footer>
</body>
</html>
"""


# --- writing it out ---------------------------------------------------------


def main() -> int:
    receipt_one = raster_receipt(RECEIPT_ONE, seed=11)
    receipt_two = raster_receipt(RECEIPT_TWO, seed=19)
    ocr_rng = Random(7)
    receipt_two_layer = [degrade(row, ocr_rng) for row in RECEIPT_TWO]

    files: dict[str, bytes] = {
        "memo.pdf": build_memo(),
        "invoice.pdf": build_invoice(),
        "report.pdf": build_report(),
        "paper-two-column.pdf": build_paper(),
        "receipt-01.pdf": build_scan(receipt_one),
        "receipt-02.pdf": build_scan(receipt_two, text_layer=receipt_two_layer),
        "receipt-01.png": receipt_one.png(),
        "receipt-02.png": receipt_two.png(),
        "handbook.docx": build_docx(),
        "article.html": ARTICLE.encode("utf-8"),
    }

    # The OCR recordings. Written from the same strings that were rasterised,
    # so they are ground truth by construction -- and a recording, not a run.
    for name, rows in (("receipt-01", RECEIPT_ONE), ("receipt-02", RECEIPT_TWO)):
        files[f"{name}.ocr.json"] = (
            json.dumps(
                {
                    "synthetic": True,
                    "recorded": True,
                    "source": f"{name}.pdf",
                    "note": (
                        "Ground truth for the scanned page, written down when the page was "
                        "rasterised. This is a recording so the ladder can be demonstrated "
                        "offline. It is not the output of an OCR engine and nothing in this "
                        "repository claims that it is."
                    ),
                    "pages": ["\n".join(rows)],
                },
                indent=2,
            )
            + "\n"
        ).encode("utf-8")

    manifest = {
        "synthetic": True,
        "generator": "make_fixtures.py",
        "note": (
            "Every file here is generated from text in the generator, with the "
            "standard library and nothing else, so it is byte-identical on any "
            "machine. No file was produced by an office suite, a scanner or an "
            "OCR engine."
        ),
        "files": {},
    }
    for name in sorted(files):
        payload = files[name]
        (HERE / name).write_bytes(payload)
        manifest["files"][name] = {
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
    (HERE / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    for name in sorted(files):
        print(f"  {name:24} {len(files[name]):>8,} bytes")
    print(f"  {'manifest.json':24} {(HERE / 'manifest.json').stat().st_size:>8,} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
