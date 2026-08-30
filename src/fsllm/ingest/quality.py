"""The quality gate: is this extraction good enough, and if not, why not.

Extraction fails in four ways and only one of them is loud:

1. **Nothing came out.** The page is a photograph. Obvious, and the easiest to
   handle -- ``chars_per_page`` near zero says it.
2. **Something came out and it is garbage.** A cheap OCR pass ran over a noisy
   scan years ago and left a text layer of ``T0TAL`` and ``l85,38`` and stray
   pipes. Every character-counting check passes.
3. **Everything came out and the order is wrong.** A two-column page extracts
   every glyph correctly and reads as nonsense. No text-only metric can see it.
4. **Everything came out and some of it is not the document.** Navigation,
   cookie banners, running heads. Correct extraction of the wrong content.

So the gate is five text metrics and one geometric one, and the geometric one
is not optional garnish: case 3 is invisible without it. That is the argument
for an extractor that reports positions rather than a string.

**A gate has to be cheap to be worth having.** Everything here is a pass over
the text and a sort of the line positions -- no model call, no network, and no
tokenizer. A gate that costs what the escalation costs is not a gate.

The thresholds in :class:`ExtractPolicy` were measured on this part's fixture
corpus and set with margin, not chosen from taste. The measurement, and the two
that had to move, are in the chapter.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from itertools import pairwise
from statistics import median
from typing import Literal

from fsllm.ingest.types import Reading, Span

_FUNCTION_WORDS = """
a an the and or but if then than that this these those of in on at to for with
from by as is are was were be been being it its they them their we our you your
he she his her not no nor so such can could will would shall should may might
must do does did have has had there where when which who whom what while
because about after before between into through during under over up down out
off again further once all any both each few more most other some only own same
too very
"""

FUNCTION_WORDS: frozenset[str] = frozenset(_FUNCTION_WORDS.split())
"""The words English prose cannot avoid.

Roughly a third of the tokens in running English are on this list. Mojibake,
CID soup and OCR garbage score near zero because they are not English, whatever
else they are. A legitimately number-heavy document -- an invoice, a receipt, a
price list -- also scores low, which is exactly why the threshold that uses this
has to be set at the level a *table* survives rather than the level *prose*
sits at. See the chapter: the invoice is the fixture that keeps this honest.
"""

_ALLOWED_PUNCTUATION = set(" \n\t.,:;!?()[]{}'\"-–—/\\&%$£€@#*+=<>°§")  # noqa: RUF001
"""Characters that are legitimately in documents, so their presence proves nothing."""

_JUNK = set("|_~`^¬«»¤¦©®±µ¶·¸¹º½¾¿×÷ˆ˜›‹•‡†")  # noqa: RUF001
"""What a cheap OCR pass emits when it reads specks, rules and paper edges as ink.

The lookalikes are deliberate and are why this line needs a ``noqa``: a tilde is
a dash the scanner misread, a pipe is the edge of a table rule, and a bullet is a
speck of dust. Every one of them is a character a human would not have typed.
"""

_TOKEN = re.compile(r"[^\s]+")
_WORD = re.compile(r"[A-Za-z']+")

LINE_TOLERANCE = 2.5
"""Points. Two spans within this vertical distance are on the same line."""

MIN_COLUMN_RUN = 25
"""Median characters per run for a cluster of runs to be a text column.

The test that stops a table being mistaken for a two-column layout. Both look
identical to a clustering of horizontal positions -- runs on the left, runs on
the right, at the same heights -- and they differ in what the runs *are*. A
column holds lines of prose; a table holds cells. Fifty characters against five.
"""


@dataclass(frozen=True, slots=True)
class Quality:
    """What an extraction looks like, measured.

    Every field is a rate in ``[0, 1]`` except ``pages``, ``chars``,
    ``chars_per_page`` and ``columns``, so a threshold reads the same way
    wherever it appears.

    Attributes:
        pages: Pages, slides or sheets seen.
        chars: Characters of non-boilerplate text.
        words: Alphabetic tokens of more than one character. Small enough and
            the language checks below stop meaning anything, which is a fact
            about the metric rather than about the document.
        chars_per_page: The scanned-document detector. A born-digital page of
            prose runs 1,500-3,500; a page image runs 0.
        empty_page_rate: Share of pages that yielded nothing. One empty page in
            a report is a divider; half of them is a scan.
        alpha_rate: Share of non-space characters that are letters or digits.
            Collapses on binary garbage and on mojibake.
        function_word_rate: Share of alphabetic tokens that are in
            :data:`FUNCTION_WORDS`. Prose runs 0.30-0.45; garbage runs near 0.
        junk_rate: Share of characters that are neither alphanumeric nor
            ordinary punctuation. The strongest single signal of a bad OCR
            layer, and near zero in anything a human typed.
        long_token_rate: Share of tokens over 15 characters that contain a
            letter or digit. Catches lost word spacing, which is what a text
            layer does when the font has no usable space glyph -- and ignores
            rules and separators, which are long by design.
        columns: Text columns detected from geometry. ``0`` means there was no
            geometry to look at -- *unknown*, not *one*.
        interleave_rate: Share of adjacent steps in *this reading's* order that
            cross between columns. Near zero when the rung read the columns in
            turn, and near one when it sorted by height and glued the two
            columns together line by line.
    """

    pages: int
    chars: int
    words: int
    chars_per_page: float
    empty_page_rate: float
    alpha_rate: float
    function_word_rate: float
    junk_rate: float
    long_token_rate: float
    columns: int
    interleave_rate: float

    @property
    def score(self) -> float:
        """One number in ``[0, 1]``, for ranking two readings of the same file.

        Deliberately *not* what :func:`decide` uses. A composite score is the
        right tool for "which of these two attempts was better" and the wrong
        tool for "is this good enough", because averaging lets a page with no
        text at all pass on the strength of its punctuation.
        """
        density = min(1.0, self.chars_per_page / 900)
        order = 1.0 - self.interleave_rate
        return round(
            0.35 * density
            + 0.20 * (1.0 - self.empty_page_rate)
            + 0.15 * self.alpha_rate
            + 0.10 * min(1.0, self.function_word_rate / 0.25)
            + 0.10 * (1.0 - min(1.0, self.junk_rate * 10))
            + 0.10 * order,
            4,
        )

    def summarise(self) -> str:
        """One line for a log or a notebook cell."""
        return (
            f"{self.pages}p {self.chars:>6} chars "
            f"({self.chars_per_page:>6.0f}/page) "
            f"alpha {self.alpha_rate:.2f} fn {self.function_word_rate:.2f} "
            f"junk {self.junk_rate:.3f} cols {self.columns} "
            f"interleave {self.interleave_rate:.2f} score {self.score:.2f}"
        )


@dataclass(frozen=True, slots=True)
class ExtractPolicy:
    """When an extraction is good enough, and what may be spent proving it.

    Thresholds are deliberately loose. A gate tuned to prose escalates every
    invoice, and escalation is the expensive branch -- a false escalation costs
    real money on every document that did not need it, forever, and nothing
    reports it. Tune this against a corpus, not against a paragraph.
    """

    min_chars_per_page: int = 120
    max_empty_page_rate: float = 0.34
    min_alpha_rate: float = 0.50
    min_function_word_rate: float = 0.02
    max_junk_rate: float = 0.02
    max_long_token_rate: float = 0.03
    max_interleave_rate: float = 0.25

    min_words_for_language: int = 60
    """Below this many words, the function-word check abstains.

    A rate computed over twenty-eight tokens is not a measurement. A receipt is
    twenty-eight tokens, almost none of them English, and it is *correctly*
    extracted -- so a language check applied to it fails a document that is
    fine, and a threshold low enough to let it pass is too low to catch
    anything. The fix is not a lower threshold. It is knowing when the metric
    does not apply, and saying so rather than guessing.
    """

    max_cost_usd: float = 0.50
    """Ceiling for one document's whole ladder. Checked *before* a rung runs."""

    def prose(self) -> ExtractPolicy:
        """The same policy tuned for running text.

        Useful when you know the corpus is prose. Ruinous when you are wrong,
        which is the point the chapter makes with the invoice.
        """
        return replace(self, min_function_word_rate=0.20, min_chars_per_page=400)


Action = Literal["accept", "escalate", "reject"]


@dataclass(frozen=True, slots=True)
class Verdict:
    """What to do with an extraction, and why.

    Attributes:
        action: ``accept`` -- use it and stop. ``escalate`` -- a better
            extractor would plausibly fix this, so climb. ``reject`` -- this is
            not a document we can read, and climbing will not help.
        reason: One sentence a human can act on. Never a bare code: the
            operator reading a log at 3am is the user of this field.
        failed: Names of the checks that failed, for a machine to group on.
    """

    action: Action
    reason: str
    failed: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return self.action == "accept"


# --- measuring --------------------------------------------------------------


def group_lines(spans: tuple[Span, ...] | list[Span], *, page: int) -> list[list[Span]]:
    """One page's spans, grouped into lines and sorted in naive reading order.

    Descending ``y`` then ascending ``x`` -- which is what every cheap extractor
    does, and what makes a two-column page come out interleaved. Each group is
    itself sorted left to right, so ``group[0].x`` is the line's left edge.
    """
    on_page = sorted(
        (s for s in spans if s.page == page and s.text.strip()),
        key=lambda s: (-s.y, s.x),
    )
    grouped: list[list[Span]] = []
    for span in on_page:
        if grouped and abs(grouped[-1][0].y - span.y) <= LINE_TOLERANCE:
            grouped[-1].append(span)
        else:
            grouped.append([span])
    return [sorted(group, key=lambda s: s.x) for group in grouped]


def lines_of(spans: tuple[Span, ...] | list[Span], *, page: int) -> list[tuple[float, float, str]]:
    """The same lines as ``(y, x_start, text)``, for code that wants no geometry."""
    return [
        (group[0].y, group[0].x, " ".join(s.text.strip() for s in group))
        for group in group_lines(spans, page=page)
    ]


def columns_of(groups: list[list[Span]]) -> tuple[int, float]:
    """Detect text columns on one page, and how badly the naive order interleaves.

    Three tests, and each one exists because a real document defeats the two
    before it:

    1. **A gutter.** The widest gap between neighbouring run positions has to be
       a real share of the page's text width. Rules out ordinary indentation.
    2. **Runs, not cells.** Both sides must hold runs of *prose* length. An
       invoice's line items cluster left and right at the same heights exactly
       like a two-column page, and differ in that its cells are five characters
       long and a column's lines are fifty.
    3. **Occupied together.** Both sides must carry text at the same heights,
       down most of the page. A totals block sits far right on rows nothing else
       occupies; a second column occupies the same rows as the first throughout.

    Args:
        groups: The page's lines, each a list of runs sorted left to right --
            what :func:`group_lines` returns.

    Returns:
        ``(columns, gutter)``. Columns is 1 or 2; a genuinely three-column page
        is rare enough that detecting it costs more than missing it. The gutter
        is the horizontal position the columns divide at, which
        :func:`interleave_of` needs and a re-ordering extractor needs too.

    Note:
        Detection is deliberately independent of reading order, because it has
        to give the same answer for the rung that got the order wrong and the
        rung that got it right. *Whether* a page has columns is a fact about the
        page. Whether a reading respected them is a fact about the reading, and
        that is :func:`interleave_of`.
    """
    runs = [span for group in groups for span in group]
    if len(runs) < 8 or len(groups) < 4:
        return 1, 0.0
    starts = [span.x for span in runs]
    spread = max(starts) - min(starts)
    if spread <= 0:
        return 1, 0.0
    ordered = sorted(set(starts))
    gaps = [(b - a, a) for a, b in pairwise(ordered)]
    if not gaps:
        return 1, 0.0
    widest, edge = max(gaps)
    if widest < 0.15 * spread:
        return 1, 0.0

    left = [span for span in runs if span.x <= edge]
    right = [span for span in runs if span.x > edge]
    if min(len(left), len(right)) < 0.25 * len(runs):
        return 1, 0.0
    if (
        min(
            median([len(span.text) for span in left]),
            median([len(span.text) for span in right]),
        )
        < MIN_COLUMN_RUN
    ):
        return 1, 0.0

    def band(y: float) -> int:
        return int(y // 6)

    left_bands = {band(span.y) for span in left}
    right_bands = {band(span.y) for span in right}
    if len(left_bands & right_bands) < 0.4 * len(left_bands | right_bands):
        return 1, 0.0
    return 2, edge


def interleave_of(spans: list[Span], *, gutter: float) -> float:
    """How often a reading order crosses the gutter, as a share of its steps.

    This is a property of the *reading*, not of the page, which is why
    :class:`~fsllm.ingest.types.Reading` stores its runs in the order the rung
    read them rather than in the order they appear in the file. A rung that
    sorts by height crosses on nearly every step. A rung that reads the left
    column and then the right crosses exactly once.
    """
    if len(spans) < 2:
        return 0.0
    sides = [0 if span.x <= gutter else 1 for span in spans]
    crossings = sum(1 for a, b in pairwise(sides) if a != b)
    return round(crossings / (len(sides) - 1), 4)


def assess(reading: Reading) -> Quality:
    """Measure an extraction. No model, no network, one pass over the text."""
    pages = max(1, reading.pages)
    page_texts = reading.page_texts()
    text = reading.text()
    chars = len(text)
    empty = sum(1 for p in page_texts if len(p.strip()) < 20)

    non_space = [c for c in text if not c.isspace()]
    alpha = sum(1 for c in non_space if c.isalnum())
    junk = sum(1 for c in text if c in _JUNK or (not c.isalnum() and c not in _ALLOWED_PUNCTUATION))

    tokens = _TOKEN.findall(text)
    words = [w.lower() for w in _WORD.findall(text) if len(w) > 1]
    functions = sum(1 for w in words if w in FUNCTION_WORDS)
    # A token is only "long" if it is a *word* that got glued to another word.
    # A rule of twenty-eight dashes across a receipt is twenty-eight characters
    # and is not a lost space, and counting it as one escalates every receipt.
    long_tokens = sum(1 for t in tokens if len(t) > 15 and any(c.isalnum() for c in t))

    columns, interleave = 1, 0.0
    if reading.spans:
        for page in range(1, pages + 1):
            found, gutter = columns_of(group_lines(reading.spans, page=page))
            if found < 2:
                continue
            columns = max(columns, found)
            on_page = [span for span in reading.spans if span.page == page]
            interleave = max(interleave, interleave_of(on_page, gutter=gutter))
    elif reading.blocks:
        columns = 0  # no geometry: unknown, and the gate must not read it as fine

    return Quality(
        pages=pages,
        chars=chars,
        words=len(words),
        chars_per_page=round(chars / pages, 2),
        empty_page_rate=round(empty / pages, 4),
        alpha_rate=round(alpha / len(non_space), 4) if non_space else 0.0,
        function_word_rate=round(functions / len(words), 4) if words else 0.0,
        junk_rate=round(junk / chars, 4) if chars else 0.0,
        long_token_rate=round(long_tokens / len(tokens), 4) if tokens else 0.0,
        columns=columns,
        interleave_rate=interleave,
    )


# --- deciding ---------------------------------------------------------------

_NO_TEXT = "the extractor found no usable text, so the page is almost certainly an image"


def decide(quality: Quality, policy: ExtractPolicy | None = None) -> Verdict:
    """Accept, escalate or reject -- and say which check decided it.

    Checked in order of how much they tell you. "There is no text" is a
    different problem from "the text is wrong", and conflating them sends a
    perfectly good born-digital page to an OCR engine.

    Note:
        ``reject`` is reserved for the case where climbing cannot help: the
        input has no pages at all. Everything else escalates, because the whole
        premise of a ladder is that a more expensive rung might fix it.
    """
    policy = policy or ExtractPolicy()
    failed: list[str] = []

    if quality.pages == 0 or quality.chars == 0:
        return Verdict("escalate", _NO_TEXT, ("chars_per_page",))

    if quality.chars_per_page < policy.min_chars_per_page:
        failed.append("chars_per_page")
    if quality.empty_page_rate > policy.max_empty_page_rate:
        failed.append("empty_page_rate")
    if quality.alpha_rate < policy.min_alpha_rate:
        failed.append("alpha_rate")
    if (
        quality.words >= policy.min_words_for_language
        and quality.function_word_rate < policy.min_function_word_rate
    ):
        failed.append("function_word_rate")
    if quality.junk_rate > policy.max_junk_rate:
        failed.append("junk_rate")
    if quality.long_token_rate > policy.max_long_token_rate:
        failed.append("long_token_rate")
    if quality.columns >= 2 and quality.interleave_rate > policy.max_interleave_rate:
        failed.append("interleave_rate")

    if not failed:
        return Verdict(
            "accept", f"{quality.chars_per_page:.0f} chars per page, clean on every check"
        )
    return Verdict("escalate", _explain(quality, failed), tuple(failed))


def _explain(quality: Quality, failed: list[str]) -> str:
    """Turn the failed checks into a sentence somebody can act on."""
    reasons = {
        "chars_per_page": (
            f"only {quality.chars_per_page:.0f} characters per page, which is a scan rather "
            "than a text layer"
        ),
        "empty_page_rate": f"{quality.empty_page_rate:.0%} of pages yielded nothing at all",
        "alpha_rate": (
            f"only {quality.alpha_rate:.0%} of the characters are letters or digits, so the "
            "text layer is decoding to something that is not language"
        ),
        "function_word_rate": (
            f"only {quality.function_word_rate:.1%} of {quality.words} words are common "
            "English function words, so this reads as garbage rather than as prose"
        ),
        "junk_rate": (
            f"{quality.junk_rate:.1%} of characters are stray symbols, which is what a poor "
            "OCR pass leaves behind"
        ),
        "long_token_rate": (
            f"{quality.long_token_rate:.1%} of tokens are over fifteen characters, so word "
            "spacing was lost"
        ),
        "interleave_rate": (
            f"the page has {quality.columns} columns and the naive reading order crosses "
            f"between them on {quality.interleave_rate:.0%} of lines, so the characters are "
            "right and the order is not"
        ),
    }
    return "; ".join(reasons[name] for name in failed)
