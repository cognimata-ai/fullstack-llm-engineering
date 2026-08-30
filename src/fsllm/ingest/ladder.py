"""The fallback ladder: try cheap, measure, climb only when measurement says to.

Three rungs, in the order the ToC names them and in the order their prices
demand: a text layer that is free, a layout pass that costs arithmetic, and an
OCR pass that costs real money on every page it touches.

The ladder is not "try things until one works". It is four rules, and each one
is a mistake somebody has shipped:

**Sorted by price, always.** A ladder whose rungs run in declaration order is a
ladder that pays for OCR on a document whose text layer was fine.

**The gate decides, not the rung.** An extractor cannot judge its own output --
the two-column reading looks perfect from inside the extractor that produced it.
Every rung is measured by the same :func:`~fsllm.ingest.quality.decide`, so
"good enough" means one thing across the whole ladder.

**Reserve before you spend.** The budget check happens *before* a rung runs,
priced on the pages we already know about, exactly as :func:`fsllm.llm_call`
reserves against the cost meter before any network traffic. A budget checked
afterwards is a report.

**Never return garbage silently.** When every rung fails the gate, the ladder
returns the best attempt it made *and says it failed*. Raising loses the
document; returning quietly poisons every chunk downstream. Neither is
acceptable, so the caller gets the text, the verdict and the reason.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from importlib.util import find_spec
from typing import Literal

from fsllm.errors import ExtractError
from fsllm.ingest.quality import ExtractPolicy, Quality, assess, decide
from fsllm.ingest.types import Block, Format, Reading, Source

Outcome = Literal["accepted", "escalated", "not_applicable", "unavailable", "over_budget", "error"]

VLM_PAGE_USD = 0.024
"""What one page costs a vision model, on Claude Opus 5, derived not guessed.

A page rendered at 150 dpi is 1275x1650 px. Claude bills images in 28x28-pixel
patches, so that page is ``ceil(1275/28) * ceil(1650/28)`` = 46 * 59 = **2,714
visual tokens**, and it is under both limits of the high-resolution tier (2,576
px long edge, 4,784 visual tokens) so it is not downscaled. Sending the PDF
itself rather than an image costs the same visual tokens *plus* the extracted
text, which Anthropic documents at 1,500-3,000 tokens per page. Take 2,000:

    (2714 + 2000) tokens x $5.00 / 1e6 = $0.0236 per page

Round to 2.4 cents. A hundred-page report is $2.40 to read once; a corpus of ten
thousand pages is $240 every time you re-ingest it. That number is the entire
argument for a ladder: it is nothing on one document and a budget line on a
corpus, and most pages never needed it.
"""


OCR_FIXES = (
    "chars_per_page",
    "empty_page_rate",
    "alpha_rate",
    "junk_rate",
    "function_word_rate",
    "long_token_rate",
)
"""What re-reading the pixels can repair: everything except the reading order."""

LAYOUT_FIXES = ("interleave_rate", "long_token_rate")
"""What re-ordering the runs can repair. Not a blank page -- there is nothing to order."""


def _always() -> bool:
    return True


@dataclass(frozen=True, slots=True)
class Rung:
    """One extractor, its price, and whether it can run here.

    Attributes:
        name: What appears in the attempt log.
        extract: ``Source -> Reading``. Pure: no network, no environment, no
            path. That is what makes the ladder testable offline and what stops
            a rung quietly reaching for a key.
        cost_per_page_usd: Declared, not measured. A price you can look up
            before you spend it is the only kind a gate can use.
        formats: Which formats this rung handles. Empty means all of them.
        fixes: The names of the gate's checks this rung could plausibly repair.
            Empty means "no claim", and a rung making no claim always runs. This
            is what stops a ladder climbing for the sake of climbing: OCR does
            not fix reading order -- an OCR engine reads across two columns
            exactly as a text layer does -- so paying for it when the failure was
            ``interleave_rate`` buys nothing, and a layout pass cannot conjure
            text onto a page that has none.
        available: Whether the rung can run at all -- a model that is not
            installed, a key that is not set. Checked before the budget, because
            an unavailable rung costs nothing and skipping it is not a failure.
        note: One line for a human reading the ladder.
    """

    name: str
    extract: Callable[[Source], Reading]
    cost_per_page_usd: float = 0.0
    formats: tuple[Format, ...] = ()
    fixes: tuple[str, ...] = ()
    available: Callable[[], bool] = _always
    note: str = ""

    def handles(self, fmt: Format) -> bool:
        return not self.formats or fmt in self.formats

    def addresses(self, failed: tuple[str, ...]) -> bool:
        """Whether this rung claims to fix any of the checks that failed."""
        return not self.fixes or not failed or bool(set(self.fixes) & set(failed))


@dataclass(frozen=True, slots=True)
class Attempt:
    """What one rung did, whatever it did.

    An attempt is recorded for every rung the ladder considered, including the
    ones it skipped. A log that only records what ran cannot answer "why did
    this document cost four cents", which is the question you will actually be
    asked.
    """

    rung: str
    outcome: Outcome
    reason: str
    cost_usd: float = 0.0
    pages: int = 0
    quality: Quality | None = None

    @property
    def score(self) -> float:
        return self.quality.score if self.quality else 0.0

    def summarise(self) -> str:
        return f"{self.rung:16} {self.outcome:12} ${self.cost_usd:7.4f}  {self.reason}"


@dataclass(frozen=True, slots=True)
class LadderRun:
    """The whole climb for one document.

    Attributes:
        reading: The best reading obtained, or ``None`` if no rung produced one.
        attempts: Every rung considered, in the order considered.
        cost_usd: What the climb actually cost.
        accepted: Whether the returned reading passed the gate. **False here is
            not an error** -- it is a document you should not silently index.
    """

    reading: Reading | None
    attempts: tuple[Attempt, ...]
    cost_usd: float
    accepted: bool

    @property
    def rung(self) -> str:
        return self.reading.rung if self.reading else ""

    @property
    def escalated(self) -> bool:
        """Whether more than one rung actually ran."""
        return sum(1 for a in self.attempts if a.outcome in ("accepted", "escalated")) > 1

    def summarise(self) -> str:
        state = "ok" if self.accepted else "UNRESOLVED"
        return f"{self.rung or '-':16} {state:11} ${self.cost_usd:7.4f}  {len(self.attempts)} attempt(s)"


def run_ladder(
    source: Source,
    rungs: Sequence[Rung],
    policy: ExtractPolicy | None = None,
) -> LadderRun:
    """Climb until the gate accepts, the money runs out, or the rungs do.

    Args:
        source: Bytes and the format they turned out to be.
        rungs: Candidate extractors, in any order -- they are sorted by price.
        policy: Thresholds and the per-document budget.

    Returns:
        A :class:`LadderRun`. Never raises for a bad document: a rung that
        throws becomes an ``error`` attempt and the climb continues, because one
        broken parser is not a reason to lose the file.
    """
    policy = policy or ExtractPolicy()
    ordered = sorted(
        (r for r in rungs if r.handles(source.format)),
        key=lambda r: r.cost_per_page_usd,
    )
    attempts: list[Attempt] = []
    best: Reading | None = None
    best_score = -1.0
    spent = 0.0
    pages_hint = 1
    failed: tuple[str, ...] = ()

    for rung in ordered:
        if not rung.addresses(failed):
            attempts.append(
                Attempt(
                    rung.name,
                    "not_applicable",
                    f"{rung.name} does not address "
                    + ", ".join(failed)
                    + ", so climbing to it would cost money and change nothing",
                )
            )
            continue
        if not rung.available():
            attempts.append(
                Attempt(rung.name, "unavailable", f"{rung.name} is not installed or not configured")
            )
            continue

        # Reserve before spending, on the pages we already know about. Every
        # later rung costs at least as much, so one refusal ends the climb.
        projected = rung.cost_per_page_usd * pages_hint
        if spent + projected > policy.max_cost_usd:
            attempts.append(
                Attempt(
                    rung.name,
                    "over_budget",
                    f"would cost ${projected:.4f} on top of ${spent:.4f}, "
                    f"past the ${policy.max_cost_usd:.2f} ceiling for this document",
                )
            )
            break

        try:
            reading = rung.extract(source)
        except ExtractError as error:
            attempts.append(Attempt(rung.name, "error", str(error)))
            continue

        pages_hint = max(pages_hint, reading.pages)
        cost = round(rung.cost_per_page_usd * reading.pages, 6)
        spent = round(spent + cost, 6)
        quality = assess(reading)
        verdict = decide(quality, policy)
        if quality.score > best_score:
            best, best_score = reading, quality.score
        attempts.append(
            Attempt(
                rung.name,
                "accepted" if verdict.ok else "escalated",
                verdict.reason,
                cost_usd=cost,
                pages=reading.pages,
                quality=quality,
            )
        )
        if verdict.ok:
            return LadderRun(reading, tuple(attempts), spent, accepted=True)
        failed = verdict.failed

    return LadderRun(best, tuple(attempts), spent, accepted=False)


# --- does the ladder earn its keep ------------------------------------------


@dataclass(frozen=True, slots=True)
class Economics:
    """Whether the ladder paid for itself, against both ways of not having one.

    A ladder is a claim: that escalating *sometimes* beats always doing the
    cheap thing and always doing the expensive thing. That claim is testable and
    is usually not tested, so a ladder becomes a thing a codebase has rather
    than a thing it can defend.

    Attributes:
        documents: How many were ingested.
        escalations: How many climbed past the first rung.
        rescued: Escalations that ended in an accepted reading. What you bought.
        wasted: Escalations that ended unresolved anyway. What you paid for and
            did not get -- and the number that decides whether a threshold is
            too tight.
        unresolved: Documents no rung could read acceptably.
        cost_usd: What the ladder actually cost.
        cheapest_only_usd: The same corpus, cheapest rung only.
        cheapest_only_failures: How many documents that would have got wrong.
        top_rung_only_usd: The same corpus, most expensive rung on every page.
    """

    documents: int
    escalations: int
    rescued: int
    wasted: int
    unresolved: int
    cost_usd: float
    cheapest_only_usd: float
    cheapest_only_failures: int
    top_rung_only_usd: float

    @property
    def escalation_rate(self) -> float:
        return round(self.escalations / self.documents, 4) if self.documents else 0.0

    @property
    def saved_usd(self) -> float:
        """Against reading everything with the most expensive rung."""
        return round(self.top_rung_only_usd - self.cost_usd, 6)

    @property
    def rescued_by_climbing(self) -> int:
        """Documents the cheap rung would have got wrong and the ladder got right."""
        return self.cheapest_only_failures - self.unresolved

    @property
    def worth_it(self) -> bool:
        """The ladder beats *both* degenerate policies.

        Cheaper than always paying for the top rung, and more correct than never
        paying for it. Failing either test means one rung, not three.
        """
        return self.rescued_by_climbing > 0 and self.cost_usd < self.top_rung_only_usd

    def summarise(self) -> str:
        return (
            f"{self.documents} documents, {self.escalations} escalated "
            f"({self.escalation_rate:.0%}), {self.rescued_by_climbing} rescued, "
            f"{self.wasted} wasted; ${self.cost_usd:.4f} against "
            f"${self.top_rung_only_usd:.4f} top-rung-only "
            f"(saved ${self.saved_usd:.4f}) and ${self.cheapest_only_usd:.4f} "
            f"cheapest-only ({self.cheapest_only_failures} wrong)"
        )


def earns_its_keep(runs: Sequence[LadderRun], *, top_cost_per_page: float) -> Economics:
    """Price the ladder against the two policies that are not a ladder.

    Args:
        runs: One per document.
        top_cost_per_page: What the most expensive rung charges. Passed in
            rather than read from the rungs so the comparison can be made
            against a rung you chose not to install, which is the interesting
            case: *would* paying for OCR everywhere have been better?

    Returns:
        :class:`Economics`. Read ``worth_it``, and if it is ``False`` read
        ``wasted`` before ``saved_usd`` -- a ladder that saves money by
        escalating uselessly has not saved anything.
    """
    documents = len(runs)
    escalations = sum(1 for r in runs if r.escalated)
    rescued = sum(1 for r in runs if r.escalated and r.accepted)
    wasted = sum(1 for r in runs if r.escalated and not r.accepted)
    unresolved = sum(1 for r in runs if not r.accepted)
    pages = [max(1, max((a.pages for a in r.attempts), default=1)) for r in runs]
    first = [
        next((a for a in r.attempts if a.outcome in ("accepted", "escalated")), None) for r in runs
    ]
    return Economics(
        documents=documents,
        escalations=escalations,
        rescued=rescued,
        wasted=wasted,
        unresolved=unresolved,
        cost_usd=round(sum(r.cost_usd for r in runs), 6),
        cheapest_only_usd=round(sum(a.cost_usd for a in first if a is not None), 6),
        cheapest_only_failures=sum(1 for a in first if a is None or a.outcome != "accepted"),
        top_rung_only_usd=round(sum(top_cost_per_page * p for p in pages), 6),
    )


# --- the rungs themselves ---------------------------------------------------


def recorded_ocr(
    recordings: Mapping[str, Sequence[str]],
    *,
    cost_per_page_usd: float = VLM_PAGE_USD,
    name: str = "ocr-recorded",
) -> Rung:
    """An OCR rung backed by a **recording**, so the ladder runs offline.

    The two scanned fixtures in this part ship the text they were rasterised
    from, in ``receipt-NN.ocr.json``, labelled as recordings in their own
    metadata. This rung reads those. It is not an OCR engine and nothing here
    claims it is one -- it is the same discipline as Part 03's synthetic eval log
    and Part 05's synthetic session: the *arithmetic* around it is real, the
    input is written down, and saying so is the point.

    It still charges :data:`VLM_PAGE_USD` per page, because the economics are
    what the ladder is for and a free top rung would make every number here a
    lie.

    Args:
        recordings: Source name to page texts.
        cost_per_page_usd: What the real rung would cost.
        name: Appears in the attempt log.
    """

    def extract(source: Source) -> Reading:
        pages = recordings.get(source.name)
        if pages is None:
            raise ExtractError(f"no recorded transcription for {source.name}")
        blocks = tuple(
            Block(text.strip(), kind="paragraph", page=number, label="recorded OCR")
            for number, text in enumerate(pages, start=1)
            if text.strip()
        )
        return Reading(blocks, pages=len(pages), rung=name)

    return Rung(
        name=name,
        extract=extract,
        cost_per_page_usd=cost_per_page_usd,
        formats=("pdf", "image"),
        fixes=OCR_FIXES,
        note="recorded transcription; stands in for a VLM or a local OCR engine",
    )


def transcriber_ocr(
    transcribe: Callable[[bytes, int], str],
    *,
    pages: int = 1,
    cost_per_page_usd: float = VLM_PAGE_USD,
    name: str = "ocr",
) -> Rung:
    """An OCR rung backed by whatever you have.

    ``transcribe`` takes the document bytes and a page number and returns that
    page's text. Everything a real top rung could be fits behind it -- a local
    engine, Docling with ``do_ocr=True``, or a vision model.

    The vision-model version needs image input on :func:`fsllm.llm_call`, which
    this harness does not have: no part in the curriculum introduces multimodal
    requests, and adding a provider surface this part could not exercise
    offline would be shipping untested code to make a diagram look complete.
    The seam is here, the price is real, and ``REFERENCES.md`` records the gap
    rather than papering over it.
    """

    def extract(source: Source) -> Reading:
        blocks = tuple(
            Block(text.strip(), kind="paragraph", page=number, label="ocr")
            for number in range(1, pages + 1)
            if (text := transcribe(source.data, number)).strip()
        )
        if not blocks:
            raise ExtractError("the transcriber returned nothing for any page")
        return Reading(blocks, pages=pages, rung=name)

    return Rung(
        name=name,
        extract=extract,
        cost_per_page_usd=cost_per_page_usd,
        formats=("pdf", "image"),
        fixes=OCR_FIXES,
        note="an OCR engine or a vision model, supplied by the caller",
    )


def docling_available() -> bool:
    """Whether Docling is importable here. It is not a dependency of this repo."""
    return find_spec("docling") is not None


def docling_rung(
    convert: Callable[[str], str] | None = None,
    *,
    cost_per_page_usd: float = 0.0,
    name: str = "docling",
) -> Rung:
    """The free path's layout rung: Docling's layout model plus TableFormer.

    Docling is what this rung is *for*. Its layout detector and table model are
    small, run on CPU, and get columns and tables right where the gutter
    heuristic in :mod:`fsllm.ingest.pdf` only gets columns right. With
    ``do_ocr=False`` -- the default the source repository ships -- a thirty-page
    document is minutes of laptop CPU and no money at all, which is why the ToC
    calls this part free end to end.

    It is **not a dependency of this repository**. It brings a deep learning
    stack with it, ``import fsllm`` has to stay free of that, and CI has to stay
    keyless and quick. So it is wired as a rung that reports itself unavailable
    until somebody installs it:

        uv run --with docling python parts/part-06-ingestion/worked_example.py

    Args:
        convert: ``path -> markdown``. Injected so the pipeline options are
            yours: this repository does not ship a configuration for a library
            it does not depend on and cannot exercise. The default is Docling's
            documented two-line form, ``DocumentConverter().convert(path)``
            followed by ``.document.export_to_markdown()``.
        cost_per_page_usd: Zero on the free path. It costs CPU, not money.
        name: Appears in the attempt log.

    Note:
        The default path writes the bytes to a temporary file, because
        Docling's converter takes a path or URL. That is a side effect inside a
        rung that is otherwise a pure function of bytes, and it is Docling's
        interface rather than a choice made here.

        **This code is not exercised by this repository's tests**, for the same
        reason the dependency is absent. What is tested is the seam: that an
        unavailable rung is skipped and recorded rather than raising, and that
        the ladder's decisions do not depend on which rung sits at that step.
    """

    def default_convert(path: str) -> str:
        from docling.document_converter import DocumentConverter

        return str(DocumentConverter().convert(path).document.export_to_markdown())

    converter = convert or default_convert

    def extract(source: Source) -> Reading:
        import tempfile
        from pathlib import Path

        from fsllm.ingest.markup import markdown

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / (source.name.rsplit("/", 1)[-1] or "document.pdf")
            path.write_bytes(source.data)
            text = converter(str(path))
        reading = markdown(text.encode("utf-8"))
        return Reading(reading.blocks, pages=reading.pages, rung=name)

    return Rung(
        name=name,
        extract=extract,
        cost_per_page_usd=cost_per_page_usd,
        formats=("pdf", "docx", "pptx", "xlsx", "html", "image"),
        available=docling_available,
        note="layout model + TableFormer, on CPU; install with `uv run --with docling`",
    )


__all__ = [
    "LAYOUT_FIXES",
    "OCR_FIXES",
    "VLM_PAGE_USD",
    "Attempt",
    "Economics",
    "LadderRun",
    "Outcome",
    "Rung",
    "docling_available",
    "docling_rung",
    "earns_its_keep",
    "recorded_ocr",
    "run_ladder",
    "transcriber_ocr",
]
