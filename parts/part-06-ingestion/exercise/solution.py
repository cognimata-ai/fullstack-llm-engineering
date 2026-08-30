"""Exercise 06, solved -- the ladder, and the arithmetic that justifies it.

Eight documents. Five of them the free extractor reads correctly. Two are
photographs. One returns every character in an order nobody can follow.

Five functions. The first four are the ladder; the fifth is the one almost
nobody writes, and it is the one that tells you whether the other four were
worth having. A fallback ladder is a *claim* -- that escalating sometimes beats
always doing the cheap thing and always doing the expensive thing -- and the
claim is two lines of arithmetic away from being tested.

Nothing here calls a model, opens a socket or reads the environment. Every
document is on disk, already extracted, and the price of a vision model is a
constant you can look up. The grader runs in milliseconds and gives the same
verdict on every machine.

Generated from `starter.py` by substituting bodies, so the signatures and
the docstrings cannot drift from the brief the learner reads.
"""

from __future__ import annotations

import io
import re
import zipfile
from collections.abc import Sequence
from itertools import pairwise

from fixtures import (
    ALLOWED_PUNCTUATION,
    FUNCTION_WORDS,
    JUNK,
    Attempt,
    CannotExtract,
    Economics,
    LadderRun,
    Policy,
    Quality,
    Rung,
    Verdict,
    columns_of,
    lines_on,
)

from fsllm.ingest.types import Reading, Source

__all__ = [
    "assess",
    "earns_its_keep",
    "run_ladder",
    "sniff",
    "verdict",
]

# What `sniff` may return. Anything else is a bug in your dispatch table.
FORMATS = ("pdf", "docx", "pptx", "xlsx", "html", "markdown", "text", "image", "unknown")


# --- your work --------------------------------------------------------------


def sniff(name: str, data: bytes) -> str:
    """What the bytes actually are, whatever the file is called.

    The extension is a claim somebody made; the bytes are evidence. A download
    that 404'd and was saved as ``report.pdf`` is an HTML error page, and every
    PDF library in the world reads it as zero pages of zero characters without
    raising anything -- which is how a corpus quietly acquires a hundred empty
    documents.

    What each format looks like on the wire:

    * ``pdf`` -- begins ``%PDF``.
    * ``image`` -- begins with a PNG signature (``\\x89PNG\\r\\n\\x1a\\n``), a
      JPEG one (``\\xff\\xd8\\xff``), ``GIF87a``/``GIF89a``, or ``BM``.
    * ``docx``/``pptx``/``xlsx`` -- all begin ``PK\\x03\\x04``, because all three
      are zip archives. They differ by what is *inside*: a ``word/document.xml``
      part, a ``ppt/slides/slide…`` part, or an ``xl/worksheets/sheet…`` part.
      Open the archive and look. A zip with none of those is ``unknown``.
    * ``html`` -- the first non-space bytes are one of ``<!doctype html``,
      ``<html``, ``<head`` or ``<body``, case-insensitively.
    * ``markdown`` and ``text`` -- the same bytes. This is the *only* place the
      extension may decide: ``.md`` is markdown, anything else that decodes as
      UTF-8 is text.
    * Anything that does not decode as UTF-8 and matches no signature is
      ``unknown``, which is a much better answer than a guess.

    Args:
        name: The file name or URL. Used only for the markdown/text tiebreak.
        data: The file.

    Returns:
        One of :data:`FORMATS`.

    Note:
        ``zipfile.ZipFile(io.BytesIO(data)).namelist()`` gives you the parts
        without unpacking anything. A ``.docx`` that is really a spreadsheet is
        not exotic -- it is what happens when somebody renames a file so an
        upload form will accept it.
    """
    if data.startswith(b"%PDF"):
        return "pdf"
    for magic in (b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"GIF87a", b"GIF89a", b"BM"):
        if data.startswith(magic):
            return "image"
    if data.startswith(b"PK\x03\x04"):
        # All three Office formats are this container. Which one it is, is a
        # fact about the parts inside, and the archive can simply be asked.
        try:
            names = set(zipfile.ZipFile(io.BytesIO(data)).namelist())
        except zipfile.BadZipFile:
            return "unknown"
        if "word/document.xml" in names:
            return "docx"
        if any(part.startswith("ppt/slides/slide") for part in names):
            return "pptx"
        if any(part.startswith("xl/worksheets/sheet") for part in names):
            return "xlsx"
        return "unknown"
    head = data[:2048]
    lowered = head.lstrip().lower()
    if any(lowered.startswith(h) for h in (b"<!doctype html", b"<html", b"<head", b"<body")):
        return "html"
    try:
        head.decode("utf-8")
    except UnicodeDecodeError:
        return "unknown"
    # The one place the name is allowed a vote: these are the same bytes.
    return "markdown" if name.lower().endswith((".md", ".markdown")) else "text"


def assess(reading: Reading) -> Quality:
    """Measure an extraction. Six text metrics and one from the geometry.

    The geometric one is not garnish. A two-column page extracts every glyph
    correctly and reads as nonsense, and **no metric over the text can see
    that** -- the characters, the letters and the English words are all exactly
    what they should be. It is visible only in where the runs were.

    Compute, over ``reading.text()`` (which already excludes boilerplate) and
    ``reading.page_texts()``:

    * ``chars``, ``words`` (alphabetic tokens of more than one character),
      ``chars_per_page``;
    * ``empty_page_rate`` -- pages whose stripped text is under 20 characters;
    * ``alpha_rate`` -- alphanumeric characters as a share of **non-space**
      characters;
    * ``function_word_rate`` -- ``words`` that are in :data:`FUNCTION_WORDS`;
    * ``junk_rate`` -- characters that are in :data:`JUNK`, or that are neither
      alphanumeric nor in :data:`ALLOWED_PUNCTUATION`, over all characters;
    * ``long_token_rate`` -- whitespace-separated tokens over 15 characters
      **that contain a letter or digit**, over all tokens.

    Then the geometry, per page, using the two provided helpers:

    * :func:`lines_on` groups a page's runs into lines in naive order;
    * :func:`columns_of` returns ``(columns, gutter)`` for those lines.

    ``columns`` is the largest found on any page. ``interleave_rate`` is
    computed **on that page's runs in the order this reading stores them** --
    ``[s for s in reading.spans if s.page == page]`` -- as the share of adjacent
    pairs where one run is at or left of the gutter and the next is right of it.
    Take the largest across pages.

    Args:
        reading: What one rung returned.

    Returns:
        A :class:`Quality`. Rates round to 4 decimal places; ``chars_per_page``
        to 2.

    Note:
        Two traps, both of which cost real money when you fall into them.

        **A rule is not a word.** A receipt has five separator lines of
        twenty-eight dashes. Counting those as long tokens escalates every
        receipt you will ever see, which is why the long-token check ignores
        tokens with no letters or digits in them.

        **Where the runs are stored is the measurement.** Interleaving is a
        property of the *reading*, not of the page: the same page read by two
        rungs gives the same ``columns`` and a completely different
        ``interleave_rate``. If you sort the runs before measuring, you have
        measured your own sort.

        A reading with no spans at all has no geometry: report ``columns`` as
        ``0`` -- unknown -- rather than ``1``. Reporting one column would be
        claiming to have looked.
    """
    pages = max(1, reading.pages)
    text = reading.text()
    chars = len(text)
    empty = sum(1 for page in reading.page_texts() if len(page.strip()) < 20)

    non_space = [c for c in text if not c.isspace()]
    alpha = sum(1 for c in non_space if c.isalnum())
    junk = sum(1 for c in text if c in JUNK or (not c.isalnum() and c not in ALLOWED_PUNCTUATION))

    tokens = text.split()
    words = [w.lower() for w in re.findall(r"[A-Za-z']+", text) if len(w) > 1]
    functions = sum(1 for word in words if word in FUNCTION_WORDS)
    # A rule of dashes is twenty-eight characters and is not a lost word space.
    long_tokens = sum(1 for t in tokens if len(t) > 15 and any(c.isalnum() for c in t))

    columns, interleave = 1, 0.0
    if reading.spans:
        for page in range(1, pages + 1):
            found, gutter = columns_of(lines_on(reading, page=page))
            if found < 2:
                continue
            columns = max(columns, found)
            # In the order *this reading* stored them. Sorting here would
            # measure the sort rather than the rung.
            sides = [0 if s.x <= gutter else 1 for s in reading.spans if s.page == page]
            if len(sides) > 1:
                crossings = sum(1 for a, b in pairwise(sides) if a != b)
                interleave = max(interleave, round(crossings / (len(sides) - 1), 4))
    elif reading.blocks:
        columns = 0  # no geometry to look at: unknown, not one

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


def verdict(quality: Quality, policy: Policy | None = None) -> Verdict:
    """Accept or escalate, and name the checks that decided it.

    Two rules before the thresholds:

    **No text at all is a different problem.** ``pages == 0`` or ``chars == 0``
    means the page is a photograph. Escalate immediately, with
    ``failed=("chars_per_page",)`` and a reason that says so. Running the other
    checks on an empty string produces a list of failures that are all the same
    failure.

    **The language check abstains when there are too few words.** A rate over
    twenty-eight tokens is not a measurement. When ``quality.words <
    policy.min_words_for_language``, skip ``function_word_rate`` entirely. This
    is not a fudge: a receipt is twenty-eight tokens, almost none of them
    English, and it is *correctly extracted*. A threshold low enough to pass it
    is too low to catch anything, so the honest move is to know when the metric
    does not apply.

    Then the checks, each appending its own name to ``failed``:

    ============================  ==================================
    ``chars_per_page``            below ``min_chars_per_page``
    ``empty_page_rate``           above ``max_empty_page_rate``
    ``alpha_rate``                below ``min_alpha_rate``
    ``function_word_rate``        below ``min_function_word_rate``
    ``junk_rate``                 above ``max_junk_rate``
    ``long_token_rate``           above ``max_long_token_rate``
    ``interleave_rate``           above ``max_interleave_rate``, and
                                  only when ``columns >= 2``
    ============================  ==================================

    Args:
        quality: The measurement.
        policy: Thresholds. Defaults to :class:`Policy`.

    Returns:
        A :class:`Verdict`. ``action`` is ``"accept"`` when nothing failed and
        ``"escalate"`` otherwise, and ``reason`` is a **sentence** -- six words
        or more, naming what actually went wrong. The grader checks that,
        because the person reading it will be reading a log at three in the
        morning.

    Note:
        The interleave check is conditional on ``columns >= 2`` for a reason
        that is easy to miss: a reading with no geometry reports ``columns ==
        0``, and a gate that treats "I could not look" as "there is one column"
        has quietly decided that every DOCX in your corpus reads in the right
        order because it never checked.
    """
    policy = policy or Policy()
    if quality.pages == 0 or quality.chars == 0:
        return Verdict(
            "escalate",
            "the extractor found no usable text at all, so this page is almost certainly an image",
            ("chars_per_page",),
        )

    failed: list[str] = []
    if quality.chars_per_page < policy.min_chars_per_page:
        failed.append("chars_per_page")
    if quality.empty_page_rate > policy.max_empty_page_rate:
        failed.append("empty_page_rate")
    if quality.alpha_rate < policy.min_alpha_rate:
        failed.append("alpha_rate")
    # Abstain rather than guess: a rate over twenty-eight tokens is not a
    # measurement, and a receipt is twenty-eight tokens of correct extraction.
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
            "accept",
            f"{quality.chars_per_page:.0f} characters per page, clean on every check",
        )
    reasons = {
        "chars_per_page": (
            f"only {quality.chars_per_page:.0f} characters per page, which is a scan "
            "rather than a text layer"
        ),
        "empty_page_rate": (f"{quality.empty_page_rate:.0%} of the pages yielded nothing at all"),
        "alpha_rate": (
            f"only {quality.alpha_rate:.0%} of characters are letters or digits, so the "
            "text layer decodes to something that is not language"
        ),
        "function_word_rate": (
            f"only {quality.function_word_rate:.1%} of {quality.words} words are common "
            "English function words, so this reads as garbage rather than prose"
        ),
        "junk_rate": (
            f"{quality.junk_rate:.1%} of characters are stray symbols, which is what a "
            "poor OCR pass leaves behind"
        ),
        "long_token_rate": (
            f"{quality.long_token_rate:.1%} of tokens run past fifteen characters, so the "
            "word spacing was lost"
        ),
        "interleave_rate": (
            f"the page has {quality.columns} columns and this reading crosses between "
            f"them on {quality.interleave_rate:.0%} of steps, so the characters are right "
            "and the order is not"
        ),
    }
    return Verdict("escalate", "; ".join(reasons[name] for name in failed), tuple(failed))


def run_ladder(
    source: Source,
    rungs: Sequence[Rung],
    policy: Policy | None = None,
) -> LadderRun:
    """Climb until the gate accepts, the money runs out, or the rungs do.

    The order of the four rules matters as much as the rules.

    1. **Cheapest first.** Sort by ``cost_per_page_usd``. A ladder that runs in
       declaration order pays for OCR on a document whose text layer was fine.
       Python's sort is stable, so rungs at the same price keep their order.
    2. **Skip a rung that cannot fix what failed.** ``rung.fixes`` names the
       checks it addresses. If the previous verdict failed only checks this rung
       does not claim, record ``outcome="not_applicable"`` and move on without
       paying. OCR does not fix reading order -- it reads across two columns
       exactly as a text layer does -- and a layout pass cannot conjure text onto
       a blank page. A rung with empty ``fixes`` makes no claim and always runs,
       and so does the first rung, which has no verdict to answer to.
    3. **Skip a rung that cannot run.** ``rung.available()`` is ``False`` when a
       model is not installed. Record ``outcome="unavailable"``. It costs
       nothing and it is not a failure.
    4. **Reserve before you spend.** Price the rung at
       ``cost_per_page_usd * pages`` -- where ``pages`` is the largest page count
       any rung has reported so far, or ``1`` before any has -- and if that would
       push the running total past ``policy.max_cost_usd``, record
       ``outcome="over_budget"`` and **stop**. Later rungs cost at least as
       much, so one refusal ends the climb. This is the same discipline as
       ``llm_call``'s cost meter: a budget checked after the call is a report.

    Then run it. Record an :class:`Attempt` for every rung considered, in the
    order considered, with ``cost_usd``, ``pages`` and ``quality`` filled in for
    the rungs that actually ran.

    * A rung that raises :class:`CannotExtract` gets ``outcome="error"`` and the
      climb **continues** -- one broken parser is not a reason to lose the file.
    * A rung the gate accepts ends the climb: return immediately with
      ``accepted=True``.
    * Otherwise remember the verdict's ``failed`` for rule 2 and carry on.

    Args:
        source: The bytes and what they turned out to be.
        rungs: Candidates, in any order.
        policy: Thresholds and the per-document ceiling.

    Returns:
        A :class:`LadderRun`. When nothing was accepted, return the **best**
        reading obtained -- highest ``chars_per_page``, ties broken by the first
        seen -- with ``accepted=False``.

    Note:
        That last sentence is the design decision in this function. Raising
        loses the document. Returning quietly poisons every chunk downstream,
        because nothing after this point will ever look at the page again. So
        the caller gets the text *and* the verdict, and deciding what to do with
        a document that could not be read is a policy call rather than a parsing
        one.

        Never raise for a bad document. This function raises for nothing.
    """
    policy = policy or Policy()
    ordered = sorted(rungs, key=lambda rung: rung.cost_per_page_usd)
    attempts: list[Attempt] = []
    best: Reading | None = None
    best_chars = -1.0
    spent = 0.0
    pages_hint = 1
    failed: tuple[str, ...] = ()

    for rung in ordered:
        if rung.fixes and failed and not set(rung.fixes) & set(failed):
            attempts.append(
                Attempt(
                    rung.name,
                    "not_applicable",
                    f"{rung.name} does not address " + ", ".join(failed),
                )
            )
            continue
        if not rung.available():
            attempts.append(Attempt(rung.name, "unavailable", f"{rung.name} is not installed here"))
            continue

        # Reserve, then spend. Every later rung costs at least as much, so one
        # refusal ends the climb rather than skipping to a cheaper alternative.
        projected = rung.cost_per_page_usd * pages_hint
        if spent + projected > policy.max_cost_usd:
            attempts.append(
                Attempt(
                    rung.name,
                    "over_budget",
                    f"would cost ${projected:.4f} on top of ${spent:.4f}, past the "
                    f"${policy.max_cost_usd:.2f} ceiling for this document",
                )
            )
            break

        try:
            reading = rung.extract(source)
        except CannotExtract as error:
            attempts.append(Attempt(rung.name, "error", str(error)))
            continue

        pages_hint = max(pages_hint, reading.pages)
        cost = round(rung.cost_per_page_usd * reading.pages, 6)
        spent = round(spent + cost, 6)
        quality = assess(reading)
        decision = verdict(quality, policy)
        if quality.chars_per_page > best_chars:
            best, best_chars = reading, quality.chars_per_page
        attempts.append(
            Attempt(
                rung.name,
                "accepted" if decision.ok else "escalated",
                decision.reason,
                cost_usd=cost,
                pages=reading.pages,
                quality=quality,
            )
        )
        if decision.ok:
            return LadderRun(reading, tuple(attempts), spent, accepted=True)
        failed = decision.failed

    return LadderRun(best, tuple(attempts), spent, accepted=False)


def earns_its_keep(runs: Sequence[LadderRun], *, top_cost_per_page: float) -> Economics:
    """Price the ladder against the two policies that are not a ladder.

    A ladder is worth having only if it beats *both* degenerate strategies:
    cheaper than paying for the top rung on every page, and more correct than
    never paying for it. One comparison on its own always flatters.

    Count, over the documents:

    * ``escalations`` -- runs where more than one rung actually ran
      (``LadderRun.escalated``);
    * ``rescued`` -- escalations that ended accepted;
    * ``wasted`` -- escalations that ended unresolved anyway. **The number to
      watch.** Money spent for nothing, and the fix is the threshold that sent
      it rather than another rung;
    * ``unresolved`` -- runs that ended not accepted.

    And price three policies:

    * ``cost_usd`` -- what the ladder actually spent.
    * ``cheapest_only_usd`` -- the first rung that *ran*, on every document, and
      ``cheapest_only_failures``, the count of documents where that first rung
      was not accepted. That is the correctness the free path gives you.
    * ``top_rung_only_usd`` -- ``top_cost_per_page`` times the page count of
      every document. Use the largest ``pages`` any attempt reported, or 1.

    Args:
        runs: One per document.
        top_cost_per_page: What the most expensive rung charges. Passed in
            rather than read off the rungs, so you can price a rung you chose
            not to install -- *would* paying for OCR everywhere have been
            better? -- which is the interesting question.

    Returns:
        An :class:`Economics`. Its ``worth_it`` is already written for you, and
        reading it is the point of the exercise.

    Note:
        ``rescued_by_climbing`` is ``cheapest_only_failures - unresolved``:
        documents the free rung would have got wrong and the ladder got right.
        That is the number the ladder exists to produce. If it is zero, you have
        one rung and a lot of machinery.
    """
    first = [
        next((a for a in run.attempts if a.outcome in ("accepted", "escalated")), None)
        for run in runs
    ]
    return Economics(
        documents=len(runs),
        escalations=sum(1 for run in runs if run.escalated),
        rescued=sum(1 for run in runs if run.escalated and run.accepted),
        wasted=sum(1 for run in runs if run.escalated and not run.accepted),
        unresolved=sum(1 for run in runs if not run.accepted),
        cost_usd=round(sum(run.cost_usd for run in runs), 6),
        cheapest_only_usd=round(sum(a.cost_usd for a in first if a is not None), 6),
        cheapest_only_failures=sum(1 for a in first if a is None or a.outcome != "accepted"),
        top_rung_only_usd=round(sum(top_cost_per_page * page_count(run) for run in runs), 6),
    )


# --- provided ---------------------------------------------------------------


def render(runs: Sequence[LadderRun], names: Sequence[str]) -> str:
    """The ladder log as aligned lines. Provided."""
    lines: list[str] = []
    for name, run in zip(names, runs, strict=True):
        state = "ok" if run.accepted else "UNRESOLVED"
        lines.append(f"{name:24} {run.rung or '-':16} {state:11} ${run.cost_usd:.4f}")
        lines.extend(f"    {a.outcome:15} {a.reason[:70]}" for a in run.attempts)
    return "\n".join(lines)


def page_count(run: LadderRun) -> int:
    """The largest page count any attempt in a run reported, at least 1. Provided."""
    return max(1, max((a.pages for a in run.attempts), default=1))


# The names below are what the stubs above need.
_HINTS = (
    ALLOWED_PUNCTUATION,
    Attempt,
    CannotExtract,
    Economics,
    FUNCTION_WORDS,
    JUNK,
    Quality,
    Rung,
    Verdict,
    columns_of,
    lines_on,
)
