"""Citations, and the difference between a citation and a footnote.

A citation is a **claim about provenance**: this sentence came from that
passage. Like any claim it is either true or false, and the whole value of the
thing is that it can be checked. A model asked to "cite your sources" emits
``[3]`` next to a sentence with no more difficulty than it emits the sentence,
and nothing about the marker says whether passage three contains anything of the
sort. That is a footnote.

So this module does two things and they are separable on purpose.

:class:`CitingReader` **produces** citations that are correct by construction,
because it extracts a sentence out of a known passage and knows which one. It is
the same deliberately stupid reader as Part 09, and it is here to set the bar: a
pipeline whose citations are worse than an extractive reader's has a problem the
model cannot be blamed for.

:func:`verify` **checks** citations that somebody else produced. It is the half
that matters in production, where the reader is a language model and the marker
is a guess until proven otherwise.

## What the check can and cannot see

The same domain of validity Part 09's :func:`~fsllm.rag.supported` declares. A
claim is checked on its **figures and names**, because those are the confabulation
surface a lexical scan can actually reach. A fluent, wrong, entirely qualitative
sentence with a marker on it verifies clean, and the report says how many claims
it was able to check so the number cannot be read as more than it is.

The upgrade over Part 09 is not accuracy. It is **locality**: Part 09 asked
whether a claim appeared anywhere in the prompt, which passes a sentence that
lifts a figure from an unrelated passage. Here the claim must appear in the
passage it cites. That turns a groundedness score into an auditable trail, and
it is the one thing a citation buys that a groundedness score cannot.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from fsllm.rag import Passage, fact_in, names_in, split_sentences

_MARKER = re.compile(r"\[(\d{1,2})\]")
_LABEL = re.compile(r"^\[(\d{1,2})\]\s+\S")
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?(?:-?[A-Za-z]+)?")
"""A figure **and any unit stuck to it**: ``17.49``, ``5m``, ``2-year``, ``4K``.

Matching the digits alone was a real bug. ``5m`` yielded the claim ``5``, and
:func:`fact_in` matches on token boundaries, so it then looked for a standalone
``5`` in a passage that says ``5m`` and reported the answer's own source
sentence as unsupported. A claim has to be extracted in the shape it will be
looked for."""


@dataclass(frozen=True, slots=True)
class Claim:
    """One sentence of an answer, its markers, and whether they hold up.

    Attributes:
        text: The sentence, marker included.
        markers: The passage numbers it cites, in the order written, from 1.
        checkable: Figures and names in the sentence -- what a lexical check
            can reach.
        supported: Checkable items found in **a cited passage**.
        elsewhere: Checkable items found in the context but not in any passage
            this sentence cites. **The interesting failure**: the pipeline had
            the fact and the answer attributed it to the wrong place, which a
            whole-prompt groundedness check scores as correct.
        missing: Checkable items nowhere in the context at all.
    """

    text: str
    markers: tuple[int, ...]
    checkable: tuple[str, ...]
    supported: tuple[str, ...]
    elsewhere: tuple[str, ...]
    missing: tuple[str, ...]

    @property
    def cited(self) -> bool:
        return bool(self.markers)

    @property
    def verified(self) -> bool:
        """Every checkable item traced to a passage this sentence cites.

        A sentence with nothing checkable is **not** verified. It is unchecked,
        and :attr:`CitationReport.checked` is where that shows up.
        """
        return bool(self.checkable) and not self.elsewhere and not self.missing


@dataclass(frozen=True, slots=True)
class CitationReport:
    """What an answer's citations are worth.

    Attributes:
        claims: Every sentence, in order.
        dangling: Markers pointing at a passage that was not in the prompt.
            Always a defect, and the cheapest one to detect.
        passages: How many passages the prompt held.
    """

    claims: tuple[Claim, ...]
    dangling: tuple[int, ...]
    passages: int

    @property
    def checked(self) -> int:
        """Sentences carrying something a lexical check can see."""
        return sum(1 for claim in self.claims if claim.checkable)

    @property
    def cited(self) -> int:
        return sum(1 for claim in self.claims if claim.cited)

    @property
    def verified(self) -> int:
        return sum(1 for claim in self.claims if claim.verified)

    @property
    def misattributed(self) -> tuple[str, ...]:
        """Items that were in the prompt and not in the passage cited for them."""
        return tuple(item for claim in self.claims for item in claim.elsewhere)

    @property
    def unsupported(self) -> tuple[str, ...]:
        return tuple(item for claim in self.claims for item in claim.missing)

    @property
    def coverage(self) -> float:
        """Share of checkable sentences that carry a marker at all."""
        checked = self.checked
        if not checked:
            return 0.0
        return round(sum(1 for c in self.claims if c.checkable and c.cited) / checked, 4)

    @property
    def precision(self) -> float:
        """Share of checkable sentences whose citation holds up."""
        checked = self.checked
        return round(self.verified / checked, 4) if checked else 0.0

    def summarise(self) -> str:
        return (
            f"{self.verified}/{self.checked} claims verified, coverage {self.coverage:.0%}, "
            f"{len(self.misattributed)} misattributed, {len(self.unsupported)} unsupported"
            + (f", dangling {sorted(self.dangling)}" if self.dangling else "")
        )


def parse_citations(text: str) -> list[tuple[str, tuple[int, ...]]]:
    """Split an answer into sentences and read the ``[n]`` markers off each.

    Markers are read per sentence rather than per answer, because "which
    sentence does this support" is the question a citation answers. An answer
    with every marker collected at the end has cited nothing in particular.
    """
    out: list[tuple[str, tuple[int, ...]]] = []
    for sentence in split_sentences(text):
        markers = tuple(dict.fromkeys(int(m.group(1)) for m in _MARKER.finditer(sentence)))
        out.append((sentence, markers))
    return out


def split_labelled(context: str) -> list[tuple[int, str]]:
    """Recover ``(marker, text)`` pairs from an assembled context.

    :func:`fsllm.rag.assemble` writes each passage as ``[n] doc-id`` on its own
    line followed by the chunk. Reading the boundaries back out of the string
    means a citing reader sees exactly what a model sees -- no privileged access
    to the objects behind the prompt -- so the two are comparable.
    """
    out: list[tuple[int, str]] = []
    marker = 0
    body: list[str] = []
    for line in context.splitlines():
        found = _LABEL.match(line)
        if found:
            if marker:
                out.append((marker, "\n".join(body).strip()))
            marker, body = int(found.group(1)), []
        elif marker:
            body.append(line)
    if marker:
        out.append((marker, "\n".join(body).strip()))
    return out


def checkable_items(sentence: str) -> list[str]:
    """Figures and names in a sentence, de-duplicated, marker digits excluded.

    Stripping the markers first is not cosmetic: ``[2]`` is a digit, and a
    check that treats it as a claim asks whether the passage contains the
    number 2 -- which most passages do, so every cited sentence would verify.
    """
    stripped = _MARKER.sub(" ", sentence)
    items: list[str] = []
    seen: set[str] = set()
    for item in [m.group(0) for m in _NUMBER.finditer(stripped)] + names_in(stripped):
        if item.casefold() not in seen:
            seen.add(item.casefold())
            items.append(item)
    return items


def verify(answer: str, passages: Sequence[Passage]) -> CitationReport:
    """Check every claim against the passage it cites.

    A marker is 1-based, matching the ``[1]``-style labels
    :func:`fsllm.rag.assemble` writes, so ``[2]`` is ``passages[1]``.

    Args:
        answer: The reply, with markers.
        passages: What the prompt held, in prompt order.

    Returns:
        Per-claim verdicts and the aggregate. Note that a claim citing *several*
        passages is satisfied if any of them supports the item -- the marker
        says "see these", not "see all of these".
    """
    claims: list[Claim] = []
    dangling: set[int] = set()
    whole = "\n\n".join(passage.text for passage in passages)
    for sentence, markers in parse_citations(answer):
        for marker in markers:
            if not 1 <= marker <= len(passages):
                dangling.add(marker)
        cited = [passages[m - 1].text for m in markers if 1 <= m <= len(passages)]
        items = checkable_items(sentence)
        supported: list[str] = []
        elsewhere: list[str] = []
        missing: list[str] = []
        for item in items:
            if any(fact_in(text, item) for text in cited):
                supported.append(item)
            elif fact_in(whole, item):
                elsewhere.append(item)
            else:
                missing.append(item)
        claims.append(
            Claim(
                text=sentence,
                markers=markers,
                checkable=tuple(items),
                supported=tuple(supported),
                elsewhere=tuple(elsewhere),
                missing=tuple(missing),
            )
        )
    return CitationReport(
        claims=tuple(claims), dangling=tuple(sorted(dangling)), passages=len(passages)
    )


CITING_SYSTEM = (
    "Answer only from the numbered passages below. After every sentence that states a "
    "fact, put the number of the passage it came from in square brackets, like [2]. "
    "Quote figures exactly. If the passages do not contain the answer, reply exactly: "
    "I don't know."
)
"""The instruction a citing model gets. It is an instruction, which is the point."""


@dataclass(slots=True)
class CitingReader:
    """Part 09's extractive reader, emitting the marker it already knows.

    It reads the same assembled string a model would, recovers the passage
    boundaries from the ``[n] doc-id`` labels :func:`fsllm.rag.assemble` writes,
    picks the best sentence and appends that passage's number. The citation is
    free and correct by construction -- the sentence came out of that passage,
    so there is nothing to guess.

    That is exactly why it belongs here. It is the floor. A citing model scoring
    below this on :attr:`CitationReport.precision` is not failing at something
    hard; it is failing at the part that needed no intelligence at all.
    """

    name: str = "extractive+cite"

    def read(self, question: str, context: str) -> str:
        from fsllm.rag import content_words

        wanted = content_words(question)
        best = ""
        best_score = 0.0
        best_marker = 0
        for marker, text in split_labelled(context):
            for sentence in split_sentences(text):
                if not sentence.endswith((".", "!", "?")):
                    continue
                words = content_words(sentence)
                if not words:
                    continue
                shared = len(wanted & words)
                if not shared:
                    continue
                score = shared / (len(words) ** 0.5)
                if score > best_score:
                    best, best_score, best_marker = sentence, score, marker
        return f"{best} [{best_marker}]" if best else "I don't know."


__all__ = [
    "CITING_SYSTEM",
    "CitationReport",
    "CitingReader",
    "Claim",
    "checkable_items",
    "parse_citations",
    "split_labelled",
    "verify",
]
