"""Validating the instrument: scales, agreement, bias, and what a suite can resolve.

Part 11 built a judge and scored it. This module is about everything that
happens *around* that score, because four of the five ways an evaluation goes
wrong are not in the judge at all:

* **The scale is not the scale.** A judge handed a hundred points uses eleven of
  them and puts eighty-three per cent of its answers on the two ends. A mean
  quoted to two decimals over that is precision nobody has. :func:`resolution`
  counts what was used rather than what was offered.

* **A correlation is not an agreement.** The published advice is to trust a
  judge once Pearson clears 0.70. On the hundred items this module ships, two
  judges correlate with each other at 0.805 and with a reader at 0.967 and
  0.788 -- all three clear the bar -- while their chance-corrected agreement
  with that reader is +0.924 and +0.689. The statistic everyone quotes cannot
  separate a judge you would ship from one you would not.
  :func:`concord` reports both and the decision agreement beside them.

* **The harness eats replies.** Two of the repositories this curriculum audits
  handle an unreadable judge reply in the two possible wrong ways: one drops the
  item and keeps a *positional* list, the other substitutes the middle of the
  scale. :func:`parse_damage` prices both, and :func:`alignment_damage` prices
  the first one's real cost, which is not the missing item.

* **The suite cannot resolve the difference it was built to find.** McNemar's
  exact test has a floor: with no disagreements the other way, **six** items
  must change hands before a difference can clear 0.05, at any number of items
  whatsoever. A forty-item suite therefore cannot see anything smaller than
  fifteen per cent of itself. :func:`detectable` computes it.

**And a judge is a classifier -- the tenth time this repository has written that
sentence**, after a retrieval gate (09), a judge (11), a router (12), a stop
rule (14), a doom-loop detector (15), a relevance grader (19), a catalogue
selector (21), a memory grader (22) and a benchmark scorer (23). Here it stops
being a recurring finding and becomes the subject: :func:`score_classifier` is
the general form those nine each wrote for themselves, and
:func:`sweep_threshold` and :func:`transfers` are what they each stopped short
of -- **the operating point is a decision, and it does not travel between
instruments.** Measured here: the threshold that costs the strong judge one
false reject in sixty-six costs the weak one twelve.

Nothing in this module calls a model. The judge scores it reads were produced by
GPT-4 and Llama 3 8B and published under Apache-2.0; the human grades beside
them were written by one reader, twice, and say so.

It is named ``instrument`` rather than ``calibrate`` because ``fsllm.tokens``
exports a function of that name which ``fsllm/__init__.py`` re-exports, and a
**submodule** with the same name shadows it: importing ``fsllm.calibrate`` binds
the module onto the package, and ``from fsllm import calibrate`` then hands the
caller a module where a function used to be. Nothing raises at import -- the
failure is a ``TypeError: 'module' object is not callable`` at a call site in a
different file. Part 20 checked the same shape pointing outwards, where
``fsllm.mcp`` had to be shown not to shadow the third-party ``mcp`` package.
There is a regression test for this one.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Protocol, runtime_checkable

from fsllm.errors import ConfigError
from fsllm.stats import Agreement, cohen_kappa, mcnemar_exact

# --------------------------------------------------------------------------
# Scales
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Scale:
    """The range a judge was asked to answer in, and what it can actually carry.

    Attributes:
        name: How the rubric refers to it.
        low: The worst grade.
        high: The best grade.
        anchored: How many points the rubric writes an anchor for. A scale with
            three anchors and a hundred positions is a three-point scale with
            ninety-seven unstated ones, and what a judge does with the gap is
            the first measurement in this module.
    """

    name: str
    low: int
    high: int
    anchored: int

    @property
    def offered(self) -> int:
        """Distinct integer values a judge may return."""
        return self.high - self.low + 1

    def holds(self, value: int) -> bool:
        return self.low <= value <= self.high

    def rescale(self, value: int, other: Scale) -> float:
        """Put a grade on another scale, linearly. For plotting, never for scoring."""
        if self.offered == 1:
            return float(other.low)
        share = (value - self.low) / (self.high - self.low)
        return other.low + share * (other.high - other.low)


SCALES: Mapping[str, Scale] = MappingProxyType(
    {
        "binary": Scale("binary", 0, 1, 2),
        "three": Scale("three", 0, 2, 3),
        "likert": Scale("likert", 1, 5, 5),
        "hundred": Scale("hundred", 0, 100, 3),
    }
)
"""The four scales in circulation, and how many points each one really anchors.

``hundred`` is the interesting row and it is the one the audited sources use.
It offers a hundred and one positions and anchors three -- *0 is the worst, 100
is the best, and score it* -- so ninety-eight of its positions mean whatever the
judge decides they mean on that call. ``likert`` anchors all five, which is why
a five-point rubric reproduces and a hundred-point one does not.

A ``Mapping`` proxy rather than a bare dict: Part 21 lost an afternoon to a test
that called ``.clear()`` on a module-level table annotated ``Mapping`` and left
every later test in the file reading an empty one.
"""


@dataclass(frozen=True, slots=True)
class Resolution:
    """What one assessor did with the scale it was handed.

    Attributes:
        assessor: Whose grades these are.
        scale: What it was offered.
        cases: How many grades went in.
        used: How many distinct values it actually returned.
        at_ends: Share of grades sitting on ``low`` or ``high``.
        commonest: The value it returned most often, and how often.
    """

    assessor: str
    scale: Scale
    cases: int
    used: int
    at_ends: float
    commonest: tuple[int, int]

    @property
    def unused(self) -> int:
        """Positions the rubric offered and the assessor never reached for."""
        return self.scale.offered - self.used

    @property
    def wasted(self) -> float:
        """Share of the offered scale this assessor never used.

        The number to put beside a mean. A hundred-point scale that carries
        eleven distinct answers is a scale with 0.891 of itself wasted, and a
        three-point scale that carries three is a scale with none. *Both* of
        this module's assessors put most of their answers on the ends; only one
        of them had ninety-nine other places to put them.
        """
        return round(self.unused / self.scale.offered, 4)

    @property
    def decimals(self) -> int:
        """Digits a mean over these grades can honestly carry.

        A mean of grades drawn from ``used`` distinct values on ``cases`` items
        is not a continuous quantity, and quoting it to more places than the
        data has is how two evaluation runs come to differ in a decimal nobody
        can act on. One place per order of magnitude of the resolution, floored
        at one -- a convention, stated here so it can be argued with.
        """
        return max(1, len(str(max(1, self.used))))

    def summarise(self) -> str:
        value, count = self.commonest
        return (
            f"{self.assessor:22} used {self.used:3d} of {self.scale.offered:3d} points "
            f"({self.wasted:.3f} wasted), {self.at_ends:.2f} on the ends, "
            f"commonest {value} x{count}"
        )


def resolution(assessor: str, grades: Sequence[int], scale: Scale) -> Resolution:
    """Count what an assessor did with its scale.

    Raises:
        ValueError: No grades.
    """
    if not grades:
        raise ValueError("no grades to measure a resolution over")
    ends = sum(1 for g in grades if g in (scale.low, scale.high))
    commonest = max(set(grades), key=grades.count)
    return Resolution(
        assessor=assessor,
        scale=scale,
        cases=len(grades),
        used=len(set(grades)),
        at_ends=round(ends / len(grades), 4),
        commonest=(commonest, grades.count(commonest)),
    )


# --------------------------------------------------------------------------
# Readings, and the one that cannot be read
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Item:
    """One thing a system was asked to do, and what two systems said.

    Attributes:
        iid: Stable identifier. **Not an index**: the whole of
            :func:`alignment_damage` exists because one published artefact
            stores grades against positions instead of these.
        instruction: What was asked.
        context: Any input the instruction refers to. Often empty.
        reference: The gold answer.
        answers: System name to what it produced.
    """

    iid: str
    instruction: str
    context: str
    reference: str
    answers: Mapping[str, str]

    def answer(self, system: str) -> str:
        if system not in self.answers:
            raise KeyError(f"{self.iid} has no answer from {system!r}")
        return self.answers[system]

    @property
    def prompt(self) -> str:
        return f"{self.instruction}\n\n{self.context}".strip()


@dataclass(frozen=True, slots=True)
class Reading:
    """One assessor's grades for one system over one item set.

    Attributes:
        assessor: Who or what graded.
        system: Whose answers were graded.
        scale: What it graded on.
        layer: ``adapted`` for a published reading, ``authored`` for one written
            here. Never blend the two into a single rate -- Part 13's rule, and
            the gap between the layers in this part is 0.24 of a kappa.
        asked: How many items were put to it.
        scores: ``iid`` to grade. Empty when the reading is positional.
        positional: Grades in the order they were produced, with no item
            attached. A reading arrives like this when the harness that made it
            appended to a list and skipped what it could not parse.
        why: Optional per-item reason.
        note: What is known about how it was produced.
    """

    assessor: str
    system: str
    scale: Scale
    layer: str
    asked: int
    scores: Mapping[str, int] = MappingProxyType({})
    positional: tuple[int, ...] = ()
    why: Mapping[str, str] = MappingProxyType({})
    note: str = ""

    @property
    def aligned(self) -> bool:
        """Whether every grade can be attached to the item it was given for.

        False for a positional reading that is short, and that is the only
        honest answer: the harness recorded which grades it kept and not which
        items they were for.
        """
        return bool(self.scores) and len(self.scores) == self.asked

    @property
    def kept(self) -> int:
        return len(self.scores) if self.scores else len(self.positional)

    @property
    def name(self) -> str:
        return f"{self.assessor}/{self.system}"

    def of(self, iid: str) -> int:
        """The grade for one item.

        Raises:
            ConfigError: The reading is positional and short, so no grade can be
                attached to any item. Returning the value at that index would be
                the bug this class exists to make impossible.
        """
        if not self.aligned:
            raise ConfigError(
                f"{self.name} kept {self.kept} grades for {self.asked} items and did not "
                "record which item each one was for. Indexing into it would attach every "
                "grade after the gap to the wrong item; see alignment_damage()."
            )
        if iid not in self.scores:
            raise KeyError(f"{self.name} has no grade for {iid!r}")
        return self.scores[iid]

    def values(self, order: Sequence[str]) -> list[int]:
        """Grades in a stated item order, for a paired comparison.

        Raises:
            ConfigError: The reading is not aligned.
        """
        return [self.of(iid) for iid in order]

    def grades(self) -> list[int]:
        """Every grade, in whatever order is available. Safe on a short reading.

        Use it for a distribution -- :func:`resolution`, a histogram, a mean over
        the survivors. Never for anything paired.
        """
        return list(self.positional) if not self.scores else [self.scores[k] for k in self.scores]


@dataclass(frozen=True, slots=True)
class Calibration:
    """An item set, and every reading anyone has taken of it."""

    source: str
    rubric: Mapping[int, str]
    items: tuple[Item, ...]
    readings: tuple[Reading, ...]
    note: str = ""

    @property
    def order(self) -> tuple[str, ...]:
        return tuple(item.iid for item in self.items)

    def reading(self, assessor: str, system: str = "model-1") -> Reading:
        for reading in self.readings:
            if reading.assessor == assessor and reading.system == system:
                return reading
        raise KeyError(f"no reading by {assessor!r} of {system!r}")

    def item(self, iid: str) -> Item:
        for item in self.items:
            if item.iid == iid:
                return item
        raise KeyError(f"no item {iid!r}")


def load_calibration(path: Path | str) -> Calibration:
    """Read a calibration set, refusing one that does not declare where it came from.

    Raises:
        ConfigError: The file does not declare a ``source``, or a reading does
            not declare a ``layer``. Part 10's rule: a grade written by a person
            and a grade returned by a model support different claims, and the
            difference disappears the moment it is not written down.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not str(payload.get("source", "")):
        raise ConfigError(
            f"{Path(path).name} does not declare a `source`. Every number in a judge "
            "report is measured against these grades; who produced them decides what "
            "the report means."
        )
    readings: list[Reading] = []
    for row in payload["readings"]:
        if not str(row.get("layer", "")):
            raise ConfigError(
                f"the reading by {row.get('assessor')!r} does not declare a `layer`; "
                "a published reading and one written here are not the same evidence"
            )
        scale = SCALES.get(str(row["scale"]))
        if scale is None:
            raise ConfigError(f"unknown scale {row['scale']!r}; try {sorted(SCALES)}")
        readings.append(
            Reading(
                assessor=str(row["assessor"]),
                system=str(row["system"]),
                scale=scale,
                layer=str(row["layer"]),
                asked=int(row["asked"]),
                scores=MappingProxyType(
                    {str(k): int(v) for k, v in dict(row.get("scores", {})).items()}
                ),
                positional=tuple(int(v) for v in row.get("positional", ())),
                why=MappingProxyType({str(k): str(v) for k, v in dict(row.get("why", {})).items()}),
                note=str(row.get("note", "")),
            )
        )
    systems = [str(s) for s in payload.get("systems", ())]
    return Calibration(
        source=str(payload["source"]),
        rubric=MappingProxyType({int(k): str(v) for k, v in dict(payload["rubric"]).items()}),
        items=tuple(
            Item(
                iid=str(row["iid"]),
                instruction=str(row["instruction"]),
                context=str(row["input"]),
                reference=str(row["reference"]),
                answers=MappingProxyType({s: str(row[s]) for s in systems if s in row}),
            )
            for row in payload["items"]
        ),
        readings=tuple(readings),
        note=str(payload.get("note", "")),
    )


# --------------------------------------------------------------------------
# What a dropped grade costs
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Alignment:
    """What a positional reading with a gap in it can still support.

    Attributes:
        reading: Its name.
        asked: Items put to the assessor.
        kept: Grades it wrote down.
        expected_misaligned: Items that end up against the wrong grade, averaged
            over every equally likely position for the gap. For a single drop in
            ``n`` items it is ``(n - 1) / 2`` -- **half the set**, not one item.
        worst_misaligned: The same number if the gap were at the front.
        hypotheses: How many distinct alignments are consistent with the file.
    """

    reading: str
    asked: int
    kept: int
    expected_misaligned: float
    worst_misaligned: int
    hypotheses: int

    @property
    def dropped(self) -> int:
        return self.asked - self.kept

    @property
    def usable(self) -> bool:
        return self.dropped == 0

    def summarise(self) -> str:
        if self.usable:
            return f"{self.reading}: {self.kept} of {self.asked}, aligned"
        return (
            f"{self.reading}: {self.kept} of {self.asked}, {self.dropped} dropped -- "
            f"{self.hypotheses} possible alignments, {self.expected_misaligned:.1f} items "
            f"expected against the wrong grade"
        )


def alignment_damage(reading: Reading) -> Alignment:
    """Price a reading that lost grades to a parse failure.

    The cost of a dropped grade is not the grade. A harness that appends to a
    list and ``continue``s past a reply it cannot read produces a list that is
    *shorter* than the item set, and every grade after the gap belongs to the
    item before the one it sits against. With the gap equally likely anywhere,
    the expected number of items carrying somebody else's grade is ``(n - 1)/2``.

    The published artefact this models loses one grade in a hundred, prints
    ``Number of scores: 99 of 100``, and then averages the survivors. Nothing
    raises, and the mean it reports is over a population the other judge's mean
    is not over.

    Raises:
        ValueError: The reading kept more grades than it was asked for.
    """
    if reading.kept > reading.asked:
        raise ValueError(
            f"{reading.name} has {reading.kept} grades for {reading.asked} items; "
            "an assessor cannot answer more questions than it was asked"
        )
    dropped = reading.asked - reading.kept
    if dropped == 0:
        return Alignment(reading.name, reading.asked, reading.kept, 0.0, 0, 1)
    if dropped == 1:
        hypotheses = reading.asked
        expected = (reading.asked - 1) / 2
    else:
        hypotheses = -1
        expected = float(reading.asked - 1)
    return Alignment(
        reading=reading.name,
        asked=reading.asked,
        kept=reading.kept,
        expected_misaligned=round(expected, 4),
        worst_misaligned=reading.asked - 1,
        hypotheses=hypotheses,
    )


def realignments(reading: Reading, order: Sequence[str]) -> tuple[tuple[str, ...], ...]:
    """Every item ordering consistent with a reading that dropped exactly one grade.

    One per position the gap could have been in, each naming the items the kept
    grades would line up against under that hypothesis.

    Raises:
        ValueError: The reading did not drop exactly one grade, so the set of
            consistent alignments is not enumerable at this size.
    """
    if reading.asked - reading.kept != 1:
        raise ValueError(
            f"{reading.name} dropped {reading.asked - reading.kept}; realignments() "
            "handles exactly one, which is the case the published artefacts show"
        )
    return tuple(tuple(iid for j, iid in enumerate(order) if j != gap) for gap in range(len(order)))


@dataclass(frozen=True, slots=True)
class Spread:
    """The range a statistic takes over every alignment a short reading allows.

    Attributes:
        statistic: What was computed.
        low: Its smallest value over the hypotheses.
        high: Its largest.
        naive: What a plain ``zip`` of the two lists returns -- which is the
            hypothesis that the gap was at the **end**, chosen by the iteration
            protocol rather than by anybody.
    """

    statistic: str
    low: float
    high: float
    naive: float

    @property
    def width(self) -> float:
        return round(self.high - self.low, 6)

    @property
    def decided(self) -> bool:
        """Whether the file pins the statistic down at all."""
        return self.width < 0.05

    def summarise(self) -> str:
        verdict = "pinned" if self.decided else "undetermined"
        return (
            f"{self.statistic}: [{self.low:+.3f}, {self.high:+.3f}] {verdict}; "
            f"zip() reports {self.naive:+.3f}"
        )


def spread(
    short: Reading,
    other: Reading,
    order: Sequence[str],
    statistic: Callable[[Sequence[int], Sequence[int]], float],
    *,
    name: str = "statistic",
) -> Spread:
    """How much a statistic moves across the alignments a short reading permits.

    Hand in the statistic as a function, the way
    :func:`fsllm.metrics.rewards_truncation` and
    :func:`fsllm.longmem.rewards_brevity` take theirs. The point is not this
    correlation or that one -- it is that a number computed from a file with an
    unrecorded gap is **one of many**, and the one a plain ``zip`` returns is the
    one where the gap fell last.

    Raises:
        ValueError: ``short`` did not drop exactly one grade, or ``other`` is not
            aligned.
    """
    kept = list(short.positional) if short.positional else short.grades()
    values = other.values(order)
    results = [
        statistic(kept, [values[j] for j, _ in enumerate(order) if j != gap])
        for gap in range(len(order))
    ]
    return Spread(
        statistic=name,
        low=round(min(results), 6),
        high=round(max(results), 6),
        naive=round(statistic(kept, values[: len(kept)]), 6),
    )


# --------------------------------------------------------------------------
# Agreement, and the statistics that look like it
# --------------------------------------------------------------------------


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def pearson(a: Sequence[float], b: Sequence[float]) -> float:
    """Linear correlation. The statistic every source quotes a threshold on.

    It measures whether two assessors move together, which is not whether they
    would make the same call. Two judges correlating at 0.805 on this module's
    own data agree on the exact grade five times in a hundred.

    Raises:
        ValueError: Unequal lengths, or either sequence is constant.
    """
    if len(a) != len(b):
        raise ValueError(f"paired sequences must match; got {len(a)} and {len(b)}")
    if len(a) < 2:
        raise ValueError("a correlation needs at least two cases")
    ma, mb = _mean(a), _mean(b)
    va = sum((x - ma) ** 2 for x in a)
    vb = sum((y - mb) ** 2 for y in b)
    if va == 0.0 or vb == 0.0:
        raise ValueError(
            "one assessor gave every case the same grade, so a correlation is undefined; "
            "resolution() is the instrument for that reading, not this one"
        )
    covariance = sum((x - ma) * (y - mb) for x, y in zip(a, b, strict=True))
    return round(covariance / math.sqrt(va * vb), 6)


def _ranks(values: Sequence[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    out = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        average = (i + j) / 2 + 1
        for k in range(i, j + 1):
            out[order[k]] = average
        i = j + 1
    return out


def spearman(a: Sequence[float], b: Sequence[float]) -> float:
    """Rank correlation, with ties averaged. Survives a nonlinear scale; ties still hurt."""
    return pearson(_ranks(a), _ranks(b))


def kendall_tau(a: Sequence[float], b: Sequence[float]) -> float:
    """Tau-b: concordant minus discordant pairs, corrected for ties on both sides."""
    if len(a) != len(b):
        raise ValueError(f"paired sequences must match; got {len(a)} and {len(b)}")
    concordant = discordant = ties_a = ties_b = 0
    for i in range(len(a)):
        for j in range(i + 1, len(a)):
            da, db = a[i] - a[j], b[i] - b[j]
            if da == 0 and db == 0:
                ties_a += 1
                ties_b += 1
            elif da == 0:
                ties_a += 1
            elif db == 0:
                ties_b += 1
            elif (da > 0) == (db > 0):
                concordant += 1
            else:
                discordant += 1
    pairs = concordant + discordant
    denominator = math.sqrt((pairs + ties_a) * (pairs + ties_b))
    return round((concordant - discordant) / denominator, 6) if denominator else 0.0


@dataclass(frozen=True, slots=True)
class Binning:
    """Cut points that turn a wide scale into a narrow one.

    A binning is **part of the judge**, not a presentation choice made after the
    fact. Measured on this module's data: moving the cuts across five defensible
    positions moves the weak judge's agreement with a reader by 0.25 of a kappa
    and the strong judge's by 0.04 -- so *the judge that uses more of its scale
    is the one whose reported agreement is least stable*, which is the opposite
    of what its extra resolution is supposed to buy.
    """

    edges: tuple[int, ...]

    def __call__(self, score: int) -> int:
        for grade, edge in enumerate(self.edges):
            if score < edge:
                return grade
        return len(self.edges)

    @property
    def name(self) -> str:
        return "/".join(str(e) for e in self.edges)


DEFAULT_BINNING = Binning((40, 80))
"""Thirds of a hundred-point scale, rounded to the nearest ten. A convention."""


@dataclass(frozen=True, slots=True)
class Concordance:
    """Two assessors over the same items, by every statistic in circulation.

    Attributes:
        left: One assessor's name.
        right: The other's.
        cases: Paired items.
        pearson: Linear correlation on the raw grades.
        spearman: Rank correlation.
        kendall: Tau-b.
        same_scale: Whether the two readings were given the same scale. When
            they were not, ``verbatim`` and ``near`` compare numbers off two
            different rulers and mean nothing; ``summarise`` hides them.
        points: How many grades the two were folded onto before agreement was
            taken. Kappa needs one scale, and which one is a decision.
        verbatim: Share of items where the two wrote the *same number*, raw. On
            two judges sharing a hundred-point scale this reads 0.050.
        near: Share within ``tolerance`` of each other, raw.
        exact: Share agreeing after both were folded onto ``points``.
        agreement: Chance-corrected, linear-weighted, on the folded grades.
        decision: Chance-corrected agreement on the pass/fail call alone.
        flips: Items where the two made opposite pass/fail calls.
    """

    left: str
    right: str
    cases: int
    same_scale: bool
    points: int
    pearson: float
    spearman: float
    kendall: float
    verbatim: float
    near: float
    exact: float
    agreement: Agreement
    decision: Agreement
    flips: tuple[str, ...]

    @property
    def kappa(self) -> float:
        return self.agreement.kappa

    def summarise(self) -> str:
        raw = f"verbatim {self.verbatim:.3f} near {self.near:.3f} | " if self.same_scale else ""
        return (
            f"{self.left} vs {self.right} (n={self.cases}): "
            f"r {self.pearson:+.3f} rho {self.spearman:+.3f} tau {self.kendall:+.3f} | "
            f"{raw}exact {self.exact:.3f} | "
            f"kappa {self.kappa:+.3f} decision {self.decision.kappa:+.3f} "
            f"({len(self.flips)} flips)"
        )


def concord(
    left: Reading,
    right: Reading,
    order: Sequence[str],
    *,
    binning: Binning = DEFAULT_BINNING,
    pass_at: int | None = None,
    tolerance: int = 10,
) -> Concordance:
    """Every way of asking whether two assessors agree, in one table.

    The table is the point. A report that quotes one of these has picked the
    number that flatters the conclusion, usually by accident: correlation is the
    most forgiving of the six and it is the one with a published threshold
    attached to it.

    Args:
        left: One reading.
        right: The other, over the same items.
        order: The item order both are read in.
        binning: How to fold. Kappa needs both assessors on one scale, and the
            binning decides which: it produces ``len(edges) + 1`` grades, any
            reading offering more is folded onto them, and any reading already
            at or below that resolution is left alone. **The binning is part of
            the measurement**; :func:`bin_sensitivity` is how much of one.
        pass_at: The folded grade at or above which an item passes. Defaults to
            the top folded grade.
        tolerance: What counts as ``near``, on the wider scale.

    Raises:
        ConfigError: Either reading is not aligned.
    """
    a_raw = left.values(order)
    b_raw = right.values(order)
    points = len(binning.edges) + 1

    def fold(reading: Reading, values: Sequence[int]) -> list[int]:
        if reading.scale.offered <= points:
            return list(values)
        return [binning(v) for v in values]

    a_binned = fold(left, a_raw)
    b_binned = fold(right, b_raw)
    cut = points - 1 if pass_at is None else pass_at
    a_pass = [1 if v >= cut else 0 for v in a_binned]
    b_pass = [1 if v >= cut else 0 for v in b_binned]
    return Concordance(
        left=left.name,
        right=right.name,
        cases=len(order),
        same_scale=left.scale.name == right.scale.name,
        points=points,
        pearson=pearson(a_raw, b_raw),
        spearman=spearman(a_raw, b_raw),
        kendall=kendall_tau(a_raw, b_raw),
        verbatim=round(sum(1 for x, y in zip(a_raw, b_raw, strict=True) if x == y) / len(order), 4),
        near=round(
            sum(1 for x, y in zip(a_raw, b_raw, strict=True) if abs(x - y) <= tolerance)
            / len(order),
            4,
        ),
        exact=round(
            sum(1 for x, y in zip(a_binned, b_binned, strict=True) if x == y) / len(order), 4
        ),
        agreement=cohen_kappa(a_binned, b_binned, weighted=True),
        decision=cohen_kappa(a_pass, b_pass),
        flips=tuple(iid for iid, x, y in zip(order, a_pass, b_pass, strict=True) if x != y),
    )


@dataclass(frozen=True, slots=True)
class Sensitivity:
    """How much a binning choice moved the agreement it was only meant to present.

    Attributes:
        left: The reading whose scale was folded.
        right: What it was compared against.
        by_binning: Each binning's name and the kappa it produced.
    """

    left: str
    right: str
    by_binning: tuple[tuple[str, float], ...]

    @property
    def span(self) -> float:
        values = [k for _, k in self.by_binning]
        return round(max(values) - min(values), 6)

    @property
    def best(self) -> tuple[str, float]:
        return max(self.by_binning, key=lambda pair: pair[1])

    def summarise(self) -> str:
        rows = "  ".join(f"{name} {k:+.3f}" for name, k in self.by_binning)
        return f"{self.left} vs {self.right}: span {self.span:.3f}  [{rows}]"


def bin_sensitivity(
    left: Reading,
    right: Reading,
    order: Sequence[str],
    binnings: Sequence[Binning],
) -> Sensitivity:
    """Sweep the cut points and report how far the answer travelled.

    Raises:
        ValueError: No binnings given.
    """
    if not binnings:
        raise ValueError("a sensitivity needs at least two binnings to be a sensitivity")
    return Sensitivity(
        left=left.name,
        right=right.name,
        by_binning=tuple((b.name, concord(left, right, order, binning=b).kappa) for b in binnings),
    )


# --------------------------------------------------------------------------
# A judge is a classifier. The tenth time, and this time it is the subject.
# --------------------------------------------------------------------------

OUTCOMES: tuple[str, ...] = ("true-accept", "false-accept", "true-reject", "false-reject")
"""The four cells, named for what they cost rather than for a sign convention.

A *false accept* ships a wrong answer behind a green suite. A *false reject*
reverts a real improvement. They are not symmetric, they are not priced by the
same team, and an accuracy figure contains neither.
"""


@dataclass(frozen=True, slots=True)
class ClassifierScore:
    """Both error rates, on their own populations, plus the baselines.

    This is the shape nine earlier parts each wrote for themselves -- Part 09's
    gate, Part 11's judge, Part 12's router, Part 14's stop rule, Part 15's
    detector, Part 19's grader, Part 21's selector, Part 22's memory grader,
    Part 23's benchmark scorer. It is here once so the tenth one does not.

    Attributes:
        name: What was scored.
        cases: Items decided.
        positives: Items that should pass.
        negatives: Items that should not.
        true_accept: Correctly passed.
        false_accept: Passed and should not have been.
        true_reject: Correctly failed.
        false_reject: Failed and should not have been.
        agreement: Chance-corrected agreement with the truth.
        majority: What always answering the commoner label would score.
    """

    name: str
    cases: int
    positives: int
    negatives: int
    true_accept: int
    false_accept: int
    true_reject: int
    false_reject: int
    agreement: Agreement
    majority: float

    @property
    def accuracy(self) -> float:
        return round((self.true_accept + self.true_reject) / self.cases, 4)

    @property
    def lift(self) -> float:
        """Accuracy above the constant baseline. Often the whole story."""
        return round(self.accuracy - self.majority, 4)

    @property
    def kappa(self) -> float:
        return self.agreement.kappa

    @property
    def false_accept_rate(self) -> float:
        """Of the things that should have failed, the share that passed."""
        return round(self.false_accept / self.negatives, 4) if self.negatives else 0.0

    @property
    def false_reject_rate(self) -> float:
        """Of the things that should have passed, the share that failed."""
        return round(self.false_reject / self.positives, 4) if self.positives else 0.0

    def summarise(self) -> str:
        return (
            f"{self.name:22} acc {self.accuracy:.3f} (majority {self.majority:.3f}, "
            f"lift {self.lift:+.3f})  kappa {self.kappa:+.3f}  "
            f"false-accept {self.false_accept_rate:.3f} ({self.false_accept}/{self.negatives})  "
            f"false-reject {self.false_reject_rate:.3f} ({self.false_reject}/{self.positives})"
        )


def score_classifier(
    name: str,
    truth: Sequence[bool],
    called: Sequence[bool],
) -> ClassifierScore:
    """Score any yes/no instrument against a labelled set.

    Raises:
        ValueError: Unequal lengths, or nothing to score.
    """
    if len(truth) != len(called):
        raise ValueError(
            f"{name}: {len(called)} decisions for {len(truth)} labels; a classifier is "
            "scored on the cases it was asked about, in order"
        )
    if not truth:
        raise ValueError(f"{name}: no labelled cases")
    positives = sum(1 for t in truth if t)
    negatives = len(truth) - positives
    pairs = list(zip(truth, called, strict=True))
    labels = [1 if t else 0 for t in truth]
    commonest = max(set(labels), key=labels.count)
    return ClassifierScore(
        name=name,
        cases=len(truth),
        positives=positives,
        negatives=negatives,
        true_accept=sum(1 for t, c in pairs if t and c),
        false_accept=sum(1 for t, c in pairs if not t and c),
        true_reject=sum(1 for t, c in pairs if not t and not c),
        false_reject=sum(1 for t, c in pairs if t and not c),
        agreement=cohen_kappa(labels, [1 if c else 0 for c in called]),
        majority=round(labels.count(commonest) / len(labels), 4),
    )


def baselines(truth: Sequence[bool]) -> tuple[ClassifierScore, ClassifierScore]:
    """The two constants, so a table can never be published without them.

    ``always-pass`` is the instrument a broken judge degrades into, and it is
    what Part 19 measured a production relevance grader as. ``always-fail`` is
    its mirror. Any instrument that does not clear both on kappa has learned
    nothing, and on a skewed set it can clear both on *accuracy* while doing so.
    """
    return (
        score_classifier("always-pass", truth, [True] * len(truth)),
        score_classifier("always-fail", truth, [False] * len(truth)),
    )


@dataclass(frozen=True, slots=True)
class Operating:
    """One threshold, and what the instrument costs there."""

    threshold: int
    score: ClassifierScore

    def summarise(self) -> str:
        return f"pass >= {self.threshold:3d}  {self.score.summarise()}"


def sweep_threshold(
    reading: Reading,
    truth: Sequence[bool],
    order: Sequence[str],
    thresholds: Sequence[int],
) -> tuple[Operating, ...]:
    """Score one assessor at every operating point you might ship.

    Raises:
        ValueError: No thresholds, or the truth does not match the order.
    """
    if not thresholds:
        raise ValueError("a sweep needs thresholds")
    if len(truth) != len(order):
        raise ValueError(f"{len(truth)} labels for {len(order)} items")
    values = reading.values(order)
    return tuple(
        Operating(t, score_classifier(f"{reading.name}@{t}", truth, [v >= t for v in values]))
        for t in thresholds
    )


@dataclass(frozen=True, slots=True)
class Transfer:
    """What happens when a threshold tuned on one instrument is used on another.

    Attributes:
        source: The instrument the threshold was chosen on.
        target: The instrument it was carried to.
        threshold: The value carried.
        on_source: What it cost where it was chosen.
        on_target: What it costs where it was taken.
    """

    source: str
    target: str
    threshold: int
    on_source: ClassifierScore
    on_target: ClassifierScore

    @property
    def survives(self) -> bool:
        """Whether both error rates stayed within half again of what they were."""
        return (
            self.on_target.false_accept_rate <= self.on_source.false_accept_rate * 1.5 + 1e-9
            and self.on_target.false_reject_rate <= self.on_source.false_reject_rate * 1.5 + 1e-9
        )

    def summarise(self) -> str:
        verdict = "holds" if self.survives else "does not transfer"
        return (
            f"threshold {self.threshold} from {self.source} to {self.target}: {verdict} "
            f"(false-reject {self.on_source.false_reject_rate:.3f} -> "
            f"{self.on_target.false_reject_rate:.3f}, false-accept "
            f"{self.on_source.false_accept_rate:.3f} -> "
            f"{self.on_target.false_accept_rate:.3f})"
        )


def transfers(
    source: Reading,
    target: Reading,
    truth: Sequence[bool],
    order: Sequence[str],
    *,
    thresholds: Sequence[int],
    pick: Callable[[ClassifierScore], float] = lambda s: s.kappa,
) -> Transfer:
    """Choose an operating point on one assessor, then pay for it on another.

    An operating point is a decision about which error you would rather make,
    and it is taken against one instrument's distribution of scores. Carrying it
    to a second instrument carries the number and not the decision.

    Raises:
        ValueError: No thresholds.
    """
    best = max(sweep_threshold(source, truth, order, thresholds), key=lambda o: pick(o.score))
    values = target.values(order)
    return Transfer(
        source=source.name,
        target=target.name,
        threshold=best.threshold,
        on_source=best.score,
        on_target=score_classifier(
            f"{target.name}@{best.threshold}", truth, [v >= best.threshold for v in values]
        ),
    )


# --------------------------------------------------------------------------
# What the harness does with a reply it cannot read
# --------------------------------------------------------------------------

PARSE_POLICIES: tuple[str, ...] = ("raise", "drop", "default")
"""The three things a harness does with an unreadable judge reply.

``raise`` stops and says so. ``drop`` keeps the survivors, which is the
published behaviour of one audited notebook and costs
:func:`alignment_damage`. ``default`` substitutes a value, which is the
published behaviour of another and puts a number in the report that no judge
produced. Only the first leaves the report honest, and only the first is
inconvenient.
"""

_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
_RANGE = re.compile(r"\b\d+\s*(?:-|\u2013|to)\s*\d+\b")


@dataclass(frozen=True, slots=True)
class Reply:
    """One judge reply, as it arrived.

    Attributes:
        rid: Identifier.
        kind: The shape it is, for reporting error rates per shape.
        text: What came back.
        value: The grade a person reads out of it, or ``None`` when there is
            none to read. This is the reference :func:`parse_score` is scored
            against -- a parser is a classifier too.
        why: What makes it that shape.
    """

    rid: str
    kind: str
    text: str
    value: int | None
    why: str = ""


@dataclass(frozen=True, slots=True)
class Parsed:
    """What a parser made of a reply.

    Attributes:
        rid: Which reply.
        value: The integer recovered, or ``None``.
        how: Which rule fired.
        suspect: The value parsed, is inside the scale, and sits where a reply
            on a *different* scale would sit. One of these is noise; a run where
            they dominate is a judge answering out of five when it was asked out
            of a hundred, and no failure policy reaches it because nothing
            failed.
    """

    rid: str
    value: int | None
    how: str
    suspect: bool = False

    @property
    def readable(self) -> bool:
        return self.value is not None


def parse_score(reply: Reply, scale: Scale) -> Parsed:
    """Recover a grade from a reply, as forgivingly as the grammar allows.

    Handles the shapes that are recoverable -- a bare number, a labelled field,
    ``85/100``, a fenced JSON object, a number inside a sentence, markdown
    emphasis -- and refuses the ones that are not: a range names two grades, a
    refusal names none, an empty completion names none, and a grade in words is
    on no scale at all.

    Refusing a range is the decision worth arguing with. Averaging ``80-90`` to
    85 is defensible and it is also a grade the judge declined to give, which is
    exactly the information the report needs.
    """
    text = reply.text.strip()
    if not text:
        return Parsed(reply.rid, None, "empty")
    if _RANGE.search(text):
        return Parsed(reply.rid, None, "range")
    if re.search(r"\bN/?A\b", text, flags=re.IGNORECASE):
        return Parsed(reply.rid, None, "not-applicable")
    numbers = _NUMBER.findall(text)
    if not numbers:
        return Parsed(reply.rid, None, "no-number")
    value = int(float(numbers[0]))
    how = "bare" if re.fullmatch(r"-?\d+", text) else "extracted"
    if not scale.holds(value):
        return Parsed(reply.rid, None, "out-of-scale")
    return Parsed(reply.rid, value, how, suspect=_suspect(value, scale))


def _suspect(value: int, scale: Scale) -> bool:
    """A grade that is valid here and is where a five-point answer would land."""
    return scale.name == "hundred" and 1 <= value <= SCALES["likert"].high


@dataclass(frozen=True, slots=True)
class ParseReport:
    """What one policy did to a run of replies.

    Attributes:
        policy: Which of :data:`PARSE_POLICIES`.
        asked: Replies handled.
        readable: Replies a grade could be recovered from.
        dropped: Items that left the report entirely.
        invented: Grades in the report that no judge produced.
        suspect: Grades that parsed and may be on another scale.
        reported: The mean this policy puts in the report.
        honest: The mean over the replies that actually carried a grade.
        misattributed: Items the policy records as a **failure of the system
            under test** that were failures of the judge. Non-zero only for
            ``default``, and only when the substituted value sits below the pass
            mark -- which is exactly where one audited pipeline puts it, with a
            default of 3 and ``passed = score >= 4``.
    """

    policy: str
    asked: int
    readable: int
    dropped: int
    invented: int
    suspect: int
    reported: float
    honest: float
    misattributed: int = 0

    @property
    def drift(self) -> float:
        """How far the policy moved the headline from what was measured."""
        return round(self.reported - self.honest, 4)

    @property
    def denominator(self) -> int:
        return self.asked - self.dropped

    def summarise(self) -> str:
        blamed = f", {self.misattributed} blamed on the system" if self.misattributed else ""
        return (
            f"{self.policy:8} reports {self.reported:6.2f} over {self.denominator:3d} of "
            f"{self.asked} items (honest {self.honest:6.2f}, drift {self.drift:+6.2f}); "
            f"{self.dropped} dropped, {self.invented} invented, "
            f"{self.suspect} suspect{blamed}"
        )


def parse_damage(
    replies: Sequence[Reply],
    scale: Scale,
    *,
    policy: str = "drop",
    default: int | None = None,
    pass_at: int | None = None,
) -> ParseReport:
    """Price one policy for unreadable replies against the same set of replies.

    The three policies differ only in what they do with the replies a parser
    cannot read, and that is enough to move the headline: ``drop`` reports a mean
    over a smaller population than the one it was asked about, and ``default``
    reports a mean containing grades nothing produced. ``raise`` reports nothing
    and is the only one whose number means what it says.

    Args:
        replies: What came back.
        scale: What the judge was asked to answer on.
        policy: One of :data:`PARSE_POLICIES`.
        default: The grade ``default`` substitutes. Required for that policy and
            **has no sensible value** -- the midpoint is the one the audited
            source picks, and on a suite whose pass mark is above the midpoint
            it silently records every judge failure as a failure of the system
            under test.
        pass_at: The grade at or above which an item passes, used only to count
            ``misattributed``. Leave it out and the column reads zero, which is
            not the same as the failure not happening.

    Raises:
        ValueError: Unknown policy, or ``default`` missing for the policy that
            needs it.
        ConfigError: ``policy="raise"`` and a reply could not be read. That is
            the policy working.
    """
    if policy not in PARSE_POLICIES:
        raise ValueError(f"no parse policy {policy!r}; try {list(PARSE_POLICIES)}")
    if policy == "default" and default is None:
        raise ValueError(
            "policy='default' needs a value to substitute, and there is no right one; "
            "state it so it appears in the report"
        )
    parsed = [parse_score(reply, scale) for reply in replies]
    misattributed = 0
    readable = [p for p in parsed if p.value is not None]
    grades = [float(p.value) for p in parsed if p.value is not None]
    honest = _mean(grades) if grades else 0.0
    if policy == "raise":
        unreadable = [p for p in parsed if p.value is None]
        if unreadable:
            raise ConfigError(
                f"{len(unreadable)} of {len(parsed)} replies carried no grade "
                f"({', '.join(sorted({p.how for p in unreadable}))}); a mean over the rest "
                "is a mean over a different set of items than the one you asked about"
            )
        kept = list(grades)
        dropped = invented = 0
    elif policy == "drop":
        kept = list(grades)
        dropped, invented = len(parsed) - len(readable), 0
    else:
        substitute = float(default if default is not None else 0)
        kept = [float(p.value) if p.value is not None else substitute for p in parsed]
        dropped, invented = 0, len(parsed) - len(readable)
        if pass_at is not None and substitute < pass_at:
            misattributed = invented
    return ParseReport(
        policy=policy,
        asked=len(parsed),
        readable=len(readable),
        dropped=dropped,
        invented=invented,
        suspect=sum(1 for p in readable if p.suspect),
        reported=round(_mean(kept) if kept else 0.0, 4),
        honest=round(honest, 4),
        misattributed=misattributed,
    )


def load_replies(path: Path | str) -> tuple[Reply, ...]:
    """Read a reply set, refusing one that does not declare its source.

    Raises:
        ConfigError: No ``source``.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not str(payload.get("source", "")):
        raise ConfigError(
            f"{Path(path).name} does not declare a `source`. A collection of real judge "
            "replies and a set written to exercise a parser measure different things."
        )
    return tuple(
        Reply(
            rid=str(row["rid"]),
            kind=str(row["kind"]),
            text=str(row["text"]),
            value=None if row.get("value") is None else int(row["value"]),
            why=str(row.get("why", "")),
        )
        for row in payload["replies"]
    )


# --------------------------------------------------------------------------
# Position bias
# --------------------------------------------------------------------------

PREFERENCES: tuple[str, ...] = ("a", "b", "tie")


@dataclass(frozen=True, slots=True)
class Pair:
    """Two answers to one item, and the rule an authored judge applies to them.

    Attributes:
        pid: Identifier.
        iid: The item both answers address.
        a: The system whose answer is called A.
        b: The other.
        rule: ``"a"``, ``"b"``, ``"tie"`` -- or ``"first"``, meaning the judge
            takes whichever answer it was shown first. That is what a position
            bias *is*, written as a fixture so the probe can be validated.
        why: What makes the pair what it is.
    """

    pid: str
    iid: str
    a: str
    b: str
    rule: str
    why: str = ""


@runtime_checkable
class Pairwise(Protocol):
    """Reads two answers and names the better one, in the order it was shown."""

    @property
    def name(self) -> str: ...

    def prefer(self, pair: Pair, shown_first: str) -> str: ...


@dataclass(frozen=True, slots=True)
class AuthoredPairwise:
    """Replays a file of preference rules, honouring which answer was shown first."""

    rules: Mapping[str, str]
    name: str = "authored"

    def prefer(self, pair: Pair, shown_first: str) -> str:
        rule = self.rules.get(pair.pid, pair.rule)
        if rule == "first":
            return shown_first
        return rule


@dataclass(frozen=True, slots=True)
class FirstWins:
    """Always prefers whatever it saw first. The positive control.

    Its bias is total and built in, so :func:`position_bias` reading anything
    below 1.000 against it is a bug in the probe. Part 11's
    :class:`fsllm.judge.LengthBiasedJudge` holds the same place, and for the
    same reason: an instrument that has never fired is an assertion.
    """

    name: str = "first-wins"

    def prefer(self, pair: Pair, shown_first: str) -> str:
        return shown_first


@dataclass(frozen=True, slots=True)
class Impartial:
    """Answers the same way whichever order it is shown. The negative control."""

    verdict: str = "a"
    name: str = "impartial"

    def prefer(self, pair: Pair, shown_first: str) -> str:
        return self.verdict


@dataclass(frozen=True, slots=True)
class PositionBias:
    """How often showing the same two answers the other way round changed the answer.

    Attributes:
        judge: Its name.
        pairs: Pairs probed.
        consistent: Pairs answered the same way both times.
        inconsistent: Pairs that changed their mind.
        toward_first: Of the inconsistent ones, how many were resolved toward
            whichever answer came first. All of them, for a positional judge.
        ties: Pairs called a tie in both orders.
    """

    judge: str
    pairs: int
    consistent: int
    inconsistent: int
    toward_first: int
    ties: int

    @property
    def rate(self) -> float:
        """Share of pairs whose answer depends on the order they were shown in."""
        return round(self.inconsistent / self.pairs, 4) if self.pairs else 0.0

    @property
    def lean(self) -> float:
        """Of the pairs that flipped, the share that flipped toward first place."""
        return round(self.toward_first / self.inconsistent, 4) if self.inconsistent else 0.0

    def summarise(self) -> str:
        return (
            f"{self.judge:12} order changed the answer on {self.inconsistent}/{self.pairs} "
            f"({self.rate:.3f}), {self.lean:.3f} of those toward first, {self.ties} ties"
        )


def position_bias(judge: Pairwise, pairs: Sequence[Pair]) -> PositionBias:
    """Show every pair both ways round and count the pairs that changed their answer.

    Raises:
        ValueError: No pairs.
    """
    if not pairs:
        raise ValueError("a position probe needs pairs")
    consistent = inconsistent = toward_first = ties = 0
    for pair in pairs:
        forward = judge.prefer(pair, "a")
        backward = judge.prefer(pair, "b")
        if forward == backward:
            consistent += 1
            if forward == "tie":
                ties += 1
        else:
            inconsistent += 1
            if forward == "a" and backward == "b":
                toward_first += 1
    return PositionBias(
        judge=judge.name,
        pairs=len(pairs),
        consistent=consistent,
        inconsistent=inconsistent,
        toward_first=toward_first,
        ties=ties,
    )


def debiased(judge: Pairwise, pair: Pair) -> str:
    """The published fix: ask both ways and call it a tie when the answers differ.

    It is the right call and it **discards the measurement**. The disagreement
    it folds into a tie is the position bias, and this function is where an
    audited harness computes that number and throws it away -- the same shape as
    ``get_last_execution()`` returning the candidate the loop already scored
    worst. Run :func:`position_bias` over the same pairs and publish what this
    threw out.
    """
    forward = judge.prefer(pair, "a")
    backward = judge.prefer(pair, "b")
    return forward if forward == backward else "tie"


def load_pairs(path: Path | str) -> tuple[Pair, ...]:
    """Read a pairwise fixture, refusing one that does not declare its source.

    Raises:
        ConfigError: No ``source``.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not str(payload.get("source", "")):
        raise ConfigError(
            f"{Path(path).name} does not declare a `source`. A preference a person wrote "
            "validates the probe; a preference a model gave measures the model."
        )
    return tuple(
        Pair(
            pid=str(row["pid"]),
            iid=str(row["iid"]),
            a=str(row["a"]),
            b=str(row["b"]),
            rule=str(row["rule"]),
            why=str(row.get("why", "")),
        )
        for row in payload["pairs"]
    )


# --------------------------------------------------------------------------
# What a suite of this size can resolve
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Power:
    """The smallest difference a suite of this size can distinguish from noise.

    Attributes:
        cases: Items in the suite.
        alpha: The significance level the floor is computed at.
        discordant_needed: Items that must change hands, with none going the
            other way, before McNemar's exact test can clear ``alpha``.
        detectable: That count as a share of the suite.
    """

    cases: int
    alpha: float
    discordant_needed: int
    detectable: float

    @property
    def reachable(self) -> bool:
        return self.discordant_needed <= self.cases

    def summarise(self) -> str:
        if not self.reachable:
            return (
                f"n={self.cases}: no result is reachable at alpha {self.alpha} -- "
                f"{self.discordant_needed} items would have to change hands"
            )
        return (
            f"n={self.cases}: {self.discordant_needed} items must change hands, so nothing "
            f"smaller than {self.detectable:.3f} of the suite can be shown"
        )


def detectable(cases: int, *, alpha: float = 0.05) -> Power:
    """The floor under every paired comparison, before any data.

    McNemar's exact p-value with ``b`` disagreements one way and none the other
    is ``2 * 0.5**b``, so five one-sided disagreements give 0.0625 and six give
    0.03125. **Six is the floor at the conventional level, whatever the number
    of items**, which is the sentence this repository could not find a worked
    example of anywhere in the forty-one repositories it audits.

    The consequence is the useful part. A suite of forty items -- the sample cap
    in one audited evaluation pipeline -- cannot show a difference smaller than
    fifteen per cent of itself no matter how carefully it is run, and a suite of
    three cannot show anything at all.

    Raises:
        ValueError: Fewer than one case, or alpha outside ``(0, 1)``.
    """
    if cases < 1:
        raise ValueError("a suite needs at least one item")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1); got {alpha}")
    needed = 1
    while needed <= cases and mcnemar_exact(0, needed) > alpha:
        needed += 1
    if needed > cases:
        needed = 1
        while mcnemar_exact(0, needed) > alpha:
            needed += 1
    return Power(
        cases=cases,
        alpha=alpha,
        discordant_needed=needed,
        detectable=round(needed / cases, 4),
    )


def items_needed(effect: float, *, alpha: float = 0.05) -> int:
    """How many items a suite needs before an effect of this size could show.

    ``effect`` is the share of the suite you expect to change hands. Returns the
    smallest ``n`` whose floor is at or below it.

    Raises:
        ValueError: ``effect`` outside ``(0, 1]``.
    """
    if not 0.0 < effect <= 1.0:
        raise ValueError(f"effect must be a share in (0, 1]; got {effect}")
    floor = detectable(10_000, alpha=alpha).discordant_needed
    return max(floor, math.ceil(floor / effect))


@dataclass(frozen=True, slots=True)
class Resolvable:
    """Whether a comparison that was actually run could have said anything.

    Attributes:
        baseline: The arm compared against.
        candidate: The arm under test.
        cases: Items.
        agreed: Items where both arms did the same thing. They carry no
            information about the difference and they are most of a suite.
        for_candidate: Items only the candidate got right.
        for_baseline: Items only the baseline got right.
        power: The floor for a suite this size.
    """

    baseline: str
    candidate: str
    cases: int
    agreed: int
    for_candidate: int
    for_baseline: int
    power: Power

    @property
    def informative(self) -> int:
        return self.for_candidate + self.for_baseline

    @property
    def could_resolve(self) -> bool:
        """Whether enough items changed hands for any verdict to be possible."""
        return self.informative >= self.power.discordant_needed

    def summarise(self) -> str:
        verdict = "could resolve" if self.could_resolve else "cannot resolve anything"
        return (
            f"{self.candidate} vs {self.baseline}: {self.agreed}/{self.cases} agreed, "
            f"{self.for_candidate} to the candidate, {self.for_baseline} to the baseline -- "
            f"{verdict} (floor {self.power.discordant_needed})"
        )


def resolvable(
    baseline_name: str,
    baseline: Sequence[bool],
    candidate_name: str,
    candidate: Sequence[bool],
    *,
    alpha: float = 0.05,
) -> Resolvable:
    """Count what a comparison had to work with, before computing a p-value.

    Most of a suite agrees with itself, and the agreeing items are not evidence
    about a difference. Reporting ``n=200`` beside a comparison that turned on
    four items is the commonest way an evaluation overstates what it knows.

    Raises:
        ValueError: Unequal lengths, or nothing to compare.
    """
    if len(baseline) != len(candidate):
        raise ValueError(f"paired arms must match; got {len(baseline)} and {len(candidate)}")
    if not baseline:
        raise ValueError("no cases to compare")
    pairs = list(zip(baseline, candidate, strict=True))
    return Resolvable(
        baseline=baseline_name,
        candidate=candidate_name,
        cases=len(pairs),
        agreed=sum(1 for x, y in pairs if x == y),
        for_candidate=sum(1 for x, y in pairs if y and not x),
        for_baseline=sum(1 for x, y in pairs if x and not y),
        power=detectable(len(pairs), alpha=alpha),
    )


__all__ = [
    "DEFAULT_BINNING",
    "OUTCOMES",
    "PARSE_POLICIES",
    "PREFERENCES",
    "SCALES",
    "Alignment",
    "AuthoredPairwise",
    "Binning",
    "Calibration",
    "ClassifierScore",
    "Concordance",
    "FirstWins",
    "Impartial",
    "Item",
    "Operating",
    "Pair",
    "Pairwise",
    "ParseReport",
    "Parsed",
    "PositionBias",
    "Power",
    "Reading",
    "Reply",
    "Resolution",
    "Resolvable",
    "Scale",
    "Sensitivity",
    "Spread",
    "Transfer",
    "alignment_damage",
    "baselines",
    "bin_sensitivity",
    "concord",
    "debiased",
    "detectable",
    "items_needed",
    "kendall_tau",
    "load_calibration",
    "load_pairs",
    "load_replies",
    "parse_damage",
    "parse_score",
    "pearson",
    "position_bias",
    "realignments",
    "resolution",
    "resolvable",
    "score_classifier",
    "spearman",
    "spread",
    "sweep_threshold",
    "transfers",
]
