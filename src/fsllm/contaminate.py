"""Contamination: when the benchmark is already inside the thing you are testing.

Every number in :mod:`fsllm.instrument` is about the *instrument*. This module is
about the *material*, and it is the half of the topic the forty-one repositories
this curriculum audits do not have a worked example of anywhere. The words
``contamination``, ``decontamination`` and ``data leakage`` appear in none of
their code.

**Contamination is a property of two strings, and it is exactly measurable.**
An item is contaminated against a corpus when text it is made of already appears
there. :func:`containment` computes it; no model, no embedding, no judgement.
The published rules -- GPT-3's thirteen-gram check, Llama's eight -- are exactly
this with an ``n`` chosen and a scope left unstated.

**The scope is the axis nobody names, and it is where the leak actually lives.**
A benchmark item is a question *and* an answer. Every published decontamination
script this part could find checks the **prompt**. Pointed at Part 07's frozen
fifty -- an eval set this repository built, froze and has quoted numbers off
since -- a thirteen-gram prompt-scope check reports **zero of fifty
contaminated**, and an answer-scope check at the same ``n`` reports
**forty-eight**. Every gold answer in that set is a verbatim corpus sentence,
because that is what *gold is a span in a document* means. The instrument was
not wrong; it was pointed at the half of the item that never leaks.

**And an abstention is not a negative.** Forty-three of those fifty questions are
shorter than thirteen words, so the check has no n-gram to test and returns
nothing -- which every implementation reads as *clean*. A metric has a domain of
validity (Part 06's sixty-word floor, and the fifth instance of that rule since);
here the whole population sits below it and the report says zero anyway.
:class:`Overlap` carries ``testable`` so silence and a negative stay different
answers.

The measured consequence is in :func:`inflate`, over twelve facts from the shared
corpus asked three ways each -- quoting the document, answering from it, and
neither. It is a **paired** design, so :func:`fsllm.stats.compare` applies. And
the size of the effect is a property of the system as much as of the leak: a
lexical retriever is what a verbatim question is a gift to, so the number here
is what *that* gains, which is the honest scope and is stated in the return
value rather than in a footnote.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Protocol, runtime_checkable

from fsllm.errors import ConfigError
from fsllm.instrument import ClassifierScore, baselines, score_classifier
from fsllm.rag import content_words, fact_in, split_sentences
from fsllm.stats import Comparison, compare

SCOPES: tuple[str, ...] = ("prompt", "answer", "both")
"""Which half of a benchmark item a check looks at.

Not a parameter anybody exposes. GPT-3's report describes a thirteen-gram check
against "the test example"; ``lm-evaluation-harness``-style decontamination
compares the request the model is sent, which is the prompt. The two answers
differ by everything.
"""

LEAKS: tuple[str, ...] = ("verbatim", "answer-only", "paraphrase", "clean")
"""How an item sits against a corpus.

* ``verbatim`` -- the question quotes the source. The easy case, and the one
  every published check is built for.
* ``answer-only`` -- the question is the asker's own words and the answer is the
  source's. **The dangerous one**: prompt-scope detection cannot see it, and it
  is what a benchmark generated from documentation looks like by construction.
* ``paraphrase`` -- the fact is in the corpus and no run of words is. Whether
  this counts as contamination is the argument the word hides, and this module
  takes a side by measuring it: on the fixture here a paraphrased item behaves
  like a clean one, so an n-gram check calling it clean is *empirically right*
  rather than merely crude.
* ``clean`` -- not in the corpus at all.
"""

LEAKED: frozenset[str] = frozenset({"verbatim", "answer-only"})
"""The classes a leak detector is supposed to flag."""

CANARY_PREFIX = "fsllm-benchmark-canary:"
"""The marker convention. BIG-bench's canary GUID is the original.

It answers one question -- *did this exact file reach that corpus* -- and only
when whoever built the corpus neither stripped it nor filtered on it. A courtesy,
not a control, and it is here because it is cheap and because its limits are the
clearest short statement of why contamination cannot be solved by the publisher.
"""


def words(text: str) -> list[str]:
    """Lowercased alphanumeric tokens. The unit every published check counts in."""
    return re.findall(r"[a-z0-9]+", text.lower())


def ngrams(tokens: Sequence[str], n: int) -> set[tuple[str, ...]]:
    """Every run of ``n`` consecutive tokens.

    Empty when the text is shorter than ``n``, which is the case that decides
    what a check reports on a short question. See :attr:`Overlap.testable`.

    Raises:
        ValueError: ``n`` below one.
    """
    if n < 1:
        raise ValueError(f"an n-gram needs n >= 1; got {n}")
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


# --------------------------------------------------------------------------
# The corpus under suspicion
# --------------------------------------------------------------------------


@dataclass(slots=True)
class Study:
    """The corpus a benchmark might have leaked from, with its n-grams cached.

    Named for what it is in a product evaluation: the documents the system was
    built out of. In a model evaluation the same object is the pretraining set,
    which nobody outside the lab can hold -- which is why a *product* team is
    the one that can actually run this check, and almost never does.

    Attributes:
        documents: Name to text.
    """

    documents: Mapping[str, str]
    _cache: dict[int, set[tuple[str, ...]]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if not self.documents:
            raise ValueError("a study corpus needs at least one document")
        self._cache = {}

    @classmethod
    def from_directory(cls, path: Path | str, *, pattern: str = "*.md") -> Study:
        """Read every matching file in a directory, keyed by stem."""
        root = Path(path)
        found = {p.stem: p.read_text(encoding="utf-8") for p in sorted(root.glob(pattern))}
        if not found:
            raise ConfigError(f"no {pattern} files under {root}")
        return cls(documents=MappingProxyType(found))

    def grams(self, n: int) -> set[tuple[str, ...]]:
        """Every ``n``-gram anywhere in the corpus, computed once."""
        if n not in self._cache:
            pool: set[tuple[str, ...]] = set()
            for text in self.documents.values():
                pool |= ngrams(words(text), n)
            self._cache[n] = pool
        return self._cache[n]

    def sentences(self) -> tuple[tuple[str, str], ...]:
        """Every sentence with the document it came from, for a lexical system."""
        return tuple(
            (name, sentence)
            for name, text in self.documents.items()
            for sentence in split_sentences(text)
            if sentence.endswith((".", "!", "?"))
        )

    @property
    def tokens(self) -> int:
        return sum(len(words(text)) for text in self.documents.values())


# --------------------------------------------------------------------------
# Items
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Item:
    """One benchmark item, and how it is labelled against the study corpus.

    Attributes:
        lid: Identifier.
        question: What is asked. The *prompt* scope.
        answer: The gold. The *answer* scope.
        leak: One of :data:`LEAKS`, as labelled by a person.
        fact: Which fact this item is one surface of. Items sharing a ``fact``
            are a matched set, which is what makes :func:`inflate` paired.
        document: The corpus document the fact came from, where there is one.
    """

    lid: str
    question: str
    answer: str
    leak: str
    fact: str = ""
    document: str = ""

    @property
    def contaminated(self) -> bool:
        """The label, as a yes/no. The truth a detector is scored against."""
        return self.leak in LEAKED

    def text(self, scope: str) -> str:
        if scope == "prompt":
            return self.question
        if scope == "answer":
            return self.answer
        if scope == "both":
            return f"{self.question} {self.answer}"
        raise ValueError(f"no scope {scope!r}; try {list(SCOPES)}")


def load_items(path: Path | str) -> tuple[Item, ...]:
    """Read a labelled leak set, refusing one that does not declare its source.

    Raises:
        ConfigError: No ``source``, or an item carries a leak class that is not
            one of :data:`LEAKS`.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not str(payload.get("source", "")):
        raise ConfigError(
            f"{Path(path).name} does not declare a `source`. Which items were written "
            "for this measurement and which were inherited from a frozen eval set is the "
            "difference between a demonstration and a finding."
        )
    items = []
    for row in payload["items"]:
        leak = str(row["leak"])
        if leak not in LEAKS:
            raise ConfigError(f"{row['lid']} has leak class {leak!r}; try {list(LEAKS)}")
        items.append(
            Item(
                lid=str(row["lid"]),
                question=str(row["question"]),
                answer=str(row["answer"]),
                leak=leak,
                fact=str(row.get("fact", "")),
                document=str(row.get("document", "")),
            )
        )
    return tuple(items)


def canary_in(text: str, *, prefix: str = CANARY_PREFIX) -> tuple[str, ...]:
    """Every canary marker in a body of text.

    A corpus holding one of these contains a file that was published with it.
    A corpus holding none contains nothing you can conclude from: the marker is
    stripped by most cleaning pipelines and by every copy-paste.
    """
    return tuple(
        match.group(0) for match in re.finditer(rf"{re.escape(prefix)}[0-9a-zA-Z:_-]+", text)
    )


# --------------------------------------------------------------------------
# Measuring the overlap
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Overlap:
    """How much of one item already exists in the corpus.

    Attributes:
        lid: Which item.
        scope: Which half was checked.
        n: The gram length.
        grams: How many ``n``-grams the text had.
        shared: How many of them are in the corpus.
        longest: The longest run of tokens found verbatim, in tokens. Computed
            separately from ``n`` because it is the number a person can judge,
            and because a single thirty-word match and thirty scattered
            thirteen-word ones are not the same finding.
    """

    lid: str
    scope: str
    n: int
    grams: int
    shared: int
    longest: int

    @property
    def testable(self) -> bool:
        """Whether the text was long enough for the check to run at all.

        **The field every implementation lacks.** A question of nine words has
        no thirteen-gram, so ``shared`` is zero, so the item reports clean --
        and it reported clean because nothing was asked, not because nothing
        was found.
        """
        return self.grams > 0

    @property
    def containment(self) -> float:
        """Share of the item's ``n``-grams that are already in the corpus.

        Zero for an untestable item, which is why :attr:`testable` has to be
        read beside it.
        """
        return round(self.shared / self.grams, 4) if self.grams else 0.0

    def summarise(self) -> str:
        if not self.testable:
            return f"{self.lid:14} {self.scope:6} n={self.n}: too short to test"
        return (
            f"{self.lid:14} {self.scope:6} n={self.n}: containment "
            f"{self.containment:.3f} ({self.shared}/{self.grams}), longest run {self.longest}"
        )


def longest_run(tokens: Sequence[str], study: Study) -> int:
    """The longest run of these tokens that appears somewhere in the corpus.

    Binary search over run length using the cached gram sets: a corpus contains
    a run of length ``k`` from this text only if it contains one of length
    ``k - 1``, so the property is monotone and the search is valid.
    """
    if not tokens:
        return 0
    low, high = 0, len(tokens)
    while low < high:
        mid = (low + high + 1) // 2
        if ngrams(tokens, mid) & study.grams(mid):
            low = mid
        else:
            high = mid - 1
    return low


def overlap(item: Item, study: Study, *, n: int = 13, scope: str = "prompt") -> Overlap:
    """Measure one item against the corpus, at one gram length, in one scope.

    Raises:
        ValueError: Unknown scope, or ``n`` below one.
    """
    if scope not in SCOPES:
        raise ValueError(f"no scope {scope!r}; try {list(SCOPES)}")
    tokens = words(item.text(scope))
    grams = ngrams(tokens, n)
    return Overlap(
        lid=item.lid,
        scope=scope,
        n=n,
        grams=len(grams),
        shared=len(grams & study.grams(n)),
        longest=longest_run(tokens, study),
    )


@dataclass(frozen=True, slots=True)
class Coverage:
    """How much of a set a check could even be run on.

    Attributes:
        scope: Which half was checked.
        n: The gram length.
        items: Items in the set.
        testable: Items long enough to carry an ``n``-gram.
        flagged: Items the check reported as contaminated.
    """

    scope: str
    n: int
    items: int
    testable: int
    flagged: int

    @property
    def abstained(self) -> int:
        """Items the check silently returned nothing for."""
        return self.items - self.testable

    @property
    def blind(self) -> float:
        return round(self.abstained / self.items, 4) if self.items else 0.0

    def summarise(self) -> str:
        return (
            f"{self.scope:6} n={self.n:2d}: flagged {self.flagged:3d}/{self.items}, "
            f"and {self.abstained} of them ({self.blind:.3f}) were too short to test"
        )


def coverage(
    items: Sequence[Item], study: Study, *, n: int = 13, scope: str = "prompt", at: float = 1e-9
) -> Coverage:
    """Run a check over a set and report what it could not look at.

    Raises:
        ValueError: No items.
    """
    if not items:
        raise ValueError("no items to check")
    measured = [overlap(item, study, n=n, scope=scope) for item in items]
    return Coverage(
        scope=scope,
        n=n,
        items=len(items),
        testable=sum(1 for o in measured if o.testable),
        flagged=sum(1 for o in measured if o.testable and o.containment > at),
    )


# --------------------------------------------------------------------------
# A leak detector is a classifier. The eleventh.
# --------------------------------------------------------------------------


@runtime_checkable
class Detector(Protocol):
    """Reads one item and the corpus, and says whether the item leaked."""

    @property
    def name(self) -> str: ...

    def flags(self, item: Item, study: Study) -> bool: ...


@dataclass(frozen=True, slots=True)
class NgramDetector:
    """The published rule, with the two things it leaves unstated made arguments.

    GPT-3's technical report describes a thirteen-gram collision check; Llama's
    uses eight. Neither names a scope, and the implementations that circulate
    check the prompt. Both numbers and both scopes are here so the difference
    can be measured instead of argued about.

    Attributes:
        n: Gram length.
        scope: Which half of the item to look at.
        at: Containment above which the item is called contaminated. The default
            is *any* collision, which is what the published rules do.
    """

    n: int = 13
    scope: str = "prompt"
    at: float = 1e-9

    @property
    def name(self) -> str:
        return f"{self.n}-gram/{self.scope}"

    def flags(self, item: Item, study: Study) -> bool:
        measured = overlap(item, study, n=self.n, scope=self.scope)
        return measured.testable and measured.containment > self.at


@dataclass(frozen=True, slots=True)
class LongestRunDetector:
    """Flags on the longest verbatim run, whatever the item's length.

    The repair for the abstention: a nine-word question has no thirteen-gram
    and does have a longest run, so the check reports something on every item
    rather than falling silent on the short ones. It costs a threshold nobody
    has published a value for, which is the honest trade.
    """

    least: int = 8
    scope: str = "prompt"

    @property
    def name(self) -> str:
        return f"run>={self.least}/{self.scope}"

    def flags(self, item: Item, study: Study) -> bool:
        return longest_run(words(item.text(self.scope)), study) >= self.least


@dataclass(frozen=True, slots=True)
class AlwaysClean:
    """Says nothing ever leaked. The constant a broken detector degrades into.

    On a benchmark with a low contamination rate it scores high accuracy, which
    is the whole reason :func:`fsllm.instrument.score_classifier` reports kappa
    beside it.
    """

    name: str = "always-clean"

    def flags(self, item: Item, study: Study) -> bool:
        return False


@dataclass(frozen=True, slots=True)
class AlwaysLeaked:
    """Says everything leaked. The other constant, and the one a nervous team ships."""

    name: str = "always-leaked"

    def flags(self, item: Item, study: Study) -> bool:
        return True


@dataclass(frozen=True, slots=True)
class Oracle:
    """Reads the label. The ceiling, and it is 1.000 by construction.

    Unlike Part 19's oracle grader, which reached 0.981 because the instrument
    underneath it was lexical, this one really is perfect -- the label *is* the
    definition here, because contamination is a property of two strings rather
    than of a meaning. Worth stating: it is the one place in this curriculum
    where the ceiling is not an empirical question.
    """

    name: str = "oracle"

    def flags(self, item: Item, study: Study) -> bool:
        return item.contaminated


def score_detector(
    detector: Detector,
    items: Sequence[Item],
    study: Study,
) -> ClassifierScore:
    """Score a leak detector against labelled items.

    The eleventh time this repository has scored a classifier and the first
    where the expensive direction is not obvious. A **missed leak** leaves an
    inflated score in a report somebody will act on. A **false flag** deletes a
    clean item from the suite, which costs statistical power -- and
    :func:`fsllm.instrument.detectable` says how much, because below six
    discordant items a suite cannot resolve anything at all.
    """
    truth = [item.contaminated for item in items]
    called = [detector.flags(item, study) for item in items]
    return score_classifier(detector.name, truth, called)


def detector_baselines(items: Sequence[Item]) -> tuple[ClassifierScore, ClassifierScore]:
    """The two constants, in the shape a leak table wants them."""
    return baselines([item.contaminated for item in items])


# --------------------------------------------------------------------------
# What the leak is worth
# --------------------------------------------------------------------------


@dataclass(slots=True)
class LexicalSystem:
    """A deterministic system to measure a leak against: retrieve, then quote.

    It finds the corpus sentence sharing the most content words with the
    question and returns it, which is :class:`fsllm.rag.ExtractiveReader`'s rule
    applied to a whole corpus instead of an assembled context. It cannot
    paraphrase, cannot invent and cannot be improved by a prompt, so every point
    it gains on a contaminated item is the contamination.

    **It is also exactly the kind of system a verbatim question is a gift to**,
    and that is the scope of every number :func:`inflate` produces here. A dense
    retriever would close part of the gap; Part 08 measured which part. What it
    would not change is the direction, because a question quoting its source
    cannot be harder to retrieve than one that does not.
    """

    study: Study
    name: str = "lexical"

    def answer(self, question: str) -> tuple[str, str]:
        """The best-matching corpus sentence, and the document it came from."""
        wanted = content_words(question)
        best: tuple[str, str] = ("", "")
        best_score = 0.0
        for document, sentence in self.study.sentences():
            shared = len(wanted & content_words(sentence))
            if not shared:
                continue
            score = shared / (len(content_words(sentence)) ** 0.5)
            if score > best_score:
                best, best_score = (document, sentence), score
        return best

    def answered(self, item: Item) -> bool:
        """Whether what it returned carries the item's gold answer.

        Scored with :func:`fsllm.rag.fact_in`, which matches on token boundaries
        -- the rule this repository has had a regression test for since Part 09,
        because a plain substring finds a fabricated ``2`` inside ``150.00``.
        """
        _, sentence = self.answer(item.question)
        if not sentence:
            return False
        gold = content_words(item.answer)
        if not gold:
            return False
        found = content_words(sentence)
        return len(gold & found) / len(gold) >= 0.6 or fact_in(sentence, item.answer)


@dataclass(frozen=True, slots=True)
class Inflation:
    """What contamination bought, measured on matched items.

    Attributes:
        system: What was measured.
        facts: How many facts were asked more than one way.
        leaked_class: The surface treated as contaminated.
        clean_class: The surface it is compared against.
        leaked_score: Share answered on the contaminated surface.
        clean_score: Share answered on the uncontaminated one.
        comparison: The paired interval, from :func:`fsllm.stats.compare`.
        scope_note: What kind of system produced this, because the size of the
            effect belongs to the system as much as to the leak.
    """

    system: str
    facts: int
    leaked_class: str
    clean_class: str
    leaked_score: float
    clean_score: float
    comparison: Comparison
    scope_note: str

    @property
    def gap(self) -> float:
        return round(self.leaked_score - self.clean_score, 4)

    def summarise(self) -> str:
        return (
            f"{self.system}: {self.leaked_class} {self.leaked_score:.3f} vs "
            f"{self.clean_class} {self.clean_score:.3f} over {self.facts} matched facts -- "
            f"{self.comparison.summarise()}"
        )


def inflate(
    items: Sequence[Item],
    answered: Callable[[Item], bool],
    *,
    system: str = "system",
    leaked_class: str = "verbatim",
    clean_class: str = "paraphrase",
    scope_note: str = "",
) -> Inflation:
    """Compare two surfaces of the same facts, paired.

    The design is the point. Comparing contaminated items against *other* items
    measures the items; comparing two surfaces of the **same fact, from the same
    document, differing only in wording** measures the leak. Matched pairs also
    make the comparison paired, so the interval is the one
    :func:`fsllm.stats.compare` computes rather than a wider one describing an
    experiment nobody ran.

    Args:
        items: The labelled set. Only facts present in both classes are used.
        answered: Whether the system got an item right. Handed in as a function,
            so the same measurement runs over a retriever, a model or a
            recording without this module knowing which.
        system: Its name, for the report.
        leaked_class: The contaminated surface.
        clean_class: The surface to compare it against.
        scope_note: What kind of system this is. Printed, because an inflation
            figure without it is a number about somebody else's retriever.

    Raises:
        ValueError: No fact is present in both classes.
    """
    by_fact: dict[str, dict[str, Item]] = {}
    for item in items:
        if item.fact and item.leak in (leaked_class, clean_class):
            by_fact.setdefault(item.fact, {})[item.leak] = item
    matched = sorted(fid for fid, surfaces in by_fact.items() if len(surfaces) == 2)
    if not matched:
        raise ValueError(
            f"no fact appears as both {leaked_class!r} and {clean_class!r}; an inflation "
            "measurement needs the same fact asked two ways, or it is measuring the items"
        )
    leaked = [1.0 if answered(by_fact[f][leaked_class]) else 0.0 for f in matched]
    clean = [1.0 if answered(by_fact[f][clean_class]) else 0.0 for f in matched]
    return Inflation(
        system=system,
        facts=len(matched),
        leaked_class=leaked_class,
        clean_class=clean_class,
        leaked_score=round(sum(leaked) / len(leaked), 4),
        clean_score=round(sum(clean) / len(clean), 4),
        comparison=compare(clean_class, clean, leaked_class, leaked, binary=True),
        scope_note=scope_note,
    )


# --------------------------------------------------------------------------
# Taking the leaks out, and what that costs
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Decontamination:
    """What removing the flagged items did to the suite.

    Attributes:
        detector: Which rule was applied.
        before: Items in the suite.
        removed: Items it deleted.
        wrongly_removed: Clean items it deleted. Power paid for nothing.
        missed: Contaminated items it left in.
        score_before: The headline over the whole suite.
        score_after: The headline over what is left.
    """

    detector: str
    before: int
    removed: int
    wrongly_removed: int
    missed: int
    score_before: float
    score_after: float

    @property
    def after(self) -> int:
        return self.before - self.removed

    @property
    def correction(self) -> float:
        """How far decontamination moved the headline."""
        return round(self.score_after - self.score_before, 4)

    def summarise(self) -> str:
        return (
            f"{self.detector:16} {self.before} -> {self.after} items, score "
            f"{self.score_before:.3f} -> {self.score_after:.3f} ({self.correction:+.3f}); "
            f"{self.wrongly_removed} clean items lost, {self.missed} leaks kept"
        )


def decontaminate(
    detector: Detector,
    items: Sequence[Item],
    study: Study,
    answered: Callable[[Item], bool],
) -> Decontamination:
    """Apply a detector, drop what it flags, and report both sides of the bill.

    The cheap direction is a wasted deletion and the expensive one is a leak
    that survives -- but the cheap direction is not free, because every deleted
    item is an item the suite no longer has to resolve a difference with. Pair
    this with :func:`fsllm.instrument.detectable` on ``after``: a suite that
    decontaminates its way below the six-discordant-item floor has bought
    honesty and spent the ability to conclude anything.

    Raises:
        ValueError: No items.
    """
    if not items:
        raise ValueError("no items to decontaminate")
    flagged = {item.lid for item in items if detector.flags(item, study)}
    kept = [item for item in items if item.lid not in flagged]
    before = sum(1 for item in items if answered(item)) / len(items)
    after = (sum(1 for item in kept if answered(item)) / len(kept)) if kept else 0.0
    return Decontamination(
        detector=detector.name,
        before=len(items),
        removed=len(flagged),
        wrongly_removed=sum(1 for item in items if item.lid in flagged and not item.contaminated),
        missed=sum(1 for item in items if item.lid not in flagged and item.contaminated),
        score_before=round(before, 4),
        score_after=round(after, 4),
    )


@dataclass(frozen=True, slots=True)
class RankDamage:
    """Whether the leaked items were deciding which system won.

    Attributes:
        arms: The arms compared, in the order they were given.
        before: Each arm's score over the whole suite.
        after: Each arm's score over the decontaminated suite.
        winner_before: Every arm tied at the top of the contaminated suite.
        winner_after: Every arm tied at the top of the clean one. **A tuple,
            because a tie is not a winner** -- taking the first index of the
            maximum reports a change of leadership when what actually happened
            is that decontamination left a suite nobody could answer. Found by
            running this module's own worked example.
    """

    arms: tuple[str, ...]
    before: tuple[float, ...]
    after: tuple[float, ...]
    winner_before: tuple[str, ...]
    winner_after: tuple[str, ...]

    @property
    def changed(self) -> bool:
        """The only question a leaderboard actually asks."""
        return set(self.winner_before) != set(self.winner_after)

    @property
    def tied_after(self) -> bool:
        return len(self.winner_after) > 1

    @staticmethod
    def _name(winners: tuple[str, ...]) -> str:
        return winners[0] if len(winners) == 1 else "tie(" + "+".join(winners) + ")"

    def summarise(self) -> str:
        rows = ", ".join(
            f"{name} {b:.3f}->{a:.3f}"
            for name, b, a in zip(self.arms, self.before, self.after, strict=True)
        )
        verdict = "the winner changed" if self.changed else "the winner held"
        return (
            f"{rows} | {self._name(self.winner_before)} -> "
            f"{self._name(self.winner_after)}: {verdict}"
        )


def rank_damage(
    detector: Detector,
    items: Sequence[Item],
    study: Study,
    arms: Mapping[str, Callable[[Item], bool]],
) -> RankDamage:
    """Score every arm before and after decontamination, and see who wins each time.

    A contamination correction that moves both arms equally changes the headline
    and not the decision, and a report that only publishes the headline cannot
    tell you which happened. This is the same shape as Part 12's rule that a
    graph arm is a second arm rather than a better one: **publish the column
    that decides, not only the one that is large.**

    Raises:
        ValueError: Fewer than two arms.
    """
    if len(arms) < 2:
        raise ValueError("a rank needs at least two arms")
    flagged = {item.lid for item in items if detector.flags(item, study)}
    kept = [item for item in items if item.lid not in flagged]
    names = tuple(arms)
    before = tuple(
        round(sum(1 for item in items if arms[name](item)) / len(items), 4) for name in names
    )
    after = tuple(
        round(sum(1 for item in kept if arms[name](item)) / len(kept), 4) if kept else 0.0
        for name in names
    )
    return RankDamage(
        arms=names,
        before=before,
        after=after,
        winner_before=tuple(n for n, v in zip(names, before, strict=True) if v == max(before)),
        winner_after=tuple(n for n, v in zip(names, after, strict=True) if v == max(after)),
    )


__all__ = [
    "CANARY_PREFIX",
    "LEAKED",
    "LEAKS",
    "SCOPES",
    "AlwaysClean",
    "AlwaysLeaked",
    "Coverage",
    "Decontamination",
    "Detector",
    "Inflation",
    "Item",
    "LexicalSystem",
    "LongestRunDetector",
    "NgramDetector",
    "Oracle",
    "Overlap",
    "RankDamage",
    "Study",
    "canary_in",
    "coverage",
    "decontaminate",
    "detector_baselines",
    "inflate",
    "load_items",
    "longest_run",
    "ngrams",
    "overlap",
    "rank_damage",
    "score_detector",
    "words",
]
