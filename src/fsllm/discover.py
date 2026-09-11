"""Choosing what to install, from the one field a catalogue shows you.

:mod:`fsllm.manifest` is what a publisher declares. This is what a consumer
does with it, and the answer is that they run a classifier over a single
free-text field -- because that is the only field a catalogue has.

Selection happens twice in an agent system, at two altitudes, and only one of
them has ever been measured here. A **model** chooses which tool to call, from
JSON Schemas that Parts 04, 17 and 20 took apart field by field. Before that, a
**person or an installer** chooses which server, plugin or skill to install at
all, from a name and a description. Part 20 priced the second decision to four
decimal places. This module prices the first, and finds it is the one with no
schema underneath it.

Four things are worth having in one place.

**It is a classifier, and that is the seventh occurrence of the rule.** After a
retrieval gate (09), a judge (11), a router (12), a stop rule (14), a stuck
detector (15) and a relevance grader (19): report both error rates, a kappa
against chance, and constant controls that bracket it. The two directions are
not symmetric and neither is cheap. A **miss** -- nothing selected when
something fitted -- costs a capability the user never learns exists. A **wrong**
selection costs an install, and an install is a grant of the user's shell,
files and credentials to somebody else's code. Neither is the "cheap direction"
the earlier parts could point at.

**The ceiling is not 1.000 and the catalogue computes it.** :func:`ceiling`
finds listings whose descriptions are identical after normalisation and reports
what the best possible description-only selector could score, because no
function of a string can prefer one of two identical strings. On the official
registry that is not a curiosity: **1,128 of 30,576** active servers share a
description verbatim with at least one other, 158 of them share the same
forty-four characters, and 22 ship the template's own placeholder text
unedited. Part 11 measured a judge against an inter-annotator ceiling of
kappa +0.907 rather than against 1.000; this is the same discipline with the
ceiling derived rather than annotated.

**The cap on the description is a prompt budget.** 30,576 descriptions at a
mean of 81 characters is 2.5 MB, so the catalogue was never going to be handed
to a model whole, and discovery at registry scale is retrieval. Over documents
of about **ten content words** -- shorter than any chunk Parts 07 to 11
measured, and Part 10 recorded that the cross-encoder's whole apparent value
moved when chunks went from seventy words to twenty-five.

**A description-only check is an approximation and says so.** The lexical
scorer here is adapted from ``Shubhamsaboo/awesome-llm-apps``' tier-2 trigger
eval, which is careful to call itself a lexical approximation of routing. It is
kept because it is free, deterministic and runs in CI -- and because a
description missing the vocabulary users actually say is the failure it catches
best, which is also the commonest one.

See ``parts/part-21-shipping/REFERENCES.md`` for what was adapted and how.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from fsllm.harness import llm_call
from fsllm.manifest import Listing, stem
from fsllm.stats import Agreement, cohen_kappa
from fsllm.tokens import TokenCount

__all__ = [
    "DEFAULT_MARGIN",
    "AlwaysAbstain",
    "AlwaysPopular",
    "Budget",
    "Catalogue",
    "Ceiling",
    "Collision",
    "KeywordSelector",
    "LexicalSelector",
    "ModelSelector",
    "Need",
    "Oracle",
    "Outcome",
    "Selector",
    "SelectorScore",
    "budget",
    "ceiling",
    "collisions",
    "indistinguishable",
    "lexical",
    "load_needs",
    "score_selector",
    "tokens",
]


DEFAULT_MARGIN: float = 1.15
"""How far a positive must clear the best near-miss to count as separated.

The value ``Shubhamsaboo/awesome-llm-apps``' tier-2 harness uses, kept
deliberately rather than retuned: a threshold picked against the labels it is
scored on is the defect Part 11 named when a judge reported 0.98.
"""


_WORD = re.compile(r"[a-z0-9']+")

_STOP_WORDS = (
    "a an the and or of to in on for with is are was were be been it its this that",
    "those these you your i me my we our they their he she his her do does did done",
    "can could should would will just very really some any all not no yes if then",
    "than as at by from into out up down over under again more most other own same",
    "so too don",
)

_STOP = frozenset(word for line in _STOP_WORDS for word in line.split())


def tokens(text: str, *, naive: bool = False) -> frozenset[str]:
    """Content words of a string, stemmed and deduplicated.

    Adapted from the tier-2 trigger eval in ``Shubhamsaboo/awesome-llm-apps``
    (Apache-2.0): same stop list, same three-character floor. The stemmer is
    :func:`stem`, which by default repairs two defects in the source's version
    and reproduces it exactly under ``naive=True`` -- both modes kept so the
    difference is **measured rather than argued**, the way
    :class:`fsllm.stuck.RepeatDetector` carries both window modes and
    :class:`fsllm.mcp.Client` keeps its correlation bug as a switch.

    Note what is *not* stopped here and is stopped in
    :func:`fsllm.manifest.claims`: ``server``, ``tool``, ``skill``. This
    function scores a user's prompt against a description, where those words are
    real signal about which catalogue is being searched. That function asks what
    a description claims, where a word every listing carries claims nothing.
    The same word is a stop word in one measurement and not the other, which is
    the domain-of-validity rule arriving in its smallest possible form.
    """
    out: set[str] = set()
    for raw in _WORD.findall(text.lower()):
        if raw in _STOP or len(raw) < 3:
            continue
        out.add(stem(raw, naive=naive))
    return frozenset(out)


def lexical(prompt: str, description: str, *, naive: bool = False) -> float:
    """How well a description answers a prompt, lexically.

    Shared tokens over the square root of the prompt's token count -- the
    normalisation the source harness uses. The square root matters: dividing by
    the prompt length would make a long prompt unable to score highly against
    any short description, and every description in an MCP registry is short.

    Returns ``0.0`` for an empty prompt rather than raising, because a
    catalogue is queried with whatever the user typed.
    """
    want = tokens(prompt, naive=naive)
    if not want:
        return 0.0
    have = tokens(description, naive=naive)
    return len(want & have) / float(len(want) ** 0.5)


# --------------------------------------------------------------------------
# The catalogue
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Catalogue:
    """Everything a consumer can choose between, as their catalogue shows it.

    Attributes:
        listings: The listings, in catalogue order.
    """

    listings: tuple[Listing, ...] = ()

    def __len__(self) -> int:
        return len(self.listings)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(item.name for item in self.listings)

    def get(self, name: str) -> Listing | None:
        return next((item for item in self.listings if item.name == name), None)

    def describe(self) -> str:
        return f"{len(self.listings)} listings, {budget(self).tokens} tokens of description"


@dataclass(frozen=True, slots=True)
class Budget:
    """What showing a whole catalogue to a model would cost.

    Attributes:
        listings: How many.
        chars: Characters of name plus description.
        count: The token count, and whether it is exact.
    """

    listings: int
    chars: int
    count: TokenCount

    @property
    def tokens(self) -> int:
        return self.count.tokens

    def describe(self) -> str:
        return f"{self.listings} listings, {self.chars} chars, {self.count}"


def budget(catalogue: Catalogue, *, chars_per_token: float = 4.0) -> Budget:
    """Price the catalogue as a prompt.

    The arithmetic behind the ``server.json`` schema's hundred-character cap,
    which reads as a style rule and is a capacity decision. A hundred characters
    is about twenty-five tokens; the official registry holds 30,576 active
    servers; and that is roughly 620,000 tokens of description, before a single
    tool schema. Nobody is putting that in a prompt, which is why the registry
    is a search API and not a manifest file -- and why the thing a consumer
    selects on is a retrieval result over ten-word documents.

    The count is an estimate and labelled as one, per Part 05's rule: a budget
    that turns out to have been running on a guess is a different bug from one
    that was wrong.
    """
    chars = sum(len(item.name) + len(item.description) for item in catalogue.listings)
    est = int(chars / chars_per_token) if chars else 0
    return Budget(
        listings=len(catalogue.listings),
        chars=chars,
        count=TokenCount(max(0, est), exact=False, source=f"chars/{chars_per_token:g}"),
    )


# --------------------------------------------------------------------------
# What a consumer wants
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Need:
    """One labelled thing a consumer came to the catalogue for.

    Attributes:
        id: Stable identifier.
        catalogue: Which catalogue this need was labelled against. A label is
            only meaningful against the listings it was written for -- the
            domain-of-validity rule, which this repo has now recorded at a word
            count, a prose style, a retrieval depth and a tool setting.
        prompt: What they said, in their own words.
        expect: The listing that answers it, or ``""`` for a need this
            catalogue genuinely does not serve.
        layer: ``derived`` if the prompt came out of a published description,
            ``authored`` if it was written for this part. Declared, so the two
            can be reported separately -- Part 13's rule about never blending
            the layers into one rate.
        lexical: ``False`` for a need that no vocabulary overlap could settle,
            kept in the file and excluded from a lexical selector's score the
            way the source harness excludes its reasoning-triggered cases.
    """

    id: str
    prompt: str
    expect: str = ""
    catalogue: str = ""
    layer: str = "authored"
    lexical: bool = True

    def to_json(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "catalogue": self.catalogue,
            "prompt": self.prompt,
            "expect": self.expect,
            "layer": self.layer,
            "lexical": self.lexical,
        }

    @classmethod
    def from_json(cls, raw: Mapping[str, Any]) -> Need:
        return cls(
            id=str(raw["id"]),
            prompt=str(raw["prompt"]),
            expect=str(raw.get("expect", "")),
            catalogue=str(raw.get("catalogue", "")),
            layer=str(raw.get("layer", "")),
            lexical=bool(raw.get("lexical", True)),
        )


def load_needs(path: str | Path) -> tuple[Need, ...]:
    """Read a needs file, refusing one whose rows do not declare their layer.

    Same refusal as :func:`fsllm.manifest.load_listings`, and for the reason
    Part 13 gave: a derived rate and an authored rate are two numbers, and a
    file that will not say which rows are which can only produce the blend,
    which is the one number that means nothing.
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = raw["needs"] if isinstance(raw, dict) else raw
    out: list[Need] = []
    for row in rows:
        layer = str(row.get("layer", "")).strip()
        if layer not in ("derived", "authored"):
            raise ValueError(f"need {row.get('id')!r} declares layer {layer!r}")
        out.append(Need.from_json(row))
    return tuple(out)


# --------------------------------------------------------------------------
# Selectors
# --------------------------------------------------------------------------


@runtime_checkable
class Selector(Protocol):
    """Anything that picks one listing out of a catalogue, or abstains.

    ``name`` is declared read-only so that a frozen dataclass satisfies it. A
    plain ``name: str`` on a Protocol demands a *settable* attribute, which
    every implementation here -- all of them frozen -- fails to provide, and the
    failure only surfaces where one is passed as a :class:`Selector` rather than
    as its own type.
    """

    @property
    def name(self) -> str:
        """For the ledger."""

    def select(self, need: Need, catalogue: Catalogue) -> str:
        """The chosen listing's name, or ``""`` to abstain."""


@dataclass(frozen=True, slots=True)
class LexicalSelector:
    """Pick the best lexical match, if it clears the runner-up by a margin.

    The tier-2 harness's logic turned into a selector: score every description
    against the prompt, take the best, and abstain unless it beats the second
    best by :data:`DEFAULT_MARGIN`. Abstaining is the part worth keeping -- a
    router that always names somebody cannot report the one outcome a catalogue
    of 30,000 near-duplicates produces most, which is that nothing here clearly
    fits.

    Attributes:
        name: For the ledger.
        margin: How far the winner must clear the runner-up.
        floor: A score below which nothing is selected at all.
        naive: Use the source harness's stemmer verbatim, defects and all.
    """

    name: str = "lexical"
    margin: float = DEFAULT_MARGIN
    floor: float = 0.0
    naive: bool = False

    def select(self, need: Need, catalogue: Catalogue) -> str:
        scored = sorted(
            (
                (lexical(need.prompt, item.description, naive=self.naive), item.name)
                for item in catalogue.listings
            ),
            key=lambda pair: (-pair[0], pair[1]),
        )
        if not scored:
            return ""
        best_score, best_name = scored[0]
        if best_score <= self.floor:
            return ""
        runner_up = scored[1][0] if len(scored) > 1 else 0.0
        if runner_up > 0.0 and best_score <= runner_up * self.margin:
            return ""
        return best_name


@dataclass(frozen=True, slots=True)
class KeywordSelector:
    """Pick the listing whose name shares a word with the prompt.

    A baseline that ignores the description entirely and reads only the
    identifier. It exists because a name like ``io.github.acme/weather-mcp``
    carries real capability signal, and any claim about what descriptions buy
    has to be made against a selector that does not read them.

    Matching is on token boundaries after splitting the identifier on its
    punctuation -- :func:`fsllm.rag.fact_in`'s rule, fifth occurrence: a
    substring test would find the specialist called ``one`` inside "done".
    """

    name: str = "keyword"

    def select(self, need: Need, catalogue: Catalogue) -> str:
        want = tokens(need.prompt)
        best: tuple[int, str] = (0, "")
        for item in catalogue.listings:
            have = tokens(re.sub(r"[^A-Za-z0-9]+", " ", item.name))
            hits = len(want & have)
            if hits > best[0] or (hits == best[0] and hits and item.name < best[1]):
                best = (hits, item.name)
        return best[1] if best[0] else ""


@dataclass(frozen=True, slots=True)
class AlwaysAbstain:
    """Never select anything. One of the two constants.

    Part 19's rule, and Part 11's before it: a classifier table without its
    constants cannot be read, because the majority baseline is often the number
    the real thing is quietly tied with. In a catalogue whose needs are mostly
    unserved, this one wins.
    """

    name: str = "abstain"

    def select(self, need: Need, catalogue: Catalogue) -> str:
        return ""


@dataclass(frozen=True, slots=True)
class AlwaysPopular:
    """Always select the same listing. The other constant.

    Stands in for a catalogue sorted by downloads and a consumer who takes the
    top result, which is not a straw man -- it is how most package choices are
    made.

    Attributes:
        name: For the ledger.
        pick: The listing to return. Empty means the first in catalogue order.
    """

    name: str = "popular"
    pick: str = ""

    def select(self, need: Need, catalogue: Catalogue) -> str:
        if self.pick:
            return self.pick
        return catalogue.listings[0].name if catalogue.listings else ""


@dataclass(frozen=True, slots=True)
class Oracle:
    """Answer from the label. The measured ceiling, and it is not 1.000.

    It returns the labelled answer, so on its own it scores perfectly -- which
    is why the number to quote beside a selector is :func:`ceiling` and not
    this. The class is here so that a ledger has a row that is a fact about the
    labels rather than about any selector, exactly as Part 19's oracle grader
    was: handed the gold and still scoring 0.981, because the instrument
    underneath it was lexical.
    """

    name: str = "oracle"

    def select(self, need: Need, catalogue: Catalogue) -> str:
        return need.expect


@dataclass(frozen=True, slots=True)
class ModelSelector:
    """Ask a model, over the same descriptions.

    The frontier path, behind the same seam, so the comparison is a comparison
    and not a change of experiment. It sends the catalogue's names and
    descriptions and nothing else, because that is what a consumer gets --
    handing the model tool schemas would measure a different decision, the one
    Part 20 already measured.

    Attributes:
        name: For the ledger.
        system: The instruction. Short, and it must license abstention, or the
            selector cannot produce the outcome the catalogue produces most.
    """

    name: str = "model"
    system: str = (
        "You choose one entry from a catalogue, or none. "
        "Reply with exactly the entry's name, or the word NONE."
    )

    def select(self, need: Need, catalogue: Catalogue) -> str:
        lines = [f"{item.name}: {item.description}" for item in catalogue.listings]
        prompt = "Catalogue:\n" + "\n".join(lines) + f"\n\nRequest: {need.prompt}\nAnswer:"
        reply = llm_call(prompt, system=self.system).text.strip()
        for item in catalogue.listings:
            if item.name == reply:
                return item.name
        return ""


# --------------------------------------------------------------------------
# Scoring it
# --------------------------------------------------------------------------

Outcome = str
"""One of ``correct``, ``wrong``, ``missed``, ``spurious``, ``abstained``."""


def _outcome(expect: str, got: str) -> Outcome:
    if expect and got == expect:
        return "correct"
    if expect and not got:
        return "missed"
    if expect:
        return "wrong"
    if got:
        return "spurious"
    return "abstained"


@dataclass(frozen=True, slots=True)
class SelectorScore:
    """How one selector did, with both error rates and a kappa.

    Attributes:
        selector: Its name.
        cases: How many needs were scored.
        correct: Right listing named.
        abstained: Rightly named nobody.
        missed: A listing fitted and none was named.
        wrong: A listing fitted and a different one was named.
        spurious: Nothing fitted and one was named.
        agreement: Kappa against chance, over the multi-class labels.
    """

    selector: str
    cases: int = 0
    correct: int = 0
    abstained: int = 0
    missed: int = 0
    wrong: int = 0
    spurious: int = 0
    agreement: Agreement | None = None

    @property
    def accuracy(self) -> float:
        return (self.correct + self.abstained) / self.cases if self.cases else 0.0

    @property
    def positives(self) -> int:
        return self.correct + self.missed + self.wrong

    @property
    def negatives(self) -> int:
        return self.abstained + self.spurious

    @property
    def miss_rate(self) -> float:
        """Share of served needs where nothing was named. The invisible failure."""
        return self.missed / self.positives if self.positives else 0.0

    @property
    def wrong_rate(self) -> float:
        """Share of served needs sent to the wrong listing. The install you regret."""
        return self.wrong / self.positives if self.positives else 0.0

    @property
    def spurious_rate(self) -> float:
        """Share of unserved needs where something was named anyway."""
        return self.spurious / self.negatives if self.negatives else 0.0

    @property
    def kappa(self) -> float:
        return self.agreement.kappa if self.agreement is not None else 0.0

    def describe(self) -> str:
        return (
            f"{self.selector:10s} acc {self.accuracy:.3f}  "
            f"miss {self.miss_rate:.3f}  wrong {self.wrong_rate:.3f}  "
            f"spurious {self.spurious_rate:.3f}  kappa {self.kappa:+.3f}"
        )


def score_selector(
    selector: Selector,
    needs: Sequence[Need],
    catalogue: Catalogue,
    *,
    lexical_only: bool = False,
) -> SelectorScore:
    """Score a selector over labelled needs. Both error rates, and a kappa.

    ``lexical_only`` drops needs marked ``lexical: false`` -- the ones the
    source harness excludes because they trigger on reasoning rather than on
    vocabulary. Scoring a lexical selector on those measures the labels, not the
    selector; scoring a model on them is the whole point of having a model.
    Passing the flag is how the two rows stay honest about having seen different
    cases, and :attr:`SelectorScore.cases` records how many.

    Kappa is computed over the multi-class label -- which listing, with
    abstention as its own class -- rather than over a right/wrong boolean,
    because accuracy against a catalogue of thirty is not comparable with
    accuracy against a catalogue of three and kappa is the correction that makes
    them so. Part 11's rule: report kappa, not accuracy.
    """
    scored = [n for n in needs if n.lexical or not lexical_only]
    counts = {"correct": 0, "abstained": 0, "missed": 0, "wrong": 0, "spurious": 0}
    index = {name: i for i, name in enumerate(catalogue.names)}
    gold: list[int] = []
    got: list[int] = []
    for need in scored:
        choice = selector.select(need, catalogue)
        counts[_outcome(need.expect, choice)] += 1
        gold.append(index.get(need.expect, -1))
        got.append(index.get(choice, -1))
    agreement = cohen_kappa(gold, got) if scored else None
    return SelectorScore(
        selector=selector.name,
        cases=len(scored),
        agreement=agreement,
        **counts,
    )


# --------------------------------------------------------------------------
# What the catalogue makes impossible
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Collision:
    """Two listings whose descriptions share too much vocabulary.

    Attributes:
        a: One listing's name.
        b: The other's.
        overlap: Shared tokens over the smaller token set.
        identical: Whether the descriptions are the same string.
    """

    a: str
    b: str
    overlap: float
    identical: bool = False

    def describe(self) -> str:
        mark = "IDENTICAL" if self.identical else f"{self.overlap:.0%} shared"
        return f"{self.a} vs {self.b}: {mark}"


def _normalise(text: str) -> str:
    """Case and whitespace folded, so two ways of writing one sentence are one.

    Shared by :func:`collisions` and :func:`indistinguishable` on purpose. Two
    functions answering "are these the same description" with two different
    notions of *same* is the kind of quiet disagreement that makes a table
    unreadable, and this one was caught by a test rather than by reading.
    """
    return " ".join(text.lower().split())


def collisions(catalogue: Catalogue, *, threshold: float = 0.5) -> tuple[Collision, ...]:
    """Pairs of listings a description-only selector will struggle to separate.

    The source harness's catalogue-level check, which fails a build when two
    descriptions share more than half of the smaller one's vocabulary. Kept at
    its threshold, and reported as data rather than as a pass/fail, because at
    registry scale the question is not whether any pair collides -- thousands
    do -- but which ones, and whether yours is among them.

    Ordered by descending overlap then by name, so two runs agree.
    """
    items = catalogue.listings
    out: list[Collision] = []
    cached = [(item.name, tokens(item.description), _normalise(item.description)) for item in items]
    for i in range(len(cached)):
        name_a, toks_a, text_a = cached[i]
        for j in range(i + 1, len(cached)):
            name_b, toks_b, text_b = cached[j]
            smaller = min(len(toks_a), len(toks_b))
            overlap = len(toks_a & toks_b) / smaller if smaller else 0.0
            same = bool(text_a) and text_a == text_b
            if same or overlap > threshold:
                out.append(Collision(name_a, name_b, overlap, identical=same))
    out.sort(key=lambda c: (-c.overlap, c.a, c.b))
    return tuple(out)


def indistinguishable(catalogue: Catalogue) -> tuple[tuple[str, ...], ...]:
    """Groups of listings whose descriptions are the same string.

    Normalised on whitespace and case, and nothing else -- this is the hard
    version of :func:`collisions`, the one where no threshold is being chosen
    and no function of the description can possibly prefer one member over
    another. Groups of one are dropped. Sorted, so two runs agree.
    """
    groups: dict[str, list[str]] = {}
    for item in catalogue.listings:
        key = _normalise(item.description)
        if not key:
            continue
        groups.setdefault(key, []).append(item.name)
    return tuple(sorted(tuple(sorted(names)) for names in groups.values() if len(names) > 1))


@dataclass(frozen=True, slots=True)
class Ceiling:
    """The best a description-only selector could score on these needs.

    Attributes:
        needs: How many were considered.
        blocked: Needs whose answer is tied with another listing's description.
        ceiling: Expected accuracy of a perfect selector that must guess
            uniformly within each tied group.
        groups: The tied groups that caused it.
    """

    needs: int
    blocked: tuple[str, ...] = ()
    ceiling: float = 1.0
    groups: tuple[tuple[str, ...], ...] = ()

    def describe(self) -> str:
        return (
            f"ceiling {self.ceiling:.3f} over {self.needs} needs; "
            f"{len(self.blocked)} blocked by {len(self.groups)} tied groups"
        )


def ceiling(catalogue: Catalogue, needs: Sequence[Need]) -> Ceiling:
    """What no selector reading only descriptions can beat.

    Computed, not asserted. For each need whose answer sits in a group of
    listings with identical descriptions, the best any such selector can do is
    pick uniformly inside the group, so it contributes ``1/n``; every other need
    contributes 1. A need the catalogue does not serve contributes 1, because
    abstaining is always available.

    This is the number to put beside a selector's accuracy, and it is the reason
    a selector reported at 0.98 on a catalogue like the official registry's has
    been tuned rather than measured. Part 11 made the point with two human
    readings of one rubric agreeing at kappa +0.907; here the ceiling falls out
    of the catalogue's own contents and needs no annotator at all.
    """
    groups = indistinguishable(catalogue)
    where: dict[str, int] = {}
    for group in groups:
        for name in group:
            where[name] = len(group)
    total = 0.0
    blocked: list[str] = []
    for need in needs:
        size = where.get(need.expect, 1) if need.expect else 1
        if size > 1:
            blocked.append(need.id)
        total += 1.0 / size
    used = tuple(g for g in groups if any(n in where for n in g))
    return Ceiling(
        needs=len(needs),
        blocked=tuple(blocked),
        ceiling=total / len(needs) if needs else 1.0,
        groups=used,
    )
