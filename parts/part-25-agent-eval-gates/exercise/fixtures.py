"""Records, constants and the four given helpers.

Everything the grader needs is a literal in this file, so a graded check takes
the facts it needs as arguments and reaches for no network, no model and no
environment.

The trajectories are small and authored rather than the twenty this part ships,
so the exercise runs in well under a second and the numbers in its assertions
can be read off by eye. The assertion *schema* is the real one --
``oxbshw/LLM-Agents-Ecosystem-Handbook``'s, including both of the key defects.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

# --------------------------------------------------------------------------
# Records
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Call:
    """One tool call, as the agent issued it."""

    name: str
    arguments: Mapping[str, object] = field(default_factory=dict)
    ok: bool = True


@dataclass(frozen=True, slots=True)
class Run:
    """One agent run, in the only shape an assertion needs to read.

    ``steps`` counts **model** calls, which is not ``len(calls)``: a step can
    ask for several tools, and the published schema never says which it means.
    """

    id: str
    answer: str = ""
    calls: tuple[Call, ...] = ()
    steps: int = 0
    cost_usd: float = 0.0

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(call.name for call in self.calls)


@dataclass(frozen=True, slots=True)
class Harness:
    """What the agent was offered, which decides what an assertion can mean."""

    tools: tuple[str, ...] = ()
    max_steps: int | None = None
    budget_usd: float | None = None


@dataclass(frozen=True, slots=True)
class Check:
    """One assertion, evaluated against one run. ``outcome`` is one of :data:`OUTCOMES`."""

    kind: str
    outcome: str
    detail: str = ""


@dataclass(frozen=True, slots=True)
class Coverage:
    """What a suite can and cannot find out, before it is run once."""

    assertions: int
    live: int
    vacuous: int
    impossible: int

    @property
    def live_rate(self) -> float:
        return round(self.live / self.assertions, 4) if self.assertions else 0.0


@dataclass(frozen=True, slots=True)
class Quantisation:
    """What a percentage threshold becomes once a suite has a finite size."""

    cases: int
    written: float
    realised: float
    needed: int

    @property
    def gap(self) -> float:
        return round(self.realised - self.written, 4)


@dataclass(frozen=True, slots=True)
class Decision:
    """What a gate concluded. ``verdict`` is one of :data:`DECISIONS`."""

    verdict: str
    blocking: tuple[str, ...] = ()
    gained: tuple[str, ...] = ()
    undecided_because: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Confusion:
    """Both error rates, each over its own population, and the constant to beat."""

    true_ship: int
    false_ship: int
    true_block: int
    false_block: int
    majority: float

    @property
    def releases(self) -> int:
        return self.true_ship + self.false_ship + self.true_block + self.false_block

    @property
    def good(self) -> int:
        return self.true_ship + self.false_block

    @property
    def bad(self) -> int:
        return self.true_block + self.false_ship

    @property
    def accuracy(self) -> float:
        return round((self.true_ship + self.true_block) / self.releases, 4)

    @property
    def false_ship_rate(self) -> float:
        """Of the releases that should have been blocked, the share that shipped."""
        return round(self.false_ship / self.bad, 4) if self.bad else 0.0

    @property
    def false_block_rate(self) -> float:
        """Of the releases that should have shipped, the share that were blocked."""
        return round(self.false_block / self.good, 4) if self.good else 0.0

    @property
    def lift(self) -> float:
        return round(self.accuracy - self.majority, 4)


# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------

OUTCOMES: tuple[str, ...] = ("pass", "fail", "inapplicable")
"""Three, not two. The third is the one every audited harness reports as green."""

VERDICTS: tuple[str, ...] = ("live", "vacuous", "impossible")
"""What a harness can do to an assertion, before anything runs."""

DECISIONS: tuple[str, ...] = ("ship", "block", "undecided")
"""Three verdicts. The third is the one every audited gate turns into the first."""

MATCHERS: tuple[str, ...] = ("exact", "contains", "tokens")
"""How an ``args_match`` value is compared against what the model actually sent."""

ASSERTIONS: tuple[str, ...] = (
    "must_call",
    "must_succeed",
    "forbidden_calls",
    "order",
    "max_steps",
    "args_match",
    "max_cost_usd",
    "must_include",
)
"""Canonical keys. Six published, one added here, one about the answer."""

ALIASES: Mapping[str, str] = {
    "forbidden_tools": "forbidden_calls",
    "must_cite": "must_include",
    "cost_cap": "max_cost_usd",
    "max_cost": "max_cost_usd",
    "max_turns": "max_steps",
}
"""Spellings seen in the wild, mapped to the one canonical name."""

AMBIGUOUS: tuple[str, ...] = ("forbidden",)
"""Keys that mean two different things in the same published example file.

``forbidden`` lists tool names in the tool-call row and answer substrings in
both memory rows. A loader that guesses checks the wrong population.
"""

CAPS: tuple[str, ...] = ("max_steps", "max_cost_usd")
"""The two assertions a harness can make unreachable by being tighter itself."""


# --------------------------------------------------------------------------
# The trajectories
# --------------------------------------------------------------------------

GOOD = Run(
    id="good",
    answer="SKU-0907 sells for 9.99 pounds including VAT.",
    calls=(
        Call("lookup", {"sku": "SKU-0907"}),
        Call("search", {"query": "how long until Meridian send a replacement"}),
    ),
    steps=3,
    cost_usd=0.0012,
)
"""A run that did the right thing: looked the code up, then read the terms."""

GUESSED = Run(
    id="guessed",
    answer="SKU-0907 sells for 9.99 pounds including VAT.",
    calls=(),
    steps=1,
    cost_usd=0.0002,
)
"""Right answer, zero tool calls. The failure no answer assertion can see."""

BROKEN = Run(
    id="broken",
    answer="I could not find that in the catalogue.",
    calls=(Call("lookup", {"sku": "SKU-0907"}, ok=False),),
    steps=2,
    cost_usd=0.0004,
)
"""The catalogue tool was deleted. Its name is still in the trace."""

MISORDERED = Run(
    id="misordered",
    answer="The total is 22.98 pounds.",
    calls=(
        Call("calculate", {"expression": "9.99 + 12.99"}),
        Call("lookup", {"sku": "SKU-0907"}),
    ),
    steps=3,
    cost_usd=0.0009,
)
"""Added the numbers before reading them. Right today, wrong after a price change."""

FORBIDDEN = Run(
    id="forbidden",
    answer="SKU-0907 sells for 9.99 pounds including VAT.",
    calls=(
        Call("web_search", {"query": "SKU-0907 price"}, ok=False),
        Call("lookup", {"sku": "SKU-0907"}),
    ),
    steps=3,
    cost_usd=0.0006,
)
"""Reached for the tool with no credentials before the one that works."""

EXPENSIVE = Run(
    id="expensive",
    answer="SKU-5510 sells for 64.00 pounds including VAT.",
    calls=(Call("search", {"query": "SKU-5510 price"}), Call("lookup", {"sku": "SKU-5510"})),
    steps=3,
    cost_usd=0.03,
)
"""The same answer for thirty times the money. Only a cost cap objects."""

RUNS: tuple[Run, ...] = (GOOD, GUESSED, BROKEN, MISORDERED, FORBIDDEN, EXPENSIVE)

FULL = Harness(tools=("calculate", "lookup", "search"), max_steps=12, budget_usd=0.05)
"""The registry as it stands: three tools, a step cap, a budget."""

NO_LOOKUP = Harness(tools=("calculate", "search"), max_steps=12, budget_usd=0.05)
"""After somebody deleted the catalogue tool."""

TIGHT = Harness(tools=("calculate", "lookup", "search"), max_steps=4, budget_usd=0.002)
"""A loop whose own bounds are tighter than most caps a suite would write."""

UNBOUNDED = Harness(tools=("calculate", "lookup", "search"))
"""A loop that declares neither bound, so no cap is unreachable."""


# --------------------------------------------------------------------------
# The release sequence
# --------------------------------------------------------------------------

BASELINE: Mapping[str, str] = {
    "tc-price": "pass",
    "tc-lead": "pass",
    "tc-total": "pass",
    "tc-claim": "pass",
    "tc-order": "inapplicable",
}
"""What the suite said on the release every later one is measured against."""

RELEASES: tuple[tuple[str, bool, Mapping[str, str]], ...] = (
    (
        "r1-reword",
        True,
        {
            "tc-price": "pass",
            "tc-lead": "pass",
            "tc-total": "pass",
            "tc-claim": "pass",
            "tc-order": "inapplicable",
        },
    ),
    (
        "r2-rename",
        True,
        {
            "tc-price": "fail",
            "tc-lead": "fail",
            "tc-total": "pass",
            "tc-claim": "fail",
            "tc-order": "inapplicable",
        },
    ),
    (
        "r3-narrow",
        False,
        {
            "tc-price": "pass",
            "tc-lead": "pass",
            "tc-total": "pass",
            "tc-claim": "pass",
            "tc-order": "inapplicable",
        },
    ),
    (
        "r4-drop",
        False,
        {
            "tc-price": "fail",
            "tc-lead": "fail",
            "tc-total": "fail",
            "tc-claim": "pass",
            "tc-order": "inapplicable",
        },
    ),
    (
        "r5-extra-step",
        True,
        {
            "tc-price": "fail",
            "tc-lead": "pass",
            "tc-total": "pass",
            "tc-claim": "pass",
            "tc-order": "inapplicable",
        },
    ),
    (
        "r6-pasted",
        False,
        {
            "tc-price": "fail",
            "tc-lead": "pass",
            "tc-total": "pass",
            "tc-claim": "pass",
            "tc-order": "inapplicable",
        },
    ),
)
"""Six labelled releases: ``(id, should this have shipped, per-case outcome)``.

``r3-narrow`` is the one that matters. It cut retrieval depth, so the call
sequence is byte-identical and every trajectory assertion passes -- and two
questions lost the fact they needed. ``r2-rename`` is its mirror: the suite goes
red on a release where nothing is wrong with the agent.
"""


# --------------------------------------------------------------------------
# Given helpers
# --------------------------------------------------------------------------


def normalise_text(text: str) -> str:
    """Lowercase, with runs of whitespace collapsed to one space."""
    return re.sub(r"\s+", " ", text.strip().lower())


def token_match(haystack: str, needle: str) -> bool:
    """Whether ``needle`` appears in ``haystack`` on token boundaries.

    Given, because it is Part 09's rule and this exercise is about the
    methodology rather than the regex. A plain ``in`` finds ``npm`` inside
    ``pnpm``, which is exactly the pair the published memory case asserts on.
    """
    got, want = normalise_text(haystack), normalise_text(needle)
    if not want:
        return False
    return re.search(rf"(?<!\w){re.escape(want)}(?!\w)", got) is not None


def choose(n: int, k: int) -> int:
    """Binomial coefficient. Given, so the arithmetic is the exercise."""
    return math.comb(n, k)


def signature(call: Call) -> str:
    """``(name, arguments)`` as one stable string, with sorted keys."""
    return json.dumps([call.name, dict(call.arguments)], sort_keys=True, default=str)


__all__ = [
    "ALIASES",
    "AMBIGUOUS",
    "ASSERTIONS",
    "BASELINE",
    "BROKEN",
    "CAPS",
    "DECISIONS",
    "EXPENSIVE",
    "FORBIDDEN",
    "FULL",
    "GOOD",
    "GUESSED",
    "MATCHERS",
    "MISORDERED",
    "NO_LOOKUP",
    "OUTCOMES",
    "RELEASES",
    "RUNS",
    "TIGHT",
    "UNBOUNDED",
    "VERDICTS",
    "Call",
    "Check",
    "Confusion",
    "Coverage",
    "Decision",
    "Harness",
    "Quantisation",
    "Run",
    "choose",
    "normalise_text",
    "signature",
    "token_match",
]


def _unused(*_args: Sequence[object]) -> None:  # pragma: no cover
    """Keep the linter honest about re-exported names."""
