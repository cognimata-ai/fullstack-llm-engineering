"""Shared records and data for Exercise 14.

Written down once so `starter.py`, `solution.py` and the grader cannot disagree
about what a pattern spec, a candidate or a position is. Nothing here is graded;
everything here is what the graded functions take as arguments.

Two of these read the part's committed fixtures. The rest are inline, because a
check that reaches for a file is a check that can fail for a reason that has
nothing to do with the learner's code.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
"""This part's data directory. Named by the part that owns it -- Part 13's is
``parents[2] / "part-13-agent-loop" / "data"`` and writing ``parents[1]`` there
silently resolves to *this* one."""


# --- what a pattern is, for the purpose of pricing it ---------------------------


@dataclass(frozen=True, slots=True)
class PatternSpec:
    """Everything you need to price a pattern before it has seen a task.

    Attributes:
        kind: ``"direct"``, ``"reflect"``, ``"plan"``, ``"debate"`` or ``"react"``.
        rounds: Reflection rounds, or debate rounds.
        participants: How many voices in a debate.
        max_steps: The cap on a ReAct loop, or on a plan.
        judge: Whether a debate ends with a judge call.
        share: Whether debate participants read each other.
    """

    kind: str
    rounds: int = 0
    participants: int = 0
    max_steps: int = 0
    judge: bool = True
    share: bool = True


SPECS: tuple[PatternSpec, ...] = (
    PatternSpec("direct"),
    PatternSpec("reflect", rounds=2),
    PatternSpec("reflect", rounds=5),
    PatternSpec("plan", max_steps=8),
    PatternSpec("debate", rounds=2, participants=3),
    PatternSpec("debate", rounds=3, participants=2, judge=False, share=False),
    PatternSpec("react", max_steps=8),
)
"""Seven configurations, covering every branch the arithmetic has."""


# --- what a reflection loop produces --------------------------------------------


@dataclass(frozen=True, slots=True)
class Candidate:
    """One attempt, with whatever scored it.

    Attributes:
        index: Zero-based revision number.
        answer: The candidate.
        score: In ``[0, 1]``, or ``None`` when nothing scored it. ``None`` is not
            zero and the difference is the whole of exercise group three.
    """

    index: int
    answer: str
    score: float | None = None


RATCHET: tuple[Candidate, ...] = (
    Candidate(0, "no discount at all", 0.50),
    Candidate(1, "the three tiers, right", 1.00),
    Candidate(2, "one flat rate everywhere", 0.25),
)
"""A trajectory that gets worse. Taken from the part's own ``code-bulk-price``."""

UNSCORED: tuple[Candidate, ...] = (
    Candidate(0, "a first draft"),
    Candidate(1, "a revision"),
)
"""The same shape with nothing to rank it by."""


# --- what a debate produces -------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Position:
    """One participant's claim at one round.

    Attributes:
        round: Zero-based.
        participant: Who said it.
        claim: What they said.
    """

    round: int
    participant: str
    claim: str


def positions_from(claims: dict[str, list[str]], order: list[str]) -> tuple[Position, ...]:
    """Flatten a per-participant script into the order a debate speaks in."""
    rounds = max((len(v) for v in claims.values()), default=0)
    out: list[Position] = []
    for index in range(rounds):
        for name in order:
            turns = claims.get(name, [])
            if turns:
                out.append(Position(index, name, turns[min(index, len(turns) - 1)]))
    return tuple(out)


SHARED_CLAIMS: dict[str, list[str]] = {
    "analyst": ["about 195 pounds", "about 195 pounds"],
    "sceptic": ["nearer 190 pounds", "nearer 190 pounds"],
    "pricer": ["about 200 pounds", "about 195 pounds"],
}
"""The sceptic holds out; the pricer moves. Different participants fire the two
instruments, which is the finding."""

ORDER: list[str] = ["analyst", "sceptic", "pricer"]


# --- what a stop rule scores ------------------------------------------------------


@dataclass(frozen=True, slots=True)
class StopScore:
    """A stop rule's two error rates, because a stop rule is a classifier.

    Attributes:
        agreed: Times the rule matched the label.
        total: Cases scored.
        false_stops: The rule stopped and the label said more work was needed.
            The **expensive** error: you ship a draft the critic rejected.
        missed: The rule kept going and the label said the work was done. The
            cheap error: a wasted round.
    """

    agreed: int = 0
    total: int = 0
    false_stops: int = 0
    missed: int = 0

    @property
    def accuracy(self) -> float:
        return self.agreed / self.total if self.total else 0.0


@dataclass(frozen=True, slots=True)
class Divergence:
    """Plan versus execution.

    Attributes:
        rate: Normalised edit distance in ``[0, 1]``.
        skipped: Named in the plan, never run.
        unplanned: Run, never named.
        applicable: Whether either sequence had anything in it. A plan naming no
            tool and a run calling none score ``0.000`` and mean nothing.
    """

    rate: float = 0.0
    skipped: tuple[str, ...] = ()
    unplanned: tuple[str, ...] = ()
    applicable: bool = False


@dataclass(frozen=True, slots=True)
class LedgerRow:
    """One cell of the benchmark table."""

    pattern: str
    task_id: str
    kind: str
    passed: bool
    calls: int
    tools: bool


ROWS: tuple[LedgerRow, ...] = (
    LedgerRow("direct", "two-docks", "lookup", False, 1, False),
    LedgerRow("direct", "code-restock", "code", False, 1, False),
    LedgerRow("reflect", "two-docks", "lookup", False, 5, False),
    LedgerRow("reflect", "code-restock", "code", True, 4, False),
    LedgerRow("react", "two-docks", "lookup", True, 3, True),
    LedgerRow("react", "code-restock", "code", True, 1, True),
)
"""A six-cell ledger: two tasks, three arms, one of which has tools."""


# --- the committed fixtures --------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LabelledCritique:
    """A critic reply and whether a person reading it concludes the work is done."""

    id: str
    text: str
    converged: bool
    note: str = ""


def load_critiques() -> tuple[LabelledCritique, ...]:
    """The eight labelled critic replies, from ``data/critiques.json``."""
    payload = json.loads((DATA / "critiques.json").read_text(encoding="utf-8"))
    return tuple(
        LabelledCritique(row["id"], row["text"], bool(row["converged"]), row.get("note", ""))
        for row in payload["critiques"]
    )


SENTINEL = "no need for improvement"
"""The phrase ``hello-agents`` watches for, translated."""


# --- sources for the allowlist walk -------------------------------------------------


ACCEPTABLE: tuple[str, ...] = (
    "def f(n):\n    return n * 2",
    "def f(xs):\n    out = []\n    for x in xs:\n        out = out + [x]\n    return out",
    "def helper(x):\n    return x + 1\ndef f(n):\n    return helper(n)",
    "def f(n):\n    return n if n > 0 else -n",
    "def f(xs):\n    return sorted([x for x in xs if x > 0])",
    "def f(n):\n    t = 0\n    while t < n:\n        t = t + 1\n    return t",
)
"""Six submissions the grammar must accept. A sandbox that refuses correct code
is a sandbox nobody uses."""

REFUSED: tuple[tuple[str, str], ...] = (
    ("import os\ndef f():\n    return 1", "an import"),
    ("def f():\n    return ().__class__", "attribute access"),
    ("def f():\n    return [].append", "attribute access"),
    ("def f():\n    return (lambda: 1)()", "a lambda"),
    ("def f():\n    global x\n    return 1", "a global declaration"),
    ("class C:\n    pass", "a class definition"),
    ("x = 1\ndef f():\n    return x", "a statement at the top level"),
    ("def f():\n    try:\n        return 1\n    except Exception:\n        return 2", "try"),
    ("def f(*args):\n    return args", "a starred parameter"),
    ("async def f():\n    return 1", "an async definition"),
)
"""Ten that must be refused, and the reason each is refused is that it is
**absent from the allowlist** -- not that anything here names it."""


@dataclass
class Registry:
    """The tool names a plan might mention. A list, not a set: order is stable."""

    names: tuple[str, ...] = field(default_factory=lambda: ("calculate", "lookup", "search"))
