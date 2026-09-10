"""The records Exercise 16 takes and returns, plus the committed recordings.

Written down once so the starter, the solution and the grader cannot drift.
Nothing here reaches for a network, a model, a clock or an environment -- the
recordings are JSON on disk, produced by ``../data/make_fixtures.py`` running
real LangGraph 1.2.11, and every one of them declares that it is a recording.
"""

from __future__ import annotations

import json
import pathlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

DATA = pathlib.Path(__file__).resolve().parents[1] / "data"

Reducer = Callable[[Any, Any], Any]
"""``(current, incoming) -> new``, applied left to right over a superstep's writes."""


# --- the schema ------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Chan:
    """One key of the state and the rule for combining writes to it.

    ``reducer=None`` means *last value wins*, which is what a graph runtime does
    for any key you did not annotate. It is the default, and it is the one that
    silently drops work.
    """

    name: str
    reducer: Reducer | None = None


@dataclass(frozen=True, slots=True)
class Schema:
    """A graph's channels: the whole of what its nodes are able to say."""

    channels: Mapping[str, Chan]

    @classmethod
    def of(cls, **kinds: Reducer | None) -> Schema:
        return cls({name: Chan(name, reducer) for name, reducer in kinds.items()})

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self.channels))


# --- the record of a run ---------------------------------------------------


@dataclass(frozen=True, slots=True)
class Write:
    """One channel write, by one task, in one superstep."""

    superstep: int
    node: str
    channel: str
    value: Any


@dataclass(frozen=True, slots=True)
class Round:
    """One superstep: which node bodies ran, and what they wrote.

    ``interrupted`` names the nodes whose task stopped at an ``interrupt()``.
    Their writes were discarded, and their bodies will run again on resume --
    which is why they are recorded here rather than dropped.
    """

    index: int
    nodes: tuple[str, ...]
    writes: tuple[Write, ...] = ()
    interrupted: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Run:
    """A finished (or bounded, or interrupted) graph run."""

    schema: Schema
    rounds: tuple[Round, ...]
    values: Mapping[str, Any] = field(default_factory=dict)
    stop: str = "end"


@dataclass(frozen=True, slots=True)
class Loss:
    """A write the run computed and then threw away."""

    channel: str
    superstep: int
    lost_from: str
    kept_superstep: int
    kept_from: str


@dataclass(frozen=True, slots=True)
class Bound:
    """What a run is allowed to spend. ``None`` means "no bound of this kind"."""

    max_supersteps: int | None = None
    max_tasks: int | None = None


# --- the recordings --------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Observation:
    """What real LangGraph did with one graph, on a named version."""

    spec: str
    values: Mapping[str, Any] | None
    error: str | None
    tasks: tuple[str, ...]
    supersteps: int
    replays: Mapping[str, int]
    version: str


def load_observations() -> dict[str, Observation]:
    """The committed recordings, refusing a file that does not declare its source."""
    raw = json.loads((DATA / "observations.json").read_text(encoding="utf-8"))
    if raw.get("source") != "recorded":
        raise ValueError("observations.json must declare source='recorded'")
    return {
        o["spec"]: Observation(
            spec=o["spec"],
            values=o["values"],
            error=o["error"],
            tasks=tuple(o["tasks"]),
            supersteps=int(o["supersteps"]),
            replays={str(k): int(v) for k, v in (o["replays"] or {}).items()},
            version=o["version"],
        )
        for o in raw["observations"]
    }


def load_facts() -> dict[str, Any]:
    """Measured facts about the library that are not about any one graph."""
    raw = json.loads((DATA / "facts.json").read_text(encoding="utf-8"))
    if raw.get("source") != "recorded":
        raise ValueError("facts.json must declare source='recorded'")
    return raw


def load_subgraph() -> dict[str, Any]:
    raw = json.loads((DATA / "subgraph.json").read_text(encoding="utf-8"))
    if raw.get("source") != "recorded":
        raise ValueError("subgraph.json must declare source='recorded'")
    return raw


# --- builders the grader and the worked runs share -------------------------


def add(current: Any, incoming: Any) -> Any:
    """Concatenate. The reducer everyone reaches for."""
    if current is None:
        return incoming
    if incoming is None:
        return current
    return current + incoming


def research(*, parallel: bool, reduced: bool) -> Run:
    """The three-node research graph, in one of its four states.

    ``search`` and ``browse`` each write one finding; ``write`` reads them.
    ``parallel`` decides whether the two writers share a superstep.
    ``reduced`` decides whether ``findings`` has a reducer.
    """
    schema = Schema.of(
        topic=None,
        findings=add if reduced else None,
        log=add,
    )
    sw = Write(0, "search", "findings", ["from-search"])
    bw = Write(0 if parallel else 1, "browse", "findings", ["from-browse"])
    sl = Write(0, "search", "log", ["search"])
    bl = Write(0 if parallel else 1, "browse", "log", ["browse"])
    if parallel:
        rounds = (
            Round(0, ("browse", "search"), (bw, bl, sw, sl)),
            Round(1, ("write",), (Write(1, "write", "log", ["write"]),)),
        )
    else:
        rounds = (
            Round(0, ("search",), (sw, sl)),
            Round(1, ("browse",), (bw, bl)),
            Round(2, ("write",), (Write(2, "write", "log", ["write"]),)),
        )
    findings = ["from-search", "from-browse"] if reduced else ["from-browse"]
    if parallel and reduced:
        findings = ["from-browse", "from-search"]  # node-name order
    return Run(
        schema=schema,
        rounds=rounds,
        values={"topic": ["retrieval"], "findings": findings, "log": ["search", "browse", "write"]},
    )


def fan_out(width: int) -> Run:
    """One dispatcher and ``width`` workers, in two supersteps."""
    schema = Schema.of(items=None, done=add)
    workers = tuple("work" for _ in range(width))
    writes = tuple(Write(1, "work", "done", [i]) for i in range(width))
    return Run(
        schema=schema,
        rounds=(Round(0, ("dispatch",)), Round(1, workers, writes)),
        values={"items": list(range(width)), "done": list(range(width))},
    )


def approval() -> tuple[Run, Run]:
    """A thread that interrupted and then resumed: two runs, one story.

    The first stops in ``review``; the second re-runs ``review`` from the top
    and carries on. Neither one alone can say the body ran twice.

    Node for node this is the ``interrupt_resume`` graph in ``../data/specs.json``,
    so it can be held against the recording of what LangGraph did with it.
    """
    schema = Schema.of(approved=add, log=add)
    first = Run(
        schema=schema,
        rounds=(
            Round(0, ("before",), (Write(0, "before", "log", ["before"]),)),
            Round(1, ("review",), (), ("review",)),
        ),
        values={"approved": [], "log": ["before"]},
        stop="interrupt",
    )
    second = Run(
        schema=schema,
        rounds=(
            Round(0, ("review",), (Write(0, "review", "log", ["review"]),)),
            Round(1, ("after",), (Write(1, "after", "log", ["after"]),)),
        ),
        values={"approved": [], "log": ["before", "review", "after"]},
    )
    return first, second


def two_writers(*, parallel: bool, reduced: bool) -> Run:
    """``search`` and ``browse`` alone, matching the recorded specs node for node.

    :func:`research` adds a third node and a ``topic`` channel, which is what a
    real graph looks like. This is the same defect stripped to exactly the graph
    that was recorded, so a conformance check compares two runs of one graph
    rather than two different graphs.
    """
    schema = Schema.of(findings=add if reduced else None, log=add)
    sw = Write(0, "search", "findings", ["from-search"])
    bw = Write(0 if parallel else 1, "browse", "findings", ["from-browse"])
    sl = Write(0, "search", "log", ["search"])
    bl = Write(0 if parallel else 1, "browse", "log", ["browse"])
    rounds = (
        (Round(0, ("browse", "search"), (bw, bl, sw, sl)),)
        if parallel
        else (Round(0, ("search",), (sw, sl)), Round(1, ("browse",), (bw, bl)))
    )
    if reduced:
        findings = ["from-browse", "from-search"] if parallel else ["from-search", "from-browse"]
    else:
        findings = ["from-browse"]
    return Run(
        schema=schema,
        rounds=rounds,
        values={"findings": findings, "log": ["search", "browse"]},
    )


def cycle(rounds: int) -> Run:
    """A node that keeps sending itself back, stopped by a bound."""
    schema = Schema.of(log=add)
    return Run(
        schema=schema,
        rounds=tuple(
            Round(i, ("spin",), (Write(i, "spin", "log", ["spin"]),)) for i in range(rounds)
        ),
        values={"log": ["spin"] * rounds},
        stop="supersteps",
    )


# Which of Part 13's record fields a graph run might still produce, and how.
RECORD: tuple[str, ...] = (
    "steps",
    "stop",
    "tool_calls",
    "tool_errors",
    "usage",
    "cost_usd",
    "attempts",
)

FROM_GRAPH: frozenset[str] = frozenset({"steps", "stop"})
"""The two a graph structurally knows. Everything else has to be a channel."""


def as_sequence(run: Run) -> Sequence[Round]:
    return run.rounds
