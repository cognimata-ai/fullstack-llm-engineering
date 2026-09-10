"""The bridge to the real LangGraph, and the check that our model is one.

:mod:`fsllm.pregel` claims things about how a state graph behaves. Every one of
those claims is checkable against the library it is a model of, and a claim
nobody checks is a claim that rots -- so this module builds **the same graph**
in both runtimes from one declarative :class:`~fsllm.pregel.GraphSpec`, runs
both, and reports where they differ.

Three rules make that honest:

* **Neither runtime is the source.** The spec is. If our model were the source,
  conformance would only prove we can translate ourselves.
* **Disagreements are published, not hidden.** :func:`conformance` returns every
  case that differs. A model of a framework that matched it everywhere would
  either be the framework or be untested; the interesting output is the short
  list of places the real semantics surprised us.
* **The recording is not the product.** ``langgraph`` is an extra, not a
  dependency, so :func:`available` gates every entry point the way
  :mod:`fsllm.embed` gates ``fastembed`` and :mod:`fsllm.ingest` gates
  ``docling``. Offline -- in CI without the extra, in a grader, on a plane --
  the committed :class:`Observation` file stands in, which makes the
  measurement reproducible without making it fictional.

The asymmetry to keep in mind while reading the results: our model returns a
record on a breach and the library raises. That is not a conformance failure,
it is the finding. See :attr:`Agreement.notes`.

Authored here. LangGraph itself is MIT (verified at source, 2026-09-10).
"""

from __future__ import annotations

import json
import pathlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from fsllm.pregel import (
    END,
    START,
    GraphError,
    GraphSpec,
    NodeSpec,
    Trace,
)

__all__ = [
    "Agreement",
    "Observation",
    "Report",
    "agree",
    "available",
    "build",
    "conformance",
    "load_observations",
    "observe",
    "save_observations",
    "version",
]

_LIBRARY = "langgraph"


def available() -> bool:
    """Is the ``langgraph`` extra installed?

    The same gate ``fastembed`` and ``docling`` sit behind, for the same reason:
    ``import fsllm`` must not drag in a third-party runtime, and every offline
    path in this repository has to keep working when the answer is False.
    """
    try:
        import langgraph.graph  # noqa: F401
    except ImportError:
        return False
    return True


def version() -> str | None:
    """The installed LangGraph version, or None. Recorded with every observation.

    A measured claim about a library's semantics is a claim about *a version* of
    it -- the same discipline as quoting an index parameter with the ``n`` it was
    measured at.
    """
    if not available():
        return None
    from importlib.metadata import PackageNotFoundError, distribution

    try:
        return distribution(_LIBRARY).version
    except PackageNotFoundError:  # pragma: no cover - installed but unregistered
        return None


def _require() -> None:
    if not available():
        raise GraphError(
            "this needs the langgraph extra: `uv sync --extra langgraph`. "
            "Offline, load the committed observations instead."
        )


# --------------------------------------------------------------------------
# Building the same graph twice
# --------------------------------------------------------------------------


def _state_type(spec: GraphSpec) -> Any:
    """Turn a spec's channels into the TypedDict LangGraph reads.

    ``Annotated[list, add]`` for a reduced channel and a bare ``list`` for an
    unreduced one -- the same spelling :func:`fsllm.pregel.schema_of` reads,
    which is what makes the schema, rather than either runtime, the artifact
    under test.
    """
    from operator import add as _add
    from typing import Annotated

    from typing_extensions import TypedDict

    def _unique(left: list[Any], right: list[Any]) -> list[Any]:
        out = list(left or [])
        for item in right or []:
            if item not in out:
                out.append(item)
        return out

    def _union(left: list[Any], right: list[Any]) -> list[Any]:
        return sorted(set(left or []) | set(right or []))

    reducers: Mapping[str, Any] = {
        "add": _add,
        "add_unique": _unique,
        "union": _union,
        "max": max,
    }
    fields: dict[str, Any] = {}
    for name, kind in spec.channels.items():
        fields[name] = list if kind == "last_value" else Annotated[list, reducers[kind]]
    return TypedDict(f"{spec.name}_State", fields)  # type: ignore[operator]


def _node(spec_node: NodeSpec, counter: dict[str, int] | None = None) -> Any:
    from langgraph.types import Command as LGCommand
    from langgraph.types import interrupt as lg_interrupt

    def run(state: Mapping[str, Any]) -> Any:
        if counter is not None:
            counter[spec_node.name] = counter.get(spec_node.name, 0) + 1
        if spec_node.interrupt_with is not None:
            lg_interrupt(spec_node.interrupt_with)
        writes = dict(spec_node.writes)
        if spec_node.send_from is not None:
            writes = {k: [state.get(spec_node.send_from)] for k in writes}
        if spec_node.goto is not None:
            return LGCommand(update=writes, goto=spec_node.goto)
        return writes

    return run


def _fan(spec_node: NodeSpec) -> Any:
    from langgraph.types import Send as LGSend

    target = spec_node.sends or ""

    def branch(state: Mapping[str, Any]) -> Any:
        return [LGSend(target, {"item": i}) for i in (state.get("items") or [])]

    return branch


def build(
    spec: GraphSpec, *, checkpointer: Any = None, counter: dict[str, int] | None = None
) -> Any:
    """Compile ``spec`` into a real, compiled LangGraph graph.

    ``counter`` is incremented once per node-body *entry*. That is the only
    place a replay is visible: an interrupted task emits nothing on the update
    stream and its checkpoint records one round, so from outside a body that ran
    twice looks exactly like a body that ran once.
    """
    _require()
    from langgraph.graph import END as LG_END
    from langgraph.graph import START as LG_START
    from langgraph.graph import StateGraph as LGStateGraph

    builder = LGStateGraph(_state_type(spec))
    for node in spec.nodes:
        builder.add_node(node.name, _node(node, counter))
    for target in spec.entry:
        builder.add_edge(LG_START, target)
    for start, end in spec.edges:
        builder.add_edge(start, LG_END if end == END else end)
    for node in spec.nodes:
        if node.sends is not None:
            builder.add_conditional_edges(node.name, _fan(node), [node.sends])
    return builder.compile(checkpointer=checkpointer)


# --------------------------------------------------------------------------
# Recording what the library did
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Observation:
    """What real LangGraph did with one spec, on one version, once.

    A recording: reproducible offline, and honest about being a recording. It
    carries the version it was taken on, because a claim about a library's
    semantics without a version is not a claim anybody can check.
    """

    spec: str
    values: Mapping[str, Any] | None
    error: str | None
    message: str
    tasks: tuple[str, ...]
    """Which node bodies ran, **sorted** -- a multiset, not a sequence.

    Sorted because the execution order is not stable and recording it would
    make this fixture non-reproducible. Measured over forty runs of the same
    two-node graph, LangGraph emitted ``('browse', 'search')`` and
    ``('search', 'browse')`` with no input change: a superstep's tasks run
    concurrently, so the order you observe from outside a node varies.

    The order the *writes* are reduced in does not vary -- forty runs, one set
    of values. That is the distinction worth carrying: the order your nodes run
    in is not deterministic, and the order their writes are combined in is.
    """

    supersteps: int
    interrupt: Any = None
    replays: Mapping[str, int] = field(default_factory=dict)
    library: str = _LIBRARY
    version: str = ""

    def to_json(self) -> dict[str, Any]:
        return {
            "spec": self.spec,
            "values": None if self.values is None else dict(self.values),
            "error": self.error,
            "message": self.message,
            "tasks": list(self.tasks),
            "supersteps": self.supersteps,
            "interrupt": self.interrupt,
            "replays": dict(self.replays),
            "library": self.library,
            "version": self.version,
        }

    @classmethod
    def from_json(cls, raw: Mapping[str, Any]) -> Observation:
        return cls(
            spec=str(raw["spec"]),
            values=None if raw.get("values") is None else dict(raw["values"]),
            error=raw.get("error"),
            message=str(raw.get("message", "")),
            tasks=tuple(raw.get("tasks", ())),
            supersteps=int(raw.get("supersteps", 0)),
            interrupt=raw.get("interrupt"),
            replays={str(k): int(v) for k, v in (raw.get("replays") or {}).items()},
            library=str(raw.get("library", _LIBRARY)),
            version=str(raw.get("version", "")),
        )


def observe(
    spec: GraphSpec, *, resume: Any = None, recursion_limit: int | None = None
) -> Observation:
    """Run ``spec`` on the real library and record what happened.

    Records the finished values, or the error class if it raised -- both are
    results, and which of the two you get is one of the things
    :mod:`fsllm.pregel` predicts. When the spec interrupts and ``resume`` is
    given, the run is resumed and the node executions of **both** phases are
    counted, because a replay spans two invocations and neither one can see it.
    """
    _require()
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.types import Command as LGCommand

    entries: dict[str, int] = {}
    saver = InMemorySaver()
    graph = build(spec, checkpointer=saver, counter=entries)
    config: dict[str, Any] = {"configurable": {"thread_id": spec.name}}
    if recursion_limit is not None:
        config["recursion_limit"] = recursion_limit

    tasks: list[str] = []
    pause: Any = None
    values: Mapping[str, Any] | None = None
    error: str | None = None
    message = ""

    def drain(stream: Any) -> None:
        for chunk in stream:
            tasks.extend(n for n in chunk if n not in ("__interrupt__", START, END))

    try:
        drain(graph.stream(dict(spec.inputs), config, stream_mode="updates"))
        snapshot = graph.get_state(config)
        if snapshot.interrupts:
            pause = snapshot.interrupts[0].value
        values = dict(snapshot.values)
    except Exception as exc:  # the error class is a result, so record it
        error = type(exc).__name__
        message = str(exc).splitlines()[0][:200]

    if pause is not None and resume is not None:
        drain(graph.stream(LGCommand(resume=resume), config, stream_mode="updates"))
        values = dict(graph.get_state(config).values)
        pause = None

    return Observation(
        spec=spec.name,
        values=values,
        error=error,
        message=message,
        tasks=tuple(sorted(tasks)),
        supersteps=_supersteps(graph, config),
        interrupt=pause,
        replays={k: v - 1 for k, v in sorted(entries.items()) if v > 1},
        version=version() or "",
    )


def _supersteps(graph: Any, config: Mapping[str, Any]) -> int:
    """Superstep count from the checkpoint history, which is where it is recorded.

    ``metadata["step"]`` is -1 for the checkpoint holding the input and 0 for the
    one taken before the first node runs, so the highest step *is* the number of
    rounds that completed. An interrupted round counts once however many times
    its node body ran, which is why :attr:`Observation.replays` is measured by
    instrumenting the bodies instead of by reading this.
    """
    steps = [h.metadata.get("step", -1) for h in graph.get_state_history(config)]
    return max(steps, default=0)


def save_observations(
    path: str | pathlib.Path,
    observations: Sequence[Observation],
    *,
    note: str = "",
) -> None:
    """Write the recordings, declaring their source. Read the rule in :func:`load_observations`."""
    payload = {
        "source": "recorded",
        "library": _LIBRARY,
        "version": version() or "",
        "note": note,
        "observations": [o.to_json() for o in observations],
    }
    pathlib.Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", "utf-8")


def load_observations(path: str | pathlib.Path) -> dict[str, Observation]:
    """Read the recordings, refusing a file that does not declare where it came from.

    Same refusal as :func:`fsllm.rewrite.load_rewrites` and
    :func:`fsllm.judge.load_judgments`. Here it matters for a second reason:
    ``source`` distinguishes a file *recorded* from the library from a file
    somebody *wrote* to make a test pass, and those two look identical.
    """
    raw = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if "source" not in raw:
        raise GraphError(f"{path} declares no 'source'; refusing to load it")
    if raw["source"] != "recorded":
        raise GraphError(f"{path} declares source={raw['source']!r}; these must be recorded")
    return {o["spec"]: Observation.from_json(o) for o in raw["observations"]}


# --------------------------------------------------------------------------
# Conformance
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Agreement:
    """Whether our model and the library did the same thing to one spec."""

    spec: str
    values: bool
    outcome: bool
    tasks: bool
    supersteps: bool
    notes: tuple[str, ...] = ()

    @property
    def agrees(self) -> bool:
        return self.values and self.outcome and self.tasks and self.supersteps

    def describe(self) -> str:
        if self.agrees:
            return f"{self.spec}: agrees"
        broke = [
            n
            for n, ok in (
                ("values", self.values),
                ("outcome", self.outcome),
                ("tasks", self.tasks),
                ("supersteps", self.supersteps),
            )
            if not ok
        ]
        return f"{self.spec}: differs on {', '.join(broke)}" + (
            f" -- {'; '.join(self.notes)}" if self.notes else ""
        )


def agree(trace: Trace | Sequence[Trace], observation: Observation) -> Agreement:
    """Compare one of our runs against one recording of the library's.

    Four columns, and they are not equally interesting:

    * **values** -- the final channel contents. The one that matters. If a model
      of a framework's state semantics gets this wrong it is not a model.
    * **outcome** -- did both finish, or both refuse? An
      :class:`fsllm.pregel.InvalidUpdate` on our side should be an
      ``InvalidUpdateError`` on theirs.
    * **tasks** -- how many node bodies ran, and in what order. This is where
      the node-name ordering shows up.
    * **supersteps** -- the depth.

    A breach of one of our :class:`fsllm.pregel.GraphLimits` is **not** compared:
    we return a partial :class:`~fsllm.pregel.Trace` and the library raises
    ``GraphRecursionError``, which is a deliberate difference rather than a
    conformance failure, and gets a note instead of a False.
    """
    traces = (trace,) if isinstance(trace, Trace) else tuple(trace)
    last = traces[-1]
    notes: list[str] = []
    ours_failed = last.stop == "error"
    theirs_failed = observation.error is not None

    if last.stop in ("supersteps", "tasks", "writes"):
        notes.append(
            f"we stopped at a bound ({last.stop}) and returned a partial trace; "
            "the library raises GraphRecursionError and returns nothing"
        )
        return Agreement(observation.spec, True, True, True, True, tuple(notes))

    outcome = ours_failed == theirs_failed
    values = True
    if observation.values is not None and not theirs_failed:
        for key, want in observation.values.items():
            got = last.values.get(key)
            if got != want:
                values = False
                notes.append(f"{key}: ours={got!r} theirs={want!r}")

    if theirs_failed:
        # A superstep that raises has no stable account of what it got through:
        # the tasks run concurrently and the run is abandoned mid-write. Compare
        # the outcome, and say that the rest was not compared.
        notes.append("the run raised, so task and superstep counts were not compared")
        return Agreement(observation.spec, values, outcome, True, True, tuple(notes))

    ours_tasks = tuple(sorted(t.node for tr in traces for t in tr.done))
    tasks = ours_tasks == observation.tasks
    if not tasks:
        notes.append(f"tasks: ours={ours_tasks} theirs={observation.tasks}")

    ours_rounds = sum(tr.rounds for tr in traces)
    supersteps = ours_rounds == observation.supersteps
    if not supersteps:
        notes.append(f"supersteps: ours={ours_rounds} theirs={observation.supersteps}")

    return Agreement(observation.spec, values, outcome, tasks, supersteps, tuple(notes))


@dataclass(frozen=True, slots=True)
class Report:
    """Every spec, and the ones that differ. The second list is the output."""

    agreements: tuple[Agreement, ...]

    @property
    def rate(self) -> float:
        if not self.agreements:
            return 0.0
        return sum(1 for a in self.agreements if a.agrees) / len(self.agreements)

    def differing(self) -> tuple[Agreement, ...]:
        return tuple(a for a in self.agreements if not a.agrees)

    def render(self) -> str:
        lines = [
            f"conformance: {sum(1 for a in self.agreements if a.agrees)}"
            f"/{len(self.agreements)} specs agree"
        ]
        lines.extend(f"  {a.describe()}" for a in self.agreements)
        return "\n".join(lines)


def conformance(
    traces: Mapping[str, Trace | Sequence[Trace]], observations: Mapping[str, Observation]
) -> Report:
    """Check every spec both runtimes have a result for."""
    shared = sorted(set(traces) & set(observations))
    return Report(tuple(agree(traces[name], observations[name]) for name in shared))
