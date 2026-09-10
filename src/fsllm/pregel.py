"""What a graph runtime actually decides for you.

Parts 13 to 15 built an agent by hand: a loop, a registry, a bound, a record.
Every one of those is a Python statement you can read. A graph runtime takes the
control flow away and gives you two things back -- **channels** and
**supersteps** -- and everything you gain from the trade (durability, time
travel, fan-out, a human in the middle) and everything you lose (the whole of
Part 13's accounting) follows from that one substitution.

So the useful thing to measure is not a framework's ergonomics. It is its
**state semantics**: given a schema, a topology and a set of writes, what does
your state end up being? That is a determinate question with a checkable answer,
and -- like Part 13's grammar and Part 14's cost shapes -- it needs no model, no
key and no network to answer.

This module is a small, honest model of those semantics: bulk-synchronous
supersteps over reduced channels, with the whole run recorded. It is **not a
reimplementation of LangGraph** and does not try to be. It exists so that four
rules are inspectable rather than folklore:

1. A node reads the channel values as of the **start** of its superstep. Writes
   land at the end. Two nodes in one superstep cannot see each other.
2. A channel's **reducer** decides what happens when more than one write
   arrives. The default reducer, :func:`last_value`, keeps the last one and
   drops the rest.
3. Two writes to a ``last_value`` channel **in one superstep** are an error --
   :class:`InvalidUpdate`, the same call LangGraph makes. Two writes to the same
   channel in **different** supersteps are silent, and the earlier value is
   gone.
4. An interrupt discards the interrupted task's writes and re-runs the node body
   from the top on resume. The channel writes are protected. Anything else the
   body did is not.

Rules 3 and 4 are where the money is, and neither is visible in a framework's
own record. So this module also ships the instruments:

    >>> trace = graph.invoke({"findings": []})       # doctest: +SKIP
    >>> lost_writes(trace)                           # doctest: +SKIP
    (LostWrite(channel='findings', lost_from='search', kept_from='browse'), ...)

:func:`lost_writes` is the number nobody reports: the writes a run threw away.
:func:`order_sensitive` is the property check -- whether a reducer's answer
depends on the order the writes happened to arrive in, which matters because
that order is decided by something you would not think to look at. And
:func:`accounting` asks, of a finished run, which of Part 13's record fields a
graph trace can still produce -- computed from the trace rather than asserted,
so that adding the missing number as a channel changes the answer.

Authored here.
"""

from __future__ import annotations

import itertools
import json
import pathlib
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import Annotated, Any, Literal, Protocol, get_args, get_origin, get_type_hints

from fsllm.errors import FsllmError

__all__ = [
    "ADD",
    "ADD_UNIQUE",
    "DEFAULT_MAX_SUPERSTEPS",
    "END",
    "LAST_VALUE",
    "MAX",
    "START",
    "UNION",
    "Accounting",
    "Channel",
    "Checkpoint",
    "Checkpointer",
    "Command",
    "Field",
    "FileCheckpointer",
    "GraphError",
    "GraphLimits",
    "GraphSpec",
    "InvalidUpdate",
    "LostWrite",
    "MemoryCheckpointer",
    "Node",
    "NodeFn",
    "NodeResult",
    "NodeSpec",
    "Pregel",
    "Reducer",
    "Schema",
    "Send",
    "StateGraph",
    "StopReason",
    "Superstep",
    "Task",
    "Trace",
    "Write",
    "accounting",
    "add",
    "add_unique",
    "as_spec",
    "dropped",
    "fork",
    "history",
    "interface",
    "interrupt",
    "iter_writes",
    "keep_max",
    "last_value",
    "load_specs",
    "lost_writes",
    "order_sensitive",
    "replays",
    "schema_of",
    "shape",
    "union",
]

# The two reserved node names. A graph never runs a node called either of these;
# they are the entry and exit of the topology.
START = "__start__"
END = "__end__"

DEFAULT_MAX_SUPERSTEPS = 25
"""LangGraph's ``recursion_limit`` default, kept so the comparison is honest.

It counts *supersteps*. It does not count tasks, and one superstep is unbounded
in width -- which is why :class:`GraphLimits` carries ``max_tasks`` as well.
"""


# --------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------


class GraphError(FsllmError):
    """A graph was built or run in a way the semantics cannot answer for."""


class InvalidUpdate(GraphError):
    """Two tasks in one superstep wrote a channel that cannot combine writes.

    This is the loud half of the unreduced-key defect, and it fires only because
    the two writes happened to land in the *same* superstep. Sequentialise the
    same two nodes and the same schema loses a write in silence -- see
    :func:`lost_writes`.
    """


# --------------------------------------------------------------------------
# Channels and reducers
# --------------------------------------------------------------------------

Reducer = Callable[[Any, Any], Any]
"""``(current, incoming) -> new``. Applied left to right over a superstep's writes."""


def last_value(current: Any, incoming: Any) -> Any:
    """Keep the incoming write and drop whatever was there. The default.

    Every key in a schema that does not name a reducer gets this one, which is
    why an unannotated ``findings: list`` is a defect rather than a style
    choice: it is not a list that accumulates, it is a slot that is overwritten.
    """
    del current
    return incoming


def add(current: Any, incoming: Any) -> Any:
    """Concatenate, the way ``operator.add`` does when the values are lists.

    Deterministic, and **order-sensitive** -- see :func:`order_sensitive`, and
    read the note there about where the order comes from.
    """
    if current is None:
        return incoming
    if incoming is None:
        return current
    return current + incoming


def add_unique(current: Any, incoming: Any) -> Any:
    """Concatenate, dropping values already present.

    Note what this does **not** buy you. It deduplicates, but it keeps values in
    the order they first arrived, so it is still order-sensitive and
    :func:`order_sensitive` says so. Deduplication and commutativity are
    different properties and reaching for the first does not get you the second.
    If you need the second, use :func:`union`.
    """
    if current is None:
        current = []
    if incoming is None:
        return list(current)
    out = list(current)
    for item in incoming:
        if item not in out:
            out.append(item)
    return out


def union(current: Any, incoming: Any) -> Any:
    """Combine and sort. The one list reducer whose answer does not move.

    Ordinary, and worth having by name: it is the only one of these that
    survives :func:`order_sensitive`, which is the property you actually want
    from a channel written by several nodes at once. The price is that you
    cannot keep duplicates and you cannot keep sequence -- which is exactly why
    it is not the default, and why the default is worth measuring.
    """
    if current is None:
        current = []
    if incoming is None:
        incoming = []
    return sorted(set(current) | set(incoming))


def keep_max(current: Any, incoming: Any) -> Any:
    """Keep the larger of the two. Commutative, associative, idempotent."""
    if current is None:
        return incoming
    if incoming is None:
        return current
    return max(current, incoming)


LAST_VALUE: Reducer = last_value
ADD: Reducer = add
ADD_UNIQUE: Reducer = add_unique
MAX: Reducer = keep_max
UNION: Reducer = union

_DEFAULTS: Mapping[Any, Callable[[], Any]] = {
    list: list,
    dict: dict,
    set: set,
    tuple: tuple,
    int: int,
    float: float,
    str: str,
    bool: bool,
}


@dataclass(frozen=True, slots=True)
class Channel:
    """One key of the state, and the rule for combining writes to it."""

    name: str
    reducer: Reducer = last_value
    default: Callable[[], Any] | None = None

    @property
    def reduced(self) -> bool:
        """False for a ``last_value`` channel -- the ones that lose writes."""
        return self.reducer is not last_value

    def empty(self) -> Any:
        """The value this channel holds before anything has written to it."""
        return None if self.default is None else self.default()

    def combine(self, current: Any, writes: Sequence[Any]) -> Any:
        """Fold a superstep's writes into the current value, left to right."""
        value = current
        for w in writes:
            value = self.reducer(value, w)
        return value


@dataclass(frozen=True, slots=True)
class Schema:
    """The channels a graph has, which is the whole of what its nodes may say."""

    channels: Mapping[str, Channel]

    @classmethod
    def of(cls, **channels: Channel | Reducer | None) -> Schema:
        """Build a schema inline. A bare reducer is shorthand for a channel."""
        built: dict[str, Channel] = {}
        for name, spec in channels.items():
            if isinstance(spec, Channel):
                built[name] = replace(spec, name=name)
            elif spec is None:
                built[name] = Channel(name)
            else:
                built[name] = Channel(name, reducer=spec)
        return cls(built)

    def unreduced(self) -> tuple[str, ...]:
        """The channels on ``last_value`` -- the ones a second write destroys.

        This is a property of the *schema*, and it is the honest place to look
        for the defect. Whether it shows up as an exception or as a missing
        result is a property of the topology, which is a much later decision
        made by somebody else.
        """
        return tuple(sorted(n for n, c in self.channels.items() if not c.reduced))

    def initial(self, values: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """The starting state: every channel's empty value, then the input."""
        state: dict[str, Any] = {n: c.empty() for n, c in self.channels.items()}
        for name, value in (values or {}).items():
            if name not in self.channels:
                raise GraphError(
                    f"input names {name!r}, which is not a channel. "
                    f"Channels are: {', '.join(sorted(self.channels))}"
                )
            state[name] = value
        return state

    def __contains__(self, name: object) -> bool:
        return name in self.channels

    def __len__(self) -> int:
        return len(self.channels)


def schema_of(state_type: type) -> Schema:
    """Read a :class:`~typing.TypedDict` the way a graph runtime reads it.

    ``Annotated[list, add]`` names a reducer; a bare ``list`` does not and gets
    :func:`last_value`. This is deliberately the same spelling LangGraph uses,
    because the point of the exercise is that the *schema* is the artifact that
    decides, and it should read identically whichever runtime consumes it.

        >>> from typing import Annotated
        >>> from typing_extensions import TypedDict
        >>> class S(TypedDict):
        ...     findings: list
        ...     log: Annotated[list, add]
        >>> schema_of(S).unreduced()
        ('findings',)
    """
    hints = get_type_hints(state_type, include_extras=True)
    channels: dict[str, Channel] = {}
    for name, hint in hints.items():
        reducer: Reducer = last_value
        base: Any = hint
        if get_origin(hint) is Annotated:
            args = get_args(hint)
            base = args[0]
            for meta in args[1:]:
                if callable(meta):
                    reducer = meta
                    break
        origin = get_origin(base) or base
        default = _DEFAULTS.get(origin)
        channels[name] = Channel(name, reducer=reducer, default=default)
    return Schema(channels)


# --------------------------------------------------------------------------
# The things a node may return
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Send:
    """Run ``node`` once against ``arg``, independently of the graph's edges.

    Fan-out. One :class:`Send` is one task, and a superstep holds as many tasks
    as you hand it -- which is the gap :attr:`GraphLimits.max_tasks` exists to
    close, because a superstep counter cannot see the width of a superstep.
    """

    node: str
    arg: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class Command:
    """A node's answer when it wants to write *and* say where to go next.

    ``resume`` is the other direction: it is what you hand back to
    :meth:`Pregel.invoke` to restart a run that stopped at an
    :func:`interrupt`.
    """

    update: Mapping[str, Any] | None = None
    goto: str | tuple[str, ...] | None = None
    resume: Any = None


NodeResult = Mapping[str, Any] | Command | Sequence[Send] | None
NodeFn = Callable[[Mapping[str, Any]], NodeResult]


@dataclass(frozen=True, slots=True)
class Node:
    """A named callable, plus the fixed edges leaving it."""

    name: str
    fn: NodeFn
    edges: tuple[str, ...] = ()
    branch: Callable[[Mapping[str, Any]], Any] | None = None
    ends: tuple[str, ...] = ()


# --------------------------------------------------------------------------
# interrupt(): the pause, written where a node can reach it
# --------------------------------------------------------------------------


class _Interrupted(Exception):
    """Internal. Raised by :func:`interrupt` to unwind out of a node body."""

    def __init__(self, value: Any) -> None:
        super().__init__("interrupted")
        self.value = value


@dataclass
class _ResumeSlot:
    """The resume values available to the task currently executing."""

    values: list[Any]
    used: int = 0

    def take(self) -> tuple[bool, Any]:
        if self.used < len(self.values):
            value = self.values[self.used]
            self.used += 1
            return True, value
        return False, None


_RESUME: ContextVar[_ResumeSlot | None] = ContextVar("fsllm_pregel_resume", default=None)


def interrupt(value: Any) -> Any:
    """Stop the graph here and hand ``value`` to whoever is driving it.

    Called from inside an ordinary node body -- which is the whole point, and
    the thing no source in the audited pool does. When the run is resumed with
    ``Command(resume=...)``, **the node body runs again from the top** and this
    call returns the resumed value instead of stopping.

    That re-execution is the part people are surprised by, and it has a number:
    every statement above this line runs ``1 + resumes`` times. The task's
    channel writes are discarded and re-made, so a reducer does not double-count
    -- but a statement that charged a card, sent an email or appended to a file
    has no such protection. Put the side effect **after** the interrupt, or make
    it idempotent, and use :func:`replays` to check which you did.
    """
    slot = _RESUME.get()
    if slot is not None:
        available, resumed = slot.take()
        if available:
            return resumed
    raise _Interrupted(value)


# --------------------------------------------------------------------------
# The record
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Write:
    """One channel write, by one task, in one superstep."""

    superstep: int
    task: str
    channel: str
    value: Any


@dataclass(frozen=True, slots=True)
class Task:
    """One execution of one node inside one superstep."""

    node: str
    id: str
    arg: Mapping[str, Any] | None = None
    interrupted: bool = False
    error: str | None = None

    @property
    def sent(self) -> bool:
        """True when this task came from a :class:`Send` rather than an edge."""
        return self.arg is not None


@dataclass(frozen=True, slots=True)
class LostWrite:
    """A write a run computed, paid for, and threw away.

    No graph runtime reports this. It is not an error -- ``last_value`` did
    exactly what it says -- which is precisely why it needs an instrument: the
    run succeeds, the answer is short, and nothing anywhere says a node's work
    was discarded.
    """

    channel: str
    superstep: int
    lost_from: str
    lost_value: Any
    kept_superstep: int
    kept_from: str
    kept_value: Any

    def describe(self) -> str:
        return (
            f"{self.channel}: {self.lost_from}'s write in superstep "
            f"{self.superstep} was overwritten by {self.kept_from} in "
            f"superstep {self.kept_superstep}"
        )


@dataclass(frozen=True, slots=True)
class Superstep:
    """One bulk-synchronous round: read, run in parallel, then write."""

    index: int
    tasks: tuple[Task, ...]
    writes: tuple[Write, ...]
    before: Mapping[str, Any]
    after: Mapping[str, Any]

    @property
    def width(self) -> int:
        """How many tasks ran. The number ``recursion_limit`` cannot see."""
        return len(self.tasks)

    @property
    def completed(self) -> bool:
        """False when a task here interrupted, so the round was attempted twice.

        Worth its own name because it is the seam between two true statements.
        A framework's event stream reports *completed* work -- an interrupted
        task emits no update, so its first attempt is invisible there. This
        record keeps both attempts, which is the only reason :func:`replays` can
        exist. Compare completed rounds when comparing against a stream; count
        every round when asking what the run actually executed.
        """
        return not any(t.interrupted for t in self.tasks)


StopReason = Literal[
    "end",
    "supersteps",
    "tasks",
    "writes",
    "interrupt",
    "error",
]


@dataclass(frozen=True, slots=True)
class Trace:
    """The whole run: every superstep, every write, and why it stopped.

    A graph runtime hands back the final channel values and raises on a breach.
    This hands back the record either way -- the rule Part 13 set when
    :class:`fsllm.agent.AgentRun` chose to return a partial run rather than
    throw from inside a loop that loses its transcript.
    """

    supersteps: tuple[Superstep, ...]
    values: Mapping[str, Any]
    stop: StopReason
    detail: str = ""
    interrupt: Any = None
    runs: Mapping[str, int] = field(default_factory=dict)
    schema: Schema | None = None

    @property
    def width(self) -> int:
        """Total tasks executed, across every superstep."""
        return sum(s.width for s in self.supersteps)

    @property
    def rounds(self) -> int:
        """Supersteps that finished. See :attr:`Superstep.completed`."""
        return sum(1 for s in self.supersteps if s.completed)

    @property
    def done(self) -> tuple[Task, ...]:
        """Every task that ran to completion, in order. Excludes interrupted attempts."""
        return tuple(t for s in self.supersteps for t in s.tasks if not t.interrupted)

    @property
    def writes(self) -> tuple[Write, ...]:
        return tuple(itertools.chain.from_iterable(s.writes for s in self.supersteps))

    @property
    def interrupted(self) -> bool:
        return self.stop == "interrupt"

    def summary(self) -> str:
        return (
            f"stop={self.stop} supersteps={len(self.supersteps)} "
            f"tasks={self.width} writes={len(self.writes)} "
            f"lost={len(lost_writes(self))}"
        )


# --------------------------------------------------------------------------
# Bounds
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class GraphLimits:
    """What ``recursion_limit`` is not.

    ``max_supersteps`` is the direct equivalent, and on its own it bounds the
    graph's *depth* while leaving its *width* free: a single superstep holding a
    five-hundred-way :class:`Send` fan-out costs five hundred node executions
    and advances the counter by one. ``max_tasks`` is the missing half.

    Same shape as :class:`fsllm.agent.Limits`, and for the same reason -- Part
    13 already found that a step cap is not a budget, because the resource and
    the counter are different quantities.
    """

    max_supersteps: int = DEFAULT_MAX_SUPERSTEPS
    max_tasks: int | None = None
    max_tasks_per_superstep: int | None = None
    max_writes: int | None = None

    def __post_init__(self) -> None:
        if self.max_supersteps < 1:
            raise GraphError("max_supersteps must be at least 1")
        for name in ("max_tasks", "max_tasks_per_superstep", "max_writes"):
            value = getattr(self, name)
            if value is not None and value < 1:
                raise GraphError(f"{name} must be at least 1 when set")


# --------------------------------------------------------------------------
# Checkpoints
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Checkpoint:
    """The channel values between two supersteps, plus what comes next.

    This is the whole of what durability buys and the whole of what it stores.
    Note what is *not* here: no usage, no cost, no attempt count, no per-tool
    outcome. A checkpoint is a snapshot of the channels, so anything you did not
    make a channel is not in it -- which is :func:`accounting`'s entire subject.
    """

    id: str
    thread: str
    step: int
    values: Mapping[str, Any]
    next: tuple[str, ...]
    parent: str | None = None
    interrupt: Any = None

    def to_json(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "thread": self.thread,
            "step": self.step,
            "values": dict(self.values),
            "next": list(self.next),
            "parent": self.parent,
            "interrupt": self.interrupt,
        }

    @classmethod
    def from_json(cls, raw: Mapping[str, Any]) -> Checkpoint:
        return cls(
            id=str(raw["id"]),
            thread=str(raw["thread"]),
            step=int(raw["step"]),
            values=dict(raw["values"]),
            next=tuple(raw.get("next", ())),
            parent=raw.get("parent"),
            interrupt=raw.get("interrupt"),
        )


class Checkpointer(Protocol):
    """Where a run's state goes so it can outlive the process that made it."""

    def put(self, checkpoint: Checkpoint) -> None: ...

    def list(self, thread: str) -> tuple[Checkpoint, ...]:
        """Newest first, which is the order every runtime returns and nobody expects."""
        ...

    def get(self, thread: str, checkpoint_id: str | None = None) -> Checkpoint | None: ...


class MemoryCheckpointer:
    """A checkpointer that does not survive the process. Useful, and not durable.

    Named for what it is. The default in every tutorial is this one, and every
    tutorial then says the graph is durable.
    """

    def __init__(self) -> None:
        self._by_thread: dict[str, list[Checkpoint]] = {}

    def put(self, checkpoint: Checkpoint) -> None:
        self._by_thread.setdefault(checkpoint.thread, []).append(checkpoint)

    def list(self, thread: str) -> tuple[Checkpoint, ...]:
        return tuple(reversed(self._by_thread.get(thread, [])))

    def get(self, thread: str, checkpoint_id: str | None = None) -> Checkpoint | None:
        saved = self._by_thread.get(thread, [])
        if not saved:
            return None
        if checkpoint_id is None:
            return saved[-1]
        for cp in reversed(saved):
            if cp.id == checkpoint_id:
                return cp
        return None


class FileCheckpointer:
    """One JSON line per checkpoint. Survives a restart, because that is the point.

    Deliberately the simplest thing that clears the bar the name sets: append a
    line, read the file back. A production store needs concurrency, retention
    and a schema version; this needs to demonstrate that the *state* is the
    thing being persisted, and that everything not in a channel is not saved.
    """

    def __init__(self, path: str | pathlib.Path) -> None:
        self.path = pathlib.Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def put(self, checkpoint: Checkpoint) -> None:
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(checkpoint.to_json(), sort_keys=True) + "\n")

    def _all(self) -> list[Checkpoint]:
        if not self.path.exists():
            return []
        out: list[Checkpoint] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                out.append(Checkpoint.from_json(json.loads(line)))
        return out

    def list(self, thread: str) -> tuple[Checkpoint, ...]:
        return tuple(reversed([c for c in self._all() if c.thread == thread]))

    def get(self, thread: str, checkpoint_id: str | None = None) -> Checkpoint | None:
        saved = [c for c in self._all() if c.thread == thread]
        if not saved:
            return None
        if checkpoint_id is None:
            return saved[-1]
        for cp in reversed(saved):
            if cp.id == checkpoint_id:
                return cp
        return None


def history(checkpointer: Checkpointer, thread: str) -> tuple[Checkpoint, ...]:
    """Every checkpoint on a thread, newest first."""
    return checkpointer.list(thread)


def fork(
    checkpointer: Checkpointer,
    thread: str,
    checkpoint_id: str,
    values: Mapping[str, Any],
) -> Checkpoint:
    """Rewind to a checkpoint, apply ``values``, and make that the thread's head.

    Read the last clause again, because it is the part the demos skip. This does
    **not** create a branch beside the existing one: it appends a new checkpoint
    whose parent is the old one, and from now on the thread's head is the fork.
    The original leaf is still in the history and still reachable **by id**, but
    every call that asks the thread for "the current state" gets the fork.

    If you want both branches live, use two threads. LangGraph's
    ``update_state`` behaves the same way and says so quietly; this says so
    loudly, because "time travel" reads like a copy and is a move.
    """
    base = checkpointer.get(thread, checkpoint_id)
    if base is None:
        raise GraphError(f"no checkpoint {checkpoint_id!r} on thread {thread!r}")
    merged = dict(base.values)
    merged.update(values)
    forked = Checkpoint(
        id=uuid.uuid4().hex,
        thread=thread,
        step=base.step,
        values=merged,
        next=base.next,
        parent=base.id,
    )
    checkpointer.put(forked)
    return forked


# --------------------------------------------------------------------------
# The graph
# --------------------------------------------------------------------------


class StateGraph:
    """Build a topology over a schema, then :meth:`compile` it.

    The method names are LangGraph's on purpose. A learner who has read this
    module should be able to read that library's graphs, and vice versa; what
    differs is that :meth:`compile` here produces something whose every
    superstep you can inspect.
    """

    def __init__(self, schema: Schema | type) -> None:
        self.schema = schema if isinstance(schema, Schema) else schema_of(schema)
        self._nodes: dict[str, Node] = {}
        self._entry: list[str] = []
        self._entry_branch: Callable[[Mapping[str, Any]], Any] | None = None

    def add_node(self, name: str, fn: NodeFn) -> StateGraph:
        if name in (START, END):
            raise GraphError(f"{name!r} is reserved")
        if name in self._nodes:
            raise GraphError(f"node {name!r} is already defined")
        self._nodes[name] = Node(name, fn)
        return self

    def add_edge(self, start: str, end: str) -> StateGraph:
        if start == START:
            self._entry.append(end)
            return self
        node = self._nodes.get(start)
        if node is None:
            raise GraphError(f"no node {start!r}")
        self._nodes[start] = replace(node, edges=(*node.edges, end))
        return self

    def add_conditional_edges(
        self,
        start: str,
        branch: Callable[[Mapping[str, Any]], Any],
        ends: Sequence[str] | None = None,
    ) -> StateGraph:
        if start == START:
            self._entry_branch = branch
            return self
        node = self._nodes.get(start)
        if node is None:
            raise GraphError(f"no node {start!r}")
        self._nodes[start] = replace(node, branch=branch, ends=tuple(ends or ()))
        return self

    def compile(self, checkpointer: Checkpointer | None = None) -> Pregel:
        if not self._entry and self._entry_branch is None:
            raise GraphError("no entry point: add an edge from START")
        for node in self._nodes.values():
            for target in (*node.edges, *node.ends):
                if target != END and target not in self._nodes:
                    raise GraphError(f"node {node.name!r} points at unknown node {target!r}")
        return Pregel(
            schema=self.schema,
            nodes=dict(self._nodes),
            entry=tuple(self._entry),
            entry_branch=self._entry_branch,
            checkpointer=checkpointer,
        )


def _as_targets(value: Any) -> tuple[str | Send, ...]:
    """Normalise whatever a branch returned into a tuple of targets."""
    if value is None:
        return ()
    if isinstance(value, str | Send):
        return (value,)
    if isinstance(value, Sequence):
        out: list[str | Send] = []
        for item in value:
            if not isinstance(item, str | Send):
                raise GraphError(f"a branch may return node names or Sends, not {item!r}")
            out.append(item)
        return tuple(out)
    raise GraphError(f"a branch may return node names or Sends, not {value!r}")


@dataclass
class Pregel:
    """A compiled graph. Run it with :meth:`invoke`; read the :class:`Trace`.

    The execution model is one loop, and it is short enough to read:

    1. Collect the tasks for this superstep, **sorted by node name** for edge
       targets and in list order for :class:`Send` fan-out.
    2. Run every task against the state as it was at the start of the superstep.
    3. Collect their writes; reduce them per channel; apply them all at once.
    4. Work out the next superstep's tasks from the edges and branches.

    Step 1's sort is worth a second look. Parallel node writes are combined in
    **node-name order**, not the order you declared them -- so renaming a node
    reorders the contents of a reduced list. That is measured, not assumed; see
    the note on :func:`order_sensitive`.
    """

    schema: Schema
    nodes: Mapping[str, Node]
    entry: tuple[str, ...] = ()
    entry_branch: Callable[[Mapping[str, Any]], Any] | None = None
    checkpointer: Checkpointer | None = None

    # -- helpers ---------------------------------------------------------

    def _entry_targets(self, state: Mapping[str, Any]) -> tuple[str | Send, ...]:
        targets: list[str | Send] = list(self.entry)
        if self.entry_branch is not None:
            targets.extend(_as_targets(self.entry_branch(state)))
        return tuple(targets)

    def _next_targets(self, node: Node, state: Mapping[str, Any]) -> tuple[str | Send, ...]:
        targets: list[str | Send] = [e for e in node.edges]
        if node.branch is not None:
            targets.extend(_as_targets(node.branch(state)))
        return tuple(targets)

    @staticmethod
    def _order(targets: Iterable[str | Send]) -> tuple[str | Send, ...]:
        """Named nodes sort by name; Sends keep the order they were produced in.

        Both halves are measured against LangGraph 1.2 in
        ``parts/part-16-langgraph/data/make_fixtures.py``, and the named half is
        the surprising one.
        """
        named = sorted({t for t in targets if isinstance(t, str)})
        sends = [t for t in targets if isinstance(t, Send)]
        return (*named, *sends)

    # -- the loop --------------------------------------------------------

    def invoke(
        self,
        state: Mapping[str, Any] | Command | None = None,
        *,
        limits: GraphLimits | None = None,
        thread: str = "default",
        resume_from: str | None = None,
    ) -> Trace:
        """Run to ``END``, to an :func:`interrupt`, or to a bound. Always return a record."""
        limits = limits or GraphLimits()
        resume_values: list[Any] = []
        if isinstance(state, Command):
            if state.resume is not None:
                resume_values = [state.resume]
            values, pending, resumed_at = self._restore(thread, resume_from)
            if state.update:
                values.update(state.update)
        elif state is None:
            values, pending, resumed_at = self._restore(thread, resume_from)
        else:
            values = self.schema.initial(state)
            pending, resumed_at = None, 0

        targets = pending if pending is not None else self._order(self._entry_targets(values))

        supersteps: list[Superstep] = []
        runs: dict[str, int] = {}
        total_tasks = 0
        total_writes = 0
        stop: StopReason = "end"
        detail = ""
        pause: Any = None
        parent = None if pending is not None else self._checkpoint(thread, 0, values, targets, None)

        targets = tuple(t for t in targets if t != END)
        index = 0
        while targets:
            if index >= limits.max_supersteps:
                stop, detail = (
                    "supersteps",
                    (
                        f"reached max_supersteps={limits.max_supersteps} with "
                        f"{len(targets)} task(s) still pending"
                    ),
                )
                break
            if (
                limits.max_tasks_per_superstep is not None
                and len(targets) > limits.max_tasks_per_superstep
            ):
                stop, detail = (
                    "tasks",
                    (
                        f"superstep {index} wanted {len(targets)} tasks, over "
                        f"max_tasks_per_superstep={limits.max_tasks_per_superstep}"
                    ),
                )
                break
            if limits.max_tasks is not None and total_tasks + len(targets) > limits.max_tasks:
                stop, detail = (
                    "tasks",
                    (
                        f"superstep {index} would take the run to "
                        f"{total_tasks + len(targets)} tasks, over "
                        f"max_tasks={limits.max_tasks}"
                    ),
                )
                break

            before = dict(values)
            tasks: list[Task] = []
            writes: list[Write] = []
            following: list[str | Send] = []
            paused = False

            for target in targets:
                name = target.node if isinstance(target, Send) else target
                if name == END:
                    continue
                node = self.nodes.get(name)
                if node is None:
                    raise GraphError(f"no node {name!r}")
                arg = dict(target.arg) if isinstance(target, Send) else None
                view: Mapping[str, Any] = {**before, **arg} if arg is not None else before
                task_id = f"{name}:{index}:{len(tasks)}"
                runs[name] = runs.get(name, 0) + 1

                slot = _ResumeSlot(list(resume_values))
                token = _RESUME.set(slot)
                try:
                    result = node.fn(view)
                except _Interrupted as exc:
                    tasks.append(Task(name, task_id, arg, interrupted=True))
                    paused, pause = True, exc.value
                    continue
                finally:
                    _RESUME.reset(token)
                if slot.used:
                    resume_values = resume_values[slot.used :]

                tasks.append(Task(name, task_id, arg))
                update, goto = self._unpack(result)
                for channel, value in update.items():
                    if channel not in self.schema:
                        raise GraphError(f"node {name!r} wrote {channel!r}, which is not a channel")
                    writes.append(Write(index, name, channel, value))
                if goto is None:
                    following.extend(self._next_targets(node, {**before, **update}))
                else:
                    following.extend(goto)

            total_tasks += len(tasks)
            total_writes += len(writes)
            if limits.max_writes is not None and total_writes > limits.max_writes:
                stop, detail = (
                    "writes",
                    (
                        f"superstep {index} took the run to {total_writes} writes, "
                        f"over max_writes={limits.max_writes}"
                    ),
                )
                supersteps.append(
                    Superstep(index, tuple(tasks), tuple(writes), before, dict(values))
                )
                break

            values = self._apply(values, writes, index)
            supersteps.append(Superstep(index, tuple(tasks), tuple(writes), before, dict(values)))

            if paused:
                stop, detail = "interrupt", "a node called interrupt()"
                parent = self._checkpoint(
                    thread, resumed_at + index + 1, values, targets, parent, pause
                )
                break

            targets = tuple(t for t in self._order(following) if t != END)
            index += 1
            parent = self._checkpoint(thread, resumed_at + index, values, targets, parent)

        return Trace(
            supersteps=tuple(supersteps),
            values=dict(values),
            stop=stop,
            detail=detail,
            interrupt=pause,
            runs=dict(runs),
            schema=self.schema,
        )

    # -- pieces of the loop ----------------------------------------------

    @staticmethod
    def _unpack(result: NodeResult) -> tuple[Mapping[str, Any], tuple[str | Send, ...] | None]:
        if result is None:
            return {}, None
        if isinstance(result, Command):
            goto = None if result.goto is None else _as_targets(result.goto)
            return (result.update or {}), goto
        if isinstance(result, Mapping):
            return result, None
        return {}, _as_targets(result)

    def _apply(
        self, values: Mapping[str, Any], writes: Sequence[Write], index: int
    ) -> dict[str, Any]:
        """Reduce a superstep's writes per channel and apply them all at once."""
        grouped: dict[str, list[Write]] = {}
        for w in writes:
            grouped.setdefault(w.channel, []).append(w)
        out = dict(values)
        for channel, group in grouped.items():
            spec = self.schema.channels[channel]
            if not spec.reduced and len(group) > 1:
                who = ", ".join(sorted(w.task for w in group))
                raise InvalidUpdate(
                    f"At key {channel!r}: can receive only one value per step, but "
                    f"superstep {index} produced {len(group)} ({who}). "
                    f"Give {channel!r} a reducer."
                )
            out[channel] = spec.combine(out[channel], [w.value for w in group])
        return out

    def _restore(
        self, thread: str, checkpoint_id: str | None
    ) -> tuple[dict[str, Any], tuple[str | Send, ...] | None, int]:
        if self.checkpointer is None:
            raise GraphError("resuming needs a checkpointer")
        cp = self.checkpointer.get(thread, checkpoint_id)
        if cp is None:
            raise GraphError(f"nothing checkpointed on thread {thread!r}")
        return dict(cp.values), tuple(cp.next), cp.step

    def _checkpoint(
        self,
        thread: str,
        step: int,
        values: Mapping[str, Any],
        targets: Sequence[str | Send],
        parent: str | None,
        pause: Any = None,
    ) -> str | None:
        if self.checkpointer is None:
            return None
        cp = Checkpoint(
            id=uuid.uuid4().hex,
            thread=thread,
            step=step,
            values=dict(values),
            next=tuple(t.node if isinstance(t, Send) else t for t in targets),
            parent=parent,
            interrupt=pause,
        )
        self.checkpointer.put(cp)
        return cp.id


# --------------------------------------------------------------------------
# The instruments
# --------------------------------------------------------------------------


def lost_writes(trace: Trace) -> tuple[LostWrite, ...]:
    """Every write this run computed and then discarded.

    A ``last_value`` channel written in superstep 2 and again in superstep 5 has
    lost the first value. Nothing raised, nothing warned, and the run's own
    record shows only the survivor -- so the only way to see the loss is to keep
    the writes, which is why :class:`Trace` does.

    Writes within a single superstep are not counted here: two of those on an
    unreduced channel are an :class:`InvalidUpdate` and the run never finished.
    That asymmetry is the finding. The loud failure needs the two writers to
    collide in one round; the silent one only needs them on the same path.
    """
    if trace.schema is None:
        raise GraphError("this trace carries no schema, so it cannot say what was reduced")
    out: list[LostWrite] = []
    last: dict[str, Write] = {}
    for step in trace.supersteps:
        for w in step.writes:
            channel = trace.schema.channels.get(w.channel)
            if channel is None or channel.reduced:
                continue
            previous = last.get(w.channel)
            if previous is not None:
                out.append(
                    LostWrite(
                        channel=w.channel,
                        superstep=previous.superstep,
                        lost_from=previous.task,
                        lost_value=previous.value,
                        kept_superstep=w.superstep,
                        kept_from=w.task,
                        kept_value=w.value,
                    )
                )
            last[w.channel] = w
    return tuple(out)


def shape(trace: Trace) -> tuple[int, ...]:
    """Tasks per superstep. The width a superstep counter cannot see.

        >>> shape(trace)                                   # doctest: +SKIP
        (1, 500, 1)

    Three supersteps, five hundred and two node executions. A
    ``recursion_limit`` of three admits that run; :attr:`GraphLimits.max_tasks`
    is the bound that does not.
    """
    return tuple(s.width for s in trace.supersteps)


def replays(*traces: Trace) -> Mapping[str, int]:
    """How many times each node body ran *beyond* the first time.

    Takes every trace on the thread, because that is the scope the question has:
    a node interrupted in one ``invoke`` and resumed in the next ran twice, and
    neither trace on its own can say so. Passing one trace measures re-entry
    inside a single run -- a cycle -- which is a different and also useful
    number.

    Zero for a graph that ran straight through. One for every node interrupted
    and resumed once, because :func:`interrupt` re-runs the body from the top.

    The channel writes are safe: the interrupted task's writes were discarded
    and re-made, so a non-idempotent reducer does not double-count. What is not
    safe is the statement above the interrupt that talked to something outside
    the graph -- it has no such protection, and this counter is how you find it.

        >>> replays(first, resumed)                        # doctest: +SKIP
        {'review': 1}
    """
    seen: dict[str, int] = {}
    for trace in traces:
        for step in trace.supersteps:
            for task in step.tasks:
                seen[task.node] = seen.get(task.node, 0) + 1
    return {node: n - 1 for node, n in sorted(seen.items()) if n > 1}


def order_sensitive(reducer: Reducer, writes: Sequence[Any], initial: Any = None) -> bool:
    """Does this reducer's answer depend on the order the writes arrived in?

    The property check, in the family of
    :func:`fsllm.metrics.rewards_truncation` and
    :func:`fsllm.graph.internally_split`: take the thing the code relies on,
    state it as a question about a function, and answer it by trying.

    It matters because the arrival order is decided somewhere you would never
    look for it. Parallel node writes are combined in **node-name order** --
    measured, in ``data/make_fixtures.py``, against LangGraph 1.2 -- so a graph
    whose nodes are ``analyse`` and ``browse`` reduces to ``[analyse, browse]``,
    and renaming ``analyse`` to ``zoom`` silently gives you ``[browse, zoom]``.
    A test written against the first order passes until a refactor, and then
    reports a bug in the wrong place.

    :func:`add` on a list is order-sensitive. :func:`add_unique` on distinct
    values, and :func:`keep_max`, are not.
    """
    if len(writes) < 2:
        return False
    results: list[Any] = []
    for order in itertools.permutations(range(len(writes))):
        value = initial
        for i in order:
            value = reducer(value, writes[i])
        results.append(value)
    first = results[0]
    return any(r != first for r in results[1:])


@dataclass(frozen=True, slots=True)
class Field:
    """One field of Part 13's record, and where a graph trace could get it."""

    name: str
    source: Literal["graph", "channel", "none"]
    note: str


@dataclass(frozen=True, slots=True)
class Accounting:
    """Which of an :class:`fsllm.agent.AgentRun`'s numbers survive the move."""

    fields: tuple[Field, ...]

    def missing(self) -> tuple[str, ...]:
        return tuple(f.name for f in self.fields if f.source == "none")

    def table(self) -> str:
        width = max(len(f.name) for f in self.fields)
        rows = [f"{f.name:<{width}}  {f.source:<8}  {f.note}" for f in self.fields]
        return "\n".join(rows)


# What Parts 13 to 15 built on, and what it would take to keep it.
_RECORD: tuple[tuple[str, str], ...] = (
    ("steps", "a superstep is a round of the graph, not a model call"),
    ("stop", "the trace records why the run ended"),
    ("tool_calls", "a graph cannot tell a tool node from any other node"),
    ("tool_errors", "ToolResult.ok has no equivalent; a failed tool is a value"),
    ("usage", "no runtime counts a token; the prompt is still quadratic"),
    ("cost_usd", "follows usage"),
    ("attempts", "the retry ladder is inside a node and invisible outside it"),
    ("repeats", "needs the call signatures fsllm.stuck.signature builds"),
    ("interventions", "a supervisor has nowhere to attach between supersteps"),
)


def accounting(trace: Trace) -> Accounting:
    """Which of Part 13's record fields a graph run can still produce.

    Computed from the trace rather than asserted from a table, which matters:
    a field reads ``none`` because nothing in this run carries it, and it reads
    ``channel`` as soon as somebody makes it a channel. That is the whole
    remedy, and stating it as a measurement rather than a warning means the
    learner can watch it change.

        >>> accounting(trace).missing()                    # doctest: +SKIP
        ('tool_calls', 'tool_errors', 'usage', 'cost_usd', 'attempts', ...)

    Add ``usage: Annotated[dict, merge]`` to the schema, have the node that
    calls the model write to it, and ``usage`` moves to ``channel``. Nothing
    else does, because nothing else was written down.
    """
    channels = set(trace.schema.channels) if trace.schema is not None else set()
    fields: list[Field] = []
    for name, note in _RECORD:
        if name in ("steps", "stop"):
            fields.append(Field(name, "graph", note))
        elif name in channels:
            fields.append(Field(name, "channel", "written by a node into a channel"))
        else:
            fields.append(Field(name, "none", note))
    return Accounting(tuple(fields))


# --------------------------------------------------------------------------
# Declarative specs -- one graph description, two runtimes
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class NodeSpec:
    """A node described as data: which channels it writes, and what."""

    name: str
    writes: Mapping[str, Any] = field(default_factory=dict)
    sends: str | None = None
    send_from: str | None = None
    interrupt_with: Any = None
    goto: str | None = None


@dataclass(frozen=True, slots=True)
class GraphSpec:
    """A whole graph described as data, so both runtimes build the same one.

    The conformance check in :mod:`fsllm.lg` needs our model and the real
    library to be running *the same graph*, and the only way to be sure of that
    is to have neither of them be the source. This is the source.
    """

    name: str
    channels: Mapping[str, str]
    nodes: tuple[NodeSpec, ...]
    entry: tuple[str, ...]
    edges: tuple[tuple[str, str], ...]
    inputs: Mapping[str, Any] = field(default_factory=dict)
    resume: Any = None
    note: str = ""

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "channels": dict(self.channels),
            "nodes": [
                {
                    k: v
                    for k, v in {
                        "name": n.name,
                        "writes": dict(n.writes),
                        "sends": n.sends,
                        "send_from": n.send_from,
                        "interrupt_with": n.interrupt_with,
                        "goto": n.goto,
                    }.items()
                    if v not in (None, {})
                }
                for n in self.nodes
            ],
            "entry": list(self.entry),
            "edges": [list(e) for e in self.edges],
            "inputs": dict(self.inputs),
            "resume": self.resume,
            "note": self.note,
        }

    @classmethod
    def from_json(cls, raw: Mapping[str, Any]) -> GraphSpec:
        return cls(
            name=str(raw["name"]),
            channels=dict(raw["channels"]),
            nodes=tuple(
                NodeSpec(
                    name=str(n["name"]),
                    writes=dict(n.get("writes", {})),
                    sends=n.get("sends"),
                    send_from=n.get("send_from"),
                    interrupt_with=n.get("interrupt_with"),
                    goto=n.get("goto"),
                )
                for n in raw["nodes"]
            ),
            entry=tuple(raw["entry"]),
            edges=tuple((str(a), str(b)) for a, b in raw["edges"]),
            inputs=dict(raw.get("inputs", {})),
            resume=raw.get("resume"),
            note=str(raw.get("note", "")),
        )


_REDUCERS: Mapping[str, Reducer] = {
    "last_value": last_value,
    "add": add,
    "add_unique": add_unique,
    "union": union,
    "max": keep_max,
}

_BASES: Mapping[str, Callable[[], Any]] = {
    "last_value": list,
    "add": list,
    "add_unique": list,
    "union": list,
    "max": int,
}


def as_spec(spec: GraphSpec, *, checkpointer: Checkpointer | None = None) -> Pregel:
    """Build one of our graphs from a :class:`GraphSpec`."""
    schema = Schema(
        {
            name: Channel(name, reducer=_REDUCERS[kind], default=_BASES[kind])
            for name, kind in spec.channels.items()
        }
    )
    builder = StateGraph(schema)
    for node in spec.nodes:
        builder.add_node(node.name, _spec_node(node))
    for target in spec.entry:
        builder.add_edge(START, target)
    for start, end in spec.edges:
        builder.add_edge(start, end)
    for node in spec.nodes:
        if node.sends is not None:
            builder.add_conditional_edges(node.name, _spec_fan(node), [node.sends])
    return builder.compile(checkpointer=checkpointer)


def _spec_node(node: NodeSpec) -> NodeFn:
    def run(state: Mapping[str, Any]) -> NodeResult:
        if node.interrupt_with is not None:
            interrupt(node.interrupt_with)
        writes = dict(node.writes)
        if node.send_from is not None:
            writes = {k: [state.get(node.send_from)] for k in writes}
        if node.goto is not None:
            return Command(update=writes, goto=node.goto)
        return writes

    return run


def _spec_fan(node: NodeSpec) -> Callable[[Mapping[str, Any]], Any]:
    target = node.sends or ""

    def branch(state: Mapping[str, Any]) -> Any:
        items = state.get("items") or []
        return [Send(target, {"item": i}) for i in items]

    return branch


def interface(outer: Schema, inner: Schema) -> tuple[str, ...]:
    """The channels a graph and its subgraph can actually talk over.

    Which is the intersection of the two schemas, and nothing else. A subgraph
    is not a function call: it does not take arguments and it does not return a
    value. It reads the channels it declares that the parent also has, and it
    writes the channels it declares that the parent also has.

    Everything outside the intersection is dropped **without an error** in both
    directions -- the parent's key the child never sees, and the child's key the
    parent never gets back. Measured against LangGraph 1.2 in
    ``parts/part-16-langgraph/data/make_fixtures.py``, where a subgraph asked
    about a key it did not declare answered ``"answered:?"`` and returned a
    perfectly ordinary success.
    """
    return tuple(sorted(set(outer.channels) & set(inner.channels)))


def dropped(outer: Schema, inner: Schema) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """``(never reaches the subgraph, never comes back)``. Both are silent."""
    shared = set(interface(outer, inner))
    down = tuple(sorted(set(outer.channels) - shared))
    up = tuple(sorted(set(inner.channels) - shared))
    return down, up


def load_specs(path: str | pathlib.Path) -> tuple[GraphSpec, ...]:
    """Read the committed graph specs, refusing a file with no declared source.

    Same rule as :func:`fsllm.rewrite.load_rewrites` and
    :func:`fsllm.judge.load_judgments`: a fixture that does not say where it
    came from is a fixture nobody can check.
    """
    raw = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if "source" not in raw:
        raise GraphError(f"{path} declares no 'source'; refusing to load it")
    return tuple(GraphSpec.from_json(s) for s in raw["specs"])


def iter_writes(trace: Trace) -> Iterator[Write]:
    """Every write in the run, in the order it was made."""
    yield from trace.writes
