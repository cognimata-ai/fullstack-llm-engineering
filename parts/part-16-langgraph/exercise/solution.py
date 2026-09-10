"""Reference answer for Exercise 16 -- break the graph, then make it durable.

Eleven functions. Not one of them needs a model, a network, a clock or a
framework, and that is the finding rather than a limitation of the exercise: a
graph runtime's job is to decide what your state ends up being given a schema, a
topology and a set of writes, and that is arithmetic. It can be checked, and
because it can be checked it can be got wrong on purpose and caught.

    make grade PART=part-16-langgraph

Read `fixtures.py` for the records these take and return. The recordings under
`../data/` are what real LangGraph 1.2.11 did with the same graphs.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from typing import Any

from fixtures import (
    FROM_GRAPH,
    RECORD,
    Bound,
    Loss,
    Observation,
    Reducer,
    Run,
    Schema,
)

# --- group one: the schema is the defect -----------------------------------------


def unreduced(schema: Schema) -> tuple[str, ...]:
    """The channels that keep only the last write, sorted.

    A channel whose ``reducer`` is ``None`` is on *last value wins*. That is the
    default for every key you did not annotate, and it is the one that throws
    work away.

    This is a property of the **schema** alone. Whether it ever bites is decided
    by the topology, which is a much later decision usually made by someone
    else -- so the schema is the honest place to look.

    Args:
        schema: The graph's channels.

    Returns:
        The unreduced channel names, sorted.
    """
    return tuple(sorted(name for name, chan in schema.channels.items() if chan.reducer is None))


def collides(run: Run) -> tuple[str, ...]:
    """Channels that a single superstep wrote more than once, unreduced. Sorted.

    The loud half of the defect. Two tasks in one round writing one
    ``last_value`` channel is the case a runtime can see, because it is holding
    both writes at once when it goes to apply them -- LangGraph raises
    ``InvalidUpdateError`` here.

    A channel *with* a reducer is never a collision, however many writes it
    takes. That is what the reducer is for.

    Args:
        run: The record of a run.

    Returns:
        The colliding channel names, sorted, with no duplicates.
    """
    hit: set[str] = set()
    for rnd in run.rounds:
        seen: dict[str, int] = {}
        for write in rnd.writes:
            seen[write.channel] = seen.get(write.channel, 0) + 1
        for channel, count in seen.items():
            chan = run.schema.channels.get(channel)
            if count > 1 and chan is not None and chan.reducer is None:
                hit.add(channel)
    return tuple(sorted(hit))


def discarded(run: Run) -> tuple[Loss, ...]:
    """Every write this run computed and then threw away, oldest first.

    The **silent** half, and the number no graph runtime reports -- because from
    the runtime's point of view nothing went wrong. An unreduced channel written
    in superstep 2 and again in superstep 5 has lost the first value, and the
    only record of the loss is the writes themselves.

    Two rules:

    * Only unreduced channels can lose a write. A reduced one combined them.
    * Writes **inside one superstep** are not counted here. Two of those on an
      unreduced channel are a collision and the run did not finish -- see
      :func:`collides`. Counting them twice would report one defect as two.

    An interrupted task's writes never landed, so they cannot have been lost;
    treat a :class:`~fixtures.Round` as contributing only the writes it holds.

    Args:
        run: The record of a run.

    Returns:
        One :class:`~fixtures.Loss` per discarded write, in superstep order.
    """
    out: list[Loss] = []
    last: dict[str, tuple[int, str]] = {}
    for rnd in run.rounds:
        # One entry per channel per superstep: a second write inside the same
        # round is a collision, not a loss, and belongs to collides().
        first_here: dict[str, tuple[int, str]] = {}
        for write in rnd.writes:
            chan = run.schema.channels.get(write.channel)
            if chan is None or chan.reducer is not None:
                continue
            first_here.setdefault(write.channel, (write.superstep, write.node))
        for channel, (step, node) in sorted(first_here.items()):
            previous = last.get(channel)
            if previous is not None:
                out.append(
                    Loss(
                        channel=channel,
                        superstep=previous[0],
                        lost_from=previous[1],
                        kept_superstep=step,
                        kept_from=node,
                    )
                )
            last[channel] = (step, node)
    return tuple(out)


# --- group two: reducers, and the order they combine in --------------------------


def combine_order(nodes: Sequence[str]) -> tuple[str, ...]:
    """The order a superstep's writes are combined in, given the nodes that ran.

    Measured against LangGraph 1.2.11: **node-name order**, not the order you
    declared the nodes in and not the order they executed in. Declaring
    ``browse`` before ``search`` and renaming ``browse`` to ``zoom`` reverses the
    contents of a reduced list, in a file nobody touched.

    Args:
        nodes: The node names that ran in one superstep. May repeat, when a
            fan-out ran the same node several times.

    Returns:
        Those same names in the order their writes are combined.
    """
    return tuple(sorted(nodes))


def depends_on_order(reducer: Reducer, writes: Sequence[Any], initial: Any = None) -> bool:
    """Does this reducer's answer change if the same writes arrive in another order?

    The property check. Try every permutation, fold each one, and say whether
    they all agree. Fewer than two writes is trivially stable.

    It matters because the arrival order is decided by :func:`combine_order` --
    that is, by your identifiers. A reducer that does not care is a reducer a
    rename cannot break.

    Beware the near-miss: a reducer that *deduplicates* is usually still
    order-sensitive, because it keeps first arrival. Dedup and commutativity are
    different properties.

    Args:
        reducer: ``(current, incoming) -> new``.
        writes: The values written, in one arbitrary order.
        initial: The channel's value before any of them.

    Returns:
        True when at least one permutation gives a different result.
    """
    if len(writes) < 2:
        return False
    results: list[Any] = []
    for order in itertools.permutations(range(len(writes))):
        value = initial
        for index in order:
            value = reducer(value, writes[index])
        results.append(value)
    return any(result != results[0] for result in results[1:])


# --- group three: depth is not width ---------------------------------------------


def shape(run: Run) -> tuple[int, ...]:
    """Tasks per superstep.

    ``(1, 200)`` is one dispatcher and a two-hundred-way fan-out: two rounds,
    two hundred and one node bodies. A superstep counter sees the 2.

    Interrupted tasks ran -- their bodies executed -- so count them.

    Args:
        run: The record of a run.

    Returns:
        One count per superstep, in order.
    """
    return tuple(len(rnd.nodes) for rnd in run.rounds)


def admits(bound: Bound, run: Run) -> bool:
    """Would this bound have let this run finish?

    ``max_supersteps`` bounds the depth and ``max_tasks`` the total width. A
    ``None`` field is not a bound.

    The reason both exist is the whole of section four: LangGraph's
    ``recursion_limit`` counts supersteps, defaults to 10007, and has no
    companion that counts tasks -- so the shipped default admits ten thousand
    rounds of an unbounded number of model calls each.

    Args:
        bound: The caps to apply.
        run: The record of a run.

    Returns:
        True when the run is within every cap that is set.
    """
    deep = bound.max_supersteps is not None and len(run.rounds) > bound.max_supersteps
    wide = bound.max_tasks is not None and sum(shape(run)) > bound.max_tasks
    return not (deep or wide)


# --- group four: durability ------------------------------------------------------


def bodies_run(*runs: Run) -> Mapping[str, int]:
    """How many times each node body executed, across every run on the thread.

    A thread is the unit, not an invocation. A node interrupted in one call and
    resumed in the next ran twice, and neither run alone can say so.

    An interrupted task's body **did** run -- it got as far as the interrupt --
    so it counts.

    Args:
        runs: Every run on one thread, in order.

    Returns:
        ``{node: executions}`` for every node that ran, sorted by name.
    """
    counted: dict[str, int] = {}
    for run in runs:
        for rnd in run.rounds:
            for node in rnd.nodes:
                counted[node] = counted.get(node, 0) + 1
    return dict(sorted(counted.items()))


def replayed(*runs: Run) -> Mapping[str, int]:
    """How many times each node body ran *beyond* the first, for nodes that repeated.

    Zero-valued entries are left out: a node that ran once has nothing to say.

    This is the number that matters for durability. ``interrupt()`` re-runs its
    node from the top, so everything above the call happens ``1 + resumes``
    times. The channel writes are safe -- an interrupted task's writes are
    discarded and re-made -- and anything the body did to the outside world is
    not.

    Args:
        runs: Every run on one thread, in order.

    Returns:
        ``{node: extra executions}``, sorted by name, omitting zeroes.
    """
    return {node: n - 1 for node, n in bodies_run(*runs).items() if n > 1}


# --- group five: what the move costs you ------------------------------------------


def unaccounted(run: Run) -> tuple[str, ...]:
    """Which of Part 13's record fields this graph run cannot produce, in ``RECORD`` order.

    A checkpoint holds channels. So a field is available when it is one of the
    two a graph structurally knows (``FROM_GRAPH``), or when somebody made it a
    channel -- and unavailable otherwise.

    Compute it from the run rather than returning a fixed list, because the
    remedy is exactly that a field moves out of this answer once it becomes a
    channel. A learner should be able to add ``usage`` to the schema and watch
    it go.

    Args:
        run: The record of a run.

    Returns:
        The missing field names, in the order they appear in ``RECORD``.
    """
    channels = set(run.schema.channels)
    return tuple(name for name in RECORD if name not in FROM_GRAPH and name not in channels)


def conforms(run: Run, observation: Observation) -> tuple[str, ...]:
    """Where this run and the recording of real LangGraph disagree. Empty means they agree.

    Compare three things, and report a short reason for each mismatch:

    * ``"values"`` -- for every key the recording carries, our run's value
      matches. Skip this entirely when the recording carries an ``error``: a run
      that raised has no final state to compare.
    * ``"tasks"`` -- the multiset of node bodies that ran. **Sorted**, because
      the execution order is not stable: the recordings were taken with a
      checkpointer, and durability destabilises the order a superstep's tasks
      run in. Interrupted attempts are not in the recording, because a task that
      interrupted emits no update, so exclude them here too.
    * ``"supersteps"`` -- how many rounds *completed*. A round in which a task
      interrupted did not complete; it will be attempted again.

    Args:
        run: Our run.
        observation: What the library did with the same graph.

    Returns:
        One string per disagreement, in the order above. Empty when they agree.
    """
    notes: list[str] = []
    if observation.error is None and observation.values is not None:
        for key, want in observation.values.items():
            got = run.values.get(key)
            if got != want:
                notes.append(f"values: {key}: ours={got!r} theirs={want!r}")
    ours = tuple(
        sorted(node for rnd in run.rounds for node in rnd.nodes if node not in rnd.interrupted)
    )
    if ours != observation.tasks:
        notes.append(f"tasks: ours={ours} theirs={observation.tasks}")
    rounds = sum(1 for rnd in run.rounds if not rnd.interrupted)
    if rounds != observation.supersteps:
        notes.append(f"supersteps: ours={rounds} theirs={observation.supersteps}")
    return tuple(notes)
