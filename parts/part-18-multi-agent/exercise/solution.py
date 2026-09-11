"""Exercise 18 -- the reference answer.

Generated from `starter.py` by substituting bodies, so the signatures and the
docstrings cannot drift from the brief the learner reads.

Original brief:

Exercise 18 -- prove the supervisor earns its keep.

Fifteen functions. Not one of them needs a model, a key or a network, and that
is the point rather than a limitation: what a delegation boundary loses is
settled before the first token, and what a topology costs is settled before the
first task. Both are arithmetic, and arithmetic can be checked.

    make grade PART=part-18-multi-agent

Read `fixtures.py` for the records these take and return, and for `render`,
`parse` and `cross`, which are given to you -- the exercise is what the boundary
costs, not how to write a parser.

The last function is the one the rest are for. Given a solo agent and three
team shapes that all answered the same tasks, say whether the org chart bought
anything -- and be able to point at the column that says why the question is
harder than it looks.
"""

from __future__ import annotations

from collections.abc import Sequence

from fixtures import (
    DIALECTS,
    PACKET_FIELDS,
    RECORD_FIELDS,
    RESOURCES,
    Arm,
    Crossing,
    Loss,
    MemberRecord,
    Packet,
    Spec,
    Tax,
    cross,
    tokens,
)

# --- group one: what the boundary loses ---------------------------------------


def structural_loss(dialect: str) -> tuple[str, ...]:
    """Which packet fields ``dialect`` has **no slot for**, in field order.

    The distinction that decides whether a loss is worth arguing about, and it
    needs no packet at all -- it is a property of the format.

    A *structural* loss is a field the dialect cannot carry. Writing the
    delegation more carefully does not help; the slot does not exist. A
    *collisional* loss is a field the dialect does carry, lost because the
    content ran into the framing.

    Read `render` in `fixtures.py` and see what each dialect actually writes
    down. A dialect returning ``()`` here can still lose things; it means every
    loss it has is the second kind.

    Args:
        dialect: One of :data:`DIALECTS`.

    Returns:
        The field names with no slot, in :data:`PACKET_FIELDS` order.

    Raises:
        ValueError: The dialect is not one of :data:`DIALECTS`.
    """
    if dialect == "prose":
        return tuple(name for name in PACKET_FIELDS if name not in ("role", "objective"))
    if dialect in ("labelled", "json"):
        return ()
    raise ValueError(f"unknown dialect {dialect!r}; expected one of {list(DIALECTS)}")


def crossing_losses(sent: Packet, received: Packet) -> tuple[Loss, ...]:
    """Everything the supervisor knew that the worker did not receive.

    Six kinds, in :data:`PACKET_FIELDS` order so two runs of the same comparison
    produce the same list:

    * ``field_missing`` -- a populated field is empty on the far side.
    * ``field_changed`` -- it arrived, altered. Worse than missing, because the
      worker will act on the altered version.
    * ``list_flattened`` -- a list of *n* items arrived as fewer than *n*.
    * ``bound_dropped`` -- one of :data:`RESOURCES` did not cross, so the worker
      is unbounded and the parent believes otherwise.
    * ``schema_dropped`` -- ``returns`` did not cross, or lost names, so whatever
      comes back is prose.
    * ``depth_dropped`` -- ``depth`` did not cross, so the worker may spawn
      without limit.

    **A field the packet left empty is never a loss.** The denominator is
    :attr:`Packet.populated`, not what the type has room for -- otherwise an
    under-specified delegation scores as a lossless one, which is exactly
    backwards.

    Report at most one loss per field: a list that arrived with fewer items is
    ``list_flattened``, not also ``field_changed``.

    Args:
        sent: What the supervisor meant.
        received: What the worker read.

    Returns:
        The losses, in field order.
    """
    out: list[Loss] = []
    populated = set(sent.populated)
    for name in PACKET_FIELDS:
        if name not in populated:
            continue
        before, after = getattr(sent, name), getattr(received, name)
        if name in ("role", "objective"):
            if not after:
                out.append(Loss("field_missing", name))
            elif before != after:
                out.append(Loss("field_changed", name))
        elif name in ("context", "tools", "constraints"):
            if not after:
                out.append(Loss("field_missing", name))
            elif len(after) < len(before):
                out.append(Loss("list_flattened", name))
            elif tuple(after) != tuple(before):
                out.append(Loss("field_changed", name))
        elif name in RESOURCES:
            if not after:
                out.append(Loss("bound_dropped", name))
        elif name == "returns":
            if not after or any(item not in set(after) for item in before):
                out.append(Loss("schema_dropped", name))
        elif not after:
            out.append(Loss("depth_dropped", name))
    return tuple(out)


def survived(sent: Packet, received: Packet) -> bool:
    """Did the same delegation come out the other side?"""
    return not crossing_losses(sent, received)


def crossing_rate(rows: Sequence[tuple[str, Packet, str]], dialect: str) -> tuple[int, int]:
    """How many of ``rows`` survive ``dialect``, as ``(kept, total)``.

    Returned as a pair rather than a rate on purpose. The caller has two layers
    and must report them separately: a derived layer drawn from the happy path
    and an authored layer of awkward-but-real packets average each other away,
    and the blend is the number that hides the finding. Part 13 settled this on
    its grammar cases and Part 11 on its judgment layers.

    Args:
        rows: ``(id, packet, collision)`` triples from one layer.
        dialect: Which dialect to cross them through.

    Returns:
        ``(kept, total)``.
    """
    kept = sum(1 for _id, packet, _collision in rows if survived(packet, cross(packet, dialect)))
    return kept, len(rows)


def tighter(packet: Packet, parent_tools: Sequence[str]) -> bool:
    """Is the worker's allowlist actually narrower than the supervisor's?

    The question worth asking before any of the rest: a specialist handed every
    tool the parent has is not a specialist, and the delegation bought nothing
    but a second prefix. It is checkable at construction, which is where Part
    04's capstone already lints tools.

    A packet naming **no** tools is not tighter. It is a worker with either
    everything or nothing, and which one depends on the receiving loop.

    Args:
        packet: The delegation.
        parent_tools: What the supervisor could reach.

    Returns:
        True when the packet's tools are a strict subset of the parent's.
    """
    if not packet.tools:
        return False
    return set(packet.tools) < set(parent_tools)


# --- group two: what the shape costs, before it runs --------------------------


def calls_for(spec: Spec) -> tuple[int, int]:
    """The ``(floor, ceiling)`` model calls for ``spec``, as a closed form.

    Four shapes:

    * ``solo`` -- one loop. ``1 .. max_steps``.
    * ``pipeline`` -- every member runs, in order, no router. At least one call
      each; at most ``max_steps`` each.
    * ``delegated`` -- one supervisor call to choose, then one loop per
      delegation, plus one interpretation call per delegation when
      ``spec.interprets``. The floor is the supervisor plus one worker call.
    * ``blackboard`` -- every member runs every round. ``workers*rounds`` at
      least, ``workers*rounds*max_steps`` at most.

    Args:
        spec: The topology, as data.

    Returns:
        ``(floor, ceiling)``.

    Raises:
        ValueError: ``spec.kind`` is not one of the four.
    """
    if spec.kind == "solo":
        return 1, spec.max_steps
    if spec.kind == "pipeline":
        return spec.workers, spec.workers * spec.max_steps
    if spec.kind == "blackboard":
        runs = spec.workers * spec.rounds
        return runs, runs * spec.max_steps
    if spec.kind == "delegated":
        reads = spec.delegations if spec.interprets else 0
        return 2, 1 + spec.delegations + spec.delegations * spec.max_steps + reads
    raise ValueError(f"no cost shape is written down for {spec.kind!r}")


def prefixes_for(spec: Spec) -> int:
    """How many distinct system-plus-tools blocks ``spec`` pays for.

    The column a single-agent cost model does not have. A prefix is at the front
    of every request, and a loop re-sends its whole conversation every step, so
    this is paid on every step of every member's conversation. Part 13 priced a
    stable prefix at 0.76x of no cache and an **unstable** one at 1.24x -- more
    than not caching at all -- and a team has this many of them to keep
    byte-stable rather than one.

    ``solo`` is 1. ``pipeline`` and ``blackboard`` are one per member.
    ``delegated`` is one per member **plus the supervisor's**.
    """
    if spec.kind == "solo":
        return 1
    if spec.kind in ("pipeline", "blackboard"):
        return spec.workers
    if spec.kind == "delegated":
        return spec.workers + 1
    raise ValueError(f"no prefix count is written down for {spec.kind!r}")


def prompt_order(spec: Spec) -> str:
    """How ``spec``'s *total prompt* grows, as a string.

    The column a step cap does not bound. Return exactly one of:

    * ``"O(n^2)"`` -- solo: one loop re-sending its conversation every step.
    * ``"O(m*n^2)"`` -- pipeline: *m* of those, each with its own conversation.
    * ``"O(d^2 + d*n^2)"`` -- delegated: the supervisor's own conversation grows
      with every report it reads, on top of each worker's loop.
    * ``"O(r*p^2)"`` -- blackboard: every member's prompt holds every other
      member's postings, so doubling the team quadruples the bill while the call
      count merely doubles.
    """
    orders = {
        "solo": "O(n^2)",
        "pipeline": "O(m*n^2)",
        "delegated": "O(d^2 + d*n^2)",
        "blackboard": "O(r*p^2)",
    }
    if spec.kind not in orders:
        raise ValueError(f"no prompt order is written down for {spec.kind!r}")
    return orders[spec.kind]


def _unread(crossing: Crossing) -> bool:
    """Did this crossing's report fail to deliver the shape its packet asked for?

    The predicate :func:`context_tax` and :func:`interpretation_calls` share. A
    packet that asked for nothing is never unread -- which means False there is
    "nothing was promised", not "the contract held".
    """
    if not crossing.sent.returns:
        return False
    return any(name not in set(crossing.fields) for name in crossing.sent.returns)


def context_tax(crossings: Sequence[Crossing], prefix_tokens: Sequence[int]) -> Tax:
    """What the extra agents cost, in tokens, split by the boundary that charged it.

    Four fields, and two of them are fixable:

    * ``prefix`` -- ``sum(prefix_tokens)``. Structural: it is what having more
      than one agent means.
    * ``restated`` -- the tokens of every crossing's ``sent.context``, joined
      with newlines. Structural for what the worker genuinely needs; avoidable
      for anything sent just in case.
    * ``reports`` -- the tokens of every crossing's ``report``, which the
      supervisor has to read back into its own conversation.
    * ``interpretation`` -- the tokens of every report that needed interpreting
      (see :func:`interpretation_calls`). Fixable, and the cheapest to fix.

    Use :func:`tokens` from `fixtures.py` so both sides count the same way.

    A solo agent has no crossings and one prefix, so passing an empty
    ``crossings`` and an empty ``prefix_tokens`` must give a :class:`Tax` whose
    ``total`` is zero. That is not a special case to code around -- it is the
    comparison.
    """
    unread = [item for item in crossings if _unread(item)]
    return Tax(
        prefix=sum(prefix_tokens),
        restated=sum(tokens("\n".join(item.sent.context)) for item in crossings),
        reports=sum(tokens(item.report) for item in crossings),
        interpretation=sum(tokens(item.report) for item in unread),
    )


def interpretation_calls(crossings: Sequence[Crossing]) -> int:
    """How many crossings cost the supervisor another model call to read.

    A crossing needs interpreting when its packet asked for a shape and the
    report did not deliver every field of it: ``sent.returns`` is non-empty and
    some name in it is missing from ``crossing.fields``.

    The cost ``bryanyzhu``'s lesson names -- *"unstructured outputs force the
    parent to call the model again to interpret them -- a second hidden cost on
    every delegation"* -- and that nothing in the pool counts. It is ``+1`` call
    per delegation, so a fan of five specialists is five extra calls before the
    synthesis step.

    A packet that asked for nothing cannot be disappointed and never counts --
    which is worth stating plainly, because zero there means *nothing was
    promised*, not *the contract held*.
    """
    return sum(1 for item in crossings if _unread(item))


# --- group three: what the record can say --------------------------------------


def opaque(members: Sequence[MemberRecord]) -> tuple[str, ...]:
    """Which of :data:`RECORD_FIELDS` no member reports, in field order.

    Compute it from the records rather than asserting it from a table, so a
    field moves from opaque to answerable the moment somebody records it.
    :func:`fsllm.pregel.accounting` and :func:`fsllm.contract.accounting` take
    the same line, for the same reason.

    A field counts as reported when **any** member carries it.
    """
    recorded = {name for record in members for name in record.numbers}
    return tuple(name for name in RECORD_FIELDS if name not in recorded)


def blame(members: Sequence[MemberRecord], *, threshold: float) -> str:
    """The first member whose ``repeats`` reached ``threshold``, or ``""``.

    The question Part 17 proved no third-party agent runtime can answer, because
    ``repeats`` is absent from all seven of them. A team total says the run was
    repetitive; the *name* is the thing you can act on.

    **The first in the order given, not every one that fires.** A supervisor
    that keeps re-delegating to a stuck worker lights up both, and the earlier
    one is the one to act on -- Part 09's blame-the-earliest-stage at a new
    boundary.

    Args:
        members: In run order, supervisor first.
        threshold: Repeats at or above which a member counts as stuck.

    Returns:
        The member's name, or ``""`` if none reached it.
    """
    for record in members:
        if record.numbers.get("repeats", 0.0) >= threshold:
            return record.name
    return ""


# --- group four: whether any of it was worth it --------------------------------


def comparable(left: Arm, right: Arm) -> str:
    """Why these two arms may not be compared, or ``""`` if they may.

    Two refusals, both of which this curriculum has already paid for:

    * **Different tool sets.** Part 14 found three of four patterns scoring 0/5
      on lookup tasks for want of a tool loop and reported it as the wiring fact
      it was. Mention both tool sets and say they are *not two arms of one
      experiment*.
    * **Different bounds.** *"The same bound"* is ambiguous for a team and the
      ambiguous reading is the flattering one: ``max_steps=4`` given to a
      supervisor **and** each of three workers is four times what the solo agent
      got. Say which arm is bounded per-member and how many times the budget
      that was, using ``right.agents``.

    Check tools first: an arm that could not reach the tool is not competing at
    all, so that refusal is the stronger one.

    Returns a string rather than raising, because the answer is often *compare
    them anyway and put this in the caption*.
    """
    if set(left.tools) != set(right.tools):
        return (
            f"{left.name} reached {sorted(left.tools)} and {right.name} reached "
            f"{sorted(right.tools)}; on a task needing a tool these are "
            "not two arms of one experiment"
        )
    if left.bound != right.bound:
        loose = right if right.bound == "per-member" else left
        return (
            f"{loose.name} is bounded per-member, so it was given up to {loose.agents}x the budget"
        )
    return ""


def token_multiple(baseline: Arm, candidate: Arm) -> float:
    """How many times the baseline's tokens ``candidate`` spent.

    Tokens rather than money: the offline path prices every call at zero, and a
    cost multiple computed there is a division by nothing that prints ``inf``.
    Return ``0.0`` when the baseline spent nothing, rather than dividing.
    """
    if not baseline.tokens:
        return 0.0
    return candidate.tokens / baseline.tokens


def earns_keep(baseline: Arm, candidate: Arm) -> str:
    """One line saying whether ``candidate`` bought anything, with the caveat attached.

    :func:`fsllm.ingest.earns_its_keep` asked this of a fallback ladder against
    both degenerate policies; this asks it of an org chart.

    The line must contain, in this order:

    1. ``f"{candidate.name} vs {baseline.name}:"``
    2. the accuracy difference as ``f"accuracy {delta:+.3f}"``
    3. the token multiple as ``f"{multiple:.2f}x the tokens"``
    4. ``f"{candidate.agents} agents against {baseline.agents}"``
    5. ``f"{candidate.lost_fields} packet field(s) lost"``

    and, when :func:`comparable` refuses them, a second line starting with
    ``"  caveat: "`` carrying that refusal. **Attached rather than dropped**: a
    multiple quoted without the caveat is the number that makes the supervisor
    look good.

    Join the two lines with a newline.
    """
    verdict = (
        f"{candidate.name} vs {baseline.name}: "
        f"accuracy {candidate.rate - baseline.rate:+.3f}, "
        f"{token_multiple(baseline, candidate):.2f}x the tokens, "
        f"{candidate.agents} agents against {baseline.agents}, "
        f"{candidate.lost_fields} packet field(s) lost"
    )
    caveat = comparable(baseline, candidate)
    return f"{verdict}\n  caveat: {caveat}" if caveat else verdict
