"""Reference solution for Exercise 17. Generated from starter.py.

Fourteen functions. Not one of them needs a model, a key, a network or a
framework, and that is the finding rather than a limitation of the exercise:
what a runtime does to your tool contract is settled before the first token, so
it is arithmetic, and arithmetic can be checked.

Read `fixtures.py` for the records these take and return. Everything under
`../data/` is a recording: eight runtimes were handed the identical three Python
functions, with the identical Google-style docstrings, and each one's answer was
read back out of it.

The last function is the one the rest are for. Given eight candidates, say which
ones you would actually ship these three tools on, and be able to point at the
column that ruled each of the others out.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence

from fixtures import (
    ALIASES,
    AUTHORED,
    DERIVABLE,
    DOCSTRING_MARKERS,
    RECORD_FIELDS,
    RESOURCES,
    ArgumentCheck,
    Bound,
    Contract,
    Loss,
    Observation,
    Source,
    Surface,
    json_payload,
)

# --- group one: what survived the derivation ---------------------------------


def dropped(authored: Contract, derived: Contract) -> tuple[str, ...]:
    """Parameters whose description the runtime threw away, sorted.

    The narrowest loss and the one that costs the most, because a parameter
    description is rendered by the provider *next to the argument* and the tool
    description is not. ``goal_id: The id of the goal to break down.`` becomes
    ``goal_id: integer``.

    A parameter the authored contract never described cannot be dropped. A
    parameter that is missing from the derived contract entirely is a different
    loss and is not reported here.

    Args:
        authored: The contract as written.
        derived: What one runtime made of it.

    Returns:
        The parameter names whose description did not survive, sorted.
    """
    lost = [item.where for item in losses(authored, derived) if item.kind == "param_description"]
    return tuple(sorted(lost))


def leaks(contract: Contract) -> bool:
    """Did a docstring section header reach the tool description?

    Use :data:`DOCSTRING_MARKERS`. Read the answer with :func:`dropped` beside
    it, because leaking and dropping are **independent** and this recording has
    an example of each combination: one runtime pastes the whole docstring in
    and derives no parameter descriptions at all, another appends only the
    ``Returns:`` block and keeps every description intact. The first is a
    relocation; the second is untidiness.

    Args:
        contract: Any contract, authored or derived.

    Returns:
        True if any marker appears in the description.
    """
    return any(marker in contract.description for marker in DOCSTRING_MARKERS)


def invented(authored: Contract, derived: Contract) -> tuple[str, ...]:
    """Parameters the runtime wrote a description for that you did not. Sorted.

    The behaviour to watch. A runtime that leaves a missing description empty
    leaves a hole you can find; a runtime that fills it with
    ``"Parameter goal_id"`` leaves a field that is present, useless, and passes
    any check for presence. Same shape as Part 11's positive control that could
    never fire and Part 15's cap that never bound a run.

    Args:
        authored: The contract as written, whose parameter descriptions may be
            empty.
        derived: What one runtime made of it.

    Returns:
        The parameter names the runtime described and the author did not, sorted.
    """
    made_up = [
        got.name
        for got in derived.params
        if got.description and not getattr(authored.param(got.name), "description", "")
    ]
    return tuple(sorted(made_up))


def losses(authored: Contract, derived: Contract) -> tuple[Loss, ...]:
    """Everything the authored contract carried that the derived one does not.

    Subtraction, in a fixed order so two runs of the same comparison give the
    same list. Report, in this order:

    1. ``tool_description`` -- the description was dropped entirely.
    2. ``docstring_leak`` -- see :func:`leaks`. ``where`` is ``""``.
    3. then, per authored parameter in order:
       ``param_missing`` (and nothing else for that parameter),
       ``param_description``, ``param_type``, ``items_type``, ``required``.
    4. ``closed`` -- the authored schema was closed and the derived one is not.

    A derived description that merely *differs* is not a loss. Two runtimes
    rewrap the summary -- one in XML, one by appending the ``Returns:`` block --
    and rewrapping is not dropping.

    Args:
        authored: The contract as written.
        derived: What one runtime made of it.

    Returns:
        The losses, in the order above. ``Loss.detail`` is not graded.
    """
    out: list[Loss] = []
    if authored.description and not derived.description:
        out.append(Loss("tool_description", "", "dropped"))
    if leaks(derived):
        out.append(Loss("docstring_leak", "", "the raw docstring reached the description"))
    for want in authored.params:
        got = derived.param(want.name)
        if got is None:
            out.append(Loss("param_missing", want.name, "not in the derived schema"))
            continue
        if want.description and not got.description:
            out.append(Loss("param_description", want.name, f"dropped {want.description!r}"))
        if want.type and got.type != want.type:
            out.append(Loss("param_type", want.name, f"{want.type!r} -> {got.type!r}"))
        if want.items is not None and got.items != want.items:
            out.append(Loss("items_type", want.name, f"{want.items!r} -> {got.items!r}"))
        if want.required and not got.required:
            out.append(Loss("required", want.name, "no longer required"))
    if authored.closed and not derived.closed:
        out.append(Loss("closed", "", "additionalProperties is not false"))
    return tuple(out)


def portable(authored: Contract, derived: Sequence[Contract]) -> tuple[str, ...]:
    """The runtimes that would send this tool the way you wrote it. Sorted.

    The question a lint can answer at startup, which is where Part 04's capstone
    already lints tools. It turns the chapter's table into a check: *this tool's
    contract does not survive two of the runtimes we deploy on, and here they
    are.*

    Args:
        authored: The contract as written.
        derived: One derivation per runtime.

    Returns:
        The ``runtime`` of every derivation that lost nothing, sorted.
    """
    return tuple(sorted(item.runtime for item in derived if not losses(authored, item)))


# --- group two: the docstring you did not finish writing ---------------------


def on_incomplete(derived: Contract | None, error: str | None) -> str:
    """What a runtime did with a function whose docstring documents no argument.

    Three behaviours:

    * ``"raises"`` -- it refused to build the tool. Loud, early, and by a wide
      margin the safest: the failure lands on the developer at import time.
    * ``"drops"`` -- it built a tool with no parameter descriptions. The model
      is handed types and no meaning.
    * ``"invents"`` -- it built a tool whose parameter descriptions it wrote
      itself.

    Args:
        derived: What the runtime produced, or None if it produced nothing.
        error: The exception it raised, if it raised.

    Returns:
        ``"raises"``, ``"drops"`` or ``"invents"``.

    Raises:
        ValueError: If there is neither a contract nor an error to read.
    """
    if error:
        return "raises"
    if derived is None:
        raise ValueError("on_incomplete needs either a derived contract or an error")
    if any(item.description for item in derived.params):
        return "invents"
    return "drops"


# --- group three: when the model breaks the contract -------------------------


def handling(check: ArgumentCheck) -> str:
    """What the runtime did with an argument its own schema forbids.

    * ``"executed"`` -- it ran the function body with the wrong type. The schema
      was a comment, and whatever happens next happens inside your code.
    * ``"raised"`` -- it stopped, out through the caller. That makes the *loop*
      responsible for deciding whether the model ever hears about it.
    * ``"returned"`` -- it came back as a result the model can read. Part 13's
      rule, and the only one of the three a model can recover from on its own.

    ``body_ran`` decides the first one, which is why the recording carries it: a
    runtime that validates and a runtime that does not can return the same
    string.

    Args:
        check: One recorded call with a forbidden argument.

    Returns:
        ``"executed"``, ``"raised"`` or ``"returned"``.
    """
    if check.body_ran:
        return "executed"
    if check.raised is not None:
        return "raised"
    return "returned"


def on_failure(check: ArgumentCheck) -> str:
    """What the runtime did with a tool that ran and then failed.

    ``"returned"`` if the failure came back as a result the model can read,
    ``"raised"`` if it came out through the caller.

    Deliberately **not** :func:`handling`. The body ran in every case here --
    that is what a failing tool does -- so ``body_ran`` carries no information,
    and a classifier built on it reports that every runtime "executed", which is
    true and useless. This part's first fixture did exactly that.

    Args:
        check: One recorded call to a tool that always raises.

    Returns:
        ``"returned"`` or ``"raised"``.
    """
    return "raised" if check.raised is not None else "returned"


def actionable(check: ArgumentCheck, parameter: str) -> bool:
    """Does what the model is shown say *which* argument was wrong?

    Part 13, one layer down: a model told only ``"error"`` retries the same
    broken call, and a model told ``"goal_id must be an integer"`` fixes it. Two
    runtimes here return the failure as data and one of them names nothing, so
    "the error reaches the model" and "the error is useful" are separate columns
    and a single tick mark hides the difference.

    Args:
        check: One recorded call.
        parameter: The argument that was wrong.

    Returns:
        True if the message the model would see names it.
    """
    return parameter in (check.message or "")


# --- group four: the record, and the bound -----------------------------------


def accounting(surface: Surface) -> tuple[Source, ...]:
    """Which of Part 13's nine numbers survive a move to this runtime.

    One :class:`Source` per entry in :data:`RECORD_FIELDS`, in that order.
    Compute it from what was introspected rather than asserting it from a table,
    so a field moves from ``none`` to ``field`` the moment somebody records it.

    For each field, in this order:

    1. The first alias in ``ALIASES[field]`` that appears in
       ``surface.reachable`` and is **not** in ``DERIVABLE.get(field, ())`` is a
       ``"field"``: the runtime hands it to you.
    2. Otherwise the first alias in ``DERIVABLE.get(field, ())`` that appears in
       ``surface.reachable`` is ``"derived"``: you can walk it out of something
       the runtime does expose.
    3. Otherwise ``"none"``, with an empty path.

    ``tool_calls`` is the row that does the work. Four runtimes expose a list of
    items or messages you can count tool calls out of, and not one exposes a
    count.

    Args:
        surface: What one runtime's result object exposes.

    Returns:
        Nine sources, in :data:`RECORD_FIELDS` order.
    """
    have = set(surface.reachable)
    out: list[Source] = []
    for name in RECORD_FIELDS:
        indirect = DERIVABLE.get(name, ())
        direct = next(
            (alias for alias in ALIASES.get(name, ()) if alias in have and alias not in indirect),
            None,
        )
        if direct is not None:
            out.append(Source(name, "field", direct))
            continue
        walked = next((alias for alias in indirect if alias in have), None)
        if walked is not None:
            out.append(Source(name, "derived", walked))
            continue
        out.append(Source(name, "none"))
    return tuple(out)


def absent(surface: Surface) -> tuple[str, ...]:
    """The record fields this runtime gives you no way to reach. Sorted.

    Not "hidden" -- absent. The remedy differs: a derived field costs you a loop
    over messages, and an absent one costs you a wrapper around the runtime,
    which is the thing the framework was supposed to save you writing.

    Args:
        surface: What one runtime's result object exposes.

    Returns:
        The field names with no source, sorted.
    """
    return tuple(sorted(item.field for item in accounting(surface) if item.kind == "none"))


def bounds_a_resource(bound: Bound) -> bool:
    """Does this bound count something you are billed for?

    Part 13 measured why it matters: four pairs of runs invert on prompt total
    as ``max_steps`` rises, because a step that searches returns three passages
    and a step of arithmetic returns nine characters. A step counter bounds the
    number of times you may be surprised, not the size of the surprise.

    ``time`` is not a resource here. See :data:`RESOURCES`.

    Args:
        bound: One runtime's bound.

    Returns:
        True if it counts anything in :data:`RESOURCES`.
    """
    return any(item in RESOURCES for item in bound.counts)


# --- group five: the decision ------------------------------------------------


def prefix_chars(contracts: Sequence[Contract]) -> int:
    """Bytes of JSON the tool block costs, as this runtime would send it.

    Use :func:`json_payload` to build the structure, then
    ``json.dumps(payload, sort_keys=True, separators=(",", ":"))`` and count the
    characters. Characters rather than tokens on purpose: a token count would be
    a labelled estimate offline and a network round-trip on the frontier path,
    and the comparison here is between two encodings of the *same three tools*,
    where the ratio is the finding and the ratio is the same either way.

    It is a prefix, so it is paid on every step of every run, and a loop
    re-sends its whole conversation each step -- Part 13 measured that total as
    quadratic in the step count.

    Args:
        contracts: One runtime's derivations.

    Returns:
        The character count.
    """
    payload = json_payload(contracts)
    return len(json.dumps(payload, sort_keys=True, separators=(",", ":")))


def shortlist(observations: Mapping[str, Observation], tool: str = "plan_steps") -> tuple[str, ...]:
    """The runtimes you could ship these three tools on today. Sorted.

    Three bars, all measured, and each one rules somebody out:

    1. **It sends what you wrote.** ``losses(AUTHORED[tool], derived)`` is empty
       for the named tool.
    2. **It checks the arguments.** ``handling(observed.bad_argument)`` is not
       ``"executed"`` -- a runtime that runs the body with a forbidden argument
       has published a type it does not enforce.
    3. **A tool failure reaches the model.** ``on_failure(observed.failing_tool)``
       is ``"returned"``, because an agent that cannot read its own errors
       cannot correct them.

    A runtime with no recorded ``bad_argument`` or ``failing_tool`` fails bars
    two and three: a measurement nobody took is not a pass.

    This is a decision rule with its criteria written down, not a ranking. Change
    a bar and the answer changes, which is the point -- somebody who needs a
    durable checkpointer more than a closed schema should get a different list,
    and should be able to say which line they changed to get it.

    Args:
        observations: Every runtime's recording, keyed by name.
        tool: Which tool to score the contract on.

    Returns:
        The runtimes clearing all three bars, sorted.
    """
    want = AUTHORED[tool]
    chosen: list[str] = []
    for name, observed in observations.items():
        derived = observed.contract(tool)
        if derived is None or losses(want, derived):
            continue
        if observed.bad_argument is None or handling(observed.bad_argument) == "executed":
            continue
        if observed.failing_tool is None or on_failure(observed.failing_tool) != "returned":
            continue
        chosen.append(name)
    return tuple(sorted(chosen))
