"""Reference answer for Exercise 15. Generated from ``starter.py``.

Bodies only: every signature and docstring above is the starter's, substituted
rather than retyped, so the two files cannot drift. CI grades this file, because
an exercise whose own reference answer stops passing has rotted into unsolvable
and nobody finds out until a learner is stuck on it.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from fixtures import Admission, Cap, Labelled, Score, State

from fsllm.agent import ToolResult

# --- group one: is this the same call? -------------------------------------------


def call_signature(name: str, arguments: Mapping[str, Any]) -> str:
    """``(name, arguments)`` as one stable string, for a byte-for-byte comparison.

    Two requirements, and both are one-liners that are wrong by default:

    * **Key order must not matter.** ``{"a": 1, "b": 2}`` and ``{"b": 2, "a": 1}``
      are one call, and a comparison of the two dicts as rendered says otherwise.
    * **A value that is not JSON must not raise.** A tool argument arrives from a
      model and can be anything; a signature function that throws inside a loop
      turns a doom-loop *check* into a crash.

    Args:
        name: The tool.
        arguments: What it was called with.

    Returns:
        A string equal for two identical calls and different for any other pair.
    """
    return json.dumps([name, dict(arguments)], sort_keys=True, default=str)


def repeated(
    results: Sequence[ToolResult],
    *,
    threshold: int = 3,
    window: int = 6,
    mode: str = "window",
) -> int | None:
    """The earliest index at which ``results`` looks like the same call repeating.

    Two rules, one line apart, and they are **not** the same classifier:

    ``mode="consecutive"``
        The last ``threshold`` calls are byte-identical. This is the rule the
        audited course states -- *"if the last three tool calls have identical
        names and identical arguments"* -- and ``A -> B -> A -> B -> A -> B``
        never satisfies it at any length.

    ``mode="window"``
        Some call occurs ``threshold`` times inside the trailing ``window``.
        This does catch the oscillation, provided the window is wide enough:
        three occurrences of a period-two cycle span five calls, so a window of
        four misses it by exactly one.

    Scan every prefix and return the **first** index at which the rule holds, not
    the last. A detector runs at each step boundary, so "does it fire" and "when
    would it have fired" are one question, and only the second says what it saved.

    Args:
        results: The trajectory, oldest first.
        threshold: Occurrences that make it a loop.
        window: How far back ``mode="window"`` looks.
        mode: ``"consecutive"`` or ``"window"``.

    Returns:
        The index of the result at which it fires, or ``None``.

    Raises:
        ValueError: ``mode`` is neither, or ``window < threshold``.
    """
    if mode not in ("consecutive", "window"):
        raise ValueError(f"mode is 'consecutive' or 'window', not {mode!r}")
    if window < threshold:
        raise ValueError(f"a window of {window} cannot hold {threshold} occurrences of one call")
    signatures = [call_signature(result.name, result.arguments) for result in results]
    for end in range(threshold, len(signatures) + 1):
        if mode == "consecutive":
            tail = signatures[end - threshold : end]
            if len(set(tail)) == 1:
                return end - 1
        else:
            tail = signatures[max(0, end - window) : end]
            if max(tail.count(item) for item in tail) >= threshold:
                return end - 1
    return None


# --- group two: the walk equality cannot see ---------------------------------------


def marching(values: Sequence[object]) -> bool:
    """Whether ``values`` is a strictly monotone numeric progression.

    Three requirements:

    * **At least three values.** Two of anything are a line.
    * **Monotone, not evenly spaced.** ``0, 100, 200`` is the textbook offset
      walk and ``0, 100, 250`` is the same failure with a variable page size.
      Either direction counts: an agent scrolling backwards through a log is as
      stuck as one scrolling forwards.
    * **The whole value is a number.** ``200`` and ``"200"`` qualify;
      ``"SKU-0907"`` does not. Pulling ``907`` out of an identifier is the
      obvious generalisation and it makes three lookups of three different
      stock codes, in ascending order, look like a walk.

    Watch ``bool``: ``True`` is an ``int`` in Python and is not a number here.
    """
    numbers: list[float] = []
    for value in values:
        if isinstance(value, bool):
            return False
        if isinstance(value, int | float):
            numbers.append(float(value))
            continue
        if isinstance(value, str):
            try:
                numbers.append(float(value.strip()))
                continue
            except ValueError:
                return False
        return False
    if len(numbers) < 3:
        return False
    pairs = range(len(numbers) - 1)
    return all(numbers[i] < numbers[i + 1] for i in pairs) or all(
        numbers[i] > numbers[i + 1] for i in pairs
    )


def walking(results: Sequence[ToolResult], *, window: int = 3) -> int | None:
    """The earliest index at which the last ``window`` calls are one argument marching.

    A walk is: the same tool, the same argument **keys**, exactly one key whose
    value changes, and that value :func:`marching`. It is the case a ring-buffer
    equality check is structurally blind to, because every call is different.

    What it cannot know is whether the walk is going to *arrive*. A legitimate
    page-through has exactly this shape until the page that holds the answer,
    which is why the grader scores it as a classifier rather than checking that
    it fires.

    Args:
        results: The trajectory, oldest first.
        window: Consecutive calls that make a walk. At least three.

    Returns:
        The index at which it fires, or ``None``.

    Raises:
        ValueError: ``window`` is below three.
    """
    if window < 3:
        raise ValueError("a walk needs at least three calls to have a direction")
    for end in range(window, len(results) + 1):
        tail = list(results[end - window : end])
        if len({result.name for result in tail}) != 1:
            continue
        keys = {frozenset(result.arguments) for result in tail}
        if len(keys) != 1:
            continue
        moving = [
            key
            for key in sorted(next(iter(keys)))
            if len({result.arguments[key] for result in tail}) > 1
        ]
        if len(moving) != 1:
            continue
        if marching([result.arguments[moving[0]] for result in tail]):
            return end - 1
    return None


# --- group three: no progress in what came back --------------------------------------


def novelty(results: Sequence[ToolResult]) -> tuple[float, ...]:
    """Per result, the share of its words that no earlier result contained.

    The no-progress heuristic, and it needs no model. Three conventions, each of
    which is a decision:

    * The first result scores **1.0** -- everything is new when nothing has been
      seen.
    * An empty result scores **0.0**: a tool that returned nothing added nothing.
    * A **share**, not a count, and over *word sets* rather than characters. A
      JSON envelope repeats the same punctuation in every result and would drag
      a character measure toward zero regardless of content.

    Lowercase alphanumeric runs are the word: ``re.findall(r"[a-z0-9]+", text)``
    over the lowercased content.

    Returns:
        One score per result, in order.
    """
    word = re.compile(r"[a-z0-9]+")
    seen: set[str] = set()
    shares: list[float] = []
    for result in results:
        words = set(word.findall(result.content.lower()))
        if not words:
            shares.append(0.0)
            continue
        shares.append(len(words - seen) / len(words))
        seen |= words
    return tuple(shares)


def stalling(results: Sequence[ToolResult], *, window: int = 3, floor: float = 0.10) -> int | None:
    """The earliest index at which ``window`` results in a row added nothing new.

    Fires when every one of the trailing ``window`` novelty scores is at or below
    ``floor``. The case equality cannot see: a model that rewords its query every
    time and gets the same passage every time is issuing calls that are never
    identical and learning nothing.

    ``floor`` is 0.10 rather than 0.0 so a result differing only in a timestamp
    still counts as no progress. It also has a domain of validity that is not
    yours to set: a search tool returning three passages instead of one keeps the
    share above any floor that does not also fire on working runs.

    Args:
        results: The trajectory, oldest first.
        window: Consecutive low-novelty results that make a stall.
        floor: At or below this share, a result counts as adding nothing.

    Returns:
        The index at which it fires, or ``None``.

    Raises:
        ValueError: ``window`` is below two, or ``floor`` is outside ``[0, 1)``.
    """
    if window < 2:
        raise ValueError("a stall needs at least two results to stall between")
    if not 0.0 <= floor < 1.0:
        raise ValueError("floor is a share of new words, so it lies in [0, 1)")
    shares = novelty(results)
    for end in range(window, len(shares) + 1):
        if all(share <= floor for share in shares[end - window : end]):
            return end - 1
    return None


# --- group four: a detector is a classifier -------------------------------------------


def score(detector: Any, cases: Sequence[Labelled], *, layer: str | None = None) -> Score:
    """Both error rates for one detector, plus the two columns they leave out.

    ``detector`` is any callable taking a sequence of results and returning the
    index it fires at, or ``None`` -- so :func:`repeated`, :func:`walking` and
    :func:`stalling` all go in here unchanged.

    Four counts and two means:

    * ``tp`` / ``fp`` / ``fn`` / ``tn`` in the obvious way, where firing on a
      **healthy** run is the expensive error: the run was working.
    * ``lead`` -- mean, over the true positives, of how many more calls the run
      made after the point the detector fired. A detector that fires on the last
      call is correct and saved nothing.
    * ``wasted`` -- mean, over the false negatives, of how many calls happened
      after the labelled onset with nothing noticing.

    Both means are 0.0 when there is nothing to average.

    Args:
        detector: The callable under test.
        cases: The labelled set.
        layer: Restrict to one declared layer. Score each layer separately: a
            derived layer and an authored one measure different things and a
            blended rate is a number about neither.

    Raises:
        ValueError: No cases in the requested layer.
    """
    rows = [case for case in cases if layer is None or case.layer == layer]
    if not rows:
        raise ValueError(f"no cases in layer {layer!r}")
    tp = fp = fn = tn = 0
    leads: list[int] = []
    wastes: list[int] = []
    for row in rows:
        at = detector(row.results)
        if row.stuck and at is not None:
            tp += 1
            leads.append(len(row.results) - at - 1)
        elif row.stuck:
            fn += 1
            wastes.append(len(row.results) - (row.at or 0))
        elif at is not None:
            fp += 1
        else:
            tn += 1
    return Score(
        cases=len(rows),
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        lead=sum(leads) / len(leads) if leads else 0.0,
        wasted=sum(wastes) / len(wastes) if wastes else 0.0,
    )


# --- group five: faults are two populations ---------------------------------------------

TRANSIENT = frozenset({"timeouterror", "connectionerror", "oserror", "ratelimit"})
PERMANENT = frozenset({"unknown tool", "invalid arguments", "undecodable arguments", "keyerror"})


def classify(
    result: ToolResult,
    *,
    transient: frozenset[str] = TRANSIENT,
    permanent: frozenset[str] = PERMANENT,
) -> str:
    """``"ok"``, ``"transient"`` or ``"permanent"``, from the record alone.

    A rate limit deserves another attempt. A missing credential deserves none,
    because it will fail identically forever -- and a single ``max_tool_errors``
    counter gives them the same three. The audited error-handling example
    computes exactly this classification and discards it at the call site, into
    an underscore: ``args, obs, _ = execute_tool(...)``.

    Match the markers as lowercase substrings of ``ToolResult.error``. An
    **unrecognised** failure is ``"permanent"``, which is the rule
    :mod:`fsllm.retry` already keeps one layer down: only a classified transient
    is retried. Treating the unknown as transient is what turns one misconfigured
    tool into a run that ends at the step cap.
    """
    if result.ok:
        return "ok"
    marker = (result.error or "").lower()
    if any(needle in marker for needle in transient):
        return "transient"
    return "permanent"


def fault_cap(*, max_permanent: int = 0, max_transient: int = 3) -> Cap:
    """A cap with a separate budget for each failure class.

    Named ``faults<Np/Mt`` -- for the defaults, ``faults<0p/3t`` -- with stop
    reason ``"tool_errors"``. It refuses when :func:`classify` finds **more
    than** ``max_permanent`` permanent faults, or more than ``max_transient``
    transient ones, in ``State.results``. The permanent message must contain the
    word ``permanent``, because a stop reason nobody can read is a stop reason
    nobody acts on.
    """

    def refuses(state: State) -> str | None:
        seen = [classify(result) for result in state.results]
        if seen.count("permanent") > max_permanent:
            return (
                f"{seen.count('permanent')} permanent tool fault(s); retrying one "
                "is spending money to get the same error"
            )
        if seen.count("transient") > max_transient:
            return f"{seen.count('transient')} transient faults, past {max_transient}"
        return None

    return Cap(f"faults<{max_permanent}p/{max_transient}t", "tool_errors", refuses)


# --- group six: the stack, and whether it earns its place -------------------------------


def admit(caps: Sequence[Cap], state: State) -> Admission:
    """May the next step happen? The first cap to refuse decides.

    Order affects only the *message*. Which caps are worth having is a different
    question, and :func:`marginal` is the only honest answer to it.

    Returns:
        An :class:`~fixtures.Admission`: allowed with nothing named, or refused
        carrying the cap's name, its reason and its stop.
    """
    for cap in caps:
        reason = cap.refuses(state)
        if reason is not None:
            return Admission(False, cap=cap.name, detail=reason, stop=cap.stop)
    return Admission(True)


def marginal(caps: Sequence[Cap], states: Sequence[State]) -> dict[str, int]:
    """Per cap, how many states it refused that **no other cap** would have.

    The column the audited cost governor needs and does not have. Its five-layer
    stack, on its own runaway profile, has four layers that never fire once --
    and the paragraph under the table explains what each of the five is for.

    A cap whose count here is zero can be deleted without changing a single
    outcome. That is not automatically a reason to delete it -- a layer may be
    there for a workload this set does not contain -- but it *is* a reason to
    stop claiming it is doing something.

    Returns:
        ``{cap name: count}``, one entry per cap, including the zeros. Reporting
        only the caps that fired would hide the finding.
    """
    grid = [[cap.refuses(state) for cap in caps] for state in states]
    return {
        cap.name: sum(
            1
            for row in grid
            if row[index] is not None
            and all(other is None for position, other in enumerate(row) if position != index)
        )
        for index, cap in enumerate(caps)
    }
