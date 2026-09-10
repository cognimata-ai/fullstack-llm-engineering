"""Exercise 15 -- catch a doom loop, then bound the run it was in.

Ten functions. Every one takes the facts it needs as arguments: no model, no
network, no environment, no clock. That is not a limitation of the exercise, it
is the finding -- a detector is a pure function of a trajectory and a cap is a
pure function of a state, which is the only reason either can be scored at all.
Nothing in the audited pool implements a doom-loop detector, and nothing in the
audited pool can tell you what one of theirs would cost you.

    make grade PART=part-15-bounding-agents

Read `fixtures.py` for the records these take and return.
"""

from __future__ import annotations

import json  # noqa: F401 - a signature is a canonical string
import re  # noqa: F401 - novelty counts words, not characters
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
    raise NotImplementedError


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
    raise NotImplementedError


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
    raise NotImplementedError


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
    raise NotImplementedError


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
    raise NotImplementedError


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
    raise NotImplementedError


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
    raise NotImplementedError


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
    raise NotImplementedError


def fault_cap(*, max_permanent: int = 0, max_transient: int = 3) -> Cap:
    """A cap with a separate budget for each failure class.

    Named ``faults<Np/Mt`` -- for the defaults, ``faults<0p/3t`` -- with stop
    reason ``"tool_errors"``. It refuses when :func:`classify` finds **more
    than** ``max_permanent`` permanent faults, or more than ``max_transient``
    transient ones, in ``State.results``. The permanent message must contain the
    word ``permanent``, because a stop reason nobody can read is a stop reason
    nobody acts on.
    """
    raise NotImplementedError


# --- group six: the stack, and whether it earns its place -------------------------------


def admit(caps: Sequence[Cap], state: State) -> Admission:
    """May the next step happen? The first cap to refuse decides.

    Order affects only the *message*. Which caps are worth having is a different
    question, and :func:`marginal` is the only honest answer to it.

    Returns:
        An :class:`~fixtures.Admission`: allowed with nothing named, or refused
        carrying the cap's name, its reason and its stop.
    """
    raise NotImplementedError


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
    raise NotImplementedError
