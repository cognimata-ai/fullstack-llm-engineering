"""Exercise 14 -- four patterns, one benchmark, one ledger.

Thirteen functions. Every one of them takes the facts it needs as arguments:
no model, no network, no environment, no clock. That is not a limitation of the
exercise, it is the finding -- almost everything worth knowing about an agentic
pattern is a property of its control flow, and control flow can be measured
with nothing running.

    make grade PART=part-14-agentic-patterns

Read `fixtures.py` for the records these take and return.
"""

from __future__ import annotations

import ast  # noqa: F401 - group six walks a parse tree
import re  # noqa: F401 - two of these match on token boundaries
from collections.abc import Sequence

from fixtures import (  # noqa: F401 - the records every signature below uses
    Candidate,
    Divergence,
    LedgerRow,
    PatternSpec,
    Position,
    StopScore,
    positions_from,
)

# --- group one: the bill, before the task ---------------------------------------


def call_count(spec: PatternSpec, *, plan_steps: int = 0) -> tuple[int, int]:
    """The best and worst case number of model calls, in that order.

    A pattern is a spending shape, and four of the five shapes can be priced from
    their configuration alone:

    * ``direct`` -- one call.
    * ``reflect`` -- generate, then per round a critique and a revision, so at
      most ``1 + 2 * rounds``. The floor is the run that converges after the
      first critique: two calls when there is a round to converge in, one when
      ``rounds`` is zero.
    * ``debate`` -- ``rounds * participants``, plus one if there is a judge.
      Floor and worst case are the same: nothing here stops early.
    * ``react`` -- between one call and ``max_steps``.
    * ``plan`` -- ``1 + len(plan)``, and **``len(plan)`` is the output of the
      first call**. With no plan yet, the worst case is ``1 + max_steps``; given
      ``plan_steps``, it is ``1 + min(plan_steps, max_steps)``. The floor is one:
      a planner whose reply holds no parseable plan ends the run there.

    Args:
        spec: The configuration.
        plan_steps: How long the plan turned out to be. Only ``plan`` uses it,
            and needing it *is* the finding.

    Returns:
        ``(floor, worst)``.

    Raises:
        ValueError: ``spec.kind`` is not one of the five.
    """
    raise NotImplementedError


def prompt_order(spec: PatternSpec) -> str:
    """How the *total* prompt across the run grows: the column a step cap misses.

    ``"O(1)"`` for a single call. ``"O(k)"`` for reflection, whose every prompt
    carries the task, one answer and one critique. ``"O(n^2)"`` for anything that
    re-sends a growing conversation -- a ReAct loop and a plan executor both do.
    A debate is ``"O(r*p^2)"`` when participants read each other and ``"O(r*p)"``
    when they do not, because in the first case every one of ``r * p`` prompts
    carries ``p`` claims.

    Raises:
        ValueError: ``spec.kind`` is not one of the five.
    """
    raise NotImplementedError


# --- group two: the stop rule -----------------------------------------------------


def fires(critique: str, phrase: str, *, word_boundary: bool = False) -> bool:
    """Whether a sentinel rule would stop the loop on this critique.

    Case-insensitive. With ``word_boundary`` the phrase must not be part of a
    longer word on either side -- the same rule :func:`fsllm.rag.fact_in` uses.

    Write it, then look at what it does to the labelled critiques. The boundary
    version fixes the accidental-substring case and does nothing at all for the
    case that matters, because in *"I would not say there is no need for
    improvement here"* the phrase really is there, standing on its own, meaning
    the opposite. What is wrong is not the matching. It is asking free prose a
    yes-or-no question.
    """
    raise NotImplementedError


def score_stop_rule(fired: Sequence[bool], labels: Sequence[bool]) -> StopScore:
    """Both error rates for a stop rule, because a stop rule is a classifier.

    ``labels[i]`` is what a person reading critique *i* concluded: ``True`` for
    "the work is done". ``fired[i]`` is what the rule did.

    The two errors are not symmetrical and reporting one number hides that. A
    rule that keeps going on finished work costs a wasted round. A rule that
    stops on unfinished work ships a draft the critic had just rejected, which is
    the failure reflection was added to prevent.

    Raises:
        ValueError: The two sequences differ in length.
    """
    raise NotImplementedError


# --- group three: which candidate gets shipped -------------------------------------


def choose(attempts: Sequence[Candidate], *, keep: str = "best") -> Candidate:
    """The candidate a reflection loop returns.

    ``keep="last"`` returns the final revision. That is what ``hello-agents``
    does -- ``return self.memory.get_last_execution()`` -- and with scores
    present it can hand back a candidate the loop has already measured as worse
    than one it produced three calls ago.

    ``keep="best"`` returns the highest score, ties going to the *earlier*
    candidate: reaching the same score later cost more calls to reach.

    Raises:
        ValueError: ``attempts`` is empty; ``keep`` is neither value; or
            ``keep="best"`` was asked for over candidates that carry no score.
            The last one is the interesting refusal -- keeping the best of things
            nothing scored is picking at random with extra steps, and it is
            better to make that unrepresentable than to test for it.
    """
    raise NotImplementedError


def regresses(attempts: Sequence[Candidate]) -> bool:
    """Whether any candidate scores below the one before it.

    The check that says whether ``keep="last"`` can lose on this trajectory. If
    it never regresses, ``last`` and ``best`` agree and the difference between
    them is an assertion rather than a measurement -- which is why the part's
    fixture generator refuses to write a task set where this is false everywhere.

    Candidates carrying no score cannot regress: return ``False``.
    """
    raise NotImplementedError


# --- group four: the plan, and what happened ---------------------------------------


def tools_named(steps: Sequence[str], known: Sequence[str]) -> tuple[str, ...]:
    """Every known tool name the steps mention, in step order, repeats kept.

    Match on token boundaries. A tool called ``price`` is inside ``prices`` and
    inside ``pricing``, so a plain ``in`` reports tools in steps that named none
    and the divergence rate below is then measuring the English language.

    Within one step, report the tools in the order ``known`` gives them -- there
    is no order inside a sentence to recover, and a stable rule beats a clever
    one that differs between two readings of the same plan.
    """
    raise NotImplementedError


def divergence(planned: Sequence[str], actual: Sequence[str]) -> Divergence:
    """Plan versus execution, from two records the agent already kept.

    ``bryanyzhu`` lists this among three planning measurements worth logging from
    day one and implements none of them.

    * ``rate`` -- Levenshtein distance between the two sequences, divided by the
      longer one. Order counts: a run that priced before it searched did not
      follow a plan that said search first, and a set comparison says it did.
      Both empty is ``0.0``.
    * ``skipped`` -- named and never run, in plan order.
    * ``unplanned`` -- run and never named, in run order.
      Multiplicity counts on both: a plan naming one lookup against a run making
      three has two unplanned lookups.
    * ``applicable`` -- whether either sequence held anything. A plan naming no
      tool and a run calling none scores a flawless ``0.0`` and has said nothing;
      every metric has a domain of validity and a table printing ``0.000`` there
      has confused having a number with knowing something.
    """
    raise NotImplementedError


def reading(rate: float, *, passed: bool, threshold: float = 0.0) -> str:
    """What a divergence and an outcome mean together. One of exactly four strings.

    * ``"followed the plan, and the plan was right"``
    * ``"followed the plan, and the plan was wrong"``
    * ``"ignored the plan and was right anyway"``
    * ``"ignored the plan and was wrong"``

    A rate above ``threshold`` counts as ignored.

    The two off-diagonal cells are the reason to compute this. Followed exactly
    to a wrong answer is a **planner** failure and no amount of executor work
    fixes it. Ignored on the way to a right answer means the planning call bought
    nothing -- one model call on every request, and invisible to every metric
    that reads only the answer.
    """
    raise NotImplementedError


# --- group five: did the collaboration collaborate? ---------------------------------


def changed_minds(positions: Sequence[Position]) -> tuple[str, ...]:
    """Participants whose claim differs from their own previous round, in speaking order.

    Read it against the alternative: a debate where nobody moves is ``r * p``
    calls producing the ``p`` claims one round would have produced. Nothing in
    the pool reports it, and it is one pass over a record the run already keeps.

    Report each participant once, in the order they first moved.
    """
    raise NotImplementedError


def decide(positions: Sequence[Position], order: Sequence[str]) -> str:
    """The claim the most participants hold at the final round.

    Ties go to the participant earliest in ``order``, which is the whole reason
    :func:`decisive` below can fire: removing a voice changes who speaks first
    among those left.

    Returns ``""`` for no positions.
    """
    raise NotImplementedError


def decisive(claims: dict[str, list[str]], order: Sequence[str]) -> dict[str, bool]:
    """For each participant: mute them, re-count, did the answer move?

    Build the full debate's verdict with :func:`decide`, then for each
    participant build the verdict of the debate without them and compare. A
    participant of one is decisive by definition.

    ``claims`` maps a participant to their claim at each round; ``order`` is the
    speaking order. Use ``fixtures.positions_from`` to flatten.

    This measures **aggregation, not persuasion**, so it is a lower bound:
    muting somebody removes their vote and cannot remove the effect they had on
    what the others said. That is why it belongs beside
    :func:`changed_minds` rather than instead of it.
    """
    raise NotImplementedError


# --- group six: what may run --------------------------------------------------------


ALLOWED_STATEMENTS: tuple[str, ...] = (
    "FunctionDef",
    "Return",
    "Assign",
    "AugAssign",
    "If",
    "For",
    "While",
    "Expr",
    "Pass",
    "Break",
    "Continue",
)
"""The statements a submitted function may use. Everything else is refused."""


def refuse(source: str) -> str:
    """Why this submission may not run, or ``""`` if it may.

    An allowlist walk, which is the whole technique. Part 13 recorded the rule
    after reading a source that guards ``shell=True`` with a denylist of five
    scary substrings: *a denylist over a free-form string is a guess about what
    an attacker will type.*

    Four things to check, and return the first that fails:

    1. It parses. Return ``"does not parse"`` if it does not.
    2. Every top-level node is a plain function definition -- no imports, no
       classes, no assignments. Return ``"top level holds a <NodeType>"``.
    3. Every function takes only plain positional parameters, with no decorators.
       Return ``"<name> takes something other than plain positional parameters"``.
    4. Every statement anywhere in the tree is in :data:`ALLOWED_STATEMENTS`, and
       no node anywhere is an ``Attribute``, ``Lambda``, ``Global``, ``Nonlocal``
       or ``NamedExpr``. Return ``"<NodeType> is not allowed"``.

    Notice what rule four buys without naming it. ``().__class__.__bases__`` is
    the first move of every sandbox escape ever written and it contains nothing a
    denylist would flag; refusing ``Attribute`` removes the whole family, along
    with attacks nobody has published yet. Notice too what it costs: a submission
    cannot call ``out.append(x)``, so the tasks have to say so.

    And this is only half a bound. A closed grammar is not a closed **cost** --
    ``while True: pass`` is three allowed statements. The counter that fixes that
    is in :func:`fsllm.bench.run_python`, and the reason it is an interpreter
    rather than a validated ``exec`` is that the only place work can be counted
    exactly is inside the thing performing it.
    """
    raise NotImplementedError


# --- group seven: the ledger ---------------------------------------------------------


def summarise(
    rows: Sequence[LedgerRow], *, kind: str | None = None
) -> dict[str, dict[str, object]]:
    """One summary per pattern: tasks, passed, calls, and whether it had tools.

    Keys per pattern: ``"tasks"``, ``"passed"``, ``"calls"`` (all ``int``) and
    ``"tools"`` (``bool`` -- ``True`` if any of that pattern's rows ran with tools
    available).

    ``kind`` filters to one half of the benchmark. Filter, never blend: the two
    halves are checked by different instruments, and a pattern with no tools
    scoring zero on the lookup half is not a fact about its reasoning.

    Patterns come back in the order they first appear in ``rows``.
    """
    raise NotImplementedError
