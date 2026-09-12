"""Reference answer to exercise 25. The grader runs this in CI.

Twelve functions in three groups. Not one needs a model, a key or a network:
every number here is arithmetic over six trajectories and six labelled releases.

**Group one -- read the schema without losing an assertion.** One published
example file spells the same assertion three ways and gives one spelling two
meanings. A loader that guesses is a loader whose suite is green for reasons
nobody wrote down.

**Group two -- three outcomes, and two questions that look like one.**
Applicability is a property of the run: an ordering nothing exercised was not
satisfied. Reachability is a property of the harness and is decidable before
anything runs: a forbidden tool nobody registered can never be called, and a
``must_call`` naming a tool that was renamed last release can never pass.

**Group three -- the gate.** A percentage threshold over a finite suite is not
the percentage you wrote. A zero-tolerance rule over a suite with any flake in
it blocks most clean releases, and the arithmetic is one line. And a gate is a
classifier over releases, so it ships both error rates.

Read ``fixtures.py`` for the records these take and return. ``token_match``,
``normalise_text``, ``choose`` and ``signature`` are given: the exercise is the
methodology, not the notation.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from fixtures import (
    ALIASES,
    AMBIGUOUS,
    ASSERTIONS,
    CAPS,  # noqa: F401 - the two a harness can make unreachable
    DECISIONS,  # noqa: F401 - ship, block, undecided
    MATCHERS,
    OUTCOMES,  # noqa: F401 - pass, fail, inapplicable
    VERDICTS,
    Check,
    Confusion,
    Coverage,
    Decision,
    Harness,
    Quantisation,
    Run,
    choose,
    normalise_text,
    signature,  # noqa: F401 - (name, arguments) as one stable string
    token_match,
)

# --- group one: read the schema without losing an assertion --------------------


def canonical_key(key: str) -> str:
    """The one spelling this runner uses, or a refusal that names the problem.

    Three rules, and the order matters:

    * A key in ``AMBIGUOUS`` means two different things in the published example
      file. Raise ``ValueError``: a loader that guesses checks the wrong
      population and nothing downstream can tell.
    * A key in ``ALIASES`` is a spelling of a canonical one. Return the
      canonical name.
    * A key that is neither, and is not already in ``ASSERTIONS``, is not an
      assertion this runner implements. Raise ``ValueError`` -- ignoring it
      leaves the case green for a reason nobody wrote down.

    Raises:
        ValueError: The key is ambiguous, or unknown.
    """
    if key in AMBIGUOUS:
        raise ValueError(
            f"`{key}` lists tool names in one row of the published example file and "
            "answer substrings in another. Write `forbidden_calls` for tools or "
            "`must_include`/`forbidden_text` for the answer."
        )
    canonical = ALIASES.get(key, key)
    if canonical not in ASSERTIONS:
        raise ValueError(
            f"`{key}` is not an assertion this runner implements. Known: {', '.join(ASSERTIONS)}."
        )
    return canonical


def read_case(expected: Mapping[str, object]) -> dict[str, object]:
    """Normalise every key of one case's ``expected`` block.

    Raises:
        ValueError: Any key is ambiguous or unknown, or the block is empty --
            a case that asserts nothing passes every run there has ever been.
    """
    if not expected:
        raise ValueError("a case that asserts nothing passes every run there has ever been")
    return {canonical_key(key): value for key, value in expected.items()}


def match_arg(value: object, expected: object, matcher: str) -> bool:
    """Whether what the model sent satisfies what the case asked for.

    ``exact`` compares the whole normalised string; ``contains`` is a substring;
    ``tokens`` uses the given ``token_match``. Values that are not both strings
    compare by equality, because an integer argument has no substring reading
    and pretending otherwise is how ``limit=1`` matches ``limit=10``.

    Raises:
        ValueError: ``matcher`` is not one of ``MATCHERS``.
    """
    if matcher not in MATCHERS:
        raise ValueError(f"unknown matcher {matcher!r}; known: {', '.join(MATCHERS)}")
    if not isinstance(value, str) or not isinstance(expected, str):
        return bool(value == expected)
    if matcher == "exact":
        return normalise_text(value) == normalise_text(expected)
    if matcher == "contains":
        return normalise_text(expected) in normalise_text(value)
    return token_match(value, expected)


# --- group two: three outcomes, and two questions that look like one -----------


def check_calls(run: Run, names: Sequence[str], *, succeed: bool) -> tuple[Check, ...]:
    """One check per name: was this tool called, and -- optionally -- did it work?

    With ``succeed=False`` this is the published ``must_call``: it passes when
    the name appears in the trace **whether or not the call worked**, because a
    failed call still carries the name the model asked for.

    With ``succeed=True`` it is ``must_succeed``, which this repository had to
    add: it passes only when at least one call to that tool returned ``ok``.
    Deleting a tool from the registry is invisible to all six published
    assertions and visible to this one.

    Every check here is ``"pass"`` or ``"fail"``; neither is ever inapplicable.
    """
    kind = "must_succeed" if succeed else "must_call"
    out: list[Check] = []
    for name in names:
        attempts = [call for call in run.calls if call.name == name]
        hit = any(call.ok for call in attempts) if succeed else bool(attempts)
        out.append(Check(kind=kind, outcome="pass" if hit else "fail", detail=name))
    return tuple(out)


def check_order(run: Run, pairs: Sequence[Sequence[str]]) -> tuple[Check, ...]:
    """One check per ``(first, second)`` pair.

    ``"pass"`` when both ran and the first ran first; ``"fail"`` when both ran
    and it did not; and ``"inapplicable"`` when the run called fewer than both
    of them -- the ordering was never exercised, and reporting that as a pass is
    the defect this exercise exists for. ``must_call`` is the assertion for a
    tool that did not run.

    ``detail`` is ``"first -> second"``.
    """
    out: list[Check] = []
    for pair in pairs:
        first, second = pair[0], pair[1]
        names = run.names
        a = names.index(first) if first in names else None
        b = names.index(second) if second in names else None
        detail = f"{first} -> {second}"
        if a is None or b is None:
            out.append(Check(kind="order", outcome="inapplicable", detail=detail))
            continue
        out.append(Check(kind="order", outcome="pass" if a < b else "fail", detail=detail))
    return tuple(out)


def outcome_of(checks: Sequence[Check]) -> str:
    """One verdict for a case from its checks.

    ``"fail"`` if any check failed. ``"inapplicable"`` if **nothing** was
    exercised -- a case whose every assertion sat out did not pass, it reported
    that this run cannot decide the question the case asks. Otherwise
    ``"pass"``.

    An empty sequence of checks is ``"inapplicable"``.
    """
    if any(check.outcome == "fail" for check in checks):
        return "fail"
    if not any(check.outcome != "inapplicable" for check in checks):
        return "inapplicable"
    return "pass"


def reach(kind: str, detail: str, value: object, harness: Harness) -> str:
    """What this harness lets one assertion mean, before anything runs.

    Return one of ``VERDICTS``:

    * ``"impossible"`` -- it can never pass. ``must_call`` or ``must_succeed``
      naming a tool this harness does not offer. Almost always a suite that has
      rotted rather than a product that has broken.
    * ``"vacuous"`` -- it can never fail. ``forbidden_calls`` naming an
      unregistered tool; ``order`` where either tool is unregistered;
      ``args_match`` for an unregistered tool; a ``max_steps`` at or above the
      loop's own ``max_steps``; a ``max_cost_usd`` at or above the budget. A cap
      is only vacuous when the harness *declares* the matching bound.
    * ``"live"`` -- anything else, including every answer assertion.

    Args:
        kind: The canonical assertion name.
        detail: The single tool name, for the per-tool kinds. For ``order`` it
            is the ``"first -> second"`` string; for a cap it is ignored.
        value: The asserted value -- the cap, for ``max_steps`` and
            ``max_cost_usd``. Ignored for the others.
        harness: What the agent was offered.
    """
    if kind in ("must_call", "must_succeed"):
        return "live" if detail in harness.tools else "impossible"
    if kind == "forbidden_calls" or kind == "args_match":
        return "live" if detail in harness.tools else "vacuous"
    if kind == "order":
        first, _, second = detail.partition(" -> ")
        both = first in harness.tools and second in harness.tools
        return "live" if both else "vacuous"
    if kind == "max_steps":
        if harness.max_steps is not None and harness.max_steps <= int(value):  # type: ignore[arg-type]
            return "vacuous"
        return "live"
    if kind == "max_cost_usd":
        if harness.budget_usd is not None and harness.budget_usd <= float(value):  # type: ignore[arg-type]
            return "vacuous"
        return "live"
    return "live"


def coverage_of(verdicts: Sequence[str]) -> Coverage:
    """Count the three verdicts. The column that belongs beside every pass rate.

    A hundred per cent on a suite whose assertions are ninety per cent vacuous
    is a fact about the suite.
    """
    counts = {verdict: 0 for verdict in VERDICTS}
    for verdict in verdicts:
        counts[verdict] += 1
    return Coverage(
        assertions=len(verdicts),
        live=counts["live"],
        vacuous=counts["vacuous"],
        impossible=counts["impossible"],
    )


# --- group three: the gate -----------------------------------------------------


def realised(cases: int, rate: float) -> Quantisation:
    """The threshold a suite of this size can actually express.

    ``>= 95%`` of twenty-five cases is 23.75, so the realised threshold is
    twenty-four out of twenty-five -- ninety-six per cent. Two of the five
    suites in one published eval plan are held to a number their own size cannot
    represent, and the gap is what the release is really judged against.

    Raises:
        ValueError: Fewer than one case, or a rate outside ``[0, 1]``.
    """
    if cases < 1:
        raise ValueError("a threshold needs at least one case")
    if not 0.0 <= rate <= 1.0:
        raise ValueError(f"a pass rate is in [0, 1]; got {rate}")
    needed = int(cases * rate)
    if needed < cases * rate - 1e-9:
        needed += 1
    return Quantisation(
        cases=cases,
        written=rate,
        realised=round(needed / cases, 4),
        needed=needed,
    )


def false_block(cases: int, flake: float, allow: int = 0) -> float:
    """The probability a clean release is blocked, from the binomial.

    With ``allow=0`` this is ``1 - (1 - flake) ** cases``. Rounded to four
    places. **Growing the suite makes the gate worse**, which is the argument:
    a team that adds a case per fixed bug is walking up this curve.

    Args:
        cases: How many cases the gate defends.
        flake: Per-case probability that a passing case fails for no reason.
        allow: How many regressions the gate tolerates before blocking.

    Raises:
        ValueError: Fewer than one case, a flake rate outside ``[0, 1]``, or a
            negative allowance.
    """
    if cases < 1:
        raise ValueError("a suite needs at least one case")
    if not 0.0 <= flake <= 1.0:
        raise ValueError(f"a flake rate is in [0, 1]; got {flake}")
    if allow < 0:
        raise ValueError("cannot allow a negative number of regressions")
    survive = 0.0
    for k in range(0, min(allow, cases) + 1):
        survive += choose(cases, k) * flake**k * (1 - flake) ** (cases - k)
    return round(1.0 - survive, 4)


def decide(
    baseline: Mapping[str, str],
    current: Mapping[str, str],
    *,
    allow: int = 0,
) -> Decision:
    """Zero tolerance, with an allowance: block on cases that stopped passing.

    ``blocking`` is every case id that was ``"pass"`` in ``baseline`` and is
    ``"fail"`` now, in ``current``'s order. ``gained`` is every case that was
    ``"fail"`` and is ``"pass"`` now -- reported because a gate that only counts
    losses cannot tell a mixed release from a clean one.

    A case that went from ``"pass"`` to ``"inapplicable"`` is **not** a
    regression: it stopped being able to say anything, which is a different
    sentence.

    The verdict is ``"block"`` when more than ``allow`` cases were lost, and
    ``"ship"`` otherwise. ``blocking`` is populated either way, so a soft-failed
    release still names what it dropped.
    """
    passing = {case for case, outcome in baseline.items() if outcome == "pass"}
    blocking = tuple(
        case for case, outcome in current.items() if case in passing and outcome == "fail"
    )
    gained = tuple(
        case
        for case, outcome in current.items()
        if outcome == "pass" and baseline.get(case) == "fail"
    )
    verdict = "block" if len(blocking) > allow else "ship"
    return Decision(verdict=verdict, blocking=blocking, gained=gained)


def gate(
    baseline: Mapping[str, str],
    current: Mapping[str, str],
    preconditions: Mapping[str, bool],
    *,
    allow: int = 0,
    on_undecided: str = "block",
) -> Decision:
    """Preconditions first, then the policy.

    A precondition that does not hold means the gate **cannot decide** -- the
    suite is too small to resolve the change, its assertions have gone vacuous,
    its items leak. Every audited implementation collapses that into shipping.
    Return a ``Decision`` whose ``verdict`` is ``on_undecided`` and whose
    ``undecided_because`` names the failing preconditions in ``preconditions``'
    order, with no ``blocking``.

    Only when every precondition holds does the policy run.

    Args:
        preconditions: Name to whether it holds.
        on_undecided: ``"ship"`` or ``"block"``. There is no safe default: one
            makes the gate decorative exactly when it matters, the other stops
            releases for reasons the release did not cause.

    Raises:
        ValueError: ``on_undecided`` is not ``"ship"`` or ``"block"``.
    """
    if on_undecided not in ("ship", "block"):
        raise ValueError(f"on_undecided is 'ship' or 'block'; got {on_undecided!r}")
    broken = tuple(name for name, holds in preconditions.items() if not holds)
    if broken:
        return Decision(verdict=on_undecided, undecided_because=broken)
    return decide(baseline, current, allow=allow)


def score_gate(truth: Sequence[bool], shipped: Sequence[bool]) -> Confusion:
    """Both error rates, each over its own population.

    ``truth[i]`` is whether release *i* should have shipped; ``shipped[i]`` is
    whether the gate let it. A *false ship* puts a broken release in front of
    users; a *false block* reverts a good one. They are not symmetric, they are
    not paid for by the same people, and an accuracy figure contains neither.

    ``majority`` is what always giving the commoner label would score, rounded
    to four places.

    Raises:
        ValueError: Unequal lengths, or nothing to score.
    """
    if len(truth) != len(shipped):
        raise ValueError(
            f"{len(shipped)} decisions for {len(truth)} labels; a gate is scored on the "
            "releases it was asked about, in order"
        )
    if not truth:
        raise ValueError("no labelled releases")
    pairs = list(zip(truth, shipped, strict=True))
    goods = sum(1 for good, _ in pairs if good)
    commoner = max(goods, len(pairs) - goods)
    return Confusion(
        true_ship=sum(1 for good, ship in pairs if good and ship),
        false_ship=sum(1 for good, ship in pairs if not good and ship),
        true_block=sum(1 for good, ship in pairs if not good and not ship),
        false_block=sum(1 for good, ship in pairs if good and not ship),
        majority=round(commoner / len(pairs), 4),
    )
