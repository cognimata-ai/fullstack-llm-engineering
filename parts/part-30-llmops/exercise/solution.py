"""Exercise 30 -- our answer.

Kept out of the learner's import path by ``conftest.py``, which only imports it
when ``FSLLM_EXERCISE_MODULE=solution``. Generated from ``starter.py`` by
substituting bodies, so the signatures and docstrings cannot drift.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Mapping, Sequence
from statistics import NormalDist

from fixtures import (
    FINGERPRINTS,
    FLOATING_NAMES,
    REVERSAL,
    Change,
    Design,
    Event,
    Score,
    State,
    canonical,
    exact_range,
    version_key,
)

# --- group one: what a version is -------------------------------------------------------


def pin_state(value: str, via: str = "literal") -> str:
    """Classify one reference as ``"pinned"``, ``"labelled"`` or ``"floating"``.

    Apply these rules in order; the first that matches decides.

    1. ``via`` is ``"symlink"``, ``"env"``, ``"branch"`` or ``"live"`` -> floating.
    2. The value is a 64-hex digest, optionally prefixed ``sha256:``, or ends in
       ``@sha256:`` plus 64 hex -> pinned.
    3. The value is a 40-hex commit id -> pinned.
    4. ``via == "range"``: one exact ``==`` specifier -> pinned, anything else ->
       floating. :func:`fixtures.exact_range` does the parsing.
    5. ``via == "repo"``: no ``@revision`` -> floating; a 40-hex revision ->
       pinned; a revision in :data:`FLOATING_NAMES` -> floating; otherwise
       labelled.
    6. Split ``name:tag`` on the last colon *after the last slash*. If the tag, or
       with no tag the last path segment up to its first dot, is in
       :data:`FLOATING_NAMES` -> floating.
    7. ``via == "tag"`` and there is no tag -> floating (a tagless image means
       latest).
    8. The tag -- or with no tag the whole value -- ends in ``-YYYYMMDD`` or
       ``@YYYYMMDD`` with a year starting 19 or 20 -> pinned.
    9. There is a tag -> labelled.
    10. Anything else -> labelled.
    """
    value = value.strip()
    if via in ("symlink", "env", "branch", "live"):
        return "floating"
    if re.fullmatch(r"(?:sha256:)?[0-9a-f]{64}", value) or re.search(
        r"@sha256:[0-9a-f]{64}$", value
    ):
        return "pinned"
    if re.fullmatch(r"[0-9a-f]{40}", value):
        return "pinned"
    if via == "range":
        return "pinned" if exact_range(value) else "floating"
    if via == "repo":
        if "@" not in value:
            return "floating"
        revision = value.rsplit("@", 1)[1]
        if re.fullmatch(r"[0-9a-f]{40}", revision):
            return "pinned"
        return "floating" if revision.lower() in FLOATING_NAMES else "labelled"
    name, tag = value, ""
    if ":" in value.rsplit("/", 1)[-1]:
        name, tag = value.rsplit(":", 1)
    bare = name.rsplit("/", 1)[-1].lower().split(".", 1)[0]
    if tag.lower() in FLOATING_NAMES or (not tag and bare in FLOATING_NAMES):
        return "floating"
    if via == "tag" and not tag:
        return "floating"
    if re.search(r"[-@](?:19|20)\d{6}$", tag or value):
        return "pinned"
    return "labelled"


def release_id(components: Mapping[str, str]) -> str:
    """``"sha256:"`` plus the hex sha256 of ``canonical({"components": components})``.

    Two mappings with the same items in a different insertion order are the same
    release, which is what :func:`fixtures.canonical` guarantees.
    """
    return "sha256:" + hashlib.sha256(canonical({"components": dict(components)})).hexdigest()


def changed_components(before: Mapping[str, str], after: Mapping[str, str]) -> tuple[str, ...]:
    """Component names whose reference differs, including added and removed ones, sorted."""
    names = set(before) | set(after)
    return tuple(sorted(name for name in names if before.get(name) != after.get(name)))


# --- group two: the log -------------------------------------------------------------------


def resolve(events: Sequence[Event], alias: str) -> str | None:
    """What an alias points at now: the release of its latest promote or rollback event."""
    for event in reversed(events):
        if event.alias == alias and event.kind in ("promote", "rollback"):
            return event.release
    return None


def revoked(events: Sequence[Event], alias: str) -> frozenset[str]:
    """Releases rolled back *away from* on this alias and not promoted to it again since.

    Walk the alias's events oldest first: a rollback adds its ``previous``; a
    promote removes its ``release``.
    """
    out: set[str] = set()
    for event in events:
        if event.alias != alias:
            continue
        if event.kind == "rollback" and event.previous:
            out.add(event.previous)
        elif event.kind == "promote":
            out.discard(event.release)
    return frozenset(out)


def rollback_target(events: Sequence[Event], alias: str) -> str | None:
    """Where a rollback would land: the pointer's most recent earlier value.

    Walk the alias's promote and rollback events newest first, and for each one
    consider its ``release`` and then its ``previous``. Return the first that is
    non-empty, is not the current release and is not revoked. ``None`` when the
    alias was never set or nothing qualifies.
    """
    current = resolve(events, alias)
    if current is None:
        return None
    excluded = revoked(events, alias) | {current}
    for event in reversed(events):
        if event.alias != alias or event.kind not in ("promote", "rollback"):
            continue
        for candidate in (event.release, event.previous):
            if candidate and candidate not in excluded:
                return candidate
    return None


def numeric_previous(labels: Sequence[str], current: str) -> str | None:
    """The label immediately below ``current`` in :func:`fixtures.version_key` order.

    What "roll back to the previous version" means when the only record is a
    directory of numbered files.
    """
    key = version_key(current)
    below = [label for label in set(labels) if version_key(label) < key]
    return max(below, key=version_key) if below else None


def known_good(events: Sequence[Event], alias: str) -> str | None:
    """The newest release promoted to this alias with verdict ``"pass"`` and not revoked."""
    gone = revoked(events, alias)
    for event in reversed(events):
        if (
            event.alias == alias
            and event.kind == "promote"
            and event.verdict == "pass"
            and event.release not in gone
        ):
            return event.release
    return None


# --- group three: combinations, state and comparable scores ------------------------------


def deployable_count(retained: Mapping[str, int]) -> int:
    """How many releases can be assembled from the versions retained per component.

    Raises:
        ValueError: No components, or a component retaining fewer than one version.
    """
    if not retained:
        raise ValueError("no components retained")
    total = 1
    for name, count in retained.items():
        if count < 1:
            raise ValueError(f"{name}: a component needs at least one version to deploy")
        total *= count
    return total


def rollback_blockers(
    current: Mapping[str, str],
    target: Mapping[str, str],
    *,
    retained: Sequence[str] = (),
    retired: Sequence[str] = (),
    state: Mapping[str, int] | None = None,
) -> tuple[str, ...]:
    """The components a rollback from ``current`` to ``target`` cannot restore by moving pointers.

    For every component whose reference differs and exists in *both* manifests,
    look up its class in :data:`REVERSAL`:

    * ``pointer`` -- never blocked;
    * ``retirable`` -- blocked if the target reference is in ``retired``;
    * ``rebuild`` -- blocked unless the target reference is in ``retained``;
    * ``state`` or ``in-flight`` -- always blocked.

    Then every component in ``state`` with a positive count is blocked too.
    Return the names sorted, without duplicates.

    Raises:
        KeyError: A differing component with no reversal class.
    """
    blocked: set[str] = set()
    for name in set(current) & set(target):
        if current[name] == target[name]:
            continue
        kind = REVERSAL[name]
        if kind == "pointer":
            continue
        if kind == "retirable":
            if target[name] in retired:
                blocked.add(name)
        elif kind == "rebuild":
            if target[name] not in retained:
                blocked.add(name)
        else:
            blocked.add(name)
    for name, count in (state or {}).items():
        if count > 0:
            blocked.add(name)
    return tuple(sorted(blocked))


def comparable_reason(baseline: Score, candidate: Score) -> str:
    """Why two scores cannot be subtracted, or ``""`` if they can.

    For each name in :data:`FINGERPRINTS`, in order, produce at most one reason:

    * both empty -> ``"neither score records its <name>"``
    * baseline empty -> ``"the baseline records no <name>"``
    * candidate empty -> ``"the candidate records no <name>"``
    * both set and different -> ``"<name> differs"``

    Then, if both case counts are non-zero and differ,
    ``"<a> cases against <b>"``. Join the reasons with ``"; "``.
    """
    reasons: list[str] = []
    for name in FINGERPRINTS:
        a, b = getattr(baseline, name), getattr(candidate, name)
        if not a and not b:
            reasons.append(f"neither score records its {name}")
        elif not a:
            reasons.append(f"the baseline records no {name}")
        elif not b:
            reasons.append(f"the candidate records no {name}")
        elif a != b:
            reasons.append(f"{name} differs")
    if baseline.cases and candidate.cases and baseline.cases != candidate.cases:
        reasons.append(f"{baseline.cases} cases against {candidate.cases}")
    return "; ".join(reasons)


# --- group four: which artifact the gate evaluated ------------------------------------------


def path_triggers(pattern: str, path: str) -> bool:
    """Whether a CI path filter matches a path.

    ``**`` matches anything including ``/``, and ``**/`` also matches nothing at
    all -- so ``**/*.md`` matches ``README.md``. ``*`` matches anything except
    ``/``. ``?`` matches one character that is not ``/``. Everything else is
    literal. The whole path must match.
    """
    parts: list[str] = []
    for token in re.findall(r"\*\*/?|\*|\?|[^*?]+", pattern):
        if token.startswith("**"):
            parts.append("(?:.*/)?" if token.endswith("/") else ".*")
        elif token == "*":
            parts.append("[^/]*")
        elif token == "?":
            parts.append("[^/]")
        else:
            parts.append(re.escape(token))
    return re.fullmatch("".join(parts), path) is not None


def gate_evaluates(design: Design, change: Change, before: State) -> tuple[str, ...]:
    """The releases this design's gate runs on for this change.

    Let ``after = before.apply(change)``.

    * ``gate == "served"`` -- ``(after.release_at(router),)`` if that differs from
      ``before.release_at(router)``, else ``()``.
    * Otherwise the gate only starts if the change is a ``"pr"`` (or the design
      gates deploys) *and* the change has paths *and* -- when the design has
      filters -- some path matches some filter. If it does not start, ``()``.
    * ``gate == "pointer"`` -- ``(after.release_at(gate_pointer),)``.
    * ``gate == "touched"`` -- the releases the change writes, then the releases
      its pointers now name, in that order, without duplicates.
    """
    after = before.apply(change)
    if design.gate == "served":
        moved = after.release_at(design.router) != before.release_at(design.router)
        return (after.release_at(design.router),) if moved else ()
    if change.kind != "pr" and not design.gates_deploys:
        return ()
    if not change.paths:
        return ()
    if design.filters and not any(
        path_triggers(pattern, path) for pattern in design.filters for path in change.paths
    ):
        return ()
    if design.gate == "pointer":
        return (after.release_at(design.gate_pointer),)
    touched = [*change.writes.values(), *(after.files[label] for label in change.points.values())]
    return tuple(dict.fromkeys(touched))


def exposed_changes(
    design: Design, initial: State, changes: Sequence[Change], good: Mapping[str, bool]
) -> tuple[str, ...]:
    """Ids of changes that put a bad release in front of users and got past the gate.

    Replay every change in order -- every change lands, whatever the gate said.
    A change is exposed when the served release moved, the new one is not good,
    and every release the gate evaluated is good (a gate that did not run lets
    everything through).
    """
    state = initial
    out: list[str] = []
    for change in changes:
        evaluated = gate_evaluates(design, change, state)
        after = state.apply(change)
        served_before = state.release_at(design.router)
        served_after = after.release_at(design.router)
        let_through = all(good[release] for release in evaluated)
        if served_after != served_before and not good[served_after] and let_through:
            out.append(change.id)
        state = after
    return tuple(out)


# --- group five: who sees the canary ---------------------------------------------------------


def salted_bucket(salt: str, unit: str, buckets: int = 10_000) -> int:
    """``int(sha256(f"{salt}:{unit}").hexdigest(), 16) % buckets``.

    The same answer in every process, which is the whole requirement.
    """
    return int(hashlib.sha256(f"{salt}:{unit}".encode()).hexdigest(), 16) % buckets


def canary_agreement(
    tables: Sequence[Mapping[str, int]], units: Sequence[str], share: float, modulus: int = 100
) -> float:
    """Of the units any table puts in the canary, the share that every table puts there.

    A unit is in the canary in one table when its bucket is below
    ``share * modulus``. Round to four places; ``0.0`` if no unit is ever in the
    canary.
    """
    ever = always = 0
    for unit in units:
        arms = [table[unit] < share * modulus for table in tables]
        ever += any(arms)
        always += all(arms)
    return round(always / ever, 4) if ever else 0.0


def mixed_share(share: float, turns: int) -> float:
    """``1 - share**turns - (1 - share)**turns``, rounded to four places.

    Raises:
        ValueError: A share outside ``[0, 1]`` or fewer than one turn.
    """
    if not 0.0 <= share <= 1.0:
        raise ValueError(f"a traffic share is in [0, 1]; got {share}")
    if turns < 1:
        raise ValueError("a conversation has at least one turn")
    return round(1.0 - share**turns - (1.0 - share) ** turns, 4)


# --- group six: how long a stage takes, and what the gate costs ---------------------------------


def samples_needed(p0: float, p1: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Observations per arm to tell a failure rate of ``p1`` from ``p0``, one-sided.

    ``ceil(((za * sqrt(2 * pbar * (1 - pbar)) + zb * sqrt(p0 * (1 - p0) + p1 * (1 - p1))) ** 2
    / (p1 - p0) ** 2)`` where ``pbar`` is the mean of the two rates, ``za`` is the
    standard normal quantile at ``1 - alpha`` and ``zb`` at ``power``
    (``statistics.NormalDist().inv_cdf``).

    Raises:
        ValueError: Rates outside ``(0, 1)`` or ``p1 <= p0``.
    """
    if not 0.0 < p0 < 1.0 or not 0.0 < p1 < 1.0:
        raise ValueError(f"failure rates are in (0, 1); got {p0} and {p1}")
    if p1 <= p0:
        raise ValueError("p1 must be worse than p0; a canary test is one-sided")
    z = NormalDist()
    za, zb = z.inv_cdf(1.0 - alpha), z.inv_cdf(power)
    pbar = (p0 + p1) / 2.0
    numerator = (
        za * math.sqrt(2.0 * pbar * (1.0 - pbar))
        + zb * math.sqrt(p0 * (1.0 - p0) + p1 * (1.0 - p1))
    ) ** 2
    return math.ceil(numerator / (p1 - p0) ** 2)


def canary_hours(
    per_hour: float, observed: float, share: float, samples: int, deff: float = 1.0
) -> float:
    """Hours until both arms hold ``samples`` observed outcomes.

    The smaller arm sets the clock: observations per hour are
    ``per_hour * observed * min(share, 1 - share) / deff``. Round to four places.
    """
    per_hour_observed = per_hour * observed * min(share, 1.0 - share) / deff
    return round(samples / per_hour_observed, 4)


def stage_power(
    per_hour: float,
    observed: float,
    share: float,
    hours: float,
    p0: float,
    p1: float,
    alpha: float = 0.05,
) -> float:
    """The power of a stage that ends on a clock, rounded to four places.

    ``n = per_hour * observed * hours * min(share, 1 - share)``, then
    ``1 - Phi((za * se0 - (p1 - p0)) / se1)`` with
    ``se0 = sqrt(2 * pbar * (1 - pbar) / n)`` and
    ``se1 = sqrt((p0 * (1 - p0) + p1 * (1 - p1)) / n)``.
    """
    n = per_hour * observed * hours * min(share, 1.0 - share)
    z = NormalDist()
    za = z.inv_cdf(1.0 - alpha)
    pbar = (p0 + p1) / 2.0
    se0 = math.sqrt(2.0 * pbar * (1.0 - pbar) / n)
    se1 = math.sqrt((p0 * (1.0 - p0) + p1 * (1.0 - p1)) / n)
    return round(1.0 - z.cdf((za * se0 - (p1 - p0)) / se1), 4)


def gate_cost(
    cases: int,
    calls_per_case: float,
    input_tokens: int,
    output_tokens: int,
    input_per_mtok: float,
    output_per_mtok: float,
    runs: int,
) -> float:
    """Dollars for ``runs`` runs of a suite, rounded to six places.

    Per call: ``(input_tokens * input_per_mtok + output_tokens * output_per_mtok)
    / 1_000_000``.
    """
    per_call = (input_tokens * input_per_mtok + output_tokens * output_per_mtok) / 1_000_000
    return round(per_call * cases * calls_per_case * runs, 6)
