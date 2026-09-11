"""Reference answer for Exercise 21 -- the surface people choose you from.

Thirteen functions, in three groups, and not one of them needs a model, a key, a
network or anything installed. Part 20's boundaries all happen *after* the
install. These are the one before it, and everything about it is decidable from
the manifests and a labelled set.

    make grade PART=part-21-shipping

**Group one -- what it says.** Which of the ten things a consumer needs this
dialect has room for, which of them this listing actually fills, what its prose
claims against what its tools serve, and whether two files that both describe it
agree.

**Group two -- whether to trust it.** A published version range is a promise
about somebody else's release schedule, and the commonest shape of it is a
promise you cannot keep. Provenance is the same question one level up.

**Group three -- whether anyone will find it.** Selection is a classifier, for
the seventh time in this curriculum. Both error rates, on the populations they
belong to, against a ceiling the catalogue computes for itself.

Read ``fixtures.py`` for the records these take and return. ``words``,
``normalise``, ``clauses`` and ``version_key`` are given -- the exercise is the
boundary, not stemming or PEP 440.
"""

from __future__ import annotations

from collections.abc import Sequence

from fixtures import (
    DECISION_FIELDS,
    Breakage,
    Cost,
    Divergence,
    Listing,
    Need,
    Rates,
    Statement,
    clauses,
    normalise,
    version_key,
    words,
)

# --- group one: what it says --------------------------------------------------


def missing_slots(dialect: str, slots: dict[str, tuple[str, ...]]) -> tuple[str, ...]:
    """The decision fields this dialect has **no slot for**, in decision order.

    Part 18's instrument at a third boundary. A format's missing slot is not a
    style complaint: no amount of careful writing recovers a field the format
    has nowhere to put.

    Raise ``ValueError`` for a dialect the table does not know. A path that
    resolves to nothing fails by producing less output, and less output does not
    look like a failure -- so say so rather than returning all ten.
    """
    if dialect not in slots:
        raise ValueError(f"unknown dialect {dialect!r}; expected one of {sorted(slots)}")
    have = set(slots[dialect])
    return tuple(name for name in DECISION_FIELDS if name not in have)


def nobody_carries(slots: dict[str, tuple[str, ...]]) -> tuple[str, ...]:
    """Decision fields **no** dialect has a slot for, in decision order.

    Computed from the table rather than asserted from memory, so that adding a
    dialect updates the answer instead of leaving a stale sentence in a chapter.
    """
    covered: set[str] = set()
    for names in slots.values():
        covered |= set(names)
    return tuple(name for name in DECISION_FIELDS if name not in covered)


def populated(listing: Listing, slots: dict[str, tuple[str, ...]]) -> tuple[str, ...]:
    """The decision fields this listing actually fills, in decision order.

    A field counts when the listing carries a value for it **and** the listing's
    own dialect has a slot for it. Both halves matter. Scoring against what the
    type has room for makes an under-specified listing look thorough, which is
    backwards; and crediting a value the dialect cannot standardise credits an
    extension point nobody reads.

    The mapping from field to value, for the fields a :class:`Listing` carries:
    ``identity`` is ``name``, ``capability`` is ``description``, ``version`` is
    ``version``, ``provenance`` is ``repository``, ``launch`` is ``launchable``,
    ``credentials`` is a non-empty ``credentials``, ``reach`` is a non-empty
    ``reach``, ``licence`` is ``licence``. Nothing maps to ``interface`` or
    ``cost``, which is :func:`nobody_carries` arriving from the other side.
    """
    carried = {
        "identity": bool(listing.name),
        "capability": bool(listing.description),
        "version": bool(listing.version),
        "provenance": bool(listing.repository),
        "launch": bool(listing.launchable),
        "credentials": bool(listing.credentials),
        "reach": bool(listing.reach),
        "licence": bool(listing.licence),
    }
    allowed = set(slots.get(listing.dialect, ()))
    return tuple(name for name in DECISION_FIELDS if carried.get(name, False) and name in allowed)


def over_claimed(description: str, tools: Sequence[str]) -> tuple[str, ...]:
    """Capability words the description asserts that no tool carries. Sorted.

    The instrument Part 17 had no need of. ``losses`` there subtracts a derived
    contract from an authored one, and every kind of loss it knows about is
    something the deriving runtime *had* and did not pass on -- a runtime cannot
    invent a capability. A manifest is a sentence somebody typed, so it can say
    anything, including things the code does not do.

    Use :func:`words` on both sides so the comparison is like for like.
    """
    claimed = words(description)
    served = set()
    for text in tools:
        served |= words(text)
    return tuple(sorted(claimed - served))


def under_stated(description: str, tools: Sequence[str]) -> tuple[str, ...]:
    """Words the tools carry that the description never mentions. Sorted.

    The other direction, on the same inputs. Over-claiming wastes an install;
    under-stating means nobody installs it at all. One number cannot be both, so
    do not try to make it.
    """
    claimed = words(description)
    served = set()
    for text in tools:
        served |= words(text)
    return tuple(sorted(served - claimed))


def diverging(statements: Sequence[Statement]) -> tuple[Divergence, ...]:
    """One :class:`Divergence` per fact **more than one** file states.

    In first-appearance order, so two runs agree. A fact a single file owns
    cannot drift and is not returned -- which makes the result a list of the
    places somebody has committed to keeping two files in step by hand, whether
    or not they have managed it today.

    Set ``agree`` from the stripped values, and ``thinnest`` to the ``source``
    with the shortest stripped value, breaking a tie on the source name so the
    answer is stable. ``thinnest`` is the interesting column: it is usually the
    copy a consumer is shown.
    """
    order: list[str] = []
    groups: dict[str, list[Statement]] = {}
    for item in statements:
        if item.key not in groups:
            groups[item.key] = []
            order.append(item.key)
        groups[item.key].append(item)
    out: list[Divergence] = []
    for key in order:
        found = groups[key]
        if len(found) < 2:
            continue
        thinnest = min(found, key=lambda s: (len(s.value.strip()), s.source))
        out.append(
            Divergence(
                key=key,
                statements=tuple(found),
                agree=len({s.value.strip() for s in found}) <= 1,
                thinnest=thinnest.source,
            )
        )
    return tuple(out)


# --- group two: whether to trust it -------------------------------------------


def admits(specifier: str, version: str) -> bool:
    """Whether a version specifier accepts that release.

    Use :func:`clauses` to split it and :func:`version_key` to compare. Handle
    ``>=``, ``>``, ``<=``, ``<``, ``==``, ``!=`` and ``~=``. A specifier with no
    clauses at all -- a bare ``mcp`` -- admits everything.

    ``~=X.Y`` means at least ``X.Y`` and still matching ``X``: compare the key
    against all but the last component of the written version.
    """
    got = version_key(version)
    for op, raw in clauses(specifier):
        want = version_key(raw)
        if op == ">=" and not got >= want:
            return False
        if op == ">" and not got > want:
            return False
        if op == "<=" and not got <= want:
            return False
        if op == "<" and not got < want:
            return False
        if op == "==" and got != want:
            return False
        if op == "!=" and got == want:
            return False
        if op == "~=":
            if not got >= want:
                return False
            keep = max(len(want) - 1, 1)
            if got[:keep] != want[:keep]:
                return False
    return True


def keeps_promise(package: str, specifier: str, breakages: Sequence[Breakage]) -> bool:
    """Whether this range excludes every release known to break the package.

    The check nobody runs. ``mcp>=1.26.0`` reads like care -- it names a
    minimum, it is not bare -- and it admits ``2.2.0``, in which the module the
    code imports no longer exists. A manifest that admits a release its own code
    cannot import is not under-specified; it is wrong, and the failure lands on
    whoever installs it next.

    Only breakages of ``package`` are this specifier's problem.
    """
    return not any(
        break_.package == package and admits(specifier, break_.version) for break_ in breakages
    )


def resurrectable(listing: Listing) -> bool:
    """Whether a deleted-and-recreated repository would go unnoticed for this listing.

    The registry schema carries ``repository.id`` for exactly one reason and
    says so in its own field description: the forge's id changes when a
    repository is deleted and recreated, so a consumer holding the old id can
    tell the namespace it trusted has changed hands.

    A listing that links a repository and does not carry its id has published
    the trust anchor's address and not the anchor. A listing that links no
    repository at all has a different gap and deserves a different name, so it
    is not this one.
    """
    return bool(listing.repository) and not listing.repository_id


def cheapest(costs: Sequence[Cost]) -> tuple[str, str]:
    """The cheapest channel by units, and by megabytes. They need not agree.

    Return ``(by_units, by_megabytes)``, breaking ties on the channel name so
    the answer is stable, and ``("", "")`` for no rows at all.

    On this part's measurements the two disagree, which means "which channel is
    lighter" has two answers and the one you quote is whichever your cost model
    happened to count. Part 08 recorded the shape when an index's cost left out
    its centroid pass.
    """
    if not costs:
        return ("", "")
    by_units = min(costs, key=lambda row: (row.median_units, row.channel)).channel
    by_bytes = min(costs, key=lambda row: (row.median_megabytes, row.channel)).channel
    return (by_units, by_bytes)


# --- group three: whether anyone will find it ---------------------------------


def outcome(expect: str, got: str) -> str:
    """Which of :data:`OUTCOMES` this selection was.

    ``correct`` -- a listing fitted and it was named. ``abstained`` -- none
    fitted and none was named, which is a *right answer* and not a shrug.
    ``missed`` -- one fitted and nothing was named. ``wrong`` -- one fitted and a
    different one was named. ``spurious`` -- none fitted and one was named.

    Five outcomes rather than right-and-wrong, because the three failures cost
    different things: a miss costs a capability the user never learns exists, a
    wrong or spurious selection costs an install, and an install is a grant of
    somebody's shell, files and credentials to code they have not read.
    """
    if expect and got == expect:
        return "correct"
    if expect and not got:
        return "missed"
    if expect:
        return "wrong"
    if got:
        return "spurious"
    return "abstained"


def error_rates(needs: Sequence[Need], chosen: Sequence[str]) -> Rates:
    """Three error rates, each over the population it belongs to.

    ``chosen[i]`` is what a selector named for ``needs[i]``, or ``""`` if it
    abstained. Raise ``ValueError`` if the two do not line up -- Part 10's rule
    about combining ranks: a misalignment that produces a plausible number is
    worse than one that raises.

    ``miss`` and ``wrong`` are over the needs that *are* served; ``spurious`` is
    over the needs that are not. A rate over an empty population is ``0.0``
    rather than an exception. Carry the per-need outcomes on ``Rates.outcomes``
    in order.
    """
    if len(needs) != len(chosen):
        raise ValueError(f"{len(needs)} needs against {len(chosen)} selections")
    outcomes = tuple(outcome(need.expect, pick) for need, pick in zip(needs, chosen, strict=True))
    served = sum(1 for need in needs if need.expect)
    unserved = len(needs) - served
    return Rates(
        miss=outcomes.count("missed") / served if served else 0.0,
        wrong=outcomes.count("wrong") / served if served else 0.0,
        spurious=outcomes.count("spurious") / unserved if unserved else 0.0,
        outcomes=outcomes,
    )


def tied_groups(catalogue: Sequence[Listing]) -> tuple[tuple[str, ...], ...]:
    """Groups of listings whose descriptions are the same string, sorted.

    Use :func:`normalise` so two spellings of one sentence are one. Groups of
    one are not groups; an empty description is not a tie, because a listing
    that says nothing is a different problem.

    This is the hard version of a near-collision check -- no threshold is being
    chosen, and no function of a description can possibly prefer one member of
    a tied group over another. On the live registry it is not a curiosity:
    1,128 of 30,576 active servers share a description verbatim with another,
    158 of them share the same forty-four characters, and 22 ship the template's
    own placeholder text unedited.
    """
    groups: dict[str, list[str]] = {}
    for item in catalogue:
        key = normalise(item.description)
        if not key:
            continue
        groups.setdefault(key, []).append(item.name)
    return tuple(sorted(tuple(sorted(names)) for names in groups.values() if len(names) > 1))


def ceiling(catalogue: Sequence[Listing], needs: Sequence[Need]) -> float:
    """The best accuracy any selector reading only descriptions could reach.

    A need whose answer sits in a tied group of ``n`` contributes ``1/n``,
    because picking uniformly inside the group is the best available. Every
    other need contributes 1, and so does a need the catalogue does not serve --
    abstaining is always available.

    No needs at all is a ceiling of ``1.0`` rather than a division by zero.

    This is the number to print beside a selector's accuracy. Part 11 measured a
    judge against two human readings agreeing at kappa +0.907 rather than
    against 1.000; here the ceiling falls out of the catalogue's own contents
    and needs no annotator.
    """
    if not needs:
        return 1.0
    size: dict[str, int] = {}
    for group in tied_groups(catalogue):
        for name in group:
            size[name] = len(group)
    total = 0.0
    for need in needs:
        total += 1.0 / (size.get(need.expect, 1) if need.expect else 1)
    return total / len(needs)
