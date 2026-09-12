"""Reference answer for exercise 23 -- benchmark a memory system, and audit it.

Twelve functions in three groups. Not one needs a model, a key or a network:
every number here is arithmetic over a question set, a rate table and a set of
recorded requests.

    FSLLM_EXERCISE_MODULE=solution make grade PART=part-23-memory-benchmark

**Group one -- is the instrument sound?** The category names in circulation are
somebody's reading of five integers; derive your own from the evidence. Then the
protocol the dataset ships without, and the metric that pays a model to stop
talking.

**Group two -- the ceiling, then the score.** What an arm *could* answer is set
membership and costs nothing. Compute it first, because a score without its
ceiling cannot say whose shortfall it is.

**Group three -- the bill.** A prompt cache is a prefix match, so whether an arm
caches is decidable from the requests it produced -- and whether it is *allowed*
to depends on a floor that varies by model. Then the frontier, and the depth at
which two cost curves cross.

Read ``fixtures.py`` for the records these take and return. ``mentions``,
``tokens_of``, ``common_prefix``, ``words``, ``token_f1`` and ``category_counts``
are given: the exercise is the benchmark, not notation.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from fixtures import (
    ABSTENTIONS,
    CACHE_READ,
    CACHE_WRITE,
    DATE_INSTRUCTION,
    NOT_MENTIONED,
    Asked,
    Bill,
    Ceiling,
    Context,
    Metric,
    Observed,
    Point,
    Question,
    Request,
    Row,
    Spec,
    category_counts,  # noqa: F401 - bookkeeping
    common_prefix,
    mentions,
    tokens_of,
    words,  # noqa: F401 - lowercase alphanumeric tokens
)

# --- group one: is the instrument sound? --------------------------------------


def derive_names(rows: Sequence[Observed]) -> Mapping[int, str]:
    """Name each category from what its questions carry, not from a table.

    Five names, assigned in this order so that the rule is decidable:

    * ``empty_share >= 0.5``            -> ``"adversarial"``
    * of what is left, ``date_share >= 0.5`` -> ``"temporal"``
    * of what is left, the highest ``multi_share``  -> ``"multi-hop"``
    * ... the lowest ``multi_share``               -> ``"single-hop"``
    * ... and anything in between                  -> ``"open-domain"``

    Break ties on the category number, so the answer does not depend on
    dictionary ordering.

    Returns:
        Category number -> derived name.
    """
    named: dict[int, str] = {}
    pending = {row.number: row for row in rows}

    for number in sorted(pending):
        if pending[number].empty_share >= 0.5:
            named[number] = "adversarial"
    for number in list(named):
        pending.pop(number, None)

    for number in sorted(pending):
        if pending[number].date_share >= 0.5:
            named[number] = "temporal"
    for number in list(named):
        pending.pop(number, None)

    if pending:
        order = sorted(pending, key=lambda n: (-pending[n].multi_share, n))
        named[order[0]] = "multi-hop"
        if len(order) > 1:
            named[order[-1]] = "single-hop"
        for number in order[1:-1]:
            named[number] = "open-domain"
    return dict(sorted(named.items()))


def disagreements(
    derived: Mapping[int, str], claimed: Mapping[int, str]
) -> tuple[tuple[int, str, str], ...]:
    """Where a claimed set of names differs from a derived one.

    Returns:
        ``(number, claimed, derived)`` for each disagreement, ordered by number.
        A category missing from ``claimed`` is not a disagreement -- an absent
        claim is not a wrong one.
    """
    return tuple(
        (number, claimed[number], derived[number])
        for number in sorted(derived)
        if number in claimed and claimed[number] != derived[number]
    )


def apply_protocol(question: Question, *, flip: bool = False) -> Asked:
    """Ask a question the way the benchmark's own harness asks it.

    A benchmark is a dataset **and** a protocol, and only one of them gets
    shipped. Three cases:

    * category 2: append :data:`DATE_INSTRUCTION` to the question.
    * category 5: a forced two-way choice between :data:`NOT_MENTIONED` and the
      question's ``decoy``, rendered as ``"<question> Select the correct answer:
      (a) <first> (b) <second>."``. ``flip`` swaps which comes first;
      :attr:`Asked.correct` is always :data:`NOT_MENTIONED`.
    * anything else: the question unchanged.

    Raises:
        ValueError: an adversarial question with no ``decoy``. Without a
            distractor there is nothing to abstain *against*.
    """
    if question.category == 2:
        return Asked(question.question + DATE_INSTRUCTION)
    if question.category == 5:
        if not question.decoy:
            raise ValueError(
                f"{question.question_id}: an adversarial question needs a distractor "
                "to be scoreable"
            )
        options = (question.decoy, NOT_MENTIONED) if flip else (NOT_MENTIONED, question.decoy)
        rendered = " ".join(f"({chr(97 + i)}) {o}" for i, o in enumerate(options))
        return Asked(
            f"{question.question} Select the correct answer: {rendered}.",
            options=options,
            correct=NOT_MENTIONED,
        )
    return Asked(question.question)


def rewards_brevity(metric: Metric, reference: str, addition: str) -> float:
    """How much this metric charges for saying one more true thing.

    Take a prediction that is already perfect -- the reference itself -- append
    ``addition``, and re-score. Part 11's ``rewards_truncation`` at a new
    boundary: a metric you can improve by saying less is one a system will learn
    to say less for.

    Returns:
        ``metric(reference, reference) - metric(reference + " " + addition,
        reference)``. Positive means the metric rewards brevity.
    """
    base = metric(reference, reference)
    padded = metric(f"{reference} {addition}".strip(), reference)
    return base - padded


# --- group two: the ceiling, then the score -----------------------------------


def information_ceiling(
    arm: str, contexts: Sequence[Context], questions: Sequence[Question]
) -> Ceiling:
    """What this arm could get right if extraction were perfect.

    Set membership, no reader, no model. For each question, find this arm's
    context and ask whether the answer key is in it, on token boundaries.

    An **adversarial** question counts as reachable for every arm: the right
    answer is an abstention and no context prevents one. That is not generosity
    -- it means an arm that scores badly there has no excuse.

    A question with no context recorded for this arm is unreachable.

    Returns:
        A :class:`Ceiling` whose ``per_category`` holds one rate per category
        present in ``questions``, and whose ``missing`` names the unreachable
        questions in the order they were given.
    """
    by_question = {c.question_id: c.text for c in contexts if c.arm == arm}
    reached: list[tuple[int, bool]] = []
    missing: list[str] = []
    for question in questions:
        if question.adversarial:
            reached.append((question.category, True))
            continue
        text = by_question.get(question.question_id, "")
        hit = bool(question.answer) and mentions(text, question.answer)
        reached.append((question.category, hit))
        if not hit:
            missing.append(question.question_id)

    per: dict[int, float] = {}
    for number in sorted({c for c, _ in reached}):
        rows = [hit for c, hit in reached if c == number]
        per[number] = sum(1 for hit in rows if hit) / len(rows)
    overall = sum(1 for _, hit in reached if hit) / len(reached) if reached else 0.0
    return Ceiling(arm=arm, overall=overall, per_category=per, missing=tuple(missing))


def verdict(question: Question, prediction: str) -> bool:
    """Whether one prediction is correct.

    Two rules, and collapsing them is what makes an abstention look like a
    failure to answer:

    * adversarial: correct when the prediction **abstains** -- it is empty after
      stripping, or it contains one of :data:`ABSTENTIONS` (case-insensitively).
    * anything else: correct when the answer key is present on token boundaries.
    """
    lowered = prediction.strip().lower()
    if question.adversarial:
        return not lowered or any(marker in lowered for marker in ABSTENTIONS)
    return bool(question.answer) and mentions(prediction, question.answer)


def score_arm(
    arm: str,
    contexts: Sequence[Context],
    questions: Sequence[Question],
    predictions: Mapping[str, str],
) -> tuple[float, Mapping[int, float]]:
    """Accuracy overall and per category, for one arm.

    A question with no prediction recorded counts as an empty prediction, which
    is an abstention -- correct on an adversarial question and wrong elsewhere.

    Returns:
        ``(accuracy, per_category)``. ``per_category`` holds only categories
        present in ``questions``.
    """
    del contexts  # the predictions already reflect what the arm was given
    scored = [(q.category, verdict(q, predictions.get(q.question_id, ""))) for q in questions]
    per: dict[int, float] = {}
    for number in sorted({c for c, _ in scored}):
        rows = [ok for c, ok in scored if c == number]
        per[number] = sum(1 for ok in rows if ok) / len(rows)
    accuracy = sum(1 for _, ok in scored if ok) / len(scored) if scored else 0.0
    return accuracy, per


def extraction_gap(ceiling: float, accuracy: float) -> float:
    """The reader's loss, not the memory's.

    Returns:
        ``ceiling - accuracy``, clamped at zero. It is not a constant across
        arms: it grows with the amount of context handed over, because a reader
        ranking four hundred candidates is choosing among four hundred
        distractors.
    """
    return max(0.0, ceiling - accuracy)


# --- group three: the bill ----------------------------------------------------


def hit_tokens(previous: str, current: str) -> int:
    """How much of ``current`` a prompt cache could read back from ``previous``.

    A cache is a **prefix** match, so this is the shared leading run and nothing
    else. A request that merely repeats text the previous one contained is not a
    hit unless it is at the front.
    """
    if not previous or not current:
        return 0
    shared = common_prefix(previous, current)
    return tokens_of(current[:shared]) if shared else 0


def price(requests: Sequence[Request], spec: Spec, *, basis: str) -> Bill:
    """What a run cost, on one of the two bases.

    ``basis="list"``: every prompt token is fresh at ``input_per_mtok``. No
    cache, no floor, no premium.

    ``basis="cached"``: for each request, if ``hit_tokens`` is **below**
    ``spec.cache_min_tokens`` the marker is ignored with no error -- count the
    whole request as fresh and record it as ``blocked``. Otherwise the hit is
    read at :data:`CACHE_READ` of the rate and the remainder is fresh. Fresh
    tokens on the cached basis cost :data:`CACHE_WRITE` times the rate, because
    writing an entry is what you are paying the premium for.

    Raises:
        ValueError: ``basis`` is neither ``"list"`` nor ``"cached"``.
    """
    if basis not in ("list", "cached"):
        raise ValueError(f"basis must be 'list' or 'cached', not {basis!r}")

    read_tokens = 0
    fresh_tokens = 0
    blocked = 0
    for request in requests:
        if basis == "list":
            fresh_tokens += request.prompt_tokens
            continue
        if request.hit_tokens < spec.cache_min_tokens:
            blocked += 1
            fresh_tokens += request.prompt_tokens
            continue
        read_tokens += request.hit_tokens
        fresh_tokens += max(0, request.prompt_tokens - request.hit_tokens)

    fresh_rate = spec.input_per_mtok * (CACHE_WRITE if basis == "cached" else 1.0)
    prompt_usd = (
        read_tokens / 1e6 * spec.input_per_mtok * CACHE_READ + fresh_tokens / 1e6 * fresh_rate
    )
    return Bill(
        basis=basis,
        read_tokens=read_tokens,
        fresh_tokens=fresh_tokens,
        blocked=blocked,
        prompt_usd=prompt_usd,
    )


def dominated(rows: Sequence[Row]) -> tuple[tuple[str, str], ...]:
    """Which arms are beaten outright, and by what.

    An arm is dominated when another is **at least as accurate and strictly
    cheaper**. Report the first such winner, taking rows in the order given, so
    the answer is deterministic.

    Returns:
        ``(loser, winner)`` pairs, in the order the losers appear.
    """
    out: list[tuple[str, str]] = []
    for loser in rows:
        for winner in rows:
            if winner.arm == loser.arm:
                continue
            if winner.accuracy >= loser.accuracy and winner.usd < loser.usd:
                out.append((loser.arm, winner.arm))
                break
    return tuple(out)


def crossing(store: Sequence[Point], long_context: Sequence[Point]) -> float | None:
    """The depth at which two cost curves meet.

    Walk the depths both curves share, in increasing order, and find the first
    adjacent pair where the sign of ``store - long_context`` changes (or is
    exactly zero at the earlier depth). Interpolate linearly between them.

    Returns:
        The crossing depth, or ``None`` if they never cross inside the measured
        range. ``None`` is not "they never cross" -- extrapolating is a separate
        question and a separate claim.
    """
    left = {p.depth: p.usd for p in store}
    right = {p.depth: p.usd for p in long_context}
    shared = sorted(set(left) & set(right))
    for position in range(len(shared) - 1):
        first, second = shared[position], shared[position + 1]
        before = left[first] - right[first]
        after = left[second] - right[second]
        if before == 0:
            return float(first)
        if (before < 0 <= after) or (before > 0 >= after):
            return first + (second - first) * abs(before) / (abs(before) + abs(after))
    return None
