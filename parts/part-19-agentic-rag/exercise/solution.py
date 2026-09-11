"""Exercise 19 -- the reference answer.

Generated from `starter.py` by substituting bodies, so the signatures and the
docstrings cannot drift from the file the learner edits. `make grade-solution`
runs the grader against this, which is the only thing that stops the exercise
rotting into unsolvable.

Original brief:

Exercise 19 -- make the loop earn its cost.

Fifteen functions. Not one of them needs a model, a key or a network, and that
is the point rather than a limitation: what a retrieval loop can possibly win is
settled by the corpus before the loop exists, what it costs is settled by its
constructor before the first token, and both are arithmetic.

    make grade PART=part-19-agentic-rag

Read `fixtures.py` for the records these take and return, and for `holds` and
`placeholders`, which are given to you -- the exercise is what a decision buys
and charges, not how to match a token boundary.

The last three are the ones the rest are for. Given a single-shot arm and two
loops that answered the same questions, say whether deciding bought anything,
say what it cost, and be able to point at the column that says why the question
is harder than it looks.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from fixtures import (
    EVIDENCE,
    POLICIES,
    TEMPLATES,
    Arm,
    Case,
    Confusion,
    Cost,
    Reach,
    holds,
    placeholders,
)

# --- group one: what there is to win ------------------------------------------


def classify(reach: Reach) -> str:
    """Which of :data:`KINDS` this question is, from what reaches its answer.

    ``"single"`` when the first narrow retrieval already holds it -- a loop can
    only lose here, because every extra decision is a chance to reject a context
    that was fine. ``"join"`` when it does not and a second query does.
    ``"absent"`` when nothing does.

    Note the order matters: a question the narrow retrieval answers is
    ``single`` even though a second query would also answer it.

    Args:
        reach: What reached this question's answer.

    Returns:
        One of ``"single"``, ``"join"``, ``"absent"``.
    """
    if reach.narrow:
        return "single"
    return "join" if reach.second else "absent"


def ceiling(reaches: Sequence[Reach]) -> float:
    """The share of the set a second retrieval could possibly improve.

    Part 10's rule, unchanged for a loop: a reranker is worth exactly the
    headroom the retriever left it, and so is a second retrieval. This is a
    property of the corpus and the retriever, not of the loop, so it can be
    computed before the loop is written -- and if it is zero, the loop's budget
    is free money.

    Args:
        reaches: One row per question.

    Returns:
        Share of questions in the ``join`` class. ``0.0`` for an empty sequence.
    """
    if not reaches:
        return 0.0
    return sum(1 for row in reaches if classify(row) == "join") / len(reaches)


def also_wider(reaches: Sequence[Reach]) -> int:
    """How many of the ``join`` questions one **wider** retrieval also reaches.

    The column that turns *"the loop helps"* into *"the loop helps, and so does
    a bigger k, for one call instead of three"*. Without it the headroom reads
    as the loop's, and most of it is not.

    Args:
        reaches: One row per question.

    Returns:
        Count of rows that are ``join`` and whose ``wider`` is true.
    """
    return sum(1 for row in reaches if classify(row) == "join" and row.wider)


# --- group two: the grader is a classifier ------------------------------------


def confuse(grader: Callable[[str, str], bool], cases: Sequence[Case]) -> Confusion:
    """Run a grader over labelled contexts and count its four outcomes.

    Args:
        grader: Takes ``(question, context)`` and returns whether the context is
            good enough to answer from.
        cases: The labelled pairs. Include the ones it gets wrong: a set of only
            the contexts a grader was tuned on measures the choice of cases.

    Returns:
        A :class:`Confusion` keyed ``(case.gold, what the grader said)``.
        Missing combinations are simply absent from ``counts``.
    """
    counts: dict[tuple[bool, bool], int] = {}
    for case in cases:
        key = (case.gold, bool(grader(case.question, case.context)))
        counts[key] = counts.get(key, 0) + 1
    return Confusion(counts)


def false_accept_rate(confusion: Confusion) -> float:
    """Of the contexts that **cannot** answer, the share graded relevant.

    The expensive direction: the loop answers from a context that does not hold
    the answer, and the answer is fluent and wrong. An accuracy number hides
    this whenever most retrievals are fine.

    Returns:
        ``0.0`` when nothing in the set was unanswerable.
    """
    cannot = confusion.get(False, True) + confusion.get(False, False)
    return confusion.get(False, True) / cannot if cannot else 0.0


def false_reject_rate(confusion: Confusion) -> float:
    """Of the contexts that **can** answer, the share graded irrelevant.

    The cheap direction, and it is not free: it buys a rewrite, another
    retrieval and another pass through the answerer, and a rewrite can retrieve
    worse than what it replaced.

    Returns:
        ``0.0`` when nothing in the set was answerable.
    """
    can = confusion.get(True, True) + confusion.get(True, False)
    return confusion.get(True, False) / can if can else 0.0


def retry_rate(confusion: Confusion) -> float:
    """The share of contexts this grader sends back for another attempt.

    The number a cost model needs, and note where it lives: a loop's bill is
    decided by a classifier several files away from anything called a budget.

    Returns:
        ``0.0`` for an empty confusion.
    """
    rejected = confusion.get(True, False) + confusion.get(False, False)
    return rejected / confusion.total if confusion.total else 0.0


def priced(confusion: Confusion, *, retry: int, wrong: int) -> int:
    """What this grader's mistakes cost, in tokens.

    A confusion matrix has no units, and the two errors are not symmetric --
    which is the whole reason to write the prices down. A false reject costs one
    trip round the loop; a false accept costs a wrong answer, and only you know
    what that is worth.

    Args:
        confusion: The grader's counts.
        retry: Tokens one rejected context costs.
        wrong: Tokens one wrong answer costs.

    Returns:
        The total.
    """
    return confusion.get(True, False) * retry + confusion.get(False, True) * wrong


# --- group three: what the shape costs, before it runs ------------------------


def calls_for(cap: int) -> int:
    """Model calls a grade-and-rewrite loop makes at its worst case.

    One grade per attempt, one rewrite per retry, one answer at the end. Writing
    it out is the point: published cost comparisons of agentic RAG count
    *retrievals*, and a retrieval is the cheap half.

    Args:
        cap: Most retrievals the loop may make, at least 1.

    Raises:
        ValueError: ``cap`` is below 1.
    """
    if cap < 1:
        raise ValueError(f"a loop makes at least one retrieval, got a cap of {cap}")
    return cap + (cap - 1) + 1


def passage_sends(k: int, cap: int, policy: str) -> int:
    """Times a passage appears in some prompt, summed, at the worst case.

    **This is what the bill is for.** A retrieval happens once; the passages it
    returned are re-sent on every call after it that carries any. Each grade
    call carries the context it is grading and the answer call carries the final
    one. The rewrite call carries nothing, because the shipped rewrite template
    has no slot for passages.

    Under ``"replace"`` every grade carries ``k`` and so does the answer, which
    is linear in the cap. Under ``"accumulate"`` grade *j* carries ``j * k`` and
    the answer carries ``cap * k``, which is quadratic.

    Args:
        k: Passages per retrieval.
        cap: Most retrievals, at least 1.
        policy: One of :data:`POLICIES`.

    Raises:
        ValueError: ``cap`` is below 1, or ``policy`` is not a known policy.
    """
    if cap < 1:
        raise ValueError(f"a loop makes at least one retrieval, got a cap of {cap}")
    if policy not in POLICIES:
        raise ValueError(f"policy must be one of {POLICIES}, got {policy!r}")
    if policy == "accumulate":
        graded = sum(j * k for j in range(1, cap + 1))
        return graded + cap * k
    return cap * k + k


def wide_cost(cost: Cost) -> float:
    """Prompt tokens for one wide call: one call, the wide context, every time.

    The arm that does not decide. It pays for the wide context on every
    question, including the ones a narrow retrieval would have settled.
    """
    return float(cost.overhead + cost.wide * cost.passage)


def loop_cost(cost: Cost, retry_rate_: float) -> float:
    """Expected prompt tokens for the loop at a given per-attempt retry rate.

    Model it as a truncated geometric over the attempt count: the loop retries
    with probability ``retry_rate_`` after each attempt and the cap absorbs the
    tail. For a run that made ``a`` attempts, the calls are
    ``a + (a - 1) + 1`` and the passage tokens are what
    :func:`passage_sends` gives for that ``a``.

    Compute it by summing over the attempt-count distribution rather than
    plugging an average attempt count into the formula: the accumulating branch
    is quadratic in attempts, and the average of a quadratic is not the
    quadratic of an average.

    Args:
        cost: The measured inputs.
        retry_rate_: Share, between 0 and 1.

    Raises:
        ValueError: ``retry_rate_`` is not between 0 and 1.
    """
    if not 0.0 <= retry_rate_ <= 1.0:
        raise ValueError(f"a retry rate is a share, got {retry_rate_}")
    weights = [retry_rate_**i * (1.0 - retry_rate_) for i in range(cost.cap - 1)]
    weights.append(retry_rate_ ** (cost.cap - 1))
    policy = "accumulate" if cost.accumulate else "replace"
    total = 0.0
    for index, weight in enumerate(weights):
        attempts = index + 1
        calls = calls_for(attempts)
        sends = passage_sends(cost.k, attempts, policy)
        total += weight * (calls * cost.overhead + sends * cost.passage)
    return total


def crossing(cost: Cost) -> float | None:
    """The retry rate at which the loop and one wide call cost the same.

    Below it the loop is cheaper; above it one wide call is. The surprise is
    which side is which: **the loop wins when it is rarely needed**, because
    what it buys is the right not to pay for a wide context on the questions
    that did not want one -- and it spends a whole call to find out.

    Return ``None`` when one arm is cheaper at every rate. That happens, and
    reporting it as ``0.0`` would claim a crossing that is not there.

    A bisection is fine and is what the library does: ``loop_cost`` rises with
    the retry rate but is quadratic in the attempt count, so there is no line to
    invert.
    """
    low = loop_cost(cost, 0.0) - wide_cost(cost)
    high = loop_cost(cost, 1.0) - wide_cost(cost)
    if low == high or (low > 0.0) == (high > 0.0):
        return None
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2.0
        if (loop_cost(cost, mid) - wide_cost(cost) > 0.0) == (high > 0.0):
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2.0


# --- group four: what the run broke, and what may be compared -----------------


def broken_links(context: str, links: Sequence[str]) -> tuple[str, ...]:
    """Which links of a multi-hop answer the final context does not carry.

    A two-hop question names one thing and asks about another. A context holding
    only the far end produces the right figure with nothing tying it to the
    question -- right, and ungrounded. Part 10 drew this line after the answer
    existed; here it is drawn before the reader is called, which is cheaper and
    blames the right component.

    Use :func:`holds`, not ``in``.

    Args:
        context: The assembled context.
        links: The chain, near end first.

    Returns:
        The missing links, in the order given. Empty when the chain is whole.
    """
    return tuple(link for link in links if not holds(context, link))


def comparable(left: Arm, right: Arm) -> str:
    """Whether two arms' rows may be averaged into one table, and why not.

    Three refusals, and the third is this part's:

    * **budget** -- ``k * retrievals``. An arm that retrieves three times at
      ``k=5`` has read fifteen passages, and its honest baseline is one call at
      fifteen, not at five. Without this column the headline is a context-budget
      comparison wearing an agency costume.
    * **bound** -- refuse on the *unit* only. ``"1 retrieval"`` against
      ``"2 retrievals"`` is the treatment; ``"2 retrievals"`` against
      ``"3 steps"`` is an ambiguity, and the reading that flatters the candidate
      is the one everybody picks. Compare the last word, ignoring a plural.
    * **tools** -- one arm can call a tool and the other cannot. Part 14 found
      three of four patterns scoring 0/5 on lookup tasks for want of a tool
      loop; that is a wiring fact, not a result.

    Returns a string rather than a bool because the right answer is usually
    "compare them anyway and put this in the caption".

    Returns:
        ``"comparable"``, or the reasons joined by ``"; "``, in the order above.
    """
    reasons: list[str] = []
    if left.budget != right.budget:
        reasons.append(f"different passage budgets ({left.budget} against {right.budget})")
    if _unit(left.bound) != _unit(right.bound):
        reasons.append(f"bounds in different units ({left.bound} against {right.bound})")
    if left.tools != right.tools:
        reasons.append("one arm can call a tool and the other cannot")
    return "; ".join(reasons) if reasons else "comparable"


def blind_to(name: str) -> tuple[str, ...]:
    """Which of :data:`EVIDENCE` a rewrite template has **no slot for**.

    A structural measurement, in the sense Parts 17 and 18 settled: a field a
    template cannot carry is not something you fix by writing the prompt more
    carefully. And it has a mechanical consequence -- a template whose only slot
    is ``question`` is a constant function of the attempt, so a deterministic
    rewriter re-issues one query until the cap stops it and the loop terminates
    by exhaustion rather than by converging.

    Args:
        name: A key of :data:`TEMPLATES`.

    Returns:
        The missing fields, in :data:`EVIDENCE` order.

    Raises:
        KeyError: No template by that name.
    """
    template = TEMPLATES[name]
    have = placeholders(template)
    return tuple(field for field in EVIDENCE if field not in have)


def _unit(bound: str) -> str:
    """The unit a bound is expressed in, ignoring a plural.

    One retrieval against two is the treatment; two retrievals against three
    steps is an ambiguity, and only the second is worth refusing.
    """
    word = bound.rsplit(" ", 1)[-1] if " " in bound else bound
    return word[:-1] if word.endswith("s") else word
