"""Exercise 22 -- four kinds of memory, and the bill for each.

Thirteen functions in three groups. Not one of them needs a model, a key, a
network or anything installed: every number in this part is arithmetic over a
conversation, a threshold table and a labelled set.

    make grade PART=part-22-agent-memory

**Group one -- what reaches the model.** Four policies behind one interface, the
retention each of them gives, and the ceiling that follows. A fact is in the
request or it is not, and that is set membership rather than an opinion.

**Group two -- what it costs.** A prompt cache is a prefix match, so whether a
policy caches is decidable from the requests it produced. Then the write side,
which every source in the pool leaves out.

**Group three -- whether the instruments are sound.** A cosine threshold decides
which contradictions a store can see. A recency term decides whether a score is
about the episode or about the store. A grader is a classifier, for the eighth
time in this curriculum.

Read ``fixtures.py`` for the records these take and return. ``normalise``,
``tokens_of``, ``cohen_kappa`` and ``similarity`` are given -- the exercise is
the memory, not notation folding or chance correction.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from fixtures import (
    CACHE_READ,  # noqa: F401 - 0.1x the input rate
    CACHE_WRITE,  # noqa: F401 - 1.25x for a five-minute entry
    CONTRADICTION_FROM,
    DUPLICATE_AT,
    Band,
    Case,
    Cost,
    Episode,
    Fact,
    Keep,
    Request,
    Row,
    Score,
    Spec,
    Turn,
    Verdict,
    cohen_kappa,  # noqa: F401 - chance-corrected agreement
    normalise,  # noqa: F401 - notation folded, wording untouched
    similarity,  # noqa: F401 - a recorded cosine, raises on a miss
    tokens_of,  # noqa: F401 - the character estimate
)

# --- group one: what reaches the model ----------------------------------------


def full_buffer(turns: Sequence[Turn]) -> tuple[Turn, ...]:
    """Every turn observed so far. The naive baseline on tokens.

    It is ``O(T**2)`` over a conversation because the whole history is re-sent
    every turn -- and it is the *best* policy for a prompt cache, because nothing
    before the newest turn ever moves. Group two is where those two facts meet.
    """
    raise NotImplementedError


def sliding_window(turns: Sequence[Turn], window: int) -> tuple[Turn, ...]:
    """The last ``window`` **messages**, oldest of them first.

    The audited implementation is ``deque(maxlen=window)``. Two of its properties
    survive here on purpose: an odd ``window`` splits a user/assistant pair, and
    eviction is from the *front*, which is where a conversation states its facts.

    Raise ``ValueError`` for a window below one.
    """
    raise NotImplementedError


def token_window(turns: Sequence[Turn], budget_tokens: int) -> tuple[Turn, ...]:
    """The longest suffix whose rendered text fits ``budget_tokens``.

    Technique 05 replaces the message count with a token budget and calls the
    count a poor proxy. Measure ``tokens_of`` over the rendered turns joined by
    newlines, and drop from the front until it fits.

    The audited loop is ``while total > limit and len(messages) > 1``, so a single
    message larger than the budget is left in place and the request goes out
    **over budget with no error**. Raise ``ValueError`` instead, naming the turn
    and both numbers.
    """
    raise NotImplementedError


def summary_buffer(
    turns: Sequence[Turn],
    summaries: Mapping[str, str],
    *,
    every: int = 8,
    keep: int = 6,
) -> tuple[str, tuple[Turn, ...]]:
    """Fold the pending turns into a summary every ``every``, keep the last ``keep``.

    Walk the turns in order. Append each to a pending list; when the pending list
    reaches ``every + keep``, fold everything except the last ``keep`` into the
    summary and keep the rest pending. The summary for a fold is
    ``summaries[f"{first.index}-{last.index}"]`` -- raise ``KeyError`` on a miss
    rather than inventing one.

    Returns the current summary (``""`` before the first fold) and the pending
    turns, which are what goes into the request verbatim.

    The summary replaces the previous one: the audited summariser is handed the
    old summary *and* the new turns, so a fact stated once has to survive every
    fold between then and now. :func:`folds` counts them.
    """
    raise NotImplementedError


def folds(*, turns: int, every: int, keep: int) -> int:
    """How many times a rolling summary is re-summarised over ``turns`` turns.

    This is the **exponent**. If one fold keeps a given fact with probability
    ``p``, the fact survives to the end with ``p ** folds``, and ``folds`` grows
    with the conversation. Part 12 found the same shape in a two-hop join and the
    remedy is the same: report the per-step number and the power, never only the
    end-to-end rate.

    Raise ``ValueError`` for ``every`` below one or negative ``keep``/``turns``.
    """
    raise NotImplementedError


def reachable(context: str, facts: Sequence[Fact]) -> tuple[str, ...]:
    """The ``fact_id``s whose ``answer`` is in ``context``, in the order given.

    **Match on token boundaries, not substrings.** A plain ``in`` finds ``47``
    inside ``18,470`` and ``400`` inside ``18,400``, so a recall check built on it
    passes inventions it should catch. Fold notation with ``normalise`` first so
    ``18,400`` matches ``£18,400``, then require a non-word character (or a
    string edge) either side of the match.

    This is the ceiling. Any measured recall above it is a leak -- the reader
    answered from the question, from the system prompt, or from knowing the
    world -- and a recall rate published without its ceiling cannot say which.
    """
    raise NotImplementedError


# --- group two: what it costs -------------------------------------------------


def common_prefix(left: str, right: str) -> int:
    """Characters shared from the start. What a prompt cache can actually read.

    A cache hit is a prefix match over the serialised request, so this is the
    measurement rather than a proxy for it. Comparing two requests by *length*,
    or by whether the policy's name contains the word "buffer", gets the answer
    wrong for exactly the policies worth comparing.
    """
    raise NotImplementedError


def cache_reads(requests: Sequence[Request], spec: Spec) -> tuple[int, ...]:
    """Tokens each request can read back from the previous one's cache.

    The common prefix with the **previous** request, in tokens -- and ``0`` when
    that prefix is shorter than ``spec.cache_min_tokens``, because below the floor
    a ``cache_control`` marker is ignored with no error at all. The first request
    reads nothing.

    This is where the whole comparison turns. A policy that evicts from the front
    has a prefix that moves every turn, so its *possible* hit rate can be 0.8 and
    its *realised* one exactly 0.000.
    """
    raise NotImplementedError


def price(
    requests: Sequence[Request],
    spec: Spec,
    *,
    basis: str = "cached",
    answer_tokens: int = 120,
) -> Cost:
    """Price a run, with the cache or without it.

    ``basis`` is ``"cached"`` or ``"list"``; raise ``ValueError`` for anything
    else. On ``"cached"``, the tokens :func:`cache_reads` allows are charged at
    ``input_per_mtok * CACHE_READ`` and everything else at
    ``input_per_mtok * CACHE_WRITE``; ``floor_blocked`` counts the requests whose
    prefix was below the floor. On ``"list"`` nothing is read and everything is
    charged at the plain input rate.

    Each request also pays ``answer_tokens`` of output at ``output_per_mtok``, and
    its maintenance tokens at the plain input and output rates -- a maintenance
    call is a one-off and caches nothing.

    Run it both ways. Ordering the policies by ``prompt_tokens`` and ordering them
    by ``controlled_usd`` are different orderings, and the second one is the bill.
    """
    raise NotImplementedError


def earns_its_keep(store: Cost, baseline: Cost, *, names: tuple[str, str]) -> Keep:
    """Put a store's read-side saving against its write-side cost.

    ``saved_usd`` is the baseline's prompt bill minus the store's -- negative when
    the injected memory is larger than the history it replaced, which happens
    whenever the baseline caches and the store does not.

    Raise ``ValueError`` when the two were priced on different bases. A store
    compared against a cached baseline and priced at list is a comparison with
    the answer built in.
    """
    raise NotImplementedError


# --- group three: whether the instruments are sound ---------------------------


def band(
    pairs: Sequence[tuple[str, str]],
    *,
    duplicate_at: float = DUPLICATE_AT,
    contradiction_from: float = CONTRADICTION_FROM,
) -> Band:
    """Which labelled conflicts a threshold pair can and cannot see.

    At or above ``duplicate_at`` the store calls the pair a duplicate, bumps the
    **stale** fact's confidence and never runs the conflict test -- that bucket is
    ``absorbed``, and it is the dangerous one. Inside the band the test runs:
    ``checked``. Below it the two are stored side by side as unrelated:
    ``distant``.

    Use the given :func:`similarity`. Preserve the input order in each bucket.
    """
    raise NotImplementedError


def classify(
    statement: str,
    stored: Mapping[str, str],
    *,
    conflicts: Sequence[tuple[str, str]],
    duplicate_at: float = DUPLICATE_AT,
    contradiction_from: float = CONTRADICTION_FROM,
) -> Verdict:
    """The audited store's three-way decision, with ``checked`` made explicit.

    ``stored`` maps a fact id to its text. Find the single most similar stored
    statement. At or above ``duplicate_at`` return ``"duplicate"`` with
    ``checked=False`` -- the early return, and nothing below that line ever runs
    for the statements most similar to what is already there. Inside the band,
    consult ``conflicts`` (pairs either way round) and return ``"contradiction"``
    or ``"new"`` with ``checked=True``. Below the band return ``"new"`` with
    ``checked=False``.

    With nothing stored, return ``Verdict("new", None, 0.0, False)``.
    """
    raise NotImplementedError


def recency(episodes: Sequence[Episode], *, mode: str = "index") -> tuple[float, ...]:
    """Recency per episode, either way, so the difference is a number.

    ``"index"`` reproduces the audited scorer: position in the list divided by
    ``len - 1`` (and ``1`` when there is one episode). The oldest is always
    exactly 0.0 and the newest always exactly 1.0, **whatever the real gap**, and
    every score changes when an episode is appended.

    ``"time"`` reads the clock the episode already carries: ``0.5 ** (age / 20)``
    where age is the newest ``at`` minus this one's. Then an episode's recency is
    a property of the episode.

    Raise ``ValueError`` for any other mode. Return ``()`` for no episodes.
    """
    raise NotImplementedError


def drift(episodes: Sequence[Episode], *, position: int, added: int, mode: str) -> float:
    """How far an episode's recency moves when unrelated episodes are stored.

    Append ``added`` episodes **at the same clock reading as the newest**, so no
    time has passed and nothing about how recent the watched episode is has
    changed. Return the absolute change in ``recency(...)[position]``.

    A score that moves anyway is scoring the size of the store, and cannot be
    thresholded or compared across sessions. Part 08's rule, one altitude up.

    Raise ``ValueError`` for no episodes or a position outside the range.
    """
    raise NotImplementedError


def score_grader(cases: Sequence[Case], *, grader: str = "lexical", layer: str = "all") -> Score:
    """Score a grader against labelled answers, on one layer at a time.

    Three graders, all of which you have already written or been given:
    ``"lexical"`` is :func:`reachable`'s token check applied to one answer and one
    token; ``"always-recalled"`` and ``"always-forgotten"`` are the two constants
    that bracket the table.

    ``layer`` is ``"verbatim"``, ``"paraphrase"`` or ``"all"``. Raise
    ``ValueError`` for an unknown grader or layer, and for a layer with no cases.

    Report the kappa, not the accuracy: on this set a constant scores about 0.5
    accuracy and exactly 0.0 kappa, and only one of those numbers has noticed.
    """
    raise NotImplementedError


def dominated(rows: Sequence[Row]) -> tuple[tuple[str, str], ...]:
    """Pairs ``(loser, winner)`` where the winner is cheaper **and** no less complete.

    The honest form of "which policy should I use". A policy that is cheaper and
    reaches fewer facts has not won anything; it has made a trade, and the trade
    is the reader's to make. What would settle the question is a policy that
    dominates.

    Sort the result by loser then winner, so a table is stable.
    """
    raise NotImplementedError
