"""Exercise 12 -- the graph, the walk, and the decision about which arm. Edit this file.

Twelve functions in five groups.

**Identity.** Two surface forms are one entity or they are two, and no rule
knows which without being told some of it. Normalise, resolve, and score the
resolver *in both directions*, because a missed merge and a false merge cost
completely different things.

**The graph.** Adjacency, a bounded walk, and the linker that decides where a
walk starts. The linker is the one people get wrong: a substring match links
``SKU-0907`` out of ``SKU-09077`` and a walk from the wrong seed answers a
question about something else.

**The join.** Rank the passages a walk crossed, and then the function that
matters more: find the *edge* that answers. A join's answer sentence is by
construction the sentence least like the question, so anything that ranks text
by similarity to the query returns the wrong end of the edge.

**Communities.** Modularity, and the property check that finds the communities a
greedy algorithm returns that are internally disconnected.

**The decision.** A structured query over the edges, and a router scored as the
classifier it is -- both error rates, and a cost that counts a misroute twice.

Nothing here calls a model, opens a socket or reads the environment. Every check
takes its facts as arguments.

Run `make grade PART=part-12-graph-rag` to see how you are doing.
"""

from __future__ import annotations

import re  # noqa: F401 - you will want it for `link` and `normalise_entity`
from collections import deque  # noqa: F401 - and this for the two walks
from collections.abc import Mapping, Sequence

from fixtures import Resolved, Routing

from fsllm.chunk import Chunk
from fsllm.graph import Edge, Mention, Triple

__all__ = [
    "aggregate_rows",
    "answer_edge",
    "build_adjacency",
    "internally_split",
    "link",
    "local_rank",
    "modularity",
    "neighbours",
    "normalise_entity",
    "resolve_entities",
    "score_extraction",
    "score_resolution",
    "score_router",
]

ROUTES = ("vector", "graph", "aggregate")
"""The three arms. Closed, and small enough to label by hand."""


# --- your work: identity ------------------------------------------------------


def normalise_entity(text: str, *, strip_variant: bool = False) -> str:
    """The key two surface forms share when they are the same thing.

    Four rules, in this order:

    1. Strip the ends, collapse runs of whitespace to one space, lowercase.
    2. Drop a leading ``"the "``. This corpus writes "The Northgate HDMI Cable
       2m carries..." in one place and "Northgate HDMI Cable 2m" in another.
    3. Drop a trailing company-form suffix -- ``ltd``, ``ltd.``, ``limited``,
       ``plc``, ``inc``, ``inc.``, ``llc``, ``group``, ``co``, ``co.`` -- with
       or without a comma before it. This one **is** right: two documents
       writing "Meridian Components Ltd" and "Meridian Components" mean one
       company, and a graph that keeps them apart never makes the join.
    4. If ``strip_variant``, also drop a trailing size or variant token: a
       number with an optional unit (``mm``, ``cm``, ``m``, ``k``, ``p``,
       ``gb``, ``w``), or one of ``single``, ``dual``, ``heavy``, ``quad``,
       ``wired``, ``wireless``.

    Rule four is **wrong on this corpus** and the flag exists so the exercise can
    price the mistake rather than assert it. It raises resolution recall to
    1.000 and merges twenty-four products into fourteen, which is how a graph
    comes to hold two prices for one SKU.

    Args:
        text: A surface form as a document spells it.
        strip_variant: Apply rule four. Leave it off.

    Returns:
        The key. Empty input gives an empty key, which matches nothing.
    """
    raise NotImplementedError


def resolve_entities(
    mentions: Sequence[Mention],
    *,
    aliases: Mapping[str, str] | None = None,
    strip_variant: bool = False,
) -> dict[str, str]:
    """Map every surface form seen to the entity key it belongs to.

    Two rules, in order:

    1. **A declared alias wins.** ``aliases`` maps a surface form to a key. This
       is where knowledge that cannot be derived goes -- that "the Scottish
       Highlands" and "the Scottish Highlands and Islands" are one destination
       is a fact about the world, not about the strings. Match an alias on the
       *normalised* form, so a declaration does not have to repeat every
       capitalisation.
    2. **Otherwise the normalised form is the key.**

    Nothing else merges. No edit distance and no embedding similarity: both
    trade a missed merge for a false one at a threshold nobody can set without
    labels, which is what :func:`score_resolution` is for.

    Args:
        mentions: Every surface form found, with its span.
        aliases: Surface form to entity key, applied before normalisation.
        strip_variant: Passed to :func:`normalise_entity`.

    Returns:
        Surface form to key, including the normalised form of each surface as a
        key of its own so a later lookup can go either way. A mention whose key
        normalises to the empty string is skipped.
    """
    raise NotImplementedError


def score_resolution(
    pairs: Sequence[tuple[str, str, bool]],
    canonical: Mapping[str, str],
) -> Resolved:
    """Score a resolution against labelled pairs.

    ``pairs`` is ``(left, right, same)``, where ``same`` is a person's judgement
    about the world. It has to be: no normalisation rule knows that "Meridian
    Components" and "Meridian Logistics" are two companies while "Meridian
    Components Ltd" and "Meridian Components" are one.

    A pair naming a surface form ``canonical`` has never seen counts as **not
    merged**. That is the correct reading rather than a convenience: an entity
    that was never extracted cannot be joined to anything.

    Look a surface up directly first, then by its normalised form, so a label
    written in a capitalisation the corpus did not use still resolves.

    Returns:
        A :class:`fixtures.Resolved` holding the four counts. Its rates are
        computed for you -- but read the ``false_merge_rate`` denominator before
        you trust one you compute elsewhere.
    """
    raise NotImplementedError


# --- your work: the graph -----------------------------------------------------


def build_adjacency(edges: Sequence[Edge]) -> dict[str, list[int]]:
    """Entity key to the indices of the edges touching it.

    Indices rather than edges, so the walk can deduplicate what it has crossed
    without comparing objects. An edge whose two ends are the same key is
    recorded once, not twice.

    Traversal is undirected -- a join does not care which way the sentence was
    phrased -- so both ends of every edge get an entry.
    """
    raise NotImplementedError


def neighbours(
    edges: Sequence[Edge],
    adjacency: Mapping[str, Sequence[int]],
    seeds: Sequence[str],
    hops: int,
) -> dict[str, int]:
    """Every key within ``hops`` of any seed, mapped to its distance.

    Breadth-first from every seed at once, so a key reachable from two seeds
    gets the shorter distance. Each seed is in the result at distance zero,
    which is what makes a one-hop walk include the seed's own relations.

    A seed the graph does not hold -- one with no entry in ``adjacency`` -- is
    skipped rather than returned at distance zero. Returning a distance for an
    entity that is not there makes an empty walk look like a successful one.
    """
    raise NotImplementedError


def link(question: str, surfaces: Mapping[str, str], *, min_chars: int = 4) -> list[str]:
    """The entity keys a question actually names, in the order they appear.

    Three rules and the first one is the one that matters:

    1. **Match on token boundaries, never on substrings.** A plain ``in`` links
       ``SKU-0907`` out of the string ``SKU-09077``, and a walk from the wrong
       seed returns a confident answer about something else. This is the rule
       from :func:`fsllm.rag.fact_in`, for the same reason.
    2. **Longest surface form first, and consume what matches.** Once "Northgate
       HDMI Cable 2m" has matched, the shorter "Northgate HDMI Cable" must not
       also match inside it.
    3. Ignore surface forms shorter than ``min_chars``. Two-character nodes
       match everywhere and link nothing useful.

    Matching is case-insensitive. A key that matches twice appears once.

    Args:
        question: What was asked.
        surfaces: Surface form to entity key. Several forms may share a key.
        min_chars: The floor on a surface form's length.

    Returns:
        Entity keys, ordered by where their surface form appears in the
        question.
    """
    raise NotImplementedError


# --- your work: the join ------------------------------------------------------


def local_rank(
    edges: Sequence[Edge],
    reached: Mapping[str, int],
    chunks: Sequence[Chunk],
    *,
    k: int,
) -> list[Chunk]:
    """Rank the passages a walk crossed, nearest edges first.

    An edge counts when the walk reached **both** of its endpoints; an edge with
    one foot outside was never crossed. It contributes to the chunk holding its
    span -- the chunk of the same document with the **greatest character
    overlap** with ``[edge.start, edge.end)``. A chunk's score is the sum over
    the edges it holds of ``1 / (1 + distance)``, where distance is the smaller
    of the two endpoints' distances from a seed.

    So a chunk near a seed outranks one far from it, and a chunk holding two
    relevant relations outranks one holding one.

    An edge whose document has no chunk covering its span contributes nothing
    rather than raising: a graph and a chunking can disagree, and a walk that
    dies because of it is worse than one that returns less.

    Ties break on ``(doc_id, start)`` so two runs give the same list.

    Note these scores are **not comparable to a cosine similarity** and not
    comparable across questions -- Part 08's rule about thresholds applies here
    too.

    Returns:
        At most ``k`` chunks, best first.
    """
    raise NotImplementedError


def answer_edge(
    edges: Sequence[Edge],
    reached: Mapping[str, int],
    predicate: str,
) -> Edge | None:
    """The edge that answers, or ``None``.

    This is the function the part is about, and the reason it exists is a
    measurement. A reader that returns the context sentence most like the
    question cannot answer a join: ask "which certification covers SKU-3383" and
    the context holds both "It is stocked as SKU-3383 and sells for 19.50
    pounds" and "Halloway Precision holds certification BS-6218". The first
    shares two tokens with the question and the second shares one, so a
    similarity-ranked reader returns the price. **Any** component that scores
    passages against the query inherits that, a cross-encoder included.

    What the graph knows and the passage does not is which edge was crossed.

    Among the edges carrying ``predicate`` whose **both** endpoints the walk
    reached, return the one **farthest** from a seed -- measured as the larger of its two
    endpoints' distances. The far end of the walk is the end the question did
    not name, which is where the answer is. Ties go to the earlier edge, so two
    runs agree.

    Returns:
        The edge, or ``None`` when the walk crossed no edge with that predicate.
        ``None`` is a real answer: it is what tells a caller to fall back to the
        reader it had before.
    """
    raise NotImplementedError


# --- your work: communities ---------------------------------------------------


def modularity(edges: Sequence[Edge], assignment: Mapping[str, int]) -> float:
    """Newman-Girvan modularity of a partition.

    The fraction of edge weight inside communities, minus what a random graph
    with the same degrees would have had:

        Q = sum over communities of  ( in[c] / 2m ) - ( tot[c] / 2m ) ** 2

    where ``2m`` is the sum of all weighted degrees, ``tot[c]`` is the sum of
    the degrees of ``c``'s members, and ``in[c]`` counts each edge inside ``c``
    **twice** -- once from each end -- which is what makes the two terms
    commensurable.

    Build the weights first: collapse parallel edges into a weight, because two
    documents stating one relation twice is stronger evidence for that link.
    Skip an edge whose two ends are the same key. A key with no assignment
    contributes nothing.

    An empty graph scores 0.0 rather than raising.
    """
    raise NotImplementedError


def internally_split(
    edges: Sequence[Edge],
    adjacency: Mapping[str, Sequence[int]],
    assignment: Mapping[str, int],
) -> tuple[int, ...]:
    """Community ids whose members are **not connected to each other**.

    The property check, and it is a handful of lines. A community is a claim
    that these nodes belong together; a community whose induced subgraph is in
    two pieces is a claim with no evidence for half of it. Greedy modularity
    maximisation produces them -- a node gets moved out from between the two
    halves it was holding together and nothing ever checks -- and every unit
    test on a modularity function passes anyway.

    For each community, walk it using only edges whose **both** ends are inside
    that community. If the walk does not reach every member, the community is
    split.

    A community of fewer than two members is never split.

    Returns:
        The ids, sorted.
    """
    raise NotImplementedError


# --- your work: the decision --------------------------------------------------


def aggregate_rows(
    edges: Sequence[Edge],
    predicate: str,
    *,
    subject: str | None = None,
    obj: str | None = None,
) -> list[tuple[str, str]]:
    """The distinct relations matching a query, as ``(subject, object)`` labels.

    This is the structured half of the part: "how many SKUs does Meridian
    supply" has no answer in any passage, because the number is a property of
    the collection. Counting the rows this returns is the answer.

    Filter on ``predicate``, and on ``subject`` and ``obj`` when given -- both
    matched against the edge's **keys**, not its labels, so a query naming
    "meridian" reaches an edge written "Meridian Components Ltd".

    Deduplicate on the ``(subject key, object key)`` pair: one relation stated in
    two documents is one row, and counting it twice inflates every aggregate the
    corpus repeats itself in.

    Return the rows as display labels -- ``subject_label`` and ``object_label``,
    falling back to the keys when a label is empty -- sorted, so two runs agree.
    """
    raise NotImplementedError


def score_router(
    cases: Sequence[tuple[str, str]],
    costs: Mapping[str, float],
) -> Routing:
    """Score routing decisions as the classifier they are.

    Args:
        cases: ``(gold, predicted)`` per question, both in :data:`ROUTES`.
        costs: Relative cost of answering on each arm.

    Fill in every field of :class:`fixtures.Routing`:

    * ``confusion`` -- ``(gold, predicted)`` to count. Only the pairs that
      occurred; a pair that never happened is absent, not zero.
    * ``accuracy`` -- share where gold equals predicted.
    * ``majority`` -- what always answering the commonest **gold** label would
      score. Accuracy on a skewed set is a number about the set, and this is the
      number it has to beat.
    * ``missed_joins`` -- questions whose gold is ``graph`` or ``aggregate`` and
      which were routed to ``vector``. The expensive error: the cheap arm
      answers from the one document it could see, and the retrieval succeeded,
      so nothing in Part 11 registers a failure.
    * ``wasted_walks`` -- questions whose gold is ``vector`` and which were
      routed anywhere else. The cheap error, and not free.
    * ``cost`` -- mean per question. A correct route costs its arm. A **misroute
      costs both**: the arm it went to, plus the arm it should have gone to,
      because any system that notices and retries pays twice. An unknown arm
      costs 1.0.

    An empty ``cases`` gives zeros rather than dividing by zero.
    """
    raise NotImplementedError


# --- your work: extraction ----------------------------------------------------


def score_extraction(
    gold: Sequence[Triple],
    got: Sequence[Triple],
) -> tuple[float, float, dict[str, tuple[int, int]]]:
    """Precision, recall, and recall per relation.

    Match on the normalised ``(subject, predicate, object)`` signature and
    **ignore the span**: two extractors can read the same relation from two
    different sentences and both be right. ``Triple.signature`` is that tuple
    and it is already computed for you.

    Report recall per predicate as well as overall. One number hides the thing
    you need to know -- an extractor can be perfect on the templated relations
    and blind to the one relation your join runs through, and the two situations
    have the same average.

    Returns:
        ``(precision, recall, {predicate: (found, gold)})``. Both rates are 0.0
        when their denominator is empty.
    """
    raise NotImplementedError
