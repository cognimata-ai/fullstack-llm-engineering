"""Exercise 12 -- the reference answer. Kept out of the learner's import path.

Generated from ``starter.py`` by substituting bodies, so the signatures and the
docstrings cannot drift from the file the learner edits.

Original brief:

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

import re
from collections import deque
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
    value = re.sub(r"\s+", " ", text.strip()).lower()
    if value.startswith("the "):
        value = value[4:]
    value = re.sub(r",?\s+(?:ltd|ltd\.|limited|plc|inc|inc\.|llc|group|co|co\.)$", "", value)
    value = value.strip()
    if strip_variant:
        value = re.sub(
            r"\s+(?:\d+(?:\.\d+)?(?:mm|cm|m|k|p|gb|w)?"
            r"|single|dual|heavy|quad|wired|wireless)$",
            "",
            value,
        ).strip()
    return value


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
    declared = {normalise_entity(k): v for k, v in (aliases or {}).items()}
    canonical: dict[str, str] = {}
    for mention in mentions:
        plain = normalise_entity(mention.text)
        key = declared.get(plain) or normalise_entity(mention.text, strip_variant=strip_variant)
        if not key:
            continue
        canonical[mention.text] = key
        canonical[plain] = key
    return canonical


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

    def key_for(surface: str) -> str | None:
        if surface in canonical:
            return canonical[surface]
        return canonical.get(normalise_entity(surface))

    true_merge = false_merge = missed_merge = true_split = 0
    for left, right, same in pairs:
        a, b = key_for(left), key_for(right)
        merged = a is not None and a == b
        if same and merged:
            true_merge += 1
        elif same:
            missed_merge += 1
        elif merged:
            false_merge += 1
        else:
            true_split += 1
    return Resolved(
        true_merge=true_merge,
        false_merge=false_merge,
        missed_merge=missed_merge,
        true_split=true_split,
    )


# --- your work: the graph -----------------------------------------------------


def build_adjacency(edges: Sequence[Edge]) -> dict[str, list[int]]:
    """Entity key to the indices of the edges touching it.

    Indices rather than edges, so the walk can deduplicate what it has crossed
    without comparing objects. An edge whose two ends are the same key is
    recorded once, not twice.

    Traversal is undirected -- a join does not care which way the sentence was
    phrased -- so both ends of every edge get an entry.
    """
    out: dict[str, list[int]] = {}
    for index, edge in enumerate(edges):
        out.setdefault(edge.subject, []).append(index)
        if edge.obj != edge.subject:
            out.setdefault(edge.obj, []).append(index)
    return out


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
    reached = {seed: 0 for seed in seeds if seed in adjacency}
    queue = deque(reached)
    while queue:
        key = queue.popleft()
        depth = reached[key]
        if depth >= hops:
            continue
        for index in adjacency.get(key, ()):
            edge = edges[index]
            other = edge.obj if key == edge.subject else edge.subject
            if other not in reached:
                reached[other] = depth + 1
                queue.append(other)
    return reached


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
    candidates = sorted(surfaces.items(), key=lambda pair: (-len(pair[0]), pair[0]))
    taken: list[tuple[int, int]] = []
    found: list[tuple[int, str]] = []
    seen: set[str] = set()
    for surface, key in candidates:
        if len(surface) < min_chars:
            continue
        pattern = re.compile(rf"(?<!\w){re.escape(surface)}(?!\w)", re.IGNORECASE)
        for match in pattern.finditer(question):
            lo, hi = match.span()
            if any(lo < end and start < hi for start, end in taken):
                continue
            taken.append((lo, hi))
            if key not in seen:
                seen.add(key)
                found.append((lo, key))
            break
    return [key for _, key in sorted(found)]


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
    by_document: dict[str, list[Chunk]] = {}
    for chunk in chunks:
        by_document.setdefault(chunk.doc_id, []).append(chunk)
    scores: dict[tuple[str, int, int], tuple[Chunk, float]] = {}
    for edge in edges:
        if edge.subject not in reached or edge.obj not in reached:
            continue
        distance = min(reached[edge.subject], reached[edge.obj])
        best: Chunk | None = None
        best_overlap = 0
        for chunk in by_document.get(edge.doc_id, ()):
            overlap = chunk.overlaps(edge.start, edge.end)
            if overlap > best_overlap:
                best, best_overlap = chunk, overlap
        if best is None:
            continue
        key = (best.doc_id, best.start, best.end)
        _, running = scores.get(key, (best, 0.0))
        scores[key] = (best, running + 1.0 / (1.0 + distance))
    ranked = sorted(scores.values(), key=lambda pair: (-pair[1], pair[0].doc_id, pair[0].start))
    return [chunk for chunk, _ in ranked[:k]]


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
    best: Edge | None = None
    best_distance = -1
    for edge in edges:
        if edge.predicate != predicate:
            continue
        if edge.subject not in reached or edge.obj not in reached:
            continue
        distance = max(reached[edge.subject], reached[edge.obj])
        if distance > best_distance:
            best, best_distance = edge, distance
    return best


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
    weights: dict[str, dict[str, float]] = {}
    for edge in edges:
        if edge.subject == edge.obj:
            continue
        for one, other in ((edge.subject, edge.obj), (edge.obj, edge.subject)):
            links = weights.setdefault(one, {})
            links[other] = links.get(other, 0.0) + 1.0
    degree = {key: sum(links.values()) for key, links in weights.items()}
    total_weight = sum(degree.values())
    if not total_weight:
        return 0.0
    inside: dict[int, float] = {}
    total: dict[int, float] = {}
    for key, links in weights.items():
        community = assignment.get(key)
        if community is None:
            continue
        total[community] = total.get(community, 0.0) + degree[key]
        for other, weight in links.items():
            if assignment.get(other) == community:
                inside[community] = inside.get(community, 0.0) + weight
    return sum(
        inside.get(community, 0.0) / total_weight - (share / total_weight) ** 2
        for community, share in total.items()
    )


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
    members: dict[int, set[str]] = {}
    for key, community in assignment.items():
        members.setdefault(community, set()).add(key)
    broken: list[int] = []
    for community, group in members.items():
        if len(group) < 2:
            continue
        start = min(group)
        seen = {start}
        queue = deque([start])
        while queue:
            node = queue.popleft()
            for index in adjacency.get(node, ()):
                edge = edges[index]
                other = edge.obj if node == edge.subject else edge.subject
                if other in group and other not in seen:
                    seen.add(other)
                    queue.append(other)
        if seen != group:
            broken.append(community)
    return tuple(sorted(broken))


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
    rows: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for edge in edges:
        if edge.predicate != predicate:
            continue
        if subject is not None and edge.subject != subject:
            continue
        if obj is not None and edge.obj != obj:
            continue
        pair = (edge.subject, edge.obj)
        if pair in seen:
            continue
        seen.add(pair)
        rows.append((edge.subject_label or edge.subject, edge.object_label or edge.obj))
    return sorted(rows)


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
    if not cases:
        return Routing()
    confusion: dict[tuple[str, str], int] = {}
    totals: dict[str, int] = {}
    right = missed = wasted = 0
    spend = 0.0
    for gold, predicted in cases:
        confusion[(gold, predicted)] = confusion.get((gold, predicted), 0) + 1
        totals[gold] = totals.get(gold, 0) + 1
        spend += costs.get(predicted, 1.0)
        if gold == predicted:
            right += 1
            continue
        spend += costs.get(gold, 1.0)
        if predicted == "vector":
            missed += 1
        elif gold == "vector":
            wasted += 1
    count = len(cases)
    return Routing(
        confusion=confusion,
        accuracy=right / count,
        majority=max(totals.values()) / count,
        missed_joins=missed,
        wasted_walks=wasted,
        cost=spend / count,
    )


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
    want = {triple.signature for triple in gold}
    have = {triple.signature for triple in got}
    found = want & have
    per: dict[str, tuple[int, int]] = {}
    for signature in want:
        hits, total = per.get(signature[1], (0, 0))
        per[signature[1]] = (hits, total + 1)
    for signature in found:
        hits, total = per[signature[1]]
        per[signature[1]] = (hits + 1, total)
    precision = len(found) / len(have) if have else 0.0
    recall = len(found) / len(want) if want else 0.0
    return precision, recall, dict(sorted(per.items()))
