"""Which arm a question goes to, scored the way every other gate in this repo is.

Part 12 adds a second retrieval arm and a small structured store. Neither
replaces the first arm: on this curriculum's fifty frozen questions the graph
arm scores far below the hybrid retriever, because most ordinary questions name
no entity and a walk from no seed returns nothing. So the product is not "the
graph". The product is **the decision**, and a decision made per question by a
rule is a classifier.

That framing carries the rules this curriculum already settled:

**A gate ships both error rates**, and here they are not symmetric in the usual
direction. Sending a join to the vector arm produces a confident answer from the
one document that *was* retrieved -- the question is answered, wrongly, and no
retrieval metric can see it. Sending an ordinary lookup to the graph arm
produces either the right answer more slowly, or nothing at all when the
question named no entity. The expensive mistake is the cheap-looking one.

**Score it against a labelled set that includes the turns it gets wrong.** The
set here is fifty single-passage questions plus this part's multi-hop and
aggregate questions, so the majority baseline is high and accuracy is nearly
useless on its own -- which is exactly why :class:`RouterReport` reports kappa
beside it.

**Two routers, because the choice is real.** :class:`HeuristicRouter` decides
from the question and the graph's schema, before any retrieval: one pass, no
extra cost, and it guesses. :class:`CascadeRouter` runs the cheap arm first and
escalates only when the retrieved passages do not contain the relation the
question asks about: more accurate, and it pays for a retrieval it sometimes
throws away. Neither is right in general. The report prices both.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from fsllm.embed import Hit
from fsllm.errors import ConfigError
from fsllm.graph import KnowledgeGraph, link, plan_aggregate, predicate_of
from fsllm.stats import Agreement, cohen_kappa
from fsllm.structured import SchemaViolation, call_structured

__all__ = [
    "ROUTES",
    "CascadeRouter",
    "HeuristicRouter",
    "ModelRouter",
    "Route",
    "RouteCase",
    "RouterReport",
    "covered",
    "load_routes",
    "predicate_of",
    "score_router",
]

Route = Literal["vector", "graph", "aggregate"]

ROUTES: tuple[Route, ...] = ("vector", "graph", "aggregate")
"""The three destinations. Closed, and small enough to label by hand."""

DEFAULT_COSTS: Mapping[Route, float] = {"vector": 1.0, "graph": 1.4, "aggregate": 0.2}
"""Relative cost of answering on each arm, in units of one vector retrieval.

Rough, and rough is enough for the comparison the report makes. The vector arm
is one encode plus a scan; the graph arm is a link, a bounded walk and the same
assembly, so a little more; an aggregate is a filter over edges already in
memory and is the cheapest thing here by a wide margin. Substitute your own --
:func:`score_router` takes the table as an argument precisely because these
numbers are properties of a deployment and not of the idea.
"""


def covered(
    hits: Sequence[Hit],
    question: str,
    graph: KnowledgeGraph,
    *,
    entity_aware: bool = True,
) -> bool:
    """Whether the retrieved passages already contain the relation asked about.

    This is the escalation test, and it is worth being precise about what it
    does *not* do. It does not ask whether the answer is right, which would need
    a label. It asks whether an edge carrying the question's relation was read
    from a span the retrieved chunks cover -- a check the graph can perform for
    free, against passages the cheap arm has already paid for.

    ``entity_aware`` is the whole of the difference between a test that works and
    one that looks like it does, and it was found by measuring rather than by
    reasoning. Without it the test asks "did we retrieve *a* lead time", and on a
    corpus where three suppliers state a lead time in three adjacent sentences
    the answer is yes for every question -- so the cascade never escalates and
    misses eight of twelve joins while reporting that the cheap arm had it
    covered. With it the test asks "did we retrieve *this entity's* lead time",
    which is the question that was being asked all along.

    The corrected test is not free either: a relation the question's entity does
    have, in a passage the retriever happened not to return, escalates a question
    the cheap arm would have answered. That is a wasted walk, and the report
    prints both columns.

    A question whose relation is unknown counts as covered, so an unrecognised
    question stays on the cheap arm rather than escalating on a guess.
    """
    predicate = predicate_of(question)
    if predicate is None or not hits:
        return True
    seeds = set(link(question, graph)) if entity_aware else None
    spans = [(hit.chunk.doc_id, hit.chunk.start, hit.chunk.end) for hit in hits]
    for edge in graph.edges:
        if edge.predicate != predicate:
            continue
        if seeds is not None and not ({edge.subject, edge.obj} & seeds):
            continue
        for doc_id, start, end in spans:
            if edge.doc_id == doc_id and edge.start < end and start < edge.end:
                return True
    return False


@runtime_checkable
class Router(Protocol):
    """Pick an arm for a question."""

    name: str

    def route(self, question: str) -> Route: ...


@dataclass(slots=True)
class HeuristicRouter:
    """Decide before retrieving, from the question and the graph's schema.

    Three rules in order:

    1. A question :func:`fsllm.graph.plan_aggregate` can turn into a query goes
       to ``aggregate``. That planner returns ``None`` for anything that is not
       about how many or which, and returning ``None`` is what makes the rule
       usable at all.
    2. A question that names an entity and asks about a relation that entity
       does **not** carry directly goes to ``graph``. The relation is somewhere
       else in the graph, which is the definition of a join.
    3. Everything else goes to ``vector``, which is both the safe default and
       the right answer for the large majority of questions.

    Rule two is where the errors live and the shape of them is worth knowing
    before the numbers: it fires on any question whose relation sits one hop
    away, including the ones where that hop is *inside the same document* and
    the vector arm would have answered perfectly well.

    Attributes:
        graph: Used for linking and for the schema, never for the answer.
        hops: How far a relation may be and still count as reachable.
    """

    graph: KnowledgeGraph
    hops: int = 2
    name: str = "heuristic"

    def route(self, question: str) -> Route:
        if plan_aggregate(question, self.graph) is not None:
            return "aggregate"
        predicate = predicate_of(question)
        seeds = link(question, self.graph)
        if predicate is None or not seeds:
            return "vector"
        for seed in seeds:
            if any(edge.predicate == predicate for edge in self.graph.edges_at(seed)):
                return "vector"
        walk = self.graph.walk(seeds, hops=self.hops)
        if any(edge.predicate == predicate for edge in walk.edges):
            return "graph"
        return "vector"


@dataclass(slots=True)
class CascadeRouter:
    """Run the cheap arm first; escalate only on evidence that it missed.

    The other half of the trade. It cannot be wrong about a question the vector
    arm answered, because it looked; it pays a retrieval on every question and
    throws that retrieval away whenever it escalates.

    Attributes:
        graph: For :func:`covered` and for checking the relation is reachable.
        retrieve: The cheap arm, ``(question, k) -> hits``. Injected rather than
            constructed, so the router can be scored against a recorded
            retriever with no network and no encoder.
        k: Depth the cheap arm is asked for.
        entity_aware: Passed to :func:`covered`. Leave it on; it is a flag so
            that the part can measure what the naive version costs rather than
            assert it.
        escalations: How many questions escalated, so the report can price it.
    """

    graph: KnowledgeGraph
    retrieve: Callable[[str, int], Sequence[Hit]]
    k: int = 5
    entity_aware: bool = True
    name: str = "cascade"
    escalations: int = 0
    probes: int = 0

    def route(self, question: str) -> Route:
        if plan_aggregate(question, self.graph) is not None:
            return "aggregate"
        predicate = predicate_of(question)
        if predicate is None:
            return "vector"
        self.probes += 1
        hits = self.retrieve(question, self.k)
        if covered(hits, question, self.graph, entity_aware=self.entity_aware):
            return "vector"
        seeds = link(question, self.graph)
        if not seeds:
            return "vector"
        walk = self.graph.walk(seeds, hops=2)
        if any(edge.predicate == predicate for edge in walk.edges):
            self.escalations += 1
            return "graph"
        return "vector"


class _Decision(BaseModel):
    """What a routing model is asked to return."""

    route: str = Field(description="One of: vector, graph, aggregate.")
    reason: str = Field(default="", description="One short sentence.")


ROUTE_SYSTEM = (
    "Choose where to send the question. `aggregate` when it asks how many things there "
    "are or which things there are. `graph` when answering needs two facts joined through "
    "something the question does not name. `vector` for everything else, including any "
    "question a single passage could answer. When unsure, answer `vector`."
)


@dataclass(slots=True)
class ModelRouter:
    """The real router, through the validate-and-repair loop from Part 04.

    It degrades to ``vector`` rather than raising. The fallback is safe -- the
    vector arm is what the product did before this part existed -- and the rule
    from Part 11 applies: degrade where the fallback is safe, raise where it is
    not.
    """

    name: str = "model"
    failures: int = 0

    def route(self, question: str) -> Route:
        try:
            reply = call_structured(question, _Decision, system=ROUTE_SYSTEM, tag="route")
            value = reply.value.route.strip().lower()
        except (SchemaViolation, ConfigError):
            self.failures += 1
            return "vector"
        if value not in ROUTES:
            self.failures += 1
            return "vector"
        return value


@dataclass(frozen=True, slots=True)
class RouteCase:
    """One labelled question.

    Attributes:
        qid: Stable identifier.
        question: What is asked.
        route: The arm that can actually answer it. Labelled by a person,
            because no rule produces this column -- which is the whole reason a
            router can be wrong.
        note: Why, for the cases where the label is arguable.
    """

    qid: str
    question: str
    route: Route
    note: str = ""


def load_routes(path: Path | str) -> tuple[RouteCase, ...]:
    """Read a committed route-label file.

    Raises:
        ConfigError: The file declares no ``source``, or uses a route outside
            :data:`ROUTES`.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not str(payload.get("source", "")):
        raise ConfigError(f"{path} does not declare a `source`; see fsllm.route.load_routes")
    cases: list[RouteCase] = []
    for item in payload["routes"]:
        route = str(item["route"])
        if route not in ROUTES:
            raise ConfigError(f"{path} labels {item['qid']} as {route!r}, not one of {ROUTES}")
        cases.append(
            RouteCase(
                qid=str(item["qid"]),
                question=str(item["question"]),
                route=route,
                note=str(item.get("note", "")),
            )
        )
    return tuple(cases)


@dataclass(frozen=True, slots=True)
class RouterReport:
    """A router scored as the classifier it is.

    Attributes:
        router: Whose numbers these are.
        confusion: ``(gold, predicted)`` to count.
        agreement: Cohen's kappa against the labels, unweighted -- the routes
            are nominal, so a disagreement between ``graph`` and ``aggregate``
            is not smaller than one between ``graph`` and ``vector``.
        cost: Mean cost per question under the supplied table, counting a
            misroute at the cost of the arm it was sent to **plus** the arm it
            should have gone to, because a wrong route is paid twice in any
            system that notices and retries.
    """

    router: str
    confusion: Mapping[tuple[str, str], int]
    agreement: Agreement
    cost: float
    probes: int = 0

    @property
    def cases(self) -> int:
        return sum(self.confusion.values())

    @property
    def accuracy(self) -> float:
        right = sum(n for (gold, got), n in self.confusion.items() if gold == got)
        return right / self.cases if self.cases else 0.0

    @property
    def majority(self) -> float:
        """What always answering the commonest label would score.

        On a set that is two-thirds ordinary lookups, a router that never routes
        anything anywhere scores 0.67. That is the number accuracy has to beat
        to mean anything, and it is why the kappa is beside it.
        """
        totals: dict[str, int] = {}
        for (gold, _), n in self.confusion.items():
            totals[gold] = totals.get(gold, 0) + n
        return max(totals.values()) / self.cases if self.cases else 0.0

    @property
    def lift(self) -> float:
        return self.accuracy - self.majority

    def recall_for(self, route: str) -> float:
        """Of the questions that belong on ``route``, how many got there."""
        total = sum(n for (gold, _), n in self.confusion.items() if gold == route)
        right = self.confusion.get((route, route), 0)
        return right / total if total else 0.0

    def precision_for(self, route: str) -> float:
        """Of the questions sent to ``route``, how many belonged there."""
        total = sum(n for (_, got), n in self.confusion.items() if got == route)
        right = self.confusion.get((route, route), 0)
        return right / total if total else 0.0

    @property
    def missed_joins(self) -> int:
        """Join questions sent to the vector arm.

        The expensive error. The vector arm retrieves the one document it can
        see, the reader answers from it, and the answer is wrong in a way no
        retrieval metric in Part 11 registers -- the retrieval succeeded.
        """
        return self.confusion.get(("graph", "vector"), 0) + self.confusion.get(
            ("aggregate", "vector"), 0
        )

    @property
    def wasted_walks(self) -> int:
        """Ordinary lookups sent to the graph arm.

        The cheap error, and it is not free: the graph arm on a question that
        names no useful entity returns fewer passages than the vector arm, so a
        wasted walk can also be a missed answer.
        """
        return sum(
            n for (gold, got), n in self.confusion.items() if gold == "vector" and got != "vector"
        )

    def table(self) -> str:
        head = f"{'gold':<10}" + "".join(f"{r:>11}" for r in ROUTES)
        rows = [head]
        for gold in ROUTES:
            cells = "".join(f"{self.confusion.get((gold, got), 0):>11}" for got in ROUTES)
            rows.append(f"{gold:<10}{cells}")
        return "\n".join(rows)

    def summarise(self) -> str:
        return (
            f"{self.router}: accuracy {self.accuracy:.3f} (majority {self.majority:.3f}, "
            f"lift {self.lift:+.3f}), kappa {self.agreement.kappa:+.3f}, "
            f"{self.missed_joins} missed join(s), {self.wasted_walks} wasted walk(s), "
            f"cost {self.cost:.2f}/question"
        )


def score_router(
    cases: Sequence[RouteCase],
    router: Router,
    *,
    costs: Mapping[str, float] | None = None,
) -> RouterReport:
    """Run a router over labelled questions and report it as a classifier.

    Args:
        cases: Labelled questions. Include the ones the router gets wrong; a set
            of only the questions it was designed for measures the choice of
            cases.
        router: What to score.
        costs: Per-route cost, defaulting to :data:`DEFAULT_COSTS`.

    Returns:
        A :class:`RouterReport`. Accuracy is in it and it is the least useful
        number there -- read the kappa, the two error columns, and the cost.
    """
    table = dict(costs or DEFAULT_COSTS)
    confusion: dict[tuple[str, str], int] = {}
    gold_ints: list[int] = []
    got_ints: list[int] = []
    spend = 0.0
    for case in cases:
        got = router.route(case.question)
        confusion[(case.route, got)] = confusion.get((case.route, got), 0) + 1
        gold_ints.append(ROUTES.index(case.route))
        got_ints.append(ROUTES.index(got))
        spend += table.get(got, 1.0)
        if got != case.route:
            spend += table.get(case.route, 1.0)
    probes = int(getattr(router, "probes", 0) or 0)
    return RouterReport(
        router=router.name,
        confusion=confusion,
        agreement=cohen_kappa(gold_ints, got_ints),
        cost=spend / len(cases) if cases else 0.0,
        probes=probes,
    )
