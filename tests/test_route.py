"""The router: a classifier with two error rates that are not interchangeable."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fsllm.chunk import Chunk
from fsllm.embed import Hit
from fsllm.errors import ConfigError
from fsllm.graph import Triple, build_graph
from fsllm.route import (
    DEFAULT_COSTS,
    ROUTES,
    CascadeRouter,
    HeuristicRouter,
    RouteCase,
    covered,
    load_routes,
    predicate_of,
    score_router,
)


def triple(subject: str, predicate: str, obj: str, doc: str = "d", start: int = 0) -> Triple:
    return Triple(subject, predicate, obj, doc, start, start + 20, f"{subject} {predicate} {obj}.")


CHAIN = [
    triple("Northgate HDMI Cable 2m", "stocked_as", "SKU-0907", "product"),
    triple("Meridian Components Ltd", "supplies", "SKU-0907", "supply"),
    triple("Meridian Components", "lead_time", "nine working days", "terms"),
    triple("Meridian Components", "certified_as", "BS-4419", "terms", 40),
]

GRAPH, _ = build_graph(CHAIN)


def passage(doc: str, start: int = 0, end: int = 20) -> Hit:
    return Hit(
        chunk=Chunk(text=f"{doc} text", doc_id=doc, start=start, end=end, ordinal=0),
        score=1.0,
        rank=0,
    )


# --- the heuristic --------------------------------------------------------------


def test_a_relation_one_hop_away_from_the_named_entity_is_a_join() -> None:
    assert HeuristicRouter(graph=GRAPH).route("What is the lead time on SKU-0907?") == "graph"


def test_a_relation_the_named_entity_carries_itself_is_not() -> None:
    assert (
        HeuristicRouter(graph=GRAPH).route("What is the lead time for Meridian Components?")
        == "vector"
    )


def test_a_question_naming_nothing_the_graph_knows_goes_to_the_cheap_arm() -> None:
    assert HeuristicRouter(graph=GRAPH).route("How long is the returns window?") == "vector"


def test_a_question_about_how_many_goes_to_the_store() -> None:
    assert (
        HeuristicRouter(graph=GRAPH).route("How many SKUs does Meridian Components supply?")
        == "aggregate"
    )


def test_a_relation_out_of_reach_falls_back_rather_than_walking() -> None:
    lonely, _ = build_graph([triple("a", "supplies", "b")])
    assert HeuristicRouter(graph=lonely, hops=2).route("What is the lead time on b?") == "vector"


# --- the escalation test --------------------------------------------------------


def test_an_unrecognised_question_counts_as_covered_so_nothing_escalates_on_a_guess() -> None:
    assert covered([passage("terms")], "how do I return this?", GRAPH)


def test_retrieving_this_entity_s_relation_counts_as_covered() -> None:
    assert covered([passage("terms", 0, 60)], "lead time for Meridian Components?", GRAPH)


def test_retrieving_someone_else_s_relation_does_not() -> None:
    """The bug the entity-aware flag exists for: a lead time is not *the* lead time."""
    question = "What is the lead time on SKU-0907?"
    assert not covered([passage("terms", 0, 60)], question, GRAPH)
    assert covered([passage("terms", 0, 60)], question, GRAPH, entity_aware=False)


def test_an_empty_ranking_counts_as_covered_rather_than_escalating() -> None:
    assert covered([], "lead time on SKU-0907?", GRAPH)


# --- the cascade ----------------------------------------------------------------


def test_the_cascade_escalates_when_the_cheap_arm_missed_the_relation() -> None:
    router = CascadeRouter(graph=GRAPH, retrieve=lambda q, k: [passage("product")])
    assert router.route("What is the lead time on SKU-0907?") == "graph"
    assert router.escalations == 1


def test_the_cascade_leaves_a_question_alone_when_the_cheap_arm_had_it() -> None:
    router = CascadeRouter(graph=GRAPH, retrieve=lambda q, k: [passage("terms", 0, 60)])
    assert router.route("What is the lead time for Meridian Components?") == "vector"
    assert router.escalations == 0


def test_the_naive_test_never_escalates_and_that_is_the_measurement() -> None:
    router = CascadeRouter(
        graph=GRAPH, retrieve=lambda q, k: [passage("terms", 0, 60)], entity_aware=False
    )
    assert router.route("What is the lead time on SKU-0907?") == "vector"
    assert router.escalations == 0


def test_the_cascade_counts_the_retrievals_it_paid_for() -> None:
    router = CascadeRouter(graph=GRAPH, retrieve=lambda q, k: [passage("product")])
    router.route("What is the lead time on SKU-0907?")
    router.route("How do I return a damaged item?")
    assert router.probes == 1


# --- scoring ---------------------------------------------------------------------


class Fixed:
    """A router that always answers the same thing. The baseline to beat."""

    def __init__(self, route: str) -> None:
        self.name = f"always {route}"
        self._route = route

    def route(self, question: str) -> str:
        return self._route


def cases() -> list[RouteCase]:
    return [
        RouteCase("v1", "a", "vector"),
        RouteCase("v2", "b", "vector"),
        RouteCase("v3", "c", "vector"),
        RouteCase("g1", "d", "graph"),
        RouteCase("a1", "e", "aggregate"),
    ]


def test_a_constant_router_scores_the_majority_and_a_kappa_of_zero() -> None:
    report = score_router(cases(), Fixed("vector"))
    assert report.accuracy == pytest.approx(0.6)
    assert report.majority == pytest.approx(0.6)
    assert report.lift == pytest.approx(0.0)
    assert report.agreement.kappa == pytest.approx(0.0)


def test_the_two_error_columns_are_separate_because_the_costs_are() -> None:
    report = score_router(cases(), Fixed("vector"))
    assert report.missed_joins == 2
    assert report.wasted_walks == 0
    graph_only = score_router(cases(), Fixed("graph"))
    assert graph_only.missed_joins == 0
    assert graph_only.wasted_walks == 3


def test_a_misroute_is_paid_twice() -> None:
    """Once for the arm it went to, once for the arm it should have gone to."""
    report = score_router([RouteCase("g1", "d", "graph")], Fixed("vector"))
    assert report.cost == pytest.approx(DEFAULT_COSTS["vector"] + DEFAULT_COSTS["graph"])


def test_precision_and_recall_are_reported_per_route() -> None:
    report = score_router(cases(), Fixed("graph"))
    assert report.recall_for("graph") == 1.0
    assert report.precision_for("graph") == pytest.approx(0.2)


def test_the_confusion_table_names_every_route_even_the_empty_ones() -> None:
    table = score_router(cases(), Fixed("vector")).table()
    for route in ROUTES:
        assert route in table


# --- the labelled file -----------------------------------------------------------


def test_a_route_file_without_a_source_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "r.json"
    path.write_text(json.dumps({"routes": []}), encoding="utf-8")
    with pytest.raises(ConfigError, match="source"):
        load_routes(path)


def test_a_route_file_naming_an_unknown_arm_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "r.json"
    path.write_text(
        json.dumps(
            {"source": "authored", "routes": [{"qid": "q", "question": "x", "route": "sql"}]}
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="sql"):
        load_routes(path)


def test_a_route_file_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "r.json"
    path.write_text(
        json.dumps(
            {
                "source": "authored",
                "routes": [{"qid": "q1", "question": "x", "route": "graph", "note": "why"}],
            }
        ),
        encoding="utf-8",
    )
    loaded = load_routes(path)
    assert loaded[0].route == "graph"
    assert loaded[0].note == "why"


def test_predicate_of_is_shared_with_the_planner_rather_than_copied() -> None:
    from fsllm.graph import predicate_of as theirs

    assert predicate_of is theirs
