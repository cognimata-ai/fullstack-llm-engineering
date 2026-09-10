"""The grader. Red against starter.py, green against solution.py.

Fifty-six checks in six groups. Every one takes its facts as arguments: no
model, no socket, no environment. The last four run against the real
fifty-eight-document corpus and pin the numbers this part's chapter quotes.
"""

from __future__ import annotations

from types import ModuleType

import pytest
from fixtures import (
    CHUNKS,
    COSTS,
    MENTIONS,
    PAIRS,
    ROUTED,
    SCRIPT,
    SPLIT_ASSIGNMENT,
    SURFACES,
    edge,
    pipeline,
)

from fsllm.graph import Mention, Triple

# --- group one: identity ------------------------------------------------------


def test_a_company_form_suffix_does_not_make_a_second_entity(pf: ModuleType) -> None:
    assert pf.normalise_entity("Meridian Components Ltd") == pf.normalise_entity(
        "Meridian Components"
    )


def test_a_comma_before_the_suffix_is_dropped_too(pf: ModuleType) -> None:
    assert pf.normalise_entity("Corvin Electronics, Inc.") == pf.normalise_entity(
        "Corvin Electronics"
    )


def test_a_leading_article_does_not_make_a_second_entity(pf: ModuleType) -> None:
    assert pf.normalise_entity("The Northgate HDMI Cable 2m") == "northgate hdmi cable 2m"


def test_whitespace_and_case_are_normalised(pf: ModuleType) -> None:
    assert pf.normalise_entity("  Halloway   PRECISION\n") == "halloway precision"


def test_two_companies_sharing_a_first_word_stay_apart(pf: ModuleType) -> None:
    assert pf.normalise_entity("Meridian Components") != pf.normalise_entity("Meridian Logistics")


def test_the_default_keeps_two_cable_lengths_apart(pf: ModuleType) -> None:
    assert pf.normalise_entity("Northgate HDMI Cable 2m") != pf.normalise_entity(
        "Northgate HDMI Cable 5m"
    )


def test_stripping_the_variant_merges_them_which_is_the_whole_problem(pf: ModuleType) -> None:
    assert pf.normalise_entity(
        "Northgate HDMI Cable 2m", strip_variant=True
    ) == pf.normalise_entity("Northgate HDMI Cable 5m", strip_variant=True)
    assert pf.normalise_entity("Monitor Arm Dual", strip_variant=True) == pf.normalise_entity(
        "Monitor Arm Heavy", strip_variant=True
    )


def test_an_empty_surface_gives_an_empty_key(pf: ModuleType) -> None:
    assert pf.normalise_entity("   ") == ""


def test_resolution_maps_two_surface_forms_to_one_key(pf: ModuleType) -> None:
    canonical = pf.resolve_entities(MENTIONS)
    assert canonical["Meridian Components Ltd"] == canonical["Meridian Components"]


def test_resolution_keys_the_normalised_form_as_well(pf: ModuleType) -> None:
    """So a lookup can go either way without normalising twice."""
    canonical = pf.resolve_entities(MENTIONS)
    assert canonical.get("northgate hdmi cable 2m") == "northgate hdmi cable 2m"


def test_a_declared_alias_beats_the_normalised_form(pf: ModuleType) -> None:
    """No rule knows two destinations are one place. A person writes it down."""
    mentions = (Mention("the Scottish Highlands", "d", 0, 5), Mention("the Highlands", "d", 9, 20))
    plain = pf.resolve_entities(mentions)
    assert len({plain[m.text] for m in mentions}) == 2
    declared = pf.resolve_entities(mentions, aliases={"the Highlands": "scottish highlands"})
    assert len({declared[m.text] for m in mentions}) == 1


def test_an_alias_is_matched_on_the_normalised_form(pf: ModuleType) -> None:
    canonical = pf.resolve_entities(
        (Mention("FLEETLINE LOGISTICS", "d", 0, 5),), aliases={"Fleetline Logistics": "fleetline"}
    )
    assert canonical["FLEETLINE LOGISTICS"] == "fleetline"


def test_resolution_scores_both_errors_separately(pf: ModuleType) -> None:
    score = pf.score_resolution(PAIRS, pf.resolve_entities(MENTIONS))
    assert (score.true_merge, score.false_merge, score.missed_merge, score.true_split) == (
        2,
        0,
        0,
        4,
    )
    assert score.precision == 1.0
    assert score.recall == 1.0
    assert score.false_merge_rate == 0.0


def test_a_pair_naming_an_entity_nobody_extracted_counts_as_not_merged(pf: ModuleType) -> None:
    """`Bramford Carriers` is in the labels and in no mention. It cannot be joined."""
    score = pf.score_resolution(PAIRS, pf.resolve_entities(MENTIONS))
    assert score.true_split == 4


def test_the_aggressive_resolver_buys_recall_with_false_merges(pf: ModuleType) -> None:
    score = pf.score_resolution(PAIRS, pf.resolve_entities(MENTIONS, strip_variant=True))
    assert score.recall == 1.0
    assert score.false_merge == 1
    assert score.false_merge_rate == pytest.approx(0.25)


# --- group two: the graph -----------------------------------------------------


def test_adjacency_records_both_ends_of_an_edge(pf: ModuleType) -> None:
    adjacency = pf.build_adjacency(SCRIPT)
    assert 0 in adjacency["cable"]
    assert 0 in adjacency["sku-1"]


def test_a_self_relation_is_recorded_once_not_twice(pf: ModuleType) -> None:
    adjacency = pf.build_adjacency([edge("a", "supplies", "a", "d", 0)])
    assert adjacency["a"] == [0]


def test_one_hop_is_the_document_you_already_had(pf: ModuleType) -> None:
    adjacency = pf.build_adjacency(SCRIPT)
    reached = pf.neighbours(SCRIPT, adjacency, ["sku-1"], 1)
    assert reached["sku-1"] == 0
    assert "meridian" in reached
    assert "nine working days" not in reached


def test_two_hops_makes_the_join(pf: ModuleType) -> None:
    adjacency = pf.build_adjacency(SCRIPT)
    reached = pf.neighbours(SCRIPT, adjacency, ["sku-1"], 2)
    assert reached["nine working days"] == 2
    assert reached["bs-4419"] == 2


def test_the_other_supplier_is_never_reached(pf: ModuleType) -> None:
    """Which is the point. A walk answers about the thing you asked about."""
    adjacency = pf.build_adjacency(SCRIPT)
    reached = pf.neighbours(SCRIPT, adjacency, ["sku-1"], 5)
    assert "four working days" not in reached


def test_a_seed_the_graph_does_not_hold_is_skipped(pf: ModuleType) -> None:
    adjacency = pf.build_adjacency(SCRIPT)
    assert pf.neighbours(SCRIPT, adjacency, ["ghost"], 2) == {}


def test_two_seeds_give_the_shorter_distance(pf: ModuleType) -> None:
    adjacency = pf.build_adjacency(SCRIPT)
    reached = pf.neighbours(SCRIPT, adjacency, ["sku-1", "meridian"], 1)
    assert reached["meridian"] == 0
    assert reached["nine working days"] == 1


def test_linking_matches_on_token_boundaries_never_substrings(pf: ModuleType) -> None:
    """A plain `in` links SKU-1 out of SKU-10 and answers about another product."""
    assert pf.link("what is the lead time on SKU-1?", SURFACES) == ["sku-1"]
    assert pf.link("what is the lead time on SKU-10?", SURFACES) == []


def test_linking_prefers_the_longest_surface_form(pf: ModuleType) -> None:
    surfaces = {"Meridian": "wrong", "Meridian Components Ltd": "meridian"}
    assert pf.link("tell me about Meridian Components Ltd", surfaces) == ["meridian"]


def test_a_surface_form_under_the_floor_is_ignored(pf: ModuleType) -> None:
    assert pf.link("about ab", {"ab": "a"}, min_chars=4) == []


def test_a_key_matching_twice_appears_once(pf: ModuleType) -> None:
    assert pf.link("SKU-1 and sku-1", SURFACES) == ["sku-1"]


def test_keys_come_back_in_the_order_they_appear(pf: ModuleType) -> None:
    found = pf.link("Fleetline Logistics ships SKU-2 to the Isle of Man", SURFACES)
    assert found == ["fleetline", "sku-2", "isle of man"]


# --- group three: the join ----------------------------------------------------


def test_local_rank_returns_the_passages_the_walk_crossed(pf: ModuleType) -> None:
    adjacency = pf.build_adjacency(SCRIPT)
    reached = pf.neighbours(SCRIPT, adjacency, ["sku-1"], 2)
    ranked = pf.local_rank(SCRIPT, reached, CHUNKS, k=5)
    assert {chunk.doc_id for chunk in ranked} == {"product", "supply", "terms"}


def test_a_nearer_edge_outranks_a_farther_one(pf: ModuleType) -> None:
    adjacency = pf.build_adjacency(SCRIPT)
    reached = pf.neighbours(SCRIPT, adjacency, ["sku-1"], 2)
    ranked = pf.local_rank(SCRIPT, reached, CHUNKS, k=5)
    assert ranked[0].doc_id == "supply"


def test_k_truncates_the_ranking(pf: ModuleType) -> None:
    adjacency = pf.build_adjacency(SCRIPT)
    reached = pf.neighbours(SCRIPT, adjacency, ["sku-1"], 2)
    assert len(pf.local_rank(SCRIPT, reached, CHUNKS, k=2)) == 2


def test_an_edge_with_no_chunk_covering_it_contributes_nothing(pf: ModuleType) -> None:
    """A graph and a chunking can disagree. A walk that dies over it is worse."""
    orphan = edge("cable", "priced_at", "1.00", "missing-document", 0)
    adjacency = pf.build_adjacency([*SCRIPT, orphan])
    reached = pf.neighbours([*SCRIPT, orphan], adjacency, ["cable"], 1)
    ranked = pf.local_rank([*SCRIPT, orphan], reached, CHUNKS, k=9)
    assert all(chunk.doc_id != "missing-document" for chunk in ranked)


def test_an_edge_with_one_foot_outside_the_walk_is_not_crossed(pf: ModuleType) -> None:
    adjacency = pf.build_adjacency(SCRIPT)
    reached = pf.neighbours(SCRIPT, adjacency, ["sku-1"], 1)
    ranked = pf.local_rank(SCRIPT, reached, CHUNKS, k=9)
    assert all(chunk.doc_id != "terms" for chunk in ranked)


def test_the_answer_edge_is_the_far_end_of_the_walk(pf: ModuleType) -> None:
    adjacency = pf.build_adjacency(SCRIPT)
    reached = pf.neighbours(SCRIPT, adjacency, ["sku-1"], 2)
    found = pf.answer_edge(SCRIPT, reached, "lead_time")
    assert found is not None
    assert found.obj == "nine working days"


def test_the_answer_edge_is_none_when_the_walk_never_crossed_one(pf: ModuleType) -> None:
    """A real answer: it is what tells a caller to fall back to its own reader."""
    adjacency = pf.build_adjacency(SCRIPT)
    reached = pf.neighbours(SCRIPT, adjacency, ["sku-1"], 1)
    assert pf.answer_edge(SCRIPT, reached, "lead_time") is None


def test_the_answer_edge_ignores_a_relation_belonging_to_someone_else(pf: ModuleType) -> None:
    adjacency = pf.build_adjacency(SCRIPT)
    reached = pf.neighbours(SCRIPT, adjacency, ["sku-1"], 3)
    found = pf.answer_edge(SCRIPT, reached, "lead_time")
    assert found is not None
    assert found.subject == "meridian"


# --- group four: communities --------------------------------------------------

ONE_COMMUNITY = dict.fromkeys(
    [
        "cable",
        "sku-1",
        "sku-2",
        "sku-3",
        "9.99",
        "meridian",
        "halloway",
        "nine working days",
        "four working days",
        "bs-4419",
        "fleetline",
        "isle of man",
    ],
    0,
)


def test_one_community_holding_everything_scores_zero(pf: ModuleType) -> None:
    assert pf.modularity(SCRIPT, ONE_COMMUNITY) == pytest.approx(0.0)


def test_a_partition_that_matches_the_structure_scores_above_zero(pf: ModuleType) -> None:
    assert pf.modularity(SCRIPT, SPLIT_ASSIGNMENT) > 0.0


def test_an_empty_graph_scores_zero_rather_than_raising(pf: ModuleType) -> None:
    assert pf.modularity([], {}) == 0.0


def test_a_key_with_no_community_contributes_nothing(pf: ModuleType) -> None:
    """Nine edges, so 2m is 18. One community holding the carrier pair scores
    2/18 - (2/18)**2, and the ten unassigned keys are simply absent."""
    only = {"fleetline": 1, "isle of man": 1}
    assert pf.modularity(SCRIPT, only) == pytest.approx(2 / 18 - (2 / 18) ** 2)


def test_a_relation_stated_twice_weighs_twice(pf: ModuleType) -> None:
    twice = [*SCRIPT, edge("meridian", "supplies", "sku-1", "other", 0)]
    assert pf.modularity(twice, SPLIT_ASSIGNMENT) != pf.modularity(SCRIPT, SPLIT_ASSIGNMENT)


def test_the_property_check_finds_a_community_that_is_in_two_pieces(pf: ModuleType) -> None:
    """Greedy modularity maximisation returns them. No modularity test notices."""
    adjacency = pf.build_adjacency(SCRIPT)
    assert pf.internally_split(SCRIPT, adjacency, SPLIT_ASSIGNMENT) == (0,)


def test_a_connected_community_is_not_reported_as_split(pf: ModuleType) -> None:
    adjacency = pf.build_adjacency(SCRIPT)
    connected = {"fleetline": 1, "isle of man": 1}
    assert pf.internally_split(SCRIPT, adjacency, connected) == ()


def test_a_community_of_one_is_never_split(pf: ModuleType) -> None:
    adjacency = pf.build_adjacency(SCRIPT)
    assert pf.internally_split(SCRIPT, adjacency, {"cable": 7}) == ()


# --- group five: the decision -------------------------------------------------


def test_an_aggregate_counts_what_no_passage_states(pf: ModuleType) -> None:
    rows = pf.aggregate_rows(SCRIPT, "supplies", subject="meridian")
    assert len(rows) == 2


def test_a_filter_matches_on_the_key_not_the_label(pf: ModuleType) -> None:
    labelled = edge("meridian", "lead_time", "nine working days", "terms", 0)
    rows = pf.aggregate_rows([labelled], "lead_time", subject="meridian")
    assert rows == [("meridian", "nine working days")]


def test_an_object_filter_works_too(pf: ModuleType) -> None:
    assert pf.aggregate_rows(SCRIPT, "supplies", obj="sku-3") == [("halloway", "sku-3")]


def test_one_relation_stated_in_two_documents_is_one_row(pf: ModuleType) -> None:
    """Counting it twice inflates every aggregate a corpus repeats itself in."""
    twice = [*SCRIPT, edge("meridian", "supplies", "sku-1", "other", 0)]
    assert len(pf.aggregate_rows(twice, "supplies", subject="meridian")) == 2


def test_rows_come_back_sorted_so_two_runs_agree(pf: ModuleType) -> None:
    rows = pf.aggregate_rows(SCRIPT, "supplies")
    assert rows == sorted(rows)


def test_an_unmatched_predicate_returns_nothing(pf: ModuleType) -> None:
    assert pf.aggregate_rows(SCRIPT, "claim_window") == []


def test_the_router_report_counts_every_decision(pf: ModuleType) -> None:
    report = pf.score_router(ROUTED, COSTS)
    assert sum(report.confusion.values()) == len(ROUTED)
    assert report.confusion[("vector", "vector")] == 3


def test_accuracy_and_the_baseline_it_has_to_beat(pf: ModuleType) -> None:
    report = pf.score_router(ROUTED, COSTS)
    assert report.accuracy == pytest.approx(5 / 8)
    assert report.majority == pytest.approx(4 / 8)
    assert report.lift == pytest.approx(0.125)


def test_the_two_error_columns_are_separate_because_the_costs_are(pf: ModuleType) -> None:
    report = pf.score_router(ROUTED, COSTS)
    assert report.missed_joins == 2
    assert report.wasted_walks == 1


def test_a_misroute_is_paid_twice(pf: ModuleType) -> None:
    report = pf.score_router((("graph", "vector"),), COSTS)
    assert report.cost == pytest.approx(COSTS["vector"] + COSTS["graph"])


def test_a_correct_route_is_paid_once(pf: ModuleType) -> None:
    report = pf.score_router((("graph", "graph"),), COSTS)
    assert report.cost == pytest.approx(COSTS["graph"])


def test_no_cases_gives_zeros_rather_than_dividing_by_zero(pf: ModuleType) -> None:
    report = pf.score_router((), COSTS)
    assert report.accuracy == 0.0
    assert report.cost == 0.0


# --- group six: extraction, and the real corpus -------------------------------


def triple(subject: str, predicate: str, obj: str, doc: str = "d", start: int = 0) -> Triple:
    return Triple(subject, predicate, obj, doc, start, start + 5, f"{subject} {obj}.")


def test_extraction_is_scored_on_the_triple_not_on_the_span(pf: ModuleType) -> None:
    """Two extractors can read one relation from two sentences and both be right."""
    precision, recall, _ = pf.score_extraction(
        [triple("a", "supplies", "b")], [triple("a", "supplies", "b", "other", 900)]
    )
    assert (precision, recall) == (1.0, 1.0)


def test_recall_is_reported_per_relation_because_one_number_hides_it(pf: ModuleType) -> None:
    _, _, per = pf.score_extraction(
        [triple("a", "supplies", "b"), triple("c", "serves", "d")],
        [triple("a", "supplies", "b")],
    )
    assert per["supplies"] == (1, 1)
    assert per["serves"] == (0, 1)


def test_an_extractor_that_found_nothing_scores_zero_rather_than_raising(pf: ModuleType) -> None:
    precision, recall, _ = pf.score_extraction([triple("a", "supplies", "b")], [])
    assert (precision, recall) == (0.0, 0.0)


@pytest.fixture(scope="session")
def real() -> dict[str, object]:
    """The real corpus, its graphs and its questions. Built once."""
    part12 = pipeline()
    _, good, _ = part12.graphs()
    return {
        "part12": part12,
        "graph": good,
        "gold": part12.gold_triples(),
        "chunks": part12.chunks(),
        "questions": part12.questions("graph"),
    }


def surfaces_of(graph: object) -> dict[str, str]:
    out: dict[str, str] = {}
    for key, entity in graph.entities.items():  # type: ignore[attr-defined]
        for surface in {entity.label, *entity.aliases, key}:
            out[surface] = key
    return out


def test_the_pattern_extractor_scores_what_the_chapter_says(pf: ModuleType, real: dict) -> None:
    """0.817 over the twelve hand-read documents, and 1.000 on the templated eight."""
    from fsllm.graph import PatternExtractor

    part12 = real["part12"]
    body = part12.texts()
    covered = sorted({t.doc_id for t in real["gold"]})
    extractor = PatternExtractor()
    got = [t for doc in covered for t in extractor.extract(doc, body[doc])]
    precision, recall, per = pf.score_extraction(real["gold"], got)
    assert precision == 1.0
    assert recall == pytest.approx(49 / 60)
    assert per["supplies"] == (13, 21)


def test_linking_finds_the_entity_a_join_question_names(pf: ModuleType, real: dict) -> None:
    surfaces = surfaces_of(real["graph"])
    assert pf.link("What is the replacement lead time on SKU-0907?", surfaces) == ["sku-0907"]


def test_the_walk_answers_eleven_of_the_twelve_joins(pf: ModuleType, real: dict) -> None:
    """The number the chapter quotes. The twelfth needs three hops, not two."""
    from fsllm.graph import predicate_of
    from fsllm.rag import fact_in

    graph = real["graph"]
    surfaces = surfaces_of(graph)
    adjacency = pf.build_adjacency(graph.edges)
    answered = 0
    for case in real["questions"]:
        question, fact = str(case["question"]), str(case["fact"])
        reached = pf.neighbours(graph.edges, adjacency, pf.link(question, surfaces), 2)
        found = pf.answer_edge(graph.edges, reached, predicate_of(question) or "")
        if found is not None and fact_in(found.sentence, fact):
            answered += 1
    assert answered == 11


def test_the_same_passages_read_two_ways_give_two_answers(pf: ModuleType, real: dict) -> None:
    """The part's finding, on the real corpus, in one check.

    Your walk retrieves the passages. Read them with a reader that ranks
    sentences by similarity to the question and you get the near end of the
    edge; read the edge itself and you get the answer. Same retrieval both times.
    """
    from fsllm.embed import Hit
    from fsllm.graph import predicate_of
    from fsllm.rag import ExtractiveReader, assemble, fact_in

    graph = real["graph"]
    surfaces = surfaces_of(graph)
    adjacency = pf.build_adjacency(graph.edges)
    by_similarity = by_edge = 0
    for case in real["questions"]:
        question, fact = str(case["question"]), str(case["fact"])
        reached = pf.neighbours(graph.edges, adjacency, pf.link(question, surfaces), 2)
        ranked = pf.local_rank(graph.edges, reached, real["chunks"], k=5)
        hits = [Hit(chunk=chunk, score=1.0, rank=n) for n, chunk in enumerate(ranked)]
        reply = ExtractiveReader().read(question, assemble(hits).text)
        by_similarity += fact_in(reply, fact)
        found = pf.answer_edge(graph.edges, reached, predicate_of(question) or "")
        by_edge += found is not None and fact_in(found.sentence, fact)
    assert by_similarity <= 3
    assert by_edge == 11


def test_modularity_of_the_real_partition_is_what_the_chapter_says(
    pf: ModuleType, real: dict
) -> None:
    from fsllm.graph import louvain

    graph = real["graph"]
    found = louvain(graph, seed=0)
    assert pf.modularity(graph.edges, found.assignment) == pytest.approx(0.813, abs=0.001)


def test_the_real_communities_are_not_internally_split_at_this_seed(
    pf: ModuleType, real: dict
) -> None:
    """Which is a result, not a reason to delete the check."""
    from fsllm.graph import louvain

    graph = real["graph"]
    adjacency = pf.build_adjacency(graph.edges)
    found = louvain(graph, seed=0)
    assert pf.internally_split(graph.edges, adjacency, found.assignment) == ()
