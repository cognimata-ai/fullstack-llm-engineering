"""The graph: resolution, extraction, walks, communities and the structured query."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fsllm.chunk import Chunk
from fsllm.errors import ConfigError
from fsllm.graph import (
    PREDICATES,
    AggregateQuery,
    EdgeReader,
    ExtractiveSummariser,
    GraphRetriever,
    Mention,
    PatternExtractor,
    Triple,
    adjusted_rand,
    aggregate,
    build_graph,
    chunk_for,
    chunk_index,
    global_search,
    internally_split,
    link,
    load_pairs,
    load_triples,
    local_search,
    louvain,
    modularity,
    normalise_entity,
    plan_aggregate,
    predicate_of,
    refine,
    resolve,
    score_extraction,
    score_resolution,
    sentence_at,
    summarise_communities,
)

# --- normalisation and resolution ---------------------------------------------


def test_a_company_form_suffix_does_not_make_a_second_entity() -> None:
    assert normalise_entity("Meridian Components Ltd") == normalise_entity("Meridian Components")


def test_a_leading_article_does_not_make_a_second_entity() -> None:
    assert normalise_entity("The Northgate HDMI Cable 2m") == normalise_entity(
        "Northgate HDMI Cable 2m"
    )


def test_two_companies_sharing_a_first_word_stay_apart() -> None:
    assert normalise_entity("Meridian Components") != normalise_entity("Meridian Logistics")


def test_stripping_the_variant_merges_two_products_which_is_the_whole_problem() -> None:
    """Off by default. The flag exists so the mistake can be priced, not made."""
    assert normalise_entity("Northgate HDMI Cable 2m") != normalise_entity(
        "Northgate HDMI Cable 5m"
    )
    assert normalise_entity("Northgate HDMI Cable 2m", strip_variant=True) == normalise_entity(
        "Northgate HDMI Cable 5m", strip_variant=True
    )


def mention(text: str, start: int = 0) -> Mention:
    return Mention(text=text, doc_id="d", start=start, end=start + len(text))


def test_resolution_groups_surface_forms_and_records_the_merge() -> None:
    found = resolve([mention("Meridian Components Ltd"), mention("Meridian Components", 40)])
    assert len(found) == 1
    assert found.same("Meridian Components Ltd", "Meridian Components")
    assert len(found.merges) == 1
    assert found.merges[0].kept == "Meridian Components Ltd"


def test_a_declared_alias_beats_the_normalised_form() -> None:
    """No rule knows two destinations are one place. A person writes it down."""
    plain = resolve(
        [mention("the Scottish Highlands"), mention("the Scottish Highlands and Islands", 40)]
    )
    assert len(plain) == 2
    declared = resolve(
        [mention("the Scottish Highlands"), mention("the Scottish Highlands and Islands", 40)],
        aliases={
            "the Scottish Highlands": "highlands",
            "the Scottish Highlands and Islands": "highlands",
        },
    )
    assert len(declared) == 1


def test_an_unseen_surface_form_resolves_to_nothing() -> None:
    found = resolve([mention("Fleetline Logistics")])
    assert found.key_for("Bramford Carriers") is None


def test_resolution_scores_both_errors_separately() -> None:
    found = resolve([mention("A Ltd"), mention("A", 10), mention("B", 20)])
    score = score_resolution(
        [("A Ltd", "A", True), ("A", "B", False), ("A Ltd", "B", False)],
        found,
    )
    assert (score.true_merge, score.false_merge, score.missed_merge, score.true_split) == (
        1,
        0,
        0,
        2,
    )
    assert score.precision == 1.0
    assert score.recall == 1.0
    assert score.false_merge_rate == 0.0


def test_a_pair_naming_an_entity_nobody_extracted_counts_as_not_merged() -> None:
    """An entity that was never extracted cannot be joined to anything."""
    score = score_resolution([("ghost", "other", True)], resolve([mention("A")]))
    assert score.missed_merge == 1


# --- extraction ----------------------------------------------------------------

DOC = """Supplier terms

*Category: Supply*

Meridian Components quotes a replacement lead time of nine working days.

Halloway Precision replaces a faulty unit in eleven working days.
"""


def test_the_pattern_extractor_finds_the_phrasing_it_has_a_pattern_for() -> None:
    found = PatternExtractor().extract("supplier-terms", DOC)
    signatures = {t.signature for t in found}
    assert ("meridian components", "lead_time", "nine working days") in signatures


def test_the_pattern_extractor_misses_the_phrasing_it_does_not() -> None:
    """The measurement this part exists to make, in one assertion."""
    found = PatternExtractor().extract("supplier-terms", DOC)
    assert not any(t.predicate == "lead_time" and "Halloway" in t.subject for t in found)


def test_an_extracted_triple_carries_the_span_it_was_read_from() -> None:
    found = PatternExtractor().extract("supplier-terms", DOC)
    triple = next(t for t in found if t.predicate == "lead_time")
    assert DOC[triple.start : triple.end] in DOC
    assert "nine working days" in triple.sentence


def test_the_document_title_stands_in_for_a_pronoun_subject() -> None:
    text = "Northgate HDMI Cable 2m (SKU-0907)\n\nIt is stocked as SKU-0907 and sells for 9.99 pounds.\n"
    found = PatternExtractor().extract("p", text)
    assert ("northgate hdmi cable 2m", "stocked_as", "sku-0907") in {t.signature for t in found}


def test_turning_the_title_hack_off_loses_the_pronoun_sentences() -> None:
    text = "Northgate HDMI Cable 2m (SKU-0907)\n\nIt is stocked as SKU-0907 and sells for 9.99 pounds.\n"
    found = PatternExtractor(subject_from_title=False).extract("p", text)
    assert not any(t.predicate == "stocked_as" for t in found)


def test_sentence_at_returns_the_sentence_not_the_match() -> None:
    """A locator is not evidence. An edge carrying half a clause reads as one."""
    start, end, text = sentence_at(DOC, DOC.index("Meridian"), DOC.index("Meridian") + 8)
    assert text.endswith("nine working days.")
    assert DOC[start:end].strip().startswith("Meridian")


def triple(subject: str, predicate: str, obj: str, doc: str = "d") -> Triple:
    return Triple(subject, predicate, obj, doc, 0, 5, f"{subject} {predicate} {obj}.")


def test_extraction_is_scored_on_the_triple_not_on_the_span() -> None:
    gold = [triple("a", "supplies", "b")]
    got = [Triple("a", "supplies", "b", "d", 99, 120, "read somewhere else.")]
    score = score_extraction(gold, got)
    assert (score.found, score.missing, score.spurious) == (1, 0, 0)


def test_extraction_recall_enters_a_join_as_a_power() -> None:
    score = score_extraction(
        [triple(str(n), "supplies", "x") for n in range(10)],
        [triple(str(n), "supplies", "x") for n in range(8)],
    )
    assert score.recall == 0.8
    assert score.two_hop_ceiling(2) == pytest.approx(0.64)
    assert score.two_hop_ceiling(3) == pytest.approx(0.512)


def test_per_predicate_recall_is_reported_because_one_number_hides_it() -> None:
    score = score_extraction(
        [triple("a", "supplies", "b"), triple("c", "serves", "d")],
        [triple("a", "supplies", "b")],
    )
    assert score.by_predicate["supplies"] == (1, 1)
    assert score.by_predicate["serves"] == (0, 1)


def write_triples(path: Path, payload: dict[str, object]) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_a_triple_file_without_a_source_is_refused(tmp_path: Path) -> None:
    path = write_triples(tmp_path / "t.json", {"triples": []})
    with pytest.raises(ConfigError, match="source"):
        load_triples(path)


def test_a_triple_file_using_an_unknown_predicate_is_refused(tmp_path: Path) -> None:
    path = write_triples(
        tmp_path / "t.json",
        {
            "source": "authored",
            "triples": [
                {
                    "subject": "a",
                    "predicate": "invented",
                    "object": "b",
                    "doc_id": "d",
                    "start": 0,
                    "end": 1,
                }
            ],
        },
    )
    with pytest.raises(ConfigError, match="PREDICATES"):
        load_triples(path)


def test_a_pair_file_with_no_pairs_is_refused(tmp_path: Path) -> None:
    """A resolver scored against an empty set reports perfect precision."""
    path = write_triples(tmp_path / "t.json", {"source": "authored", "triples": [], "pairs": []})
    with pytest.raises(ConfigError, match="pairs"):
        load_pairs(path)


# --- the graph -----------------------------------------------------------------

CHAIN = [
    triple("Northgate HDMI Cable 2m", "stocked_as", "SKU-0907", "product"),
    triple("Meridian Components Ltd", "supplies", "SKU-0907", "supply"),
    triple("Meridian Components", "lead_time", "nine working days", "terms"),
]


def test_a_graph_joins_two_documents_through_a_shared_entity() -> None:
    graph, _ = build_graph(CHAIN)
    reached = graph.neighbours("sku-0907", hops=2)
    assert "nine working days" in reached
    assert reached["nine working days"] == 2


def test_one_hop_is_the_document_you_already_had() -> None:
    graph, _ = build_graph(CHAIN)
    assert "nine working days" not in graph.neighbours("sku-0907", hops=1)


def test_traversal_is_undirected_and_reporting_is_not() -> None:
    graph, _ = build_graph(CHAIN)
    edge = next(e for e in graph.edges if e.predicate == "supplies")
    assert edge.other("sku-0907") == "meridian components"
    assert edge.subject == "meridian components"
    assert "supplies" in edge.describe()


def test_a_self_relation_is_dropped_rather_than_making_a_loop() -> None:
    graph, _ = build_graph([triple("a", "supplies", "A")])
    assert graph.size == 0


def test_removing_a_relation_leaves_a_smaller_graph() -> None:
    graph, _ = build_graph(CHAIN)
    thinner = graph.without(["supplies"])
    assert thinner.size == graph.size - 1


def test_components_finds_a_graph_that_is_in_pieces() -> None:
    graph, _ = build_graph([triple("a", "supplies", "b"), triple("c", "supplies", "d")])
    assert len(graph.components()) == 2


def test_linking_matches_on_token_boundaries_never_substrings() -> None:
    """The rule from fsllm.rag.fact_in: a plain `in` links SKU-0907 out of SKU-09077."""
    graph, _ = build_graph(CHAIN)
    assert link("What is the lead time on SKU-0907?", graph) == ["sku-0907"]
    assert link("What is the lead time on SKU-09077?", graph) == []


def test_linking_prefers_the_longest_surface_form() -> None:
    graph, _ = build_graph(
        [
            triple("Northgate HDMI Cable 2m", "stocked_as", "SKU-0907"),
            triple("Northgate", "supplies", "x"),
        ]
    )
    assert link("Tell me about the Northgate HDMI Cable 2m", graph) == ["northgate hdmi cable 2m"]


# --- search --------------------------------------------------------------------


def passage(doc: str, text: str, start: int = 0) -> Chunk:
    return Chunk(text=text, doc_id=doc, start=start, end=start + len(text), ordinal=0)


CHUNKS = [
    passage("product", "It is stocked as SKU-0907 and sells for 9.99 pounds."),
    passage("supply", "Meridian Components Ltd supplies SKU-0907."),
    passage("terms", "Meridian Components quotes a replacement lead time of nine working days."),
]


def test_a_chunk_is_found_by_greatest_overlap() -> None:
    index = chunk_index(CHUNKS)
    assert chunk_for(index, "terms", 0, 5) is CHUNKS[2]
    assert chunk_for(index, "missing", 0, 5) is None


def test_local_search_returns_hits_so_everything_downstream_works_unchanged() -> None:
    graph, _ = build_graph(CHAIN)
    hits, walk = local_search(graph, "lead time on SKU-0907?", CHUNKS, hops=2, k=5)
    assert {hit.chunk.doc_id for hit in hits} == {"product", "supply", "terms"}
    assert [hit.rank for hit in hits] == [0, 1, 2]
    assert walk.seeds == ("sku-0907",)


def test_a_question_that_links_nothing_retrieves_nothing() -> None:
    """Not badly -- nothing. It is why a graph is a second arm and not a better one."""
    graph, _ = build_graph(CHAIN)
    hits, walk = local_search(graph, "how long is the returns window?", CHUNKS)
    assert hits == []
    assert walk.seeds == ()


def test_a_nearer_edge_outranks_a_farther_one() -> None:
    graph, _ = build_graph(CHAIN)
    hits, _ = local_search(graph, "lead time on SKU-0907?", CHUNKS, hops=2, k=5)
    scores = {hit.chunk.doc_id: hit.score for hit in hits}
    assert scores["supply"] > scores["terms"]


def test_the_graph_retriever_satisfies_the_retriever_protocol() -> None:
    graph, _ = build_graph(CHAIN)
    arm = GraphRetriever(graph=graph, hops=2)
    arm.index(CHUNKS)
    assert [hit.chunk.doc_id for hit in arm.search("lead time on SKU-0907?", 3)] == [
        "product",
        "supply",
        "terms",
    ]
    assert arm.last_walk is not None


def test_the_extractive_rule_returns_the_near_end_of_the_edge() -> None:
    """The finding EdgeReader exists for: a join's answer is the sentence least
    like the question, so a similarity-ranked reader returns the wrong one."""
    from fsllm.rag import ExtractiveReader

    context = "\n\n".join(chunk.text for chunk in CHUNKS)
    reply = ExtractiveReader().read("What is the lead time on SKU-0907?", context)
    assert "SKU-0907" in reply
    assert "nine working days" not in reply


def test_the_edge_reader_answers_the_join() -> None:
    graph, _ = build_graph(CHAIN)
    context = "\n\n".join(chunk.text for chunk in CHUNKS)
    reader = EdgeReader(graph=graph, hops=2)
    assert "nine working days" in reader.read("What is the lead time on SKU-0907?", context)


def test_the_edge_reader_falls_through_on_a_question_outside_the_vocabulary() -> None:
    from fsllm.rag import ExtractiveReader

    graph, _ = build_graph(CHAIN)
    reader = EdgeReader(graph=graph, hops=2, fallback=ExtractiveReader())
    assert reader.read("Is it stocked?", "It is stocked as SKU-0907.") != "I don't know."


def test_the_edge_reader_says_so_when_it_has_no_fallback() -> None:
    graph, _ = build_graph(CHAIN)
    assert EdgeReader(graph=graph).read("what is the weather", "") == "I don't know."


# --- communities ---------------------------------------------------------------

TWO_GROUPS = [
    triple("a", "supplies", "b"),
    triple("b", "supplies", "c"),
    triple("c", "supplies", "a"),
    triple("x", "serves", "y"),
    triple("y", "serves", "z"),
    triple("z", "serves", "x"),
    triple("a", "serves", "x"),
]


def test_louvain_finds_the_two_groups_that_are_there() -> None:
    graph, _ = build_graph(TWO_GROUPS)
    found = louvain(graph, seed=0)
    assert len(found) == 2
    assert found.modularity > 0.2


def test_modularity_of_one_community_holding_everything_is_zero() -> None:
    graph, _ = build_graph(TWO_GROUPS)
    assert modularity(graph, dict.fromkeys(graph.entities, 0)) == pytest.approx(0.0)


def test_community_ids_are_renumbered_by_size_so_two_runs_compare() -> None:
    graph, _ = build_graph([*TWO_GROUPS, triple("q", "supplies", "r")])
    sizes = louvain(graph, seed=0).sizes()
    assert sizes == sorted(sizes, reverse=True)


def test_the_property_check_finds_a_community_that_is_in_two_pieces() -> None:
    """Louvain can return one. Every unit test on modularity passes anyway."""
    graph, _ = build_graph([triple("a", "supplies", "b"), triple("c", "supplies", "d")])
    assert internally_split(graph, {"a": 0, "b": 0, "c": 0, "d": 0}) == (0,)


def test_a_connected_community_is_not_reported_as_split() -> None:
    graph, _ = build_graph([triple("a", "supplies", "b")])
    assert internally_split(graph, {"a": 0, "b": 0}) == ()


def test_refine_splits_the_pieces_and_the_check_then_passes() -> None:
    from fsllm.graph import Communities

    graph, _ = build_graph([triple("a", "supplies", "b"), triple("c", "supplies", "d")])
    broken = Communities(assignment={"a": 0, "b": 0, "c": 0, "d": 0}, modularity=0.0)
    fixed = refine(graph, broken)
    assert fixed.split == ()
    assert len(fixed) == 2


def test_repairing_a_split_community_raises_modularity() -> None:
    """Always, and the sign is Leiden's whole case: the partition Louvain
    returned was not even a local optimum of the objective it was maximising."""
    from fsllm.graph import Communities

    graph, _ = build_graph([triple("a", "supplies", "b"), triple("c", "supplies", "d")])
    broken = {"a": 0, "b": 0, "c": 0, "d": 0}
    before = modularity(graph, broken)
    after = refine(graph, Communities(assignment=broken, modularity=before))
    assert after.modularity > before


def test_a_partition_carries_the_resolution_it_was_scored_at() -> None:
    """Two modularities at two resolutions are two numbers."""
    graph, _ = build_graph(TWO_GROUPS)
    assert louvain(graph, seed=0, resolution=2.0).resolution == 2.0
    assert refine(graph, louvain(graph, seed=0, resolution=2.0)).resolution == 2.0


def test_adjusted_rand_is_one_for_the_same_partition_under_other_names() -> None:
    assert adjusted_rand({"a": 0, "b": 0, "c": 1}, {"a": "x", "b": "x", "c": "y"}) == pytest.approx(
        1.0
    )


def test_adjusted_rand_is_about_zero_for_an_unrelated_partition() -> None:
    left = {str(n): n % 2 for n in range(10)}
    right = {str(n): n % 5 for n in range(10)}
    assert abs(adjusted_rand(left, right)) < 0.3


def test_adjusted_rand_only_scores_the_keys_the_two_share() -> None:
    assert adjusted_rand({"a": 0, "b": 0, "z": 1}, {"a": "x", "b": "x"}) == pytest.approx(0.0)


# --- summaries and global search ------------------------------------------------


def test_a_summary_is_written_over_the_edges_not_the_text() -> None:
    graph, _ = build_graph(CHAIN)
    found = louvain(graph, seed=0)
    summaries = summarise_communities(graph, found, ExtractiveSummariser(), min_size=2)
    assert summaries
    assert "lead time" in summaries[0].text


def test_a_community_of_one_node_is_not_summarised() -> None:
    graph, _ = build_graph(TWO_GROUPS)
    found = louvain(graph, seed=0)
    assert all(
        len(s.entities) >= 2 for s in summarise_communities(graph, found, ExtractiveSummariser())
    )


def test_global_search_reports_what_the_map_step_touched() -> None:
    graph, _ = build_graph(CHAIN)
    summaries = summarise_communities(graph, louvain(graph, seed=0), ExtractiveSummariser())
    answer = global_search("what lead time is quoted?", summaries, k=2)
    assert answer.considered == len(summaries)
    assert answer.calls == 0


def test_global_search_drops_a_community_that_scored_nothing() -> None:
    graph, _ = build_graph(CHAIN)
    summaries = summarise_communities(graph, louvain(graph, seed=0), ExtractiveSummariser())
    assert global_search("zzzz qqqq", summaries).partials == ()


# --- structured retrieval -------------------------------------------------------


def test_an_aggregate_counts_what_no_passage_states() -> None:
    graph, _ = build_graph(
        [triple("m", "supplies", f"SKU-{n}") for n in range(5)] + [triple("h", "supplies", "SKU-9")]
    )
    result = aggregate(graph, AggregateQuery(op="count", predicate="supplies", subject="m"))
    assert result.value == 5


def test_an_aggregate_carries_the_sentences_that_back_it() -> None:
    graph, _ = build_graph([triple("m", "supplies", "SKU-1")])
    result = aggregate(graph, AggregateQuery(op="list", predicate="supplies", subject="m"))
    assert result.sentences


def test_a_query_naming_a_predicate_outside_the_vocabulary_raises() -> None:
    graph, _ = build_graph(CHAIN)
    with pytest.raises(ConfigError, match="unknown predicate"):
        aggregate(graph, AggregateQuery(op="count", predicate="invented"))


def test_a_query_naming_an_unknown_operation_raises() -> None:
    graph, _ = build_graph(CHAIN)
    with pytest.raises(ConfigError, match="unknown aggregate operation"):
        aggregate(graph, AggregateQuery(op="describe", predicate="supplies"))


def test_a_filter_reaches_an_entity_written_a_second_way() -> None:
    graph, _ = build_graph(CHAIN)
    result = aggregate(
        graph, AggregateQuery(op="count", predicate="lead_time", subject="Meridian Components Ltd")
    )
    assert result.value == 1


def test_the_planner_refuses_a_question_that_is_not_about_the_collection() -> None:
    graph, _ = build_graph(CHAIN)
    assert plan_aggregate("How do I return a damaged item?", graph) is None


def test_the_planner_refuses_when_its_filter_cannot_bind() -> None:
    """A SKU takes no part in `certified_as`, so this is a join, not an aggregate.
    An unfiltered aggregate here answers a question nobody asked."""
    graph, _ = build_graph([*CHAIN, triple("Meridian Components", "certified_as", "BS-4419")])
    assert plan_aggregate("Which certification covers SKU-0907?", graph) is None


def test_the_planner_binds_an_object_filter() -> None:
    graph, _ = build_graph(
        [triple("p", "warranty_term", "3-year"), triple("q", "warranty_term", "2-year")]
    )
    plan = plan_aggregate("How many products carry a 3-year warranty?", graph)
    assert plan is not None
    assert aggregate(graph, plan).value == 1


def test_every_predicate_the_planner_can_produce_is_in_the_vocabulary() -> None:
    from fsllm.graph import _AGGREGATE_WORDS

    assert {predicate for _, predicate in _AGGREGATE_WORDS} <= set(PREDICATES)


def test_predicate_of_returns_none_for_a_question_about_nothing_in_the_schema() -> None:
    assert predicate_of("How do I reset the firmware?") is None
