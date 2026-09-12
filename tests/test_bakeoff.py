"""Running the arms, and pricing what running them cost."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fsllm.bakeoff import (
    ARMS,
    ORDERS,
    REPORTABLE,
    Arm,
    BenchLedger,
    Bm25Store,
    FullContext,
    Headerless,
    LastSessions,
    NoContext,
    Reach,
    Window,
    absent,
    arm_named,
    ceiling,
    compare_arms,
    cost_curve,
    crossing,
    dependency_verdict,
    load_footprints,
    order_cost,
    ordered,
    run,
)
from fsllm.errors import ConfigError
from fsllm.longmem import load_questions, load_transcripts

DATA = Path(__file__).resolve().parents[1] / "parts" / "part-23-memory-benchmark" / "data"


@pytest.fixture(scope="module")
def corpus():
    return load_transcripts(DATA / "transcripts.json"), load_questions(DATA / "questions.json")


@pytest.fixture(scope="module")
def runs(corpus):
    transcripts, questions = corpus
    return [run(arm_named(name), transcripts, questions) for name in ARMS]


@pytest.fixture(scope="module")
def ceilings(corpus):
    transcripts, questions = corpus
    return {name: ceiling(arm_named(name), transcripts, questions) for name in ARMS}


@pytest.fixture(scope="module")
def footprints():
    return load_footprints(DATA / "footprints.json")


# -- the arms -------------------------------------------------------------


def test_every_named_arm_builds():
    for name in ARMS:
        assert isinstance(arm_named(name), Arm)


def test_an_unknown_arm_is_refused():
    with pytest.raises(ConfigError):
        arm_named("telepathy")


def test_a_zero_width_window_is_refused():
    with pytest.raises(ConfigError):
        Window(0)


def test_a_zero_retrieval_store_is_refused():
    with pytest.raises(ConfigError):
        Bm25Store(0)


def test_a_zero_session_arm_is_refused():
    with pytest.raises(ConfigError):
        LastSessions(0)


def test_full_context_sends_every_turn(corpus):
    transcripts, _ = corpus
    arm = FullContext()
    arm.prepare(transcripts[0])
    assert arm.context("anything").turns == len(transcripts[0].turns)


def test_no_context_sends_nothing(corpus):
    transcripts, _ = corpus
    arm = NoContext()
    arm.prepare(transcripts[0])
    got = arm.context("anything")
    assert got.text == "" and got.tokens == 0


def test_headerless_is_the_same_turns_and_fewer_tokens(corpus):
    transcripts, _ = corpus
    full, bare = FullContext(), Headerless()
    full.prepare(transcripts[0])
    bare.prepare(transcripts[0])
    assert bare.context("x").turns == full.context("x").turns
    assert bare.context("x").tokens < full.context("x").tokens


def test_a_window_keeps_the_end_and_drops_the_beginning(corpus):
    transcripts, _ = corpus
    arm = Window(16)
    arm.prepare(transcripts[0])
    text = arm.context("x").text
    assert transcripts[0].turns[-1].text in text
    assert transcripts[0].turns[0].text not in text


def test_a_retrieving_arm_performs_one_retrieval_per_question(corpus):
    transcripts, _ = corpus
    arm = Bm25Store(8)
    arm.prepare(transcripts[0])
    assert arm.context("loading bays").retrievals == 1


def test_a_retrieving_arm_keeps_the_session_header_on_what_it_returns(corpus):
    transcripts, _ = corpus
    arm = Bm25Store(8)
    arm.prepare(transcripts[0])
    assert "[Session" in arm.context("loading bays").text


def test_a_retrieving_arm_returns_at_most_what_was_asked_for(corpus):
    # And often fewer: BM25 scores only turns sharing a term with the query, so
    # a store's context size is bounded by k rather than equal to it. Its cost
    # is therefore a function of the question's vocabulary, which is a thing no
    # cost model that multiplies k by a token count will tell you.
    transcripts, _ = corpus
    arm = Bm25Store(8)
    arm.prepare(transcripts[0])
    narrow = arm.context("loading bays").turns
    wide = arm.context("the site and the work and the team and the year").turns
    assert 0 < narrow <= 8
    assert narrow < wide <= 8


def test_last_sessions_keeps_a_date(corpus):
    transcripts, _ = corpus
    arm = LastSessions(1)
    arm.prepare(transcripts[0])
    assert transcripts[0].sessions[-1].long_date in arm.context("x").text


# -- running --------------------------------------------------------------


def test_a_run_answers_every_question(runs, corpus):
    _, questions = corpus
    for got in runs:
        assert got.n == len(questions)


def test_a_missing_transcript_is_refused(corpus):
    transcripts, questions = corpus
    with pytest.raises(ConfigError):
        run(FullContext(), transcripts[:1], [q for q in questions if q.transcript_id == "conv-c"])


def test_an_unknown_order_is_refused(corpus):
    _, questions = corpus
    with pytest.raises(ConfigError):
        ordered(questions, "alphabetical-by-vibe")


def test_both_orders_keep_every_question(corpus):
    _, questions = corpus
    for how in ORDERS:
        assert len(ordered(questions, how)) == len(questions)


def test_grouped_order_keeps_a_transcript_together(corpus):
    _, questions = corpus
    ids = [q.transcript_id for q in ordered(questions, "grouped")]
    assert ids == sorted(ids)


def test_interleaved_order_does_not(corpus):
    _, questions = corpus
    ids = [q.transcript_id for q in ordered(questions, "interleaved")]
    assert ids != sorted(ids)


def test_the_order_does_not_change_the_answers(corpus):
    transcripts, questions = corpus
    a = run(Bm25Store(8), transcripts, questions, order="grouped")
    b = run(Bm25Store(8), transcripts, questions, order="interleaved")
    assert a.accuracy == b.accuracy


def test_a_run_records_a_layer_for_every_prediction(runs):
    for got in runs:
        assert all(p.layer for p in got.predictions)


def test_layers_are_reported_separately(runs):
    # Part 13's rule: report the layers, never the blend.
    for got in runs:
        assert set(got.by_layer()) == {"derived", "authored"}


# -- the ceiling ----------------------------------------------------------


def test_full_context_reaches_everything(ceilings):
    assert ceilings["full-context"].overall == 1.0


def test_no_context_reaches_only_the_abstentions(ceilings):
    got = ceilings["no-context"]
    assert got.per_category[5] == 1.0
    assert all(v == 0.0 for c, v in got.per_category.items() if c != 5)


def test_dropping_the_session_header_lowers_the_temporal_ceiling(ceilings):
    assert ceilings["headerless"].per_category[2] < ceilings["full-context"].per_category[2]


def test_the_header_loss_is_invisible_in_the_score(runs):
    # The instrument's whole justification: the ceiling sees a loss the score
    # cannot, because the fixed reader could not use a header either way.
    by_arm = {r.arm: r for r in runs}
    assert by_arm["headerless"].accuracy == by_arm["full-context"].accuracy


def test_retrieval_reaches_less_than_everything_but_more_than_a_window(ceilings):
    assert (
        ceilings["window-16"].overall
        < ceilings["bm25-8"].overall
        < ceilings["full-context"].overall
    )


def test_a_missing_transcript_is_refused_by_the_ceiling_too(corpus):
    transcripts, questions = corpus
    with pytest.raises(ConfigError):
        ceiling(FullContext(), transcripts[:1], questions)


# -- the ledger -----------------------------------------------------------


def test_the_pools_memory_column_is_beaten_by_an_arm_it_never_runs(runs, ceilings):
    led = compare_arms(runs, ceilings=ceilings)
    by_arm = {r.arm: r for r in led.rows}
    assert by_arm["bm25-8"].accuracy > by_arm["full-context"].accuracy
    assert by_arm["bm25-8"].prompt_tokens < by_arm["full-context"].prompt_tokens


def test_the_extraction_gap_grows_with_the_context_handed_over(runs, ceilings):
    led = compare_arms(runs, ceilings=ceilings)
    by_arm = {r.arm: r for r in led.rows}
    assert by_arm["full-context"].extraction_gap > by_arm["bm25-8"].extraction_gap


def test_no_context_has_no_extraction_gap(runs, ceilings):
    by_arm = {r.arm: r for r in compare_arms(runs, ceilings=ceilings).rows}
    assert by_arm["no-context"].extraction_gap == 0.0


def test_a_bad_basis_is_refused(runs):
    with pytest.raises(ConfigError):
        compare_arms(runs, basis="vibes")


def test_a_ledger_on_one_basis_is_comparable(runs):
    assert compare_arms(runs, basis="cached").comparable() is None


def test_a_ledger_mixing_bases_refuses_in_words(runs):
    # Part 14 refuses across tools, 18 across bound, 19 across budget, 22 across
    # the basis. The refusal is a string, not an exception, because the right
    # answer is usually "compare them anyway and put this in the caption".
    cached = compare_arms(runs[:2], basis="cached")
    listed = compare_arms(runs[2:4], basis="list")
    note = BenchLedger(
        rows=cached.rows + listed.rows, model="claude-opus-5", basis="cached"
    ).comparable()
    assert note is not None and "bases" in note


def test_the_table_renders_every_arm(runs, ceilings):
    table = compare_arms(runs, ceilings=ceilings).table()
    for name in ARMS:
        assert name in table


def test_something_is_dominated(runs, ceilings):
    assert compare_arms(runs, ceilings=ceilings).dominated()


def test_the_cheapest_arm_is_the_one_that_sends_least(runs):
    led = compare_arms(runs, basis="list")
    assert led.cheapest is not None and led.cheapest.arm == "no-context"


def test_the_basis_changes_the_ordering_by_cost(runs):
    cached = {r.arm: r.controlled_usd for r in compare_arms(runs, basis="cached").rows}
    listed = {r.arm: r.controlled_usd for r in compare_arms(runs, basis="list").rows}
    # Part 22's finding, arriving at a benchmark: the arm with the stable prefix
    # is the one the cache rescues, and it is the arm that sends the most.
    assert cached["full-context"] < listed["full-context"] / 5


def test_a_short_prefix_falls_below_the_cache_floor(runs):
    by_arm = {r.arm: r for r in compare_arms(runs, basis="cached").rows}
    # window-16 sends fewer tokens than window-32 and costs more, because its
    # prefix is under ModelSpec.cache_min_tokens and nothing is read back.
    assert by_arm["window-16"].prompt_tokens < by_arm["window-32"].prompt_tokens
    assert by_arm["window-16"].controlled_usd > by_arm["window-32"].controlled_usd


def test_a_retrieving_arm_never_caches(runs):
    by_arm = {r.arm: r for r in compare_arms(runs, basis="cached").rows}
    assert by_arm["bm25-8"].hit_rate == 0.0


def test_the_long_context_arm_caches_almost_everything(runs):
    by_arm = {r.arm: r for r in compare_arms(runs, basis="cached").rows}
    assert by_arm["full-context"].hit_rate > 0.9


# -- the crossing and the order ------------------------------------------


def test_a_cost_curve_rises_with_depth(corpus):
    transcripts, questions = corpus
    curve = cost_curve(Bm25Store(8), transcripts, questions, depths=(1, 4, 8))
    assert [usd for _, usd in curve] == sorted(usd for _, usd in curve)


def test_the_store_is_ahead_at_the_depth_the_benchmark_runs(corpus):
    transcripts, questions = corpus
    got = crossing(Bm25Store(8), FullContext(), transcripts, questions)
    assert got.store_wins


def test_pricing_at_list_never_lets_long_context_catch_up(corpus):
    transcripts, questions = corpus
    got = crossing(Bm25Store(8), FullContext(), transcripts, questions, basis="list")
    assert got.at is None and got.implied is None
    assert got.ratio > 5


def test_pricing_with_the_cache_puts_a_crossing_within_reach(corpus):
    transcripts, questions = corpus
    got = crossing(Bm25Store(8), FullContext(), transcripts, questions, basis="cached")
    assert got.implied is not None and got.implied > got.measured
    assert got.ratio < 2


def test_the_order_questions_are_asked_in_changes_the_bill(corpus):
    transcripts, questions = corpus
    got = order_cost(FullContext(), transcripts, questions)
    assert got.ratio > 2


def test_an_arm_that_never_cached_cannot_lose_by_being_interleaved(corpus):
    transcripts, questions = corpus
    got = order_cost(Bm25Store(8), transcripts, questions)
    assert got.ratio == pytest.approx(1.0)


# -- the frameworks -------------------------------------------------------


def test_four_frameworks_are_recorded(footprints):
    assert len(footprints) == 4


def test_a_fixture_without_provenance_is_refused(tmp_path):
    bad = tmp_path / "f.json"
    bad.write_text(json.dumps({"frameworks": []}))
    with pytest.raises(ConfigError):
        load_footprints(bad)


def test_no_framework_reports_what_it_spent_in_money(footprints):
    assert "cost_usd" in Reach(footprints).universal_gap


def test_the_richest_accounting_is_not_the_most_popular(footprints):
    by_name = {f.name: f for f in footprints}
    assert len(by_name["letta"].reports) > len(by_name["mem0"].reports)
    assert by_name["mem0"].reports == ()


def test_one_framework_does_not_import_on_a_clean_install(footprints):
    broken = [f for f in footprints if not f.imports_clean]
    assert [f.name for f in broken] == ["graphiti"]
    assert "httpx" in broken[0].import_error


def test_absent_is_the_complement_of_reports(footprints):
    for f in footprints:
        assert set(absent(f)) | set(f.reports) == set(REPORTABLE)
        assert not set(absent(f)) & set(f.reports)


def test_only_the_framework_with_both_token_sides_is_priceable(footprints):
    assert {f.name for f in footprints if f.priceable} == {"letta", "graphiti"}


def test_a_client_size_is_not_a_system_size(footprints):
    by_name = {f.name: f for f in footprints}
    # 10 MB of client, 596 MB of server. The number you would put in a
    # dependency table is wrong by a factor of sixty.
    assert by_name["letta"].size_mb == 10
    assert "596" in by_name["letta"].needs


def test_every_framework_fails_at_least_two_of_the_three_reasons(footprints):
    for f in footprints:
        assert dependency_verdict(f).reasons >= 2
        assert not dependency_verdict(f).admit


def test_the_import_reason_never_applies_because_of_the_gate(footprints):
    for f in footprints:
        assert not dependency_verdict(f).dirties_import


def test_the_reach_table_names_the_universal_gap(footprints):
    assert "cost_usd" in Reach(footprints).table()
