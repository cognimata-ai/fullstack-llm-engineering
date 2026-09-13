"""Grader for exercise 27. Passes or fails; nothing here is self-assessed.

Every check takes the facts it needs as arguments -- a rate card, a list of
durations, a handful of calls. No network, no subprocess, no model, and no
reading of the real environment.
"""

from __future__ import annotations

from collections.abc import Sequence
from types import ModuleType

import pytest
from fixtures import (
    CAUSES,
    COLD_START,
    FREE,
    LAYERS,
    RATES,
    READ_MULTIPLIER,
    WRITE_MULTIPLIER,
    Attempt,
    CallRow,
    Counts,
    Rate,
)

# --- small, explicit material --------------------------------------------------------

PREFIX = {
    "identity": "You answer questions about orders. " * 20,
    "tools": '{"name": "search", "description": "Search the catalogue."}',
    "context": "AAA\n\nBBB",
    "memory": "The customer is on a business account.",
}

LADDER = [float(v) for v in range(1, 101)]
"""1..100, so a percentile's answer is its own number and mistakes are obvious."""

DEEP = RATES["deep"]
FAST = RATES["fast"]


def call(
    call_id: str,
    *,
    purpose: str = "answer",
    t_s: float = 0.0,
    tier: str = "deep",
    prompt: int = 2_000,
    output: int = 100,
    prefix: int = 1_500,
) -> CallRow:
    return CallRow(
        id=call_id,
        purpose=purpose,
        t_s=t_s,
        tier=tier,
        prompt_tokens=prompt,
        output_tokens=output,
        prefix_tokens=prefix,
    )


def session(calls: int, *, gap_s: float, tier: str = "deep", **kwargs: object) -> list[CallRow]:
    return [
        call(f"c{i}", t_s=i * gap_s, tier=tier, **kwargs)  # type: ignore[arg-type]
        for i in range(calls)
    ]


# --- group one: render the prefix -------------------------------------------------------


def test_the_prefix_renders_in_the_pinned_order(ex: ModuleType) -> None:
    assert (
        ex.render_prefix({"identity": "a", "tools": "b", "context": "c", "memory": "d"}) == "abcd"
    )


def test_a_dict_in_another_order_renders_identically(ex: ModuleType) -> None:
    forward = ex.render_prefix({"identity": "a", "tools": "b", "context": "c", "memory": "d"})
    backward = ex.render_prefix({"memory": "d", "context": "c", "tools": "b", "identity": "a"})
    assert forward == backward


def test_a_missing_layer_renders_empty_and_keeps_its_position(ex: ModuleType) -> None:
    assert ex.render_prefix({"identity": "a", "memory": "d"}) == "ad"


def test_an_empty_mapping_renders_nothing(ex: ModuleType) -> None:
    assert ex.render_prefix({}) == ""


def test_nothing_is_inserted_between_layers(ex: ModuleType) -> None:
    rendered = ex.render_prefix(PREFIX)
    assert rendered == "".join(PREFIX[name] for name in LAYERS)


# --- group one: fingerprints --------------------------------------------------------------


def test_there_is_a_fingerprint_per_layer_plus_the_whole_prefix(ex: ModuleType) -> None:
    marks = ex.fingerprints(PREFIX)
    assert set(marks) == set(LAYERS) | {"prefix"}


def test_every_fingerprint_is_twelve_hex_characters(ex: ModuleType) -> None:
    for value in ex.fingerprints(PREFIX).values():
        assert len(value) == 12
        assert all(character in "0123456789abcdef" for character in value)


def test_the_prefix_fingerprint_moves_when_one_layer_does(ex: ModuleType) -> None:
    moved = dict(PREFIX, tools=PREFIX["tools"] + " ")
    assert ex.fingerprints(PREFIX)["prefix"] != ex.fingerprints(moved)["prefix"]


def test_only_the_layer_that_moved_has_a_new_fingerprint(ex: ModuleType) -> None:
    moved = dict(PREFIX, memory="something else")
    before, after = ex.fingerprints(PREFIX), ex.fingerprints(moved)
    assert before["memory"] != after["memory"]
    assert before["identity"] == after["identity"]
    assert before["tools"] == after["tools"]
    assert before["context"] == after["context"]


def test_the_prefix_fingerprint_is_over_the_rendered_prefix(ex: ModuleType) -> None:
    from fixtures import sha12

    assert ex.fingerprints(PREFIX)["prefix"] == sha12(ex.render_prefix(PREFIX))


def test_an_absent_layer_fingerprints_as_the_empty_string(ex: ModuleType) -> None:
    from fixtures import sha12

    assert ex.fingerprints({"identity": "a"})["memory"] == sha12("")


# --- group one: what moved -----------------------------------------------------------------


def test_a_stable_prefix_moved_nothing(ex: ModuleType) -> None:
    assert ex.moved_layers(PREFIX, dict(PREFIX)) == ()


def test_the_moved_layers_come_back_in_render_order(ex: ModuleType) -> None:
    after = dict(PREFIX, memory="new", identity="new")
    assert ex.moved_layers(PREFIX, after) == ("identity", "memory")


def test_a_reordering_of_equal_length_is_still_a_drift(ex: ModuleType) -> None:
    # The two context files swap. Same length, different bytes, new cache key.
    after = dict(PREFIX, context="BBB\n\nAAA")
    assert ex.moved_layers(PREFIX, after) == ("context",)
    assert len(ex.render_prefix(after)) == len(ex.render_prefix(PREFIX))


def test_adding_a_layer_that_was_absent_is_a_drift(ex: ModuleType) -> None:
    assert ex.moved_layers({"identity": "a"}, {"identity": "a", "tools": "b"}) == ("tools",)


def test_a_layer_going_from_absent_to_empty_is_not_a_drift(ex: ModuleType) -> None:
    assert ex.moved_layers({"identity": "a"}, {"identity": "a", "tools": ""}) == ()


# --- group one: why no read ---------------------------------------------------------------


def test_a_healthy_prefix_has_no_cause_at_all(ex: ModuleType) -> None:
    result = ex.why_no_read(prefix_tokens=2_000, floor=512, marked=True)
    assert result.causes == ()
    assert result.cause is None
    assert result.multiplier == pytest.approx(1.0)


def test_not_asking_is_the_first_cause(ex: ModuleType) -> None:
    result = ex.why_no_read(prefix_tokens=2_000, floor=512, marked=False)
    assert result.cause == "no-marker"


def test_below_the_floor_the_marker_is_ignored(ex: ModuleType) -> None:
    result = ex.why_no_read(prefix_tokens=611, floor=4_096, marked=True)
    assert result.cause == "below-floor"


def test_a_moved_prefix_is_named(ex: ModuleType) -> None:
    result = ex.why_no_read(prefix_tokens=2_000, floor=512, marked=True, drifted=("identity",))
    assert result.cause == "prefix-drift"


def test_a_gap_wider_than_the_ttl_expires_the_entry(ex: ModuleType) -> None:
    result = ex.why_no_read(prefix_tokens=2_000, floor=512, marked=True, gap_s=900.0, ttl_s=300.0)
    assert result.cause == "expired"


def test_a_gap_inside_the_ttl_is_not_a_cause(ex: ModuleType) -> None:
    result = ex.why_no_read(prefix_tokens=2_000, floor=512, marked=True, gap_s=10.0, ttl_s=300.0)
    assert result.causes == ()


def test_a_first_request_is_a_cold_start_and_not_an_expiry(ex: ModuleType) -> None:
    result = ex.why_no_read(prefix_tokens=2_000, floor=512, marked=True, gap_s=None)
    assert "expired" not in result.causes


def test_every_cause_that_holds_is_reported(ex: ModuleType) -> None:
    result = ex.why_no_read(
        prefix_tokens=10,
        floor=4_096,
        marked=False,
        drifted=("tools",),
        gap_s=900.0,
        ttl_s=300.0,
    )
    assert result.causes == CAUSES


def test_the_causes_come_back_earliest_first(ex: ModuleType) -> None:
    result = ex.why_no_read(
        prefix_tokens=2_000, floor=512, marked=True, drifted=("tools",), gap_s=900.0, ttl_s=300.0
    )
    assert result.causes == ("prefix-drift", "expired")


def test_an_unhonoured_marker_costs_nothing(ex: ModuleType) -> None:
    for marked, floor in ((False, 512), (True, 4_096)):
        result = ex.why_no_read(prefix_tokens=611, floor=floor, marked=marked)
        assert result.multiplier == pytest.approx(1.0), result.causes


def test_an_unhonoured_marker_costs_nothing_even_when_the_prefix_also_moved(
    ex: ModuleType,
) -> None:
    result = ex.why_no_read(prefix_tokens=10, floor=4_096, marked=True, drifted=("tools",))
    assert set(result.causes) == {"below-floor", "prefix-drift"}
    assert result.multiplier == pytest.approx(1.0)


def test_a_honoured_marker_over_a_moving_key_costs_more_than_no_cache(ex: ModuleType) -> None:
    result = ex.why_no_read(prefix_tokens=2_000, floor=512, marked=True, drifted=("identity",))
    assert result.multiplier == pytest.approx(WRITE_MULTIPLIER)
    assert result.multiplier > 1.0


def test_an_expired_entry_costs_the_same_premium(ex: ModuleType) -> None:
    result = ex.why_no_read(prefix_tokens=2_000, floor=512, marked=True, gap_s=600.0, ttl_s=300.0)
    assert result.multiplier == pytest.approx(WRITE_MULTIPLIER)


def test_exactly_two_of_the_four_causes_are_free(ex: ModuleType) -> None:
    expensive = []
    for cause in CAUSES:
        kwargs: dict[str, object] = {"prefix_tokens": 2_000, "floor": 512, "marked": True}
        if cause == "no-marker":
            kwargs["marked"] = False
        elif cause == "below-floor":
            kwargs["floor"] = 4_096
        elif cause == "prefix-drift":
            kwargs["drifted"] = ("tools",)
        else:
            kwargs["gap_s"] = 900.0
        if ex.why_no_read(**kwargs).multiplier > 1.0:  # type: ignore[arg-type]
            expensive.append(cause)
    assert sorted(expensive) == sorted(set(CAUSES) - set(FREE))


# --- group one: what the wire shows -----------------------------------------------------------


def test_a_read_settles_it(ex: ModuleType) -> None:
    reading = ex.what_the_wire_shows([Counts(fresh=10, read=900, output=5)])
    assert reading.consistent_with == ()
    assert reading.healthy


def test_nothing_written_cannot_separate_the_two_free_causes(ex: ModuleType) -> None:
    reading = ex.what_the_wire_shows([Counts(fresh=900, output=5)])
    assert set(reading.consistent_with) == set(FREE)


def test_one_write_cannot_be_told_from_a_cold_start(ex: ModuleType) -> None:
    reading = ex.what_the_wire_shows([Counts(fresh=10, written=900, output=5)])
    assert COLD_START in reading.consistent_with


def test_writing_on_every_call_cannot_separate_drift_from_expiry(ex: ModuleType) -> None:
    rows = [Counts(fresh=10, written=900, output=5) for _ in range(4)]
    reading = ex.what_the_wire_shows(rows)
    assert set(reading.consistent_with) == {"prefix-drift", "expired"}
    assert COLD_START not in reading.consistent_with


def test_one_read_anywhere_in_the_run_is_enough(ex: ModuleType) -> None:
    rows = [Counts(fresh=10, written=900, output=5)] * 3 + [Counts(fresh=10, read=900, output=5)]
    assert ex.what_the_wire_shows(rows).healthy


def test_the_wire_never_names_a_single_cause(ex: ModuleType) -> None:
    # Four causes, one bit. Every unhealthy reading is ambiguous.
    for rows in (
        [Counts(fresh=900, output=5)],
        [Counts(fresh=10, written=900, output=5)],
        [Counts(fresh=10, written=900, output=5)] * 3,
    ):
        assert len(ex.what_the_wire_shows(rows).consistent_with) > 1


def test_no_responses_is_refused(ex: ModuleType) -> None:
    with pytest.raises(ValueError):
        ex.what_the_wire_shows([])


# --- group two: pricing one call ------------------------------------------------------------------


def test_fresh_input_is_priced_at_the_input_rate(ex: ModuleType) -> None:
    assert ex.price_call(Counts(fresh=1_000_000), DEEP) == pytest.approx(DEEP.input_per_mtok)


def test_output_is_priced_at_the_output_rate(ex: ModuleType) -> None:
    assert ex.price_call(Counts(output=1_000_000), DEEP) == pytest.approx(DEEP.output_per_mtok)


def test_a_cache_read_is_a_tenth_of_a_fresh_token(ex: ModuleType) -> None:
    fresh = ex.price_call(Counts(fresh=1_000), DEEP)
    read = ex.price_call(Counts(read=1_000), DEEP)
    assert read == pytest.approx(fresh * READ_MULTIPLIER)


def test_a_cache_write_costs_a_quarter_more_than_a_fresh_token(ex: ModuleType) -> None:
    fresh = ex.price_call(Counts(fresh=1_000), DEEP)
    written = ex.price_call(Counts(written=1_000), DEEP)
    assert written == pytest.approx(fresh * WRITE_MULTIPLIER)


def test_the_lines_add_up(ex: ModuleType) -> None:
    counts = Counts(fresh=100, read=900, written=200, output=50)
    parts = sum(
        ex.price_call(one, DEEP)
        for one in (
            Counts(fresh=counts.fresh),
            Counts(read=counts.read),
            Counts(written=counts.written),
            Counts(output=counts.output),
        )
    )
    assert ex.price_call(counts, DEEP) == pytest.approx(parts)


def test_an_empty_call_costs_nothing(ex: ModuleType) -> None:
    assert ex.price_call(Counts(), DEEP) == pytest.approx(0.0)


def test_the_cheaper_tier_is_cheaper_for_the_same_tokens(ex: ModuleType) -> None:
    counts = Counts(fresh=1_000, output=100)
    assert ex.price_call(counts, FAST) < ex.price_call(counts, DEEP)


# --- group two: billing a run ------------------------------------------------------------------------


def test_a_run_of_one_call_writes_and_reads_nothing(ex: ModuleType) -> None:
    result = ex.bill_run([call("c0")], RATES)
    assert result.read_tokens == 0
    assert result.causes == {}


def test_the_second_call_reads_what_the_first_wrote(ex: ModuleType) -> None:
    result = ex.bill_run(session(2, gap_s=30.0), RATES)
    assert result.read_tokens == 1_500
    assert result.causes == {}


def test_caching_a_stable_prefix_is_worth_more_than_it_costs(ex: ModuleType) -> None:
    calls = session(20, gap_s=30.0)
    cached = ex.bill_run(calls, RATES)
    plain = ex.bill_run(calls, RATES, marked=False)
    assert cached.total_usd < plain.total_usd
    assert cached.read_share > 0.5


def test_a_moving_prefix_costs_more_than_not_caching_at_all(ex: ModuleType) -> None:
    calls = session(20, gap_s=30.0)
    plain = ex.bill_run(calls, RATES, marked=False)
    drifting = ex.bill_run(calls, RATES, drifting=True)
    assert drifting.total_usd > plain.total_usd
    assert drifting.read_tokens == 0


def test_an_unmarked_run_names_the_cause_on_every_call(ex: ModuleType) -> None:
    result = ex.bill_run(session(5, gap_s=30.0), RATES, marked=False)
    assert result.causes == {"no-marker": 5}


def test_a_drifting_run_names_drift_on_every_call_after_the_first(ex: ModuleType) -> None:
    result = ex.bill_run(session(5, gap_s=30.0), RATES, drifting=True)
    assert result.causes.get("prefix-drift") == 5


def test_the_cheap_tier_cannot_cache_this_prefix(ex: ModuleType) -> None:
    # 1,500 tokens clears deep's 512 floor and sits under fast's 4,096.
    result = ex.bill_run(session(6, gap_s=30.0, tier="fast"), RATES)
    assert result.read_tokens == 0
    assert result.causes == {"below-floor": 6}


def test_the_same_prefix_caches_on_the_expensive_tier(ex: ModuleType) -> None:
    result = ex.bill_run(session(6, gap_s=30.0, tier="deep"), RATES)
    assert result.read_tokens > 0
    assert result.causes == {}


def test_calls_further_apart_than_the_ttl_never_read(ex: ModuleType) -> None:
    result = ex.bill_run(session(6, gap_s=600.0), RATES, ttl_s=300.0)
    assert result.read_tokens == 0
    assert result.causes.get("expired") == 5


def test_each_tier_keeps_its_own_entry(ex: ModuleType) -> None:
    calls = [
        call("a", t_s=0.0, tier="deep"),
        call("b", t_s=10.0, tier="balanced", prefix=1_500),
        call("c", t_s=20.0, tier="deep"),
    ]
    result = ex.bill_run(calls, RATES)
    # The balanced call in the middle does not evict deep's entry.
    assert result.read_tokens == 1_500


def test_a_read_refreshes_the_entry(ex: ModuleType) -> None:
    # Four calls 200s apart: every gap is inside a 300s TTL, so all read.
    result = ex.bill_run(session(4, gap_s=200.0), RATES, ttl_s=300.0)
    assert result.read_tokens == 3 * 1_500


def test_the_prompt_total_counts_every_token_however_it_was_billed(ex: ModuleType) -> None:
    calls = session(4, gap_s=30.0)
    assert ex.bill_run(calls, RATES).prompt_tokens == 4 * 2_000


def test_the_bill_splits_by_purpose(ex: ModuleType) -> None:
    calls = [
        call("a", purpose="answer", t_s=0.0),
        call("b", purpose="grade", t_s=5.0),
        call("c", purpose="answer", t_s=10.0),
    ]
    result = ex.bill_run(calls, RATES)
    assert set(result.by_purpose) == {"answer", "grade"}
    assert sum(result.by_purpose.values()) == pytest.approx(result.total_usd)


def test_an_empty_run_costs_nothing_and_says_so(ex: ModuleType) -> None:
    result = ex.bill_run([], RATES)
    assert result.total_usd == pytest.approx(0.0)
    assert result.read_share == 0.0


# --- group two: the crossing ---------------------------------------------------------------------------


def test_a_dense_tier_keeps_its_prefix_warm(ex: ModuleType) -> None:
    result = ex.min_traffic_share(calls=120, window_s=3600.0, ttl_s=300.0, share=0.5)
    assert result.pays
    assert result.gap_s == pytest.approx(60.0)


def test_a_sparse_tier_writes_every_time(ex: ModuleType) -> None:
    result = ex.min_traffic_share(calls=120, window_s=3600.0, ttl_s=300.0, share=0.02)
    assert not result.pays
    assert result.gap_s > 300.0


def test_the_minimum_share_is_where_the_gap_equals_the_ttl(ex: ModuleType) -> None:
    result = ex.min_traffic_share(calls=120, window_s=3600.0, ttl_s=300.0, share=1.0)
    assert result.min_share == pytest.approx(0.1)


def test_the_line_does_not_move_with_how_cheap_the_tier_is(ex: ModuleType) -> None:
    # There is no rate in the signature at all, which is the point.
    a = ex.min_traffic_share(calls=100, window_s=1000.0, ttl_s=300.0, share=0.5)
    b = ex.min_traffic_share(calls=100, window_s=1000.0, ttl_s=300.0, share=0.5)
    assert a.min_share == pytest.approx(b.min_share)


def test_a_quiet_service_cannot_cache_a_tier_at_any_share(ex: ModuleType) -> None:
    result = ex.min_traffic_share(calls=6, window_s=3600.0, ttl_s=300.0, share=1.0)
    assert result.min_share == pytest.approx(1.0)
    assert not result.pays


def test_a_share_of_zero_is_refused(ex: ModuleType) -> None:
    with pytest.raises(ValueError):
        ex.min_traffic_share(calls=10, window_s=10.0, ttl_s=10.0, share=0.0)


def test_a_share_above_one_is_refused(ex: ModuleType) -> None:
    with pytest.raises(ValueError):
        ex.min_traffic_share(calls=10, window_s=10.0, ttl_s=10.0, share=1.5)


def test_a_run_with_no_calls_is_refused(ex: ModuleType) -> None:
    with pytest.raises(ValueError):
        ex.min_traffic_share(calls=0, window_s=10.0, ttl_s=10.0, share=0.5)


# --- group two: the decision -------------------------------------------------------------------------------


def test_the_cheapest_arm_that_clears_the_bar_is_chosen(ex: ModuleType) -> None:
    rows = [("deep", 0.26, 1.0), ("routed", 0.22, 0.87), ("skip", 0.20, 0.98)]
    assert ex.cheapest_that_answers(rows, 0.95) == ("skip", 0.20, 0.98)


def test_an_arm_that_is_cheaper_because_it_is_wrong_is_not_chosen(ex: ModuleType) -> None:
    rows = [("deep", 0.26, 1.0), ("broken", 0.01, 0.10)]
    assert ex.cheapest_that_answers(rows, 0.95) == ("deep", 0.26, 1.0)


def test_a_bar_nothing_clears_returns_nothing(ex: ModuleType) -> None:
    rows = [("deep", 0.26, 0.90), ("routed", 0.22, 0.87)]
    assert ex.cheapest_that_answers(rows, 0.99) is None


def test_the_bar_is_inclusive(ex: ModuleType) -> None:
    rows = [("exact", 0.10, 0.95), ("dearer", 0.20, 1.0)]
    assert ex.cheapest_that_answers(rows, 0.95) == ("exact", 0.10, 0.95)


def test_an_empty_table_returns_nothing(ex: ModuleType) -> None:
    assert ex.cheapest_that_answers([], 0.5) is None


# --- group three: the percentile ----------------------------------------------------------------------------


def test_a_percentile_is_its_own_value_on_the_ladder(ex: ModuleType) -> None:
    assert ex.nearest_rank(LADDER, 0.95) == 95.0
    assert ex.nearest_rank(LADDER, 0.50) == 50.0
    assert ex.nearest_rank(LADDER, 0.99) == 99.0


def test_nearest_rank_returns_an_observation_that_really_happened(ex: ModuleType) -> None:
    values = [3.0, 1.0, 90.0, 2.0]
    assert ex.nearest_rank(values, 0.95) in values


def test_it_never_interpolates(ex: ModuleType) -> None:
    assert ex.nearest_rank([10.0, 20.0], 0.5) in (10.0, 20.0)


def test_the_extremes_are_the_extremes(ex: ModuleType) -> None:
    assert ex.nearest_rank(LADDER, 0.0) == 1.0
    assert ex.nearest_rank(LADDER, 1.0) == 100.0


def test_the_sample_does_not_have_to_arrive_sorted(ex: ModuleType) -> None:
    assert ex.nearest_rank(list(reversed(LADDER)), 0.95) == 95.0


def test_a_single_observation_is_every_percentile_of_itself(ex: ModuleType) -> None:
    assert ex.nearest_rank([7.0], 0.99) == 7.0


def test_an_empty_sample_is_refused_rather_than_reported_as_zero(ex: ModuleType) -> None:
    with pytest.raises(ValueError):
        ex.nearest_rank([], 0.95)


def test_a_quantile_outside_the_unit_interval_is_refused(ex: ModuleType) -> None:
    with pytest.raises(ValueError):
        ex.nearest_rank(LADDER, 1.5)


# --- group three: the floor ---------------------------------------------------------------------------------


def test_a_p95_needs_twenty_observations(ex: ModuleType) -> None:
    assert ex.smallest_sample(0.95) == 20


def test_a_p99_needs_a_hundred(ex: ModuleType) -> None:
    assert ex.smallest_sample(0.99) == 100


def test_a_p90_needs_ten_and_a_p50_needs_two(ex: ModuleType) -> None:
    assert ex.smallest_sample(0.90) == 10
    assert ex.smallest_sample(0.50) == 2


def test_below_the_floor_the_p95_really_is_the_maximum(ex: ModuleType) -> None:
    for size in (2, 5, 12, 19):
        sample = [float(v) for v in range(1, size + 1)]
        assert ex.nearest_rank(sample, 0.95) == max(sample)


def test_at_the_floor_it_stops_being_the_maximum(ex: ModuleType) -> None:
    sample = [float(v) for v in range(1, 21)]
    assert ex.nearest_rank(sample, 0.95) < max(sample)


def test_below_the_floor_the_p95_and_the_p99_are_the_same_number(ex: ModuleType) -> None:
    sample = [1.0, 2.0, 3.0, 50.0]
    assert ex.nearest_rank(sample, 0.95) == ex.nearest_rank(sample, 0.99)


def test_a_quantile_of_one_is_refused_because_it_has_no_floor(ex: ModuleType) -> None:
    with pytest.raises(ValueError):
        ex.smallest_sample(1.0)


# --- group three: pooling -------------------------------------------------------------------------------------


def test_averaging_two_shards_is_not_the_pooled_percentile(ex: ModuleType) -> None:
    result = ex.pool_percentile([[1.0] * 100, [100.0] * 100], 0.95)
    assert result.naive == pytest.approx(50.5)
    assert result.pooled == pytest.approx(100.0)
    assert result.misleading


def test_identical_shards_are_the_one_case_averaging_is_exact(ex: ModuleType) -> None:
    result = ex.pool_percentile([LADDER, LADDER], 0.95)
    assert result.naive == pytest.approx(result.pooled)
    assert not result.misleading


def test_each_shards_own_value_is_reported(ex: ModuleType) -> None:
    result = ex.pool_percentile([[1.0] * 100, [100.0] * 100], 0.95)
    assert result.per_shard == (1.0, 100.0)


def test_the_relative_error_is_signed(ex: ModuleType) -> None:
    high = ex.pool_percentile([[1.0] * 100, [100.0] * 100], 0.95)
    assert high.relative_error < 0  # the average understates the pooled tail here
    low = ex.pool_percentile([[1.0] * 10, [100.0] * 190], 0.05)
    assert low.relative_error > 0


def test_one_shard_is_its_own_answer_and_is_refused(ex: ModuleType) -> None:
    with pytest.raises(ValueError):
        ex.pool_percentile([LADDER], 0.95)


def test_an_empty_shard_is_refused_rather_than_skipped(ex: ModuleType) -> None:
    with pytest.raises(ValueError):
        ex.pool_percentile([LADDER, []], 0.95)


# --- group three: the tail you deleted -------------------------------------------------------------------------


def _mixed(kept: int, failed: int) -> list[Attempt]:
    ok = [Attempt(float(v), True) for v in range(1, kept + 1)]
    bad = [Attempt(1000.0, False) for _ in range(failed)]
    return ok + bad


def test_a_success_only_table_under_reports_the_tail(ex: ModuleType) -> None:
    result = ex.with_failures(_mixed(95, 5))
    assert result.complete_p95 > result.observed_p95
    assert result.complete_p99 > result.observed_p99


def test_the_kept_and_attempted_counts_are_both_reported(ex: ModuleType) -> None:
    result = ex.with_failures(_mixed(90, 10))
    assert result.kept == 90
    assert result.attempts == 100
    assert result.drop_rate == pytest.approx(0.10)


def test_the_timeout_duration_is_taken_as_measured(ex: ModuleType) -> None:
    result = ex.with_failures([Attempt(10.0, True), Attempt(60_000.0, False)])
    assert result.complete_p99 == pytest.approx(60_000.0)


def test_nothing_moves_when_nothing_failed(ex: ModuleType) -> None:
    attempts = [Attempt(float(v), True) for v in range(1, 101)]
    result = ex.with_failures(attempts)
    assert result.observed_p95 == pytest.approx(result.complete_p95)
    assert result.drop_rate == pytest.approx(0.0)


def test_no_attempts_is_refused(ex: ModuleType) -> None:
    with pytest.raises(ValueError):
        ex.with_failures([])


def test_a_run_in_which_everything_failed_has_no_comparison_to_make(ex: ModuleType) -> None:
    with pytest.raises(ValueError):
        ex.with_failures([Attempt(1.0, False), Attempt(2.0, False)])


# --- group three: which clock the cache moves --------------------------------------------------------------------


def _clock(ex: ModuleType, output: int, share: float = 0.9) -> object:
    return ex.cache_clock(
        12_000,
        output,
        prefill_tps=8_000.0,
        decode_tps=60.0,
        queue_ms=120.0,
        read_share=share,
    )


def test_the_three_phases_add_up(ex: ModuleType) -> None:
    saving = _clock(ex, 100, share=0.0)
    assert saving.cold_total_ms == pytest.approx(120.0 + 1_500.0 + (100_000.0 / 60.0))  # type: ignore[attr-defined]


def test_a_cache_removes_prefill(ex: ModuleType) -> None:
    saving = _clock(ex, 100)
    assert saving.warm_ttft_ms < saving.cold_ttft_ms  # type: ignore[attr-defined]


def test_a_cache_changes_nothing_about_decode(ex: ModuleType) -> None:
    saving = _clock(ex, 500)
    cold_decode = saving.cold_total_ms - saving.cold_ttft_ms  # type: ignore[attr-defined]
    warm_decode = saving.warm_total_ms - saving.warm_ttft_ms  # type: ignore[attr-defined]
    assert cold_decode == pytest.approx(warm_decode)


def test_the_whole_wall_clock_saving_lands_in_time_to_first_token(ex: ModuleType) -> None:
    saving = _clock(ex, 400)
    removed_total = saving.cold_total_ms - saving.warm_total_ms  # type: ignore[attr-defined]
    removed_ttft = saving.cold_ttft_ms - saving.warm_ttft_ms  # type: ignore[attr-defined]
    assert removed_total == pytest.approx(removed_ttft)


def test_the_ttft_saving_does_not_move_with_the_reply_length(ex: ModuleType) -> None:
    short = _clock(ex, 10)
    long = _clock(ex, 2_000)
    assert short.ttft_saved == pytest.approx(long.ttft_saved)  # type: ignore[attr-defined]


def test_the_total_saving_collapses_as_the_reply_grows(ex: ModuleType) -> None:
    short = _clock(ex, 10)
    long = _clock(ex, 2_000)
    assert short.total_saved > long.total_saved * 4  # type: ignore[attr-defined]


def test_no_cached_share_saves_nothing(ex: ModuleType) -> None:
    saving = _clock(ex, 100, share=0.0)
    assert saving.ttft_saved == pytest.approx(0.0)  # type: ignore[attr-defined]
    assert saving.total_saved == pytest.approx(0.0)  # type: ignore[attr-defined]


def test_a_fully_cached_prompt_still_pays_the_queue(ex: ModuleType) -> None:
    saving = _clock(ex, 100, share=1.0)
    assert saving.warm_ttft_ms == pytest.approx(120.0)  # type: ignore[attr-defined]
    assert saving.ttft_saved < 1.0  # type: ignore[attr-defined]


def test_a_read_share_outside_the_unit_interval_is_refused(ex: ModuleType) -> None:
    with pytest.raises(ValueError):
        _clock(ex, 100, share=1.5)


# --- group three: the published claim --------------------------------------------------------------------------------


def test_the_audited_claim_is_not_supported_by_its_own_numbers(ex: ModuleType) -> None:
    audit = ex.audit_speedup(
        stated=(150.0, 400.0),
        cold_ms=240.0,
        warm_ms=131.0,
        n_warm=1,
        expected_cold_ms=15_000.0,
    )
    assert not audit.supported
    assert audit.observed < 2.0


def test_the_baseline_was_not_a_baseline(ex: ModuleType) -> None:
    audit = ex.audit_speedup(
        stated=(150.0, 400.0),
        cold_ms=240.0,
        warm_ms=131.0,
        n_warm=1,
        expected_cold_ms=15_000.0,
    )
    assert audit.baseline_suspect
    assert audit.baseline_ratio is not None and audit.baseline_ratio < 0.02


def test_one_measurement_per_arm_resolves_nothing(ex: ModuleType) -> None:
    audit = ex.audit_speedup(stated=(1.0, 3.0), cold_ms=300.0, warm_ms=150.0, n_warm=1)
    assert not audit.resolvable


def test_twenty_measurements_resolve_a_p95(ex: ModuleType) -> None:
    audit = ex.audit_speedup(stated=(1.0, 3.0), cold_ms=300.0, warm_ms=150.0, n_warm=20)
    assert audit.resolvable


def test_a_claim_inside_its_own_range_is_supported(ex: ModuleType) -> None:
    audit = ex.audit_speedup(stated=(1.5, 3.0), cold_ms=300.0, warm_ms=150.0, n_warm=20)
    assert audit.supported
    assert audit.observed == pytest.approx(2.0)


def test_no_stated_expectation_makes_no_baseline_judgement(ex: ModuleType) -> None:
    audit = ex.audit_speedup(stated=(1.0, 3.0), cold_ms=300.0, warm_ms=150.0, n_warm=20)
    assert audit.baseline_ratio is None
    assert not audit.baseline_suspect


def test_a_plausible_baseline_is_not_flagged(ex: ModuleType) -> None:
    audit = ex.audit_speedup(
        stated=(1.0, 3.0),
        cold_ms=14_000.0,
        warm_ms=7_000.0,
        n_warm=20,
        expected_cold_ms=15_000.0,
    )
    assert not audit.baseline_suspect


# --- the findings, end to end ----------------------------------------------------------------------------------------


def test_the_cheap_tier_saves_on_rate_and_loses_the_cache(ex: ModuleType) -> None:
    """The whole argument of the part, in one check.

    Same calls, same prefix. Routed to the cheap tier the rate falls and the
    prefix stops caching, because the cheapest model in the table has the
    highest cache floor.
    """
    deep_calls = session(20, gap_s=30.0, tier="deep")
    fast_calls = session(20, gap_s=30.0, tier="fast")
    deep = ex.bill_run(deep_calls, RATES)
    fast = ex.bill_run(fast_calls, RATES)
    deep_plain = ex.bill_run(deep_calls, RATES, marked=False)
    fast_plain = ex.bill_run(fast_calls, RATES, marked=False)
    at_list = fast_plain.total_usd / deep_plain.total_usd
    against_cache = fast.total_usd / deep.total_usd
    assert at_list < against_cache
    assert fast.read_tokens == 0
    assert deep.read_tokens > 0


def test_a_rate_card_with_a_lower_floor_changes_the_answer(ex: ModuleType) -> None:
    """The floor is a field, not a constant, and it decides this comparison."""
    generous = dict(RATES)
    generous["fast"] = Rate(
        input_per_mtok=FAST.input_per_mtok,
        output_per_mtok=FAST.output_per_mtok,
        cache_min_tokens=512,
    )
    calls = session(20, gap_s=30.0, tier="fast")
    assert ex.bill_run(calls, RATES).read_tokens == 0
    assert ex.bill_run(calls, generous).read_tokens > 0


def test_the_four_causes_are_decidable_offline_and_the_wire_gives_two_bits_less(
    ex: ModuleType,
) -> None:
    """Each cause is named exactly before the call, and ambiguous after it."""
    settings: Sequence[tuple[str, dict[str, object]]] = (
        ("no-marker", {"marked": False}),
        ("below-floor", {"floor": 4_096}),
        ("prefix-drift", {"drifted": ("tools",)}),
        ("expired", {"gap_s": 900.0}),
    )
    for cause, override in settings:
        kwargs: dict[str, object] = {"prefix_tokens": 611, "floor": 512, "marked": True}
        kwargs.update(override)
        assert ex.why_no_read(**kwargs).cause == cause  # type: ignore[arg-type]
    # And the wire, for any of them, names more than one.
    for rows in ([Counts(fresh=900)], [Counts(fresh=10, written=900)] * 2):
        assert len(ex.what_the_wire_shows(rows).consistent_with) == 2
