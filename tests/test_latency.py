"""Latency as a distribution: the estimators, the floors, and the tail you deleted."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fsllm.latency import (
    BUDGETS,
    DEFAULT_METHOD,
    FIELDS,
    METHODS,
    OUTCOMES,
    PHASES,
    REPORTED,
    Attempt,
    Budget,
    Row,
    Speed,
    absent,
    break_even_output,
    cache_saving,
    censored,
    compare_arms,
    decompose,
    estimator_spread,
    load_samples,
    meets,
    pool,
    quantile,
    rank_of,
    resolvable,
    smallest_n,
    summarise,
)

DATA = Path(__file__).resolve().parents[1] / "parts" / "part-27-cost-latency" / "data"

LADDER = [float(v) for v in range(1, 101)]
"""1..100, so a quantile's answer is its own percentile and mistakes are obvious."""


# --- quantiles ------------------------------------------------------------------


def test_nearest_rank_returns_an_observation_that_really_happened() -> None:
    values = [3.0, 1.0, 90.0, 2.0]
    assert quantile(values, 0.95) in values


def test_linear_interpolation_can_return_a_latency_nothing_ever_took() -> None:
    values = [10.0, 20.0]
    assert quantile(values, 0.5, method="linear") == 15.0
    assert 15.0 not in values


def test_every_method_agrees_at_the_extremes() -> None:
    for method in METHODS:
        assert quantile(LADDER, 0.0, method=method) == 1.0
        assert quantile(LADDER, 1.0, method=method) == 100.0


def test_the_ladder_makes_the_percentile_its_own_value() -> None:
    assert quantile(LADDER, 0.95) == 95.0
    assert quantile(LADDER, 0.50) == 50.0


def test_a_quantile_of_nothing_raises_rather_than_returning_zero() -> None:
    with pytest.raises(ValueError, match="at least one observation"):
        quantile([], 0.95)


def test_an_unknown_method_is_refused() -> None:
    with pytest.raises(ValueError, match="method must be one of"):
        quantile(LADDER, 0.95, method="numpy")


def test_a_quantile_outside_the_unit_interval_is_refused() -> None:
    with pytest.raises(ValueError, match=r"q must be in \[0, 1\]"):
        quantile(LADDER, 1.5)


def test_rank_is_one_based_and_lands_inside_the_sample() -> None:
    for n in (1, 2, 7, 20, 100):
        for q in (0.0, 0.5, 0.95, 1.0):
            assert 1 <= rank_of(n, q) <= n


def test_the_default_method_is_the_one_objectives_are_written_in() -> None:
    assert DEFAULT_METHOD == "nearest-rank"


# --- the floor nobody is told about ---------------------------------------------


def test_a_p95_needs_twenty_samples_and_a_p99_needs_a_hundred() -> None:
    assert smallest_n(0.95) == 20
    assert smallest_n(0.99) == 100
    assert smallest_n(0.90) == 10


def test_the_floor_does_not_move_with_how_fast_anything_is() -> None:
    assert smallest_n(0.95) == smallest_n(0.95)
    fast = resolvable(0.95, 12)
    slow = resolvable(0.95, 12)
    assert fast.needed == slow.needed == 20


def test_below_the_floor_the_p95_is_the_maximum() -> None:
    for n in (2, 5, 12, 19):
        result = resolvable(0.95, n)
        assert result.degenerate
        assert result.rank == n
        assert result.above == 1


def test_at_the_floor_it_stops_being_the_maximum() -> None:
    result = resolvable(0.95, 20)
    assert not result.degenerate
    assert result.above == 2


def test_a_degenerate_p95_equals_every_higher_quantile() -> None:
    sample = [1.0, 2.0, 3.0, 50.0]
    assert quantile(sample, 0.95) == quantile(sample, 0.99) == max(sample)


def test_resolution_describes_itself_without_a_library() -> None:
    assert "needs n>=20" in resolvable(0.95, 5).describe()


# --- summaries ------------------------------------------------------------------


def test_a_summary_carries_the_quantiles_an_objective_names() -> None:
    summary = summarise(LADDER)
    assert summary.n == 100
    assert summary.p50 == 50.0
    assert summary.p95 == 95.0
    assert summary.maximum == 100.0
    for q in REPORTED:
        assert summary.quantile(q) > 0


def test_a_summary_refuses_a_quantile_it_does_not_carry() -> None:
    with pytest.raises(KeyError):
        summarise(LADDER).quantile(0.75)


def test_the_mean_cannot_express_a_tail() -> None:
    flat = summarise([10.0] * 99 + [10.0])
    spiky = summarise([1.0] * 99 + [1000.0])
    assert flat.tail_ratio == pytest.approx(1.0)
    assert spiky.tail_ratio < 1.5
    # Same mean-ish story, completely different maxima: the mean hides it.
    assert spiky.maximum / flat.maximum == pytest.approx(100.0)


def test_an_empty_summary_raises_rather_than_reporting_zeros() -> None:
    with pytest.raises(ValueError):
        summarise([])


# --- estimator disagreement ------------------------------------------------------


def test_the_five_estimators_disagree_when_the_tail_is_sparse() -> None:
    sample = [1.0] * 19 + [500.0]
    spread = estimator_spread(sample, 0.95)
    assert spread.span > 0
    assert set(spread.by_method) == set(METHODS)
    assert spread.low <= spread.by_method["nearest-rank"] <= spread.high


def test_they_agree_exactly_when_the_sample_is_dense() -> None:
    assert estimator_spread([5.0] * 200, 0.95).span == 0.0


def test_the_span_is_reported_as_a_share_of_the_default() -> None:
    spread = estimator_spread([1.0] * 19 + [500.0], 0.95)
    assert spread.span_share == pytest.approx(spread.span / spread.by_method["nearest-rank"])


# --- pooling ---------------------------------------------------------------------


def test_averaging_two_shards_percentiles_is_not_the_pooled_percentile() -> None:
    fast = [1.0] * 100
    slow = [100.0] * 100
    result = pool([fast, slow], 0.95)
    assert result.naive == pytest.approx(50.5)
    assert result.pooled == pytest.approx(100.0)
    assert result.misleading


def test_weighting_by_observations_does_not_rescue_it() -> None:
    result = pool([[1.0] * 190, [100.0] * 10], 0.95)
    assert result.weighted != pytest.approx(result.pooled)


def test_identical_shards_are_the_one_case_averaging_is_exact() -> None:
    result = pool([LADDER, LADDER], 0.95)
    assert result.naive == pytest.approx(result.pooled)
    assert not result.misleading


def test_one_shard_is_its_own_answer_and_is_refused() -> None:
    with pytest.raises(ValueError, match="at least two shards"):
        pool([LADDER], 0.95)


def test_an_empty_shard_is_refused_rather_than_skipped() -> None:
    with pytest.raises(ValueError, match="shard 1 is empty"):
        pool([LADDER, []], 0.95)


# --- the tail you deleted ---------------------------------------------------------


def test_outcomes_are_a_closed_set() -> None:
    assert OUTCOMES == ("ok", "error", "timeout")
    with pytest.raises(ValueError, match="outcome must be one of"):
        Attempt(1.0, "slow")


def test_a_success_only_table_under_reports_every_quantile() -> None:
    attempts = [Attempt(float(v)) for v in range(1, 96)] + [
        Attempt(1000.0, "timeout") for _ in range(5)
    ]
    result = censored(attempts)
    assert result.kept == 95
    assert result.dropped["timeout"] == 5
    assert result.complete.p95 > result.observed.p95
    assert all(shift >= 0 for shift in result.shift.values())


def test_the_timeout_duration_is_a_measurement_not_an_estimate() -> None:
    # A request abandoned at sixty seconds really did occupy sixty seconds.
    attempts = [Attempt(10.0), Attempt(60_000.0, "timeout")]
    assert censored(attempts).complete.maximum == 60_000.0


def test_censoring_needs_at_least_one_success_to_compare_against() -> None:
    with pytest.raises(ValueError, match="every attempt failed"):
        censored([Attempt(1.0, "timeout")])


def test_censoring_needs_attempts() -> None:
    with pytest.raises(ValueError, match="no attempts"):
        censored([])


def test_the_drop_rate_is_reported_beside_the_shift() -> None:
    attempts = [Attempt(1.0) for _ in range(90)] + [Attempt(99.0, "error") for _ in range(10)]
    assert censored(attempts).drop_rate == pytest.approx(0.10)


# --- decomposition ----------------------------------------------------------------


def test_the_three_phases_are_named() -> None:
    assert PHASES == ("queue", "prefill", "decode")


def test_prefill_is_faster_than_decode_by_construction() -> None:
    speed = Speed(prefill_tps=8000.0, decode_tps=60.0)
    assert speed.ratio > 100


def test_both_rates_must_be_positive() -> None:
    with pytest.raises(ValueError, match="positive"):
        Speed(prefill_tps=0.0, decode_tps=60.0)


def test_total_is_the_sum_and_ttft_stops_before_decode() -> None:
    speed = Speed(prefill_tps=1000.0, decode_tps=100.0, queue_ms=50.0)
    split = decompose(1000, 100, speed=speed)
    assert split.prefill_ms == pytest.approx(1000.0)
    assert split.decode_ms == pytest.approx(1000.0)
    assert split.ttft_ms == pytest.approx(1050.0)
    assert split.total_ms == pytest.approx(2050.0)


def test_the_ttft_share_falls_as_the_reply_grows() -> None:
    speed = Speed(prefill_tps=8000.0, decode_tps=60.0)
    short = decompose(12_000, 10, speed=speed)
    long = decompose(12_000, 1000, speed=speed)
    assert short.ttft_share > long.ttft_share


def test_negative_token_counts_are_refused() -> None:
    with pytest.raises(ValueError, match="negative"):
        decompose(-1, 10, speed=Speed(prefill_tps=10.0, decode_tps=1.0))


# --- what a cache does to the clock -------------------------------------------------


def test_a_cache_removes_prefill_and_never_decode() -> None:
    speed = Speed(prefill_tps=8000.0, decode_tps=60.0)
    saving = cache_saving(12_000, 400, speed=speed, read_share=0.9)
    assert saving.warm.decode_ms == pytest.approx(saving.cold.decode_ms)
    assert saving.warm.prefill_ms < saving.cold.prefill_ms


def test_the_whole_clock_saving_lands_in_time_to_first_token() -> None:
    speed = Speed(prefill_tps=8000.0, decode_tps=60.0)
    saving = cache_saving(12_000, 400, speed=speed, read_share=0.9)
    assert saving.lands_in_ttft == pytest.approx(1.0)


def test_the_same_cache_saves_far_less_of_a_long_reply() -> None:
    speed = Speed(prefill_tps=8000.0, decode_tps=60.0)
    short = cache_saving(12_000, 10, speed=speed, read_share=0.9)
    long = cache_saving(12_000, 2000, speed=speed, read_share=0.9)
    assert short.ttft_saved == pytest.approx(long.ttft_saved)
    assert short.total_saved > long.total_saved * 4


def test_a_read_share_outside_the_unit_interval_is_refused() -> None:
    with pytest.raises(ValueError, match="read_share"):
        cache_saving(100, 10, speed=Speed(prefill_tps=10.0, decode_tps=1.0), read_share=1.5)


def test_the_break_even_reply_length_is_a_length_not_a_percentage() -> None:
    speed = Speed(prefill_tps=8000.0, decode_tps=60.0)
    length = break_even_output(12_000, speed=speed, read_share=0.9, floor=0.05)
    assert length > 0
    assert cache_saving(12_000, length, speed=speed, read_share=0.9).total_saved < 0.05
    assert cache_saving(12_000, length - 1, speed=speed, read_share=0.9).total_saved >= 0.05


def test_a_floor_outside_the_open_unit_interval_is_refused() -> None:
    with pytest.raises(ValueError, match="floor"):
        break_even_output(
            100, speed=Speed(prefill_tps=10.0, decode_tps=1.0), read_share=0.5, floor=0.0
        )


# --- objectives ---------------------------------------------------------------------


def test_an_objective_has_to_say_which_clock_it_is_about() -> None:
    with pytest.raises(ValueError, match="metric must be"):
        Budget("chat", "seconds", p95_ms=2000.0)


def test_the_published_table_holds_two_objectives_for_one_row() -> None:
    assert BUDGETS["interactive"].metric == "ttft"
    assert BUDGETS["interactive-total"].metric == "total"
    assert BUDGETS["interactive"].p95_ms < BUDGETS["interactive-total"].p95_ms


def test_a_p50_objective_above_the_p95_objective_is_refused() -> None:
    with pytest.raises(ValueError, match="not an objective"):
        Budget("odd", "total", p95_ms=100.0, p50_ms=200.0)


def test_a_verdict_says_whether_the_sample_could_decide_it() -> None:
    tiny = meets(BUDGETS["interactive"], summarise([100.0] * 12))
    plenty = meets(BUDGETS["interactive"], summarise([100.0] * 120))
    assert tiny.meets and not tiny.decidable
    assert plenty.meets and plenty.decidable


def test_a_breach_reports_its_headroom_as_a_negative_number() -> None:
    verdict = meets(BUDGETS["interactive"], summarise([9_000.0] * 100))
    assert not verdict.meets
    assert verdict.p95_headroom_ms < 0


# --- which numbers you can actually get -----------------------------------------------


def test_the_repository_records_a_total_and_no_time_to_first_token() -> None:
    # Completion.latency_s is total; ToolResult.elapsed_s is the tool. Neither is ttft.
    reach = absent(("total", "tool"))
    assert reach.of("total") == "record"
    assert reach.of("tool") == "record"
    assert reach.of("ttft") == "none"
    assert "ttft" in reach.absent


def test_a_field_becomes_derived_when_every_input_it_needs_exists() -> None:
    reach = absent(("total", "ttft"), derivable={"decode": ("total", "ttft")})
    assert reach.of("decode") == "derived"


def test_a_derivation_with_a_missing_input_is_still_absent() -> None:
    reach = absent(("total",), derivable={"decode": ("total", "ttft")})
    assert reach.of("decode") == "none"


def test_an_unknown_field_is_refused_rather_than_ignored() -> None:
    with pytest.raises(KeyError, match="not latency fields"):
        absent(("total", "vibes"))


def test_every_field_is_classified() -> None:
    reach = absent(())
    assert set(reach.by_field) == set(FIELDS)
    assert reach.present == ()


# --- the ledger -------------------------------------------------------------------------


def _row(arm: str, metric: str, values: list[float]) -> Row:
    return Row(arm=arm, metric=metric, summary=summarise(values))


def test_a_ledger_refuses_to_rank_two_different_clocks() -> None:
    ledger = compare_arms([_row("a", "ttft", LADDER), _row("b", "total", LADDER)])
    refusal = ledger.comparable()
    assert refusal is not None and "two clocks" in refusal
    with pytest.raises(ValueError):
        ledger.best()


def test_a_ledger_refuses_to_rank_two_different_estimators() -> None:
    rows = (
        Row("a", "total", summarise(LADDER, method="nearest-rank")),
        Row("b", "total", summarise(LADDER, method="linear")),
    )
    refusal = compare_arms(rows).comparable()
    assert refusal is not None and "estimator" in refusal


def test_a_comparable_ledger_ranks_on_the_tail_not_the_mean() -> None:
    steady = [10.0] * 100
    spiky = [1.0] * 90 + [100.0] * 10
    ledger = compare_arms([_row("steady", "total", steady), _row("spiky", "total", spiky)])
    assert ledger.comparable() is None
    assert ledger.best().arm == "steady"


# --- the fixture ------------------------------------------------------------------------


def test_the_recorded_samples_declare_where_they_were_taken() -> None:
    samples = load_samples(DATA / "samples.json")
    assert samples
    for sample in samples:
        assert sample.source == "measured"
        assert sample.machine


def test_a_sample_that_does_not_say_where_it_came_from_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "samples.json"
    path.write_text(json.dumps({"samples": [{"name": "x", "attempts": []}]}), encoding="utf-8")
    with pytest.raises(KeyError, match="declares no source/machine"):
        load_samples(path)


def test_an_undeclared_source_value_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "samples.json"
    path.write_text(
        json.dumps(
            {
                "samples": [
                    {"name": "x", "source": "guessed", "machine": "m", "attempts": []},
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="source must be"):
        load_samples(path)


def test_every_recorded_sample_can_express_a_p95() -> None:
    for sample in load_samples(DATA / "samples.json"):
        assert not resolvable(0.95, len(sample.durations)).degenerate


def test_the_interpreter_sample_really_censors_its_own_tail() -> None:
    samples = {s.name: s for s in load_samples(DATA / "samples.json")}
    result = censored(samples["budgeted-interpreter"].attempts)
    assert result.kept < result.attempts
    assert result.complete.p95 > result.observed.p95 * 2


def test_the_two_shards_cannot_be_averaged() -> None:
    samples = {s.name: s for s in load_samples(DATA / "samples.json")}
    result = pool(
        [list(samples["rag-answer"].durations), list(samples["rag-answer-k20"].durations)], 0.95
    )
    assert result.misleading
