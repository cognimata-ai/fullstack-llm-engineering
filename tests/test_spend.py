"""The bill: why the cache is not firing, and what routing does to both halves."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fsllm.caching import NO_CACHE, CachePolicy
from fsllm.spend import (
    CAUSES,
    COLD_START,
    COST_MULTIPLIER,
    KINDS,
    LAYERS,
    PURPOSES,
    TIER_MODELS,
    TIERS,
    ByPurpose,
    Call,
    Claim,
    Fixed,
    ModelRouter,
    Oracle,
    Rendered,
    Request,
    SkipDeterministic,
    SpendLedger,
    Workload,
    anomaly,
    audit_claim,
    bill,
    break_even_share,
    cache_multiplier,
    compare_arms,
    diagnose,
    drift,
    earns_its_keep,
    evidence,
    key_of,
    load_workload,
    localise,
    price,
    read_ceiling,
    replay,
)
from fsllm.types import Usage

DATA = Path(__file__).resolve().parents[1] / "parts" / "part-27-cost-latency" / "data"

POLICY = CachePolicy()
CHEAP = {
    "classify": "fast",
    "title": "fast",
    "summarise": "fast",
    "grade": "fast",
    "rewrite": "balanced",
    "answer": "deep",
}


def _rendered(turn: int, **layers: str) -> Rendered:
    base = {"identity": "I", "tools": "T", "context": "C", "memory": "M"}
    base.update(layers)
    return Rendered(turn=turn, layers=base)


# --- the prefix ------------------------------------------------------------------


def test_layers_render_in_a_pinned_order_not_a_dict_order() -> None:
    forward = Rendered(0, {"identity": "a", "tools": "b", "context": "c", "memory": "d"})
    backward = Rendered(0, {"memory": "d", "context": "c", "tools": "b", "identity": "a"})
    assert forward.text == backward.text == "abcd"


def test_an_unknown_layer_is_refused() -> None:
    with pytest.raises(KeyError, match="not prefix layers"):
        Rendered(0, {"vibes": "x"})


def test_a_missing_layer_renders_empty_and_keeps_its_position() -> None:
    assert Rendered(0, {"identity": "a", "memory": "d"}).text == "ad"


def test_the_fingerprint_moves_when_one_byte_does() -> None:
    a = _rendered(0)
    b = _rendered(1, context="c")
    assert a.fingerprint() != b.fingerprint()


def test_a_per_layer_fingerprint_localises_the_drift() -> None:
    a = _rendered(0)
    b = _rendered(1, tools="T2")
    before, after = a.fingerprints(), b.fingerprints()
    assert before["tools"] != after["tools"]
    assert before["identity"] == after["identity"]
    assert before["prefix"] != after["prefix"]


def test_drift_names_the_layers_and_nothing_else() -> None:
    result = drift(_rendered(0), _rendered(1, memory="M2"))
    assert result.moved
    assert result.changed == ("memory",)


def test_a_drift_of_zero_characters_is_still_a_drift() -> None:
    result = drift(_rendered(0, context="ab"), _rendered(1, context="ba"))
    assert result.moved
    assert result.delta_chars == 0


def test_a_stable_prefix_reports_no_drift() -> None:
    assert not drift(_rendered(0), _rendered(1)).moved


def test_localise_walks_consecutive_pairs_and_a_single_turn_has_none() -> None:
    turns = [_rendered(0), _rendered(1), _rendered(2, tools="T2")]
    drifts = localise(turns)
    assert len(drifts) == 2
    assert [d.moved for d in drifts] == [False, True]
    assert localise([_rendered(0)]) == ()


# --- the four causes ---------------------------------------------------------------


def test_the_causes_are_a_closed_set_reported_earliest_first() -> None:
    assert CAUSES == ("no-marker", "below-floor", "prefix-drift", "expired")
    assert set(COST_MULTIPLIER) == set(CAUSES)


def test_no_policy_is_the_first_cause() -> None:
    result = diagnose(model="claude-opus-5", prefix_tokens=5_000, policy=None)
    assert result.cause == "no-marker"
    assert not result.marker_honoured


def test_a_policy_with_no_breakpoints_is_the_same_as_no_policy() -> None:
    assert diagnose(model="claude-opus-5", prefix_tokens=5_000, policy=NO_CACHE).cause == (
        "no-marker"
    )


def test_below_the_floor_the_marker_is_ignored_without_an_error() -> None:
    result = diagnose(model="claude-haiku-4-5", prefix_tokens=2_000, policy=POLICY)
    assert result.cause == "below-floor"
    assert result.minimum == 4096
    assert not result.marker_honoured


def test_the_floor_is_per_model_and_not_monotonic() -> None:
    prefix = 611  # the workload this part ships
    opus = diagnose(model="claude-opus-5", prefix_tokens=prefix, policy=POLICY)
    sonnet = diagnose(model="claude-sonnet-5", prefix_tokens=prefix, policy=POLICY)
    haiku = diagnose(model="claude-haiku-4-5", prefix_tokens=prefix, policy=POLICY)
    assert opus.will_read
    assert sonnet.cause == "below-floor"
    assert haiku.cause == "below-floor"
    # The cheapest model has the highest floor, which is the whole trap.
    assert haiku.minimum > opus.minimum


def test_a_moved_prefix_is_the_expensive_failure() -> None:
    result = diagnose(
        model="claude-opus-5", prefix_tokens=5_000, policy=POLICY, drifted=("identity",)
    )
    assert result.cause == "prefix-drift"
    assert result.marker_honoured
    assert result.multiplier > 1.0


def test_an_expired_entry_is_the_cause_routing_creates() -> None:
    result = diagnose(
        model="claude-opus-5", prefix_tokens=5_000, policy=POLICY, gap_s=900.0, ttl_s=300.0
    )
    assert result.cause == "expired"
    assert result.multiplier == COST_MULTIPLIER["expired"]


def test_a_gap_inside_the_ttl_is_not_a_cause() -> None:
    assert diagnose(
        model="claude-opus-5", prefix_tokens=5_000, policy=POLICY, gap_s=10.0, ttl_s=300.0
    ).will_read


def test_two_of_the_four_causes_are_free_and_two_are_not() -> None:
    assert COST_MULTIPLIER["no-marker"] == COST_MULTIPLIER["below-floor"] == 1.0
    assert COST_MULTIPLIER["prefix-drift"] > 1.0
    assert COST_MULTIPLIER["expired"] > 1.0


def test_an_unhonoured_marker_costs_nothing_even_when_the_prefix_also_moved() -> None:
    result = diagnose(
        model="claude-haiku-4-5", prefix_tokens=100, policy=POLICY, drifted=("tools",)
    )
    assert result.causes == ("below-floor", "prefix-drift")
    assert result.multiplier == 1.0  # nothing was written, so nothing was overcharged


def test_the_local_path_has_no_cache_to_diagnose() -> None:
    result = diagnose(model="llama3.2:1b", prefix_tokens=10, policy=None, path="local")
    assert result.will_read
    assert result.multiplier == 1.0


def test_an_unknown_frontier_model_raises_rather_than_guessing_a_floor() -> None:
    with pytest.raises(KeyError):
        diagnose(model="claude-opus-9", prefix_tokens=5_000, policy=POLICY)


# --- what the wire can prove ---------------------------------------------------------


def test_the_wire_cannot_tell_no_marker_from_below_floor() -> None:
    result = evidence([Usage(input_tokens=900, output_tokens=50)])
    assert set(result.consistent_with) == {"no-marker", "below-floor"}
    assert not result.decided


def test_the_wire_cannot_tell_drift_from_expiry() -> None:
    written = Usage(input_tokens=10, output_tokens=5, cache_write_tokens=900)
    result = evidence([written] * 4)
    assert set(result.consistent_with) == {"prefix-drift", "expired"}


def test_one_response_cannot_tell_a_cold_start_from_a_broken_prefix() -> None:
    written = Usage(input_tokens=10, output_tokens=5, cache_write_tokens=900)
    assert COLD_START in evidence([written]).consistent_with


def test_a_read_settles_it() -> None:
    result = evidence([Usage(input_tokens=10, output_tokens=5, cache_read_tokens=900)])
    assert result.healthy
    assert result.consistent_with == ()


def test_evidence_needs_a_response() -> None:
    with pytest.raises(ValueError, match="nothing to conclude"):
        evidence([])


def test_the_wire_carries_one_bit_over_four_causes() -> None:
    nothing = evidence([Usage(input_tokens=900, output_tokens=5)])
    something = evidence([Usage(input_tokens=10, output_tokens=5, cache_write_tokens=900)] * 2)
    assert len(nothing.consistent_with) == 2
    assert len(something.consistent_with) == 2
    assert not set(nothing.consistent_with) & set(something.consistent_with)


# --- pricing ---------------------------------------------------------------------------


def test_the_four_charge_lines_add_up_to_the_total() -> None:
    usage = Usage(input_tokens=100, output_tokens=50, cache_read_tokens=900, cache_write_tokens=200)
    priced = price(usage, model="claude-opus-5")
    assert priced.total_usd == pytest.approx(
        priced.fresh_usd + priced.read_usd + priced.write_usd + priced.output_usd
    )
    assert priced.prompt_usd == pytest.approx(priced.total_usd - priced.output_usd)


def test_a_cache_read_costs_a_tenth_of_a_fresh_token() -> None:
    fresh = price(Usage(input_tokens=1000), model="claude-opus-5")
    cached = price(Usage(cache_read_tokens=1000), model="claude-opus-5")
    assert cached.total_usd == pytest.approx(fresh.total_usd * 0.1)


def test_an_hour_ttl_write_costs_more_than_a_five_minute_one() -> None:
    short = price(Usage(cache_write_tokens=1000), model="claude-opus-5", ttl="5m")
    long = price(Usage(cache_write_tokens=1000), model="claude-opus-5", ttl="1h")
    assert long.total_usd > short.total_usd


# --- the other cache ---------------------------------------------------------------------


def test_there_are_two_things_called_the_cache() -> None:
    assert KINDS == ("prompt", "response")


def test_a_response_key_is_order_independent_over_its_parameters() -> None:
    a = Request(0.0, "how long is delivery?", {"k": 3, "hybrid": True})
    b = Request(9.0, "how long is delivery?", {"hybrid": True, "k": 3})
    assert key_of(a) == key_of(b)


def test_one_differing_parameter_makes_a_different_key() -> None:
    a = Request(0.0, "q", {"k": 3})
    b = Request(0.0, "q", {"k": 5})
    assert key_of(a) != key_of(b)


def test_the_response_cache_hit_rate_is_a_property_of_the_traffic() -> None:
    traffic = [Request(float(i), "same", {}) for i in range(10)]
    stats = replay(traffic, ttl_s=300.0)
    assert stats.hits == 9
    assert stats.hit_rate == pytest.approx(0.9)
    assert stats.ceiling == pytest.approx(0.9)


def test_distinct_traffic_can_never_hit_however_long_the_ttl() -> None:
    traffic = [Request(float(i), f"q{i}", {}) for i in range(10)]
    stats = replay(traffic, ttl_s=86_400.0)
    assert stats.hits == 0
    assert stats.ceiling == 0.0


def test_an_expired_entry_is_counted_apart_from_a_plain_miss() -> None:
    traffic = [Request(0.0, "same", {}), Request(1000.0, "same", {})]
    stats = replay(traffic, ttl_s=300.0)
    assert stats.hits == 0
    assert stats.expired == 1
    assert stats.ceiling == pytest.approx(0.5)


def test_a_non_positive_ttl_is_refused() -> None:
    with pytest.raises(ValueError, match="ttl_s must be positive"):
        replay([Request(0.0, "q", {})], ttl_s=0.0)


# --- auditing a published claim ------------------------------------------------------------


def test_a_claim_is_unsupported_when_the_measurement_is_two_orders_out() -> None:
    audit = audit_claim(
        Claim(
            name="week6 README",
            stated=(150.0, 400.0),
            cold_ms=240.0,
            warm_ms=131.0,
            expected_cold_ms=15_000.0,
        )
    )
    assert not audit.supported
    assert audit.observed < 2.0
    assert audit.shortfall > 80


def test_a_baseline_far_below_its_own_stated_cold_time_was_not_cold() -> None:
    audit = audit_claim(
        Claim("x", (150.0, 400.0), cold_ms=240.0, warm_ms=131.0, expected_cold_ms=15_000.0)
    )
    assert audit.baseline_suspect
    assert audit.baseline_ratio is not None and audit.baseline_ratio < 0.02


def test_a_claim_with_no_stated_expectation_makes_no_baseline_judgement() -> None:
    audit = audit_claim(Claim("x", (1.0, 3.0), cold_ms=300.0, warm_ms=150.0))
    assert audit.baseline_ratio is None
    assert not audit.baseline_suspect
    assert audit.supported


def test_one_measurement_per_arm_cannot_express_a_tail() -> None:
    audit = audit_claim(Claim("x", (1.0, 3.0), cold_ms=300.0, warm_ms=150.0))
    assert audit.resolution.degenerate
    assert audit.resolution.needed == 20


def test_an_inverted_stated_range_is_refused() -> None:
    with pytest.raises(ValueError, match="inverted"):
        Claim("x", (400.0, 150.0), cold_ms=1.0, warm_ms=1.0)


def test_a_non_positive_duration_is_refused() -> None:
    with pytest.raises(ValueError, match="positive"):
        Claim("x", (1.0, 2.0), cold_ms=0.0, warm_ms=1.0)


# --- the workload -----------------------------------------------------------------------------


def test_purposes_and_tiers_are_closed_sets_and_skip_is_a_tier() -> None:
    assert "skip" in TIERS
    assert set(TIER_MODELS) == set(TIERS)
    assert TIER_MODELS["skip"] == ""


def test_an_unknown_purpose_is_refused() -> None:
    with pytest.raises(ValueError, match="purpose must be one of"):
        Call(id="c", purpose="vibes", t_s=0.0, prompt_tokens=10, output_tokens=1, prefix_tokens=5)


def test_a_prefix_cannot_be_larger_than_the_prompt_it_sits_in() -> None:
    with pytest.raises(ValueError, match="cannot sit inside"):
        Call(id="c", purpose="answer", t_s=0.0, prompt_tokens=10, output_tokens=1, prefix_tokens=99)


def test_a_call_refuses_a_tier_it_carries_no_label_for() -> None:
    call = Call(
        id="c", purpose="answer", t_s=0.0, prompt_tokens=10, output_tokens=1, prefix_tokens=5
    )
    with pytest.raises(KeyError, match="carries no label"):
        call.answers("deep")


def test_a_workload_that_does_not_declare_its_source_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "w.json"
    path.write_text(json.dumps({"name": "x", "calls": []}), encoding="utf-8")
    with pytest.raises(KeyError, match="declares no source"):
        load_workload(path)


def test_the_shipped_workload_is_derived_and_exercises_every_purpose() -> None:
    workload = load_workload(DATA / "workload.json")
    assert workload.source == "derived"
    assert set(workload.purposes) == set(PURPOSES)
    assert len(workload.calls) > 100


def test_the_shipped_prefix_clears_one_floor_and_misses_two() -> None:
    workload = load_workload(DATA / "workload.json")
    prefix = workload.calls[0].prefix_tokens
    assert 512 <= prefix < 1024


# --- routing ----------------------------------------------------------------------------------


def _workload() -> Workload:
    return load_workload(DATA / "workload.json")


def test_a_fixed_router_costs_nothing_to_run() -> None:
    assert Fixed("deep").overhead.total_tokens == 0


def test_a_by_purpose_router_also_costs_nothing_to_run() -> None:
    assert ByPurpose(CHEAP).overhead.total_tokens == 0


def test_a_by_purpose_router_refuses_a_tier_outside_the_table() -> None:
    with pytest.raises(ValueError, match="tiers must be drawn from"):
        ByPurpose({"answer": "enormous"})


def test_a_model_router_pays_for_its_own_question_on_every_call() -> None:
    workload = _workload()
    routed = bill(workload, ModelRouter(CHEAP), policy=POLICY)
    free = bill(workload, ByPurpose(CHEAP), policy=POLICY)
    assert routed.router_calls == len(workload.calls)
    assert routed.router_usd > 0
    assert routed.total_usd > free.total_usd


def test_skipping_is_decided_per_purpose_not_per_call() -> None:
    router = SkipDeterministic(frozenset({"classify", "title"}), Fixed("deep"))
    workload = _workload()
    skipped = [c for c in workload.calls if router.route(c) == "skip"]
    assert {c.purpose for c in skipped} == {"classify", "title"}


def test_skipping_an_unknown_purpose_is_refused() -> None:
    with pytest.raises(ValueError, match="not purposes"):
        SkipDeterministic(frozenset({"vibes"}), Fixed("deep"))


def test_the_oracle_reads_labels_and_is_therefore_the_ceiling() -> None:
    workload = _workload()
    oracle = bill(workload, Oracle(), policy=POLICY)
    deep = bill(workload, Fixed("deep"), policy=POLICY)
    assert oracle.accuracy == pytest.approx(deep.accuracy)
    assert oracle.total_usd < deep.total_usd


# --- the bill ------------------------------------------------------------------------------------


def test_caching_a_stable_prefix_is_worth_more_than_it_costs() -> None:
    workload = _workload()
    cached = bill(workload, Fixed("deep"), policy=POLICY)
    plain = bill(workload, Fixed("deep"), policy=POLICY, cached=False)
    assert cache_multiplier(cached, plain) < 1.0
    assert cached.read_share > 0.5


def test_a_drifting_prefix_costs_more_than_not_caching_at_all() -> None:
    workload = _workload()
    plain = bill(workload, Fixed("deep"), policy=POLICY, cached=False)
    drifting = bill(workload, Fixed("deep"), policy=POLICY, drifting=True)
    assert drifting.total_usd > plain.total_usd
    assert drifting.read_share == 0.0
    assert drifting.causes()["prefix-drift"] == len(workload.calls)


def test_the_cheap_tiers_cannot_cache_this_prefix_at_all() -> None:
    workload = _workload()
    routed = bill(workload, ByPurpose(CHEAP), policy=POLICY)
    assert routed.causes()["below-floor"] > 0
    assert routed.read_share < bill(workload, Fixed("deep"), policy=POLICY).read_share


def test_routing_saves_far_more_at_list_price_than_against_a_working_cache() -> None:
    workload = _workload()
    with_cache = (
        bill(workload, ByPurpose(CHEAP), policy=POLICY).total_usd
        / bill(workload, Fixed("deep"), policy=POLICY).total_usd
    )
    without = (
        bill(workload, ByPurpose(CHEAP), policy=POLICY, cached=False).total_usd
        / bill(workload, Fixed("deep"), policy=POLICY, cached=False).total_usd
    )
    assert without < with_cache


def test_the_possible_read_share_is_reported_beside_the_realised_one() -> None:
    workload = _workload()
    router = ByPurpose(CHEAP)
    possible = read_ceiling(workload, router)
    realised = bill(workload, router, policy=POLICY).read_share
    assert possible > realised * 2


def test_a_skipped_call_costs_nothing_and_is_scored_on_the_measured_column() -> None:
    workload = _workload()
    router = SkipDeterministic(frozenset({"title"}), Fixed("deep"))
    run = bill(workload, router, policy=POLICY)
    rows = [r for r in run.rows if r.tier == "skip"]
    assert rows
    assert all(r.usd == 0.0 for r in rows)
    assert all(r.correct == r.call.deterministic_ok for r in rows)


def test_the_bill_splits_by_purpose_and_by_tier() -> None:
    run = bill(_workload(), ByPurpose(CHEAP), policy=POLICY)
    assert sum(run.by_purpose().values()) == pytest.approx(run.total_usd - run.router_usd)
    assert set(run.by_tier()) <= set(TIERS)


# --- where routing and caching cross ----------------------------------------------------------------


def test_a_tier_below_its_share_writes_every_time() -> None:
    dense = break_even_share(
        tier="fast", model="claude-haiku-4-5", calls=120, window_s=3600, ttl_s=300, share=0.5
    )
    sparse = break_even_share(
        tier="fast", model="claude-haiku-4-5", calls=120, window_s=3600, ttl_s=300, share=0.02
    )
    assert dense.pays
    assert not sparse.pays
    assert sparse.gap_s > sparse.ttl_s


def test_the_line_does_not_depend_on_how_cheap_the_tier_is() -> None:
    a = break_even_share(
        tier="fast", model="claude-haiku-4-5", calls=100, window_s=1000, ttl_s=300, share=0.5
    )
    b = break_even_share(
        tier="deep", model="claude-opus-5", calls=100, window_s=1000, ttl_s=300, share=0.5
    )
    assert a.min_share == pytest.approx(b.min_share)


def test_a_share_outside_the_half_open_interval_is_refused() -> None:
    with pytest.raises(ValueError, match="share must be"):
        break_even_share(tier="fast", model="m", calls=10, window_s=10, ttl_s=10, share=0.0)


# --- the ledger ---------------------------------------------------------------------------------------


def test_a_ledger_refuses_to_mix_list_and_cached_prices() -> None:
    workload = _workload()
    cached = compare_arms([bill(workload, Fixed("deep"), policy=POLICY)], basis="cached")
    listed = compare_arms(
        [bill(workload, Fixed("deep"), policy=POLICY, cached=False)], basis="list"
    )
    ledger = SpendLedger(rows=cached.rows + listed.rows)
    refusal = ledger.comparable()
    assert refusal is not None and "list and cached" in refusal
    with pytest.raises(ValueError):
        ledger.cheapest()


def test_a_ledger_can_be_asked_for_the_cheapest_arm_that_still_answers() -> None:
    workload = _workload()
    ledger = compare_arms(
        [
            bill(workload, Fixed("deep"), policy=POLICY),
            bill(workload, ByPurpose(CHEAP), policy=POLICY),
        ]
    )
    assert ledger.cheapest().arm == "by-purpose"
    assert ledger.cheapest_at(0.99) is not None
    assert ledger.cheapest_at(0.99).arm == "fixed:deep"  # type: ignore[union-attr]


def test_a_ledger_returns_none_when_nothing_meets_the_bar() -> None:
    ledger = compare_arms([bill(_workload(), ByPurpose(CHEAP), policy=POLICY)])
    assert ledger.cheapest_at(1.0) is None


def test_an_unknown_basis_is_refused() -> None:
    with pytest.raises(ValueError, match="basis must be"):
        compare_arms([], basis="guessed")


def test_a_cheaper_arm_that_lost_answers_is_refused_by_default() -> None:
    workload = _workload()
    baseline = bill(workload, Fixed("deep"), policy=POLICY)
    candidate = bill(workload, ByPurpose(CHEAP), policy=POLICY)
    assert "REFUSED" in earns_its_keep(candidate, baseline).verdict


def test_a_stated_tolerance_lets_a_cheaper_arm_through() -> None:
    workload = _workload()
    baseline = bill(workload, Fixed("deep"), policy=POLICY)
    candidate = bill(
        workload, SkipDeterministic(frozenset({"title"}), Fixed("deep")), policy=POLICY
    )
    keep = earns_its_keep(candidate, baseline, tolerance=0.05)
    assert "REFUSED" not in keep.verdict
    assert keep.saving > 0


# --- the anomaly rule ----------------------------------------------------------------------------------


def test_a_step_change_fires_once_and_then_becomes_the_new_normal() -> None:
    series = [10.0] * 10 + [40.0] * 10
    run = anomaly(series)
    assert run.fired == (10,)
    assert run.final_ratio == pytest.approx(4.0)


def test_a_gradual_climb_never_fires_at_any_multiple_of_its_own_week() -> None:
    series = [10.0 * (1.10**day) for day in range(30)]
    run = anomaly(series)
    assert run.silent
    assert run.final_ratio > 10


def test_a_window_of_one_is_yesterday_not_a_baseline() -> None:
    with pytest.raises(ValueError, match="not a baseline"):
        anomaly([1.0] * 10, window=1)


def test_a_series_shorter_than_its_window_is_refused() -> None:
    with pytest.raises(ValueError, match="cannot fill"):
        anomaly([1.0] * 5, window=7)


# --- the shipped session -----------------------------------------------------------------------------------


def test_the_shipped_session_drifts_where_it_says_it_does() -> None:
    payload = json.loads((DATA / "session.json").read_text(encoding="utf-8"))
    turns = [Rendered(turn=t["turn"], layers=t["layers"]) for t in payload["turns"]]
    drifts = {d.after: d.changed for d in localise(turns) if d.moved}
    assert drifts[2] == ("context",)
    assert drifts[4] == ("memory",)
    assert drifts[7] == ("tools",)
    assert drifts[10] == ("identity",)


def test_the_context_swap_changes_nothing_a_size_check_would_see() -> None:
    payload = json.loads((DATA / "session.json").read_text(encoding="utf-8"))
    turns = [Rendered(turn=t["turn"], layers=t["layers"]) for t in payload["turns"]]
    swap = next(d for d in localise(turns) if d.after == 2)
    assert swap.moved
    assert swap.delta_chars == 0


def test_the_short_prefix_in_the_fixture_is_below_every_frontier_floor() -> None:
    payload = json.loads((DATA / "session.json").read_text(encoding="utf-8"))
    short = Rendered(turn=0, layers=payload["small_prefix"]["layers"])
    assert len(short.text) < 512 * 4
    assert set(payload["layers"]) == set(LAYERS)
