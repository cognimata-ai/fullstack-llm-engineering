"""Grader for exercise 22. Red against ``starter.py``, green against ``solution.py``.

Every check takes its facts as arguments or reads a committed fixture. No model,
no key, no network, no subprocess.
"""

from __future__ import annotations

from types import ModuleType

import pytest
from fixtures import (
    CACHE_READ,
    CACHE_WRITE,
    OPUS5,
    Case,
    Cost,
    Episode,
    Request,
    Row,
    Spec,
    Turn,
    load_cases,
    load_conflicts,
    load_facts,
    load_summaries,
    load_turns,
    tokens_of,
)

# --- shared material ----------------------------------------------------------


def _turns(count: int, *, step: int = 1) -> tuple[Turn, ...]:
    return tuple(
        Turn(
            index=index,
            role="user" if index % 2 == 0 else "assistant",
            text=f"Message {index} about freight and nothing else at all.",
            session=index // 20,
        )
        for index in range(0, count * step, step)
    )


def _requests(turns: tuple[Turn, ...], *, system: str = "SYSTEM: s") -> tuple[Request, ...]:
    """Append-only requests, as a full buffer produces them."""
    out = []
    for index in range(1, len(turns) // 2 + 1):
        body = "\n".join(t.render() for t in turns[: 2 * index])
        out.append(Request(turn=2 * index, text=f"{system}\n{body}"))
    return tuple(out)


def _moving(turns: tuple[Turn, ...], width: int) -> tuple[Request, ...]:
    """Requests from a policy that evicts from the front, so the prefix moves."""
    out = []
    for index in range(1, len(turns) // 2 + 1):
        window = turns[max(0, 2 * index - width) : 2 * index]
        body = "\n".join(t.render() for t in window)
        out.append(Request(turn=2 * index, text=f"SYSTEM: s\n{body}"))
    return tuple(out)


def _episodes(count: int, *, gap: float = 1.0) -> tuple[Episode, ...]:
    return tuple(
        Episode(f"e{i}", first=i * 20, last=i * 20 + 19, summary="a summary.", at=i * gap)
        for i in range(count)
    )


# --- group one: what reaches the model ----------------------------------------


def test_a_full_buffer_keeps_everything(ex: ModuleType) -> None:
    turns = _turns(20)
    assert ex.full_buffer(turns) == turns


def test_a_full_buffer_of_nothing_is_nothing(ex: ModuleType) -> None:
    assert ex.full_buffer(()) == ()


def test_a_full_buffer_returns_a_tuple_not_the_list_it_was_given(ex: ModuleType) -> None:
    given = list(_turns(4))
    got = ex.full_buffer(given)
    assert isinstance(got, tuple)
    given.clear()
    assert len(got) == 4


@pytest.mark.parametrize("window", [1, 2, 6, 16])
def test_a_sliding_window_keeps_the_last_n_messages(ex: ModuleType, window: int) -> None:
    turns = _turns(20)
    kept = ex.sliding_window(turns, window)
    assert len(kept) == window
    assert kept == turns[-window:]


def test_a_sliding_window_wider_than_the_conversation_keeps_all_of_it(ex: ModuleType) -> None:
    turns = _turns(4)
    assert ex.sliding_window(turns, 40) == turns


def test_a_sliding_window_keeps_them_oldest_first(ex: ModuleType) -> None:
    kept = ex.sliding_window(_turns(20), 4)
    assert [t.index for t in kept] == sorted(t.index for t in kept)


def test_an_odd_window_splits_a_user_assistant_pair(ex: ModuleType) -> None:
    """A property of the audited design, kept so it is visible."""
    kept = ex.sliding_window(_turns(20), 5)
    assert kept[0].role == "assistant"


def test_a_window_below_one_is_refused(ex: ModuleType) -> None:
    with pytest.raises(ValueError):
        ex.sliding_window(_turns(4), 0)


def test_a_token_window_keeps_the_suffix_that_fits(ex: ModuleType) -> None:
    turns = _turns(20)
    kept = ex.token_window(turns, 120)
    assert kept == turns[-len(kept) :]
    assert tokens_of("\n".join(t.render() for t in kept)) <= 120


def test_a_token_window_is_monotone_in_its_budget(ex: ModuleType) -> None:
    turns = _turns(20)
    narrow = ex.token_window(turns, 80)
    wide = ex.token_window(turns, 200)
    assert len(wide) >= len(narrow)
    assert set(t.index for t in narrow) <= set(t.index for t in wide)


def test_a_token_window_with_room_for_everything_keeps_everything(ex: ModuleType) -> None:
    turns = _turns(6)
    assert ex.token_window(turns, 10_000) == turns


def test_a_single_turn_over_budget_is_refused_rather_than_sent(ex: ModuleType) -> None:
    """The audited loop stops at one message and sends it anyway, over budget."""
    big = (Turn(index=0, role="user", text="x" * 4000, session=0),)
    with pytest.raises(ValueError):
        ex.token_window(big, 50)


def test_the_refusal_names_the_turn_and_both_numbers(ex: ModuleType) -> None:
    big = (Turn(index=7, role="user", text="y" * 2000, session=0),)
    with pytest.raises(ValueError, match="7"):
        ex.token_window(big, 60)


def test_a_token_window_differs_from_a_message_count_on_uneven_turns(ex: ModuleType) -> None:
    """Technique 05's whole case against technique 02, and it needs one long turn."""
    turns = list(_turns(20))
    turns[13] = Turn(index=13, role="assistant", text="z" * 500, session=0)
    by_count = ex.sliding_window(tuple(turns), 10)
    by_budget = ex.token_window(tuple(turns), 120)
    assert len(by_budget) != len(by_count)


def test_a_summary_buffer_folds_and_keeps(ex: ModuleType) -> None:
    turns, summaries = load_turns(), load_summaries()
    summary, pending = ex.summary_buffer(turns, summaries, every=8, keep=6)
    assert summary
    assert summary in summaries.values()
    assert len(pending) == 8
    assert pending[-1].index == 79


def test_a_summary_buffer_has_no_summary_before_its_first_fold(ex: ModuleType) -> None:
    turns, summaries = load_turns(), load_summaries()
    summary, pending = ex.summary_buffer(turns[:6], summaries, every=8, keep=6)
    assert summary == ""
    assert len(pending) == 6


def test_a_rolling_summary_keeps_nothing_verbatim(ex: ModuleType) -> None:
    turns, summaries = load_turns(), load_summaries()
    summary, pending = ex.summary_buffer(turns, summaries, every=8, keep=0)
    assert summary
    assert pending == ()


def test_the_summary_is_the_latest_fold_not_an_accumulation(ex: ModuleType) -> None:
    """It replaces the previous one, which is why retention is a power."""
    turns, summaries = load_turns(), load_summaries()
    summary, _ = ex.summary_buffer(turns, summaries, every=8, keep=6)
    assert summary == summaries["64-71"]


def test_a_missing_authored_summary_raises_rather_than_inventing(ex: ModuleType) -> None:
    turns = load_turns()
    with pytest.raises(KeyError):
        ex.summary_buffer(turns, {"0-7": "only the first span."}, every=8, keep=6)


@pytest.mark.parametrize(
    ("turns", "every", "keep", "expected"),
    [(80, 8, 6, 9), (80, 8, 0, 10), (3, 8, 6, 0), (14, 8, 6, 1), (0, 8, 6, 0)],
)
def test_folds_counts_the_exponent(
    ex: ModuleType, turns: int, every: int, keep: int, expected: int
) -> None:
    assert ex.folds(turns=turns, every=every, keep=keep) == expected


def test_folds_grows_with_the_conversation(ex: ModuleType) -> None:
    assert ex.folds(turns=160, every=8, keep=6) > ex.folds(turns=80, every=8, keep=6)


@pytest.mark.parametrize("kwargs", [{"every": 0}, {"keep": -1}, {"turns": -1}])
def test_folds_refuses_a_nonsense_cadence(ex: ModuleType, kwargs: dict[str, int]) -> None:
    args = {"turns": 10, "every": 8, "keep": 6, **kwargs}
    with pytest.raises(ValueError):
        ex.folds(**args)


def test_reachable_finds_every_planted_fact_in_the_whole_conversation(ex: ModuleType) -> None:
    turns, facts = load_turns(), load_facts()
    context = "\n".join(t.render() for t in turns)
    assert ex.reachable(context, facts) == tuple(f.fact_id for f in facts)


def test_reachable_finds_nothing_in_an_empty_context(ex: ModuleType) -> None:
    assert ex.reachable("", load_facts()) == ()


def test_reachable_matches_on_token_boundaries(ex: ModuleType) -> None:
    """``47`` must not be found inside ``18,470``. The rule, fifth occurrence."""
    facts = load_facts()
    assert ex.reachable("the invoice came to 18,470 pounds.", facts) == ()


def test_reachable_does_not_find_a_figure_inside_a_code(ex: ModuleType) -> None:
    facts = load_facts()
    assert "F10" not in ex.reachable("the part number is SKU-1120.", facts)


def test_reachable_folds_notation_but_not_wording(ex: ModuleType) -> None:
    facts = load_facts()
    assert "F05" in ex.reachable("the ceiling is £18,400 all in.", facts)
    assert "F05" not in ex.reachable("the ceiling is eighteen thousand four hundred.", facts)


def test_reachable_preserves_the_order_it_was_given(ex: ModuleType) -> None:
    facts = load_facts()
    context = "Westbrook Logistics and Raghunathan."
    assert ex.reachable(context, facts) == ("F01", "F09")


def test_a_narrow_window_reaches_almost_nothing(ex: ModuleType) -> None:
    turns, facts = load_turns(), load_facts()
    kept = ex.sliding_window(turns, 4)
    context = "\n".join(t.render() for t in kept)
    assert len(ex.reachable(context, facts)) <= 1


def test_a_wider_window_reaches_a_superset(ex: ModuleType) -> None:
    turns, facts = load_turns(), load_facts()
    narrow = ex.reachable("\n".join(t.render() for t in ex.sliding_window(turns, 8)), facts)
    wide = ex.reachable("\n".join(t.render() for t in ex.sliding_window(turns, 30)), facts)
    assert set(narrow) <= set(wide)


def test_the_summary_arms_reach_more_than_the_window_at_the_same_budget(ex: ModuleType) -> None:
    turns, facts, summaries = load_turns(), load_facts(), load_summaries()
    summary, pending = ex.summary_buffer(turns, summaries, every=8, keep=6)
    with_summary = ex.reachable(summary + "\n" + "\n".join(t.render() for t in pending), facts)
    window = ex.reachable("\n".join(t.render() for t in ex.sliding_window(turns, 16)), facts)
    assert len(with_summary) > len(window)


def test_the_summary_loses_the_earliest_fact(ex: ModuleType) -> None:
    """A summary is a state, not a history. It cannot say what you said first."""
    turns, facts, summaries = load_turns(), load_facts(), load_summaries()
    summary, pending = ex.summary_buffer(turns, summaries, every=8, keep=6)
    reached = ex.reachable(summary + "\n" + "\n".join(t.render() for t in pending), facts)
    assert "F01" not in reached
    assert len(reached) < len(facts)


# --- group two: what it costs -------------------------------------------------


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [("abcdef", "abcxyz", 3), ("abc", "abc", 3), ("", "abc", 0), ("abc", "", 0), ("x", "y", 0)],
)
def test_common_prefix_counts_shared_leading_characters(
    ex: ModuleType, left: str, right: str, expected: int
) -> None:
    assert ex.common_prefix(left, right) == expected


def test_common_prefix_is_symmetric(ex: ModuleType) -> None:
    assert ex.common_prefix("abcdef", "abcxyz") == ex.common_prefix("abcxyz", "abcdef")


def test_the_first_request_reads_nothing(ex: ModuleType) -> None:
    reads = ex.cache_reads(_requests(load_turns()), OPUS5)
    assert reads[0] == 0


def test_an_append_only_run_reads_most_of_its_prompt_back(ex: ModuleType) -> None:
    reads = ex.cache_reads(_requests(load_turns()), OPUS5)
    assert reads[-1] > 1000
    assert sum(reads) > 0


def test_a_moving_prefix_reads_nothing_at_all(ex: ModuleType) -> None:
    """Its possible hit rate is high and its realised one is exactly zero."""
    reads = ex.cache_reads(_moving(load_turns(), 16), OPUS5)
    assert set(reads) == {0}


def test_the_cache_floor_is_read_from_the_spec(ex: ModuleType) -> None:
    requests = _requests(load_turns())
    low = Spec(input_per_mtok=15.0, output_per_mtok=75.0, cache_min_tokens=1)
    high = Spec(input_per_mtok=15.0, output_per_mtok=75.0, cache_min_tokens=100_000)
    assert sum(ex.cache_reads(requests, low)) > 0
    assert sum(ex.cache_reads(requests, high)) == 0


def test_a_short_run_is_blocked_by_the_floor(ex: ModuleType) -> None:
    reads = ex.cache_reads(_requests(_turns(6)), OPUS5)
    assert set(reads) == {0}


def test_price_totals_the_prompt(ex: ModuleType) -> None:
    requests = _requests(load_turns())
    cost = ex.price(requests, OPUS5, basis="list")
    assert cost.prompt_tokens == sum(tokens_of(r.text) for r in requests)
    assert cost.read_tokens == 0
    assert cost.fresh_tokens == cost.prompt_tokens


def test_price_at_list_charges_the_plain_input_rate(ex: ModuleType) -> None:
    requests = _requests(_turns(20))
    cost = ex.price(requests, OPUS5, basis="list")
    assert cost.fresh_usd == pytest.approx(cost.fresh_tokens / 1e6 * OPUS5.input_per_mtok)


def test_price_cached_splits_reads_from_fresh_tokens(ex: ModuleType) -> None:
    requests = _requests(load_turns())
    cost = ex.price(requests, OPUS5, basis="cached")
    assert cost.read_tokens > 0
    assert cost.read_tokens + cost.fresh_tokens == cost.prompt_tokens
    assert cost.read_usd == pytest.approx(
        cost.read_tokens / 1e6 * OPUS5.input_per_mtok * CACHE_READ
    )
    assert cost.fresh_usd == pytest.approx(
        cost.fresh_tokens / 1e6 * OPUS5.input_per_mtok * CACHE_WRITE
    )


def test_price_counts_the_requests_the_floor_blocked(ex: ModuleType) -> None:
    blocked = ex.price(_moving(load_turns(), 16), OPUS5, basis="cached")
    assert blocked.floor_blocked == 40
    assert blocked.hit_rate == 0.0


def test_price_at_list_blocks_nothing_because_it_caches_nothing(ex: ModuleType) -> None:
    assert ex.price(_requests(load_turns()), OPUS5, basis="list").floor_blocked == 0


def test_price_charges_output_per_request(ex: ModuleType) -> None:
    requests = _requests(_turns(20))
    cost = ex.price(requests, OPUS5, basis="list", answer_tokens=100)
    assert cost.answer_tokens == 100 * len(requests)
    assert cost.answer_usd == pytest.approx(cost.answer_tokens / 1e6 * OPUS5.output_per_mtok)


def test_price_charges_maintenance_at_the_plain_rates(ex: ModuleType) -> None:
    requests = (Request(turn=0, text="SYSTEM: s", maintenance_in=400, maintenance_out=100),)
    cost = ex.price(requests, OPUS5, basis="cached")
    assert cost.maintenance_usd == pytest.approx(
        400 / 1e6 * OPUS5.input_per_mtok + 100 / 1e6 * OPUS5.output_per_mtok
    )


def test_price_refuses_an_unknown_basis(ex: ModuleType) -> None:
    with pytest.raises(ValueError):
        ex.price(_requests(_turns(4)), OPUS5, basis="wishful")


def test_an_append_only_run_is_cheaper_cached_than_at_list(ex: ModuleType) -> None:
    requests = _requests(load_turns())
    assert (
        ex.price(requests, OPUS5, basis="cached").prompt_usd
        < ex.price(requests, OPUS5, basis="list").prompt_usd
    )


def test_a_moving_prefix_is_dearer_cached_than_at_list(ex: ModuleType) -> None:
    """A cache that writes every request and reads none costs 25% more."""
    requests = _moving(load_turns(), 16)
    cached = ex.price(requests, OPUS5, basis="cached").prompt_usd
    listed = ex.price(requests, OPUS5, basis="list").prompt_usd
    assert cached > listed
    assert cached / listed == pytest.approx(CACHE_WRITE, rel=1e-6)


def test_the_arm_that_sends_the_most_tokens_costs_the_least(ex: ModuleType) -> None:
    """The headline. Ordering by tokens is not ordering by dollars."""
    turns = load_turns()
    whole = ex.price(_requests(turns), OPUS5, basis="cached")
    window = ex.price(_moving(turns, 16), OPUS5, basis="cached")
    assert whole.prompt_tokens > 2 * window.prompt_tokens
    assert whole.controlled_usd < window.controlled_usd


def test_output_is_most_of_the_total_and_no_policy_changes_it(ex: ModuleType) -> None:
    cost = ex.price(_requests(load_turns()), OPUS5, basis="cached")
    assert cost.answer_usd / cost.total_usd > 0.5
    assert cost.controlled_usd == pytest.approx(cost.prompt_usd + cost.maintenance_usd)


def test_earns_its_keep_puts_the_saving_against_the_maintenance(ex: ModuleType) -> None:
    turns = load_turns()
    store = ex.price(
        tuple(
            Request(turn=r.turn, text=r.text[:200], maintenance_in=500, maintenance_out=50)
            for r in _requests(turns)
        ),
        OPUS5,
        basis="cached",
    )
    baseline = ex.price(_requests(turns), OPUS5, basis="cached")
    keep = ex.earns_its_keep(store, baseline, names=("store", "baseline"))
    assert keep.store == "store"
    assert keep.baseline == "baseline"
    assert keep.maintenance_usd == pytest.approx(store.maintenance_usd)
    assert keep.net_usd == pytest.approx(keep.saved_usd - keep.maintenance_usd)


def test_earns_its_keep_reports_a_loss_when_maintenance_exceeds_the_saving(
    ex: ModuleType,
) -> None:
    cheap = Cost(
        basis="cached",
        prompt_tokens=10,
        read_tokens=0,
        fresh_tokens=10,
        answer_tokens=0,
        floor_blocked=0,
        read_usd=0.0,
        fresh_usd=0.001,
        answer_usd=0.0,
        maintenance_usd=1.0,
    )
    dear = Cost(
        basis="cached",
        prompt_tokens=100,
        read_tokens=0,
        fresh_tokens=100,
        answer_tokens=0,
        floor_blocked=0,
        read_usd=0.0,
        fresh_usd=0.01,
        answer_usd=0.0,
        maintenance_usd=0.0,
    )
    keep = ex.earns_its_keep(cheap, dear, names=("store", "base"))
    assert keep.saved_usd > 0
    assert not keep.earns


def test_earns_its_keep_refuses_two_bases(ex: ModuleType) -> None:
    requests = _requests(_turns(10))
    with pytest.raises(ValueError):
        ex.earns_its_keep(
            ex.price(requests, OPUS5, basis="cached"),
            ex.price(requests, OPUS5, basis="list"),
            names=("a", "b"),
        )


# --- group three: whether the instruments are sound ---------------------------


def test_the_band_splits_the_committed_conflicts_in_half(ex: ModuleType) -> None:
    got = ex.band(load_conflicts())
    assert got.pairs == 12
    assert len(got.absorbed) == 6
    assert len(got.checked) == 6
    assert got.distant == ()
    assert got.blind_rate == pytest.approx(0.5)


def test_the_band_preserves_the_order_it_was_given(ex: ModuleType) -> None:
    conflicts = load_conflicts()
    got = ex.band(conflicts)
    order = [conflicts.index(pair) for pair in got.absorbed]
    assert order == sorted(order)


def test_raising_the_duplicate_threshold_tests_more_of_them(ex: ModuleType) -> None:
    conflicts = load_conflicts()
    assert len(ex.band(conflicts, duplicate_at=0.99).checked) == 12
    assert ex.band(conflicts, duplicate_at=0.99).absorbed == ()


def test_lowering_the_band_floor_stores_them_side_by_side(ex: ModuleType) -> None:
    got = ex.band(load_conflicts(), duplicate_at=0.99, contradiction_from=0.99)
    assert len(got.distant) == 12
    assert got.blind_rate == pytest.approx(1.0)


def test_a_total_reversal_is_tested_and_a_digit_swap_is_not(ex: ModuleType) -> None:
    """The band's decision is uncorrelated with the size of the conflict."""
    reversal = (
        "The loading dock has a height limit of 1.12 metres.",
        "The loading dock has no height limit.",
    )
    swap = (
        "Structural items must carry BS-4419 certification.",
        "Structural items must carry BS-7671 certification.",
    )
    got = ex.band((reversal, swap))
    assert got.checked == (reversal,)
    assert got.absorbed == (swap,)


def test_an_empty_band_has_a_zero_blind_rate(ex: ModuleType) -> None:
    assert ex.band(()).blind_rate == 0.0


def test_classify_with_nothing_stored_is_new(ex: ModuleType) -> None:
    verdict = ex.classify("The user prefers dark mode.", {}, conflicts=load_conflicts())
    assert verdict.outcome == "new"
    assert verdict.against is None
    assert not verdict.checked


def test_an_absorbed_conflict_is_never_even_tested(ex: ModuleType) -> None:
    stored = {"m0": "Structural items must carry BS-4419 certification."}
    verdict = ex.classify(
        "Structural items must carry BS-7671 certification.",
        stored,
        conflicts=load_conflicts(),
    )
    assert verdict.outcome == "duplicate"
    assert not verdict.checked
    assert verdict.against == "m0"


def test_a_conflict_in_the_band_is_tested_and_reported(ex: ModuleType) -> None:
    stored = {"m0": "The user's courier is Marlingford Freight."}
    verdict = ex.classify(
        "The user's courier is Westbrook Logistics.", stored, conflicts=load_conflicts()
    )
    assert verdict.outcome == "contradiction"
    assert verdict.checked


def test_an_unlabelled_pair_in_the_band_is_new_and_still_checked(ex: ModuleType) -> None:
    stored = {"m0": "The user's courier is Marlingford Freight."}
    verdict = ex.classify("The user's courier is Westbrook Logistics.", stored, conflicts=())
    assert verdict.outcome == "new"
    assert verdict.checked


def test_classify_reports_the_similarity_it_decided_on(ex: ModuleType) -> None:
    stored = {"m0": "The user prefers dark mode."}
    verdict = ex.classify("The user prefers light mode.", stored, conflicts=load_conflicts())
    assert verdict.similarity == pytest.approx(0.9335)


def test_classify_consults_only_the_nearest_stored_statement(ex: ModuleType) -> None:
    """The second half of the same defect: a statement can duplicate one fact
    and contradict another, and the argmax only ever sees one of them."""
    stored = {
        "m0": "Structural items must carry BS-4419 certification.",
        "m1": "The user prefers dark mode.",
    }
    verdict = ex.classify(
        "Structural items must carry BS-7671 certification.",
        stored,
        conflicts=load_conflicts(),
    )
    assert verdict.against == "m0"


def test_index_recency_pins_the_ends(ex: ModuleType) -> None:
    scores = ex.recency(_episodes(4), mode="index")
    assert scores[0] == 0.0
    assert scores[-1] == 1.0


def test_index_recency_ignores_the_real_gap(ex: ModuleType) -> None:
    assert ex.recency(_episodes(3, gap=1.0), mode="index") == ex.recency(
        _episodes(3, gap=10_000.0), mode="index"
    )


def test_time_recency_does_not_ignore_it(ex: ModuleType) -> None:
    assert ex.recency(_episodes(3, gap=1.0), mode="time") != ex.recency(
        _episodes(3, gap=10_000.0), mode="time"
    )


def test_time_recency_puts_the_newest_at_one(ex: ModuleType) -> None:
    scores = ex.recency(_episodes(4), mode="time")
    assert scores[-1] == pytest.approx(1.0)
    assert all(0.0 < score <= 1.0 for score in scores)


def test_one_episode_is_the_newest_under_either_mode(ex: ModuleType) -> None:
    assert ex.recency(_episodes(1), mode="index") == (0.0,)
    assert ex.recency(_episodes(1), mode="time") == (1.0,)


def test_recency_of_nothing_is_nothing(ex: ModuleType) -> None:
    assert ex.recency((), mode="index") == ()
    assert ex.recency((), mode="time") == ()


def test_recency_refuses_an_unknown_mode(ex: ModuleType) -> None:
    with pytest.raises(ValueError):
        ex.recency(_episodes(2), mode="guesswork")


def test_index_recency_moves_when_an_unrelated_episode_is_stored(ex: ModuleType) -> None:
    assert ex.drift(_episodes(3), position=1, added=2, mode="index") == pytest.approx(0.25)


def test_time_recency_does_not_move(ex: ModuleType) -> None:
    assert ex.drift(_episodes(3), position=1, added=2, mode="time") == pytest.approx(0.0)


def test_drift_grows_with_how_many_arrive(ex: ModuleType) -> None:
    small = ex.drift(_episodes(3), position=1, added=1, mode="index")
    large = ex.drift(_episodes(3), position=1, added=6, mode="index")
    assert large > small


def test_drift_refuses_no_episodes_or_a_bad_position(ex: ModuleType) -> None:
    with pytest.raises(ValueError):
        ex.drift((), position=0, added=1, mode="index")
    with pytest.raises(ValueError):
        ex.drift(_episodes(2), position=5, added=1, mode="index")


def test_the_token_check_is_exact_on_verbatim_answers(ex: ModuleType) -> None:
    score = ex.score_grader(load_cases(), grader="lexical", layer="verbatim")
    assert score.kappa == pytest.approx(1.0)
    assert score.false_recall_rate == 0.0
    assert score.false_forget_rate == 0.0
    assert score.cases == 83


def test_and_barely_above_chance_on_paraphrased_ones(ex: ModuleType) -> None:
    score = ex.score_grader(load_cases(), grader="lexical", layer="paraphrase")
    assert score.kappa < 0.15
    assert score.false_recall_rate > 0.5
    assert score.false_forget_rate > 0.3
    assert score.cases == 28


def test_the_blend_describes_neither_layer(ex: ModuleType) -> None:
    cases = load_cases()
    verbatim = ex.score_grader(cases, grader="lexical", layer="verbatim")
    paraphrase = ex.score_grader(cases, grader="lexical", layer="paraphrase")
    blend = ex.score_grader(cases, grader="lexical", layer="all")
    assert paraphrase.kappa < blend.kappa < verbatim.kappa


@pytest.mark.parametrize("grader", ["always-recalled", "always-forgotten"])
def test_a_constant_grader_scores_exactly_chance(ex: ModuleType, grader: str) -> None:
    score = ex.score_grader(load_cases(), grader=grader, layer="all")
    assert score.kappa == pytest.approx(0.0)
    assert 0.4 < score.accuracy < 0.6


def test_always_recalled_forgets_nothing_and_recalls_everything_falsely(
    ex: ModuleType,
) -> None:
    score = ex.score_grader(load_cases(), grader="always-recalled", layer="all")
    assert score.false_forget == 0
    assert score.false_recall_rate == 1.0


def test_always_forgotten_is_the_mirror(ex: ModuleType) -> None:
    score = ex.score_grader(load_cases(), grader="always-forgotten", layer="all")
    assert score.false_recall == 0
    assert score.false_forget_rate == 1.0


def test_the_confusion_matrix_totals_the_cases(ex: ModuleType) -> None:
    cases = load_cases()
    score = ex.score_grader(cases, grader="lexical", layer="all")
    assert score.cases == len(cases)


def test_score_grader_refuses_an_unknown_grader_or_layer(ex: ModuleType) -> None:
    cases = load_cases()
    with pytest.raises(ValueError):
        ex.score_grader(cases, grader="vibes", layer="all")
    with pytest.raises(ValueError):
        ex.score_grader(cases, grader="lexical", layer="derived")


def test_score_grader_refuses_a_layer_with_no_cases(ex: ModuleType) -> None:
    only_verbatim = tuple(c for c in load_cases() if c.layer == "verbatim")
    with pytest.raises(ValueError):
        ex.score_grader(only_verbatim, grader="lexical", layer="paraphrase")


def test_a_grader_on_one_case_still_reports(ex: ModuleType) -> None:
    case = Case(
        probe_id="P",
        answer="Westbrook Logistics.",
        token="Westbrook",
        remembered=True,
        layer="verbatim",
    )
    score = ex.score_grader((case,), grader="lexical", layer="verbatim")
    assert score.true_recall == 1
    assert score.accuracy == 1.0


def test_dominated_finds_the_cheaper_and_no_less_complete(ex: ModuleType) -> None:
    rows = (
        Row(policy="full", ceiling=1.0, controlled_usd=0.0449),
        Row(policy="window", ceiling=0.20, controlled_usd=0.0782),
        Row(policy="rolling", ceiling=0.80, controlled_usd=0.0403),
    )
    assert ex.dominated(rows) == (("window", "full"), ("window", "rolling"))


def test_nothing_dominates_the_most_complete_and_cheapest_arm(ex: ModuleType) -> None:
    rows = (
        Row(policy="full", ceiling=1.0, controlled_usd=0.0449),
        Row(policy="window", ceiling=0.20, controlled_usd=0.0782),
        Row(policy="rolling", ceiling=0.80, controlled_usd=0.0403),
    )
    assert "full" not in {loser for loser, _ in ex.dominated(rows)}


def test_a_cheaper_but_less_complete_arm_dominates_nothing(ex: ModuleType) -> None:
    rows = (
        Row(policy="a", ceiling=1.0, controlled_usd=0.10),
        Row(policy="b", ceiling=0.5, controlled_usd=0.01),
    )
    assert ex.dominated(rows) == ()


def test_dominated_is_sorted_so_a_table_is_stable(ex: ModuleType) -> None:
    rows = (
        Row(policy="z", ceiling=0.5, controlled_usd=0.30),
        Row(policy="a", ceiling=0.9, controlled_usd=0.10),
        Row(policy="m", ceiling=0.6, controlled_usd=0.20),
    )
    got = ex.dominated(rows)
    assert got == tuple(sorted(got))


def test_dominated_on_one_row_is_empty(ex: ModuleType) -> None:
    assert ex.dominated((Row(policy="only", ceiling=1.0, controlled_usd=0.01),)) == ()


def test_an_identical_pair_dominates_neither_way(ex: ModuleType) -> None:
    rows = (
        Row(policy="a", ceiling=0.5, controlled_usd=0.10),
        Row(policy="b", ceiling=0.5, controlled_usd=0.10),
    )
    assert ex.dominated(rows) == ()


# --- the whole thing together -------------------------------------------------


def test_the_arm_nothing_dominates_is_the_one_that_keeps_everything(
    ex: ModuleType,
) -> None:
    """Every piece above, composed, on the committed conversation."""
    turns, facts, summaries = load_turns(), load_facts(), load_summaries()
    summary, pending = ex.summary_buffer(turns, summaries, every=8, keep=6)
    contexts = {
        "full-buffer": "\n".join(t.render() for t in ex.full_buffer(turns)),
        "window": "\n".join(t.render() for t in ex.sliding_window(turns, 16)),
        "summary": summary + "\n" + "\n".join(t.render() for t in pending),
    }
    requests = {
        "full-buffer": _requests(turns),
        "window": _moving(turns, 16),
        "summary": tuple(
            Request(turn=r.turn, text=f"SYSTEM: s\n{summary}", maintenance_in=400)
            for r in _requests(turns)
        ),
    }
    rows = tuple(
        Row(
            policy=name,
            ceiling=len(ex.reachable(contexts[name], facts)) / len(facts),
            controlled_usd=ex.price(requests[name], OPUS5, basis="cached").controlled_usd,
        )
        for name in contexts
    )
    losers = {loser for loser, _ in ex.dominated(rows)}
    assert "full-buffer" not in losers
    assert "window" in losers
