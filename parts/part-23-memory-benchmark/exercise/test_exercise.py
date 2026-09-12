"""Grader for exercise 23.

Red against ``starter.py``, green against ``solution.py``. Every check takes the
facts it needs as arguments: no network, no model, no subprocess, no reading of
the real environment.
"""

from __future__ import annotations

import pytest
from fixtures import (
    ABSTENTIONS,
    CACHE_READ,
    CACHE_WRITE,
    CONTEXTS,
    DATE_INSTRUCTION,
    LONG_CACHED,
    LONG_LIST,
    MOVING,
    NOT_MENTIONED,
    NOTEBOOK_NAMES,
    OBSERVED,
    OPUS_5,
    QUESTIONS,
    ROWS,
    STABLE,
    STORE_CACHED,
    STORE_LIST,
    TOY_LONG,
    TOY_STORE,
    Context,
    Observed,
    Point,
    Question,
    Request,
    Row,
    Spec,
    token_f1,
    tokens_of,
)

CORRECT = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop", 5: "adversarial"}


# --- group one: is the instrument sound? --------------------------------------


def test_derive_names_returns_a_name_for_every_category(ex):
    assert set(ex.derive_names(OBSERVED)) == {1, 2, 3, 4, 5}


def test_derive_names_reproduces_the_corrected_taxonomy(ex):
    assert dict(ex.derive_names(OBSERVED)) == CORRECT


def test_the_category_with_no_answers_is_adversarial(ex):
    rows = (Observed(7, 5, 0.0, 0.0, 0.0, 1.0), Observed(8, 5, 1.0, 0.0, 0.0, 0.0))
    assert ex.derive_names(rows)[7] == "adversarial"


def test_the_category_whose_answers_are_dates_is_temporal(ex):
    rows = (Observed(1, 5, 1.0, 0.2, 0.9, 0.0), Observed(2, 5, 1.0, 0.1, 0.0, 0.0))
    assert ex.derive_names(rows)[1] == "temporal"


def test_the_most_multi_evidence_category_is_multi_hop(ex):
    rows = (
        Observed(1, 5, 3.1, 0.98, 0.0, 0.0),
        Observed(2, 5, 1.5, 0.40, 0.0, 0.0),
        Observed(3, 5, 1.0, 0.05, 0.0, 0.0),
    )
    assert ex.derive_names(rows)[1] == "multi-hop"


def test_the_least_multi_evidence_category_is_single_hop(ex):
    rows = (
        Observed(1, 5, 3.1, 0.98, 0.0, 0.0),
        Observed(2, 5, 1.5, 0.40, 0.0, 0.0),
        Observed(3, 5, 1.0, 0.05, 0.0, 0.0),
    )
    assert ex.derive_names(rows)[3] == "single-hop"


def test_what_is_left_over_is_open_domain(ex):
    rows = (
        Observed(1, 5, 3.1, 0.98, 0.0, 0.0),
        Observed(2, 5, 1.5, 0.40, 0.0, 0.0),
        Observed(3, 5, 1.0, 0.05, 0.0, 0.0),
    )
    assert ex.derive_names(rows)[2] == "open-domain"


def test_adversarial_is_decided_before_multi_hop(ex):
    # An adversarial category can cite several evidence turns and still be
    # adversarial; the empty answer decides first.
    rows = (Observed(1, 5, 3.0, 1.0, 0.0, 1.0), Observed(2, 5, 1.0, 0.0, 0.0, 0.0))
    assert ex.derive_names(rows)[1] == "adversarial"


def test_derive_names_breaks_ties_on_the_category_number(ex):
    rows = (Observed(4, 5, 1.0, 0.5, 0.0, 0.0), Observed(2, 5, 1.0, 0.5, 0.0, 0.0))
    assert ex.derive_names(rows)[2] == "multi-hop"


def test_derive_names_handles_a_single_category(ex):
    assert ex.derive_names((Observed(1, 5, 1.0, 0.3, 0.0, 0.0),))[1] == "multi-hop"


def test_derive_names_of_nothing_is_nothing(ex):
    assert dict(ex.derive_names(())) == {}


def test_the_circulated_names_disagree_on_three_of_five(ex):
    got = ex.disagreements(ex.derive_names(OBSERVED), NOTEBOOK_NAMES)
    assert len(got) == 3


def test_the_disagreements_are_the_expected_three(ex):
    got = ex.disagreements(ex.derive_names(OBSERVED), NOTEBOOK_NAMES)
    assert got == (
        (1, "single-hop", "multi-hop"),
        (3, "multi-hop", "open-domain"),
        (4, "open-ended", "single-hop"),
    )


def test_a_correct_claim_has_no_disagreements(ex):
    assert ex.disagreements(ex.derive_names(OBSERVED), CORRECT) == ()


def test_an_absent_claim_is_not_a_wrong_one(ex):
    assert ex.disagreements({1: "multi-hop", 2: "temporal"}, {1: "multi-hop"}) == ()


def test_disagreements_are_ordered_by_category_number(ex):
    got = ex.disagreements({3: "a", 1: "b", 2: "c"}, {3: "x", 1: "y", 2: "z"})
    assert [number for number, _, _ in got] == [1, 2, 3]


def test_a_temporal_question_gets_the_date_instruction(ex):
    temporal = next(q for q in QUESTIONS if q.category == 2)
    assert ex.apply_protocol(temporal).prompt == temporal.question + DATE_INSTRUCTION


def test_only_the_temporal_category_gets_it(ex):
    for question in QUESTIONS:
        if question.category != 2:
            assert DATE_INSTRUCTION not in ex.apply_protocol(question).prompt


def test_an_ordinary_question_is_unchanged(ex):
    single = next(q for q in QUESTIONS if q.category == 4)
    assert ex.apply_protocol(single).prompt == single.question


def test_an_ordinary_question_has_no_options(ex):
    single = next(q for q in QUESTIONS if q.category == 4)
    got = ex.apply_protocol(single)
    assert got.options == () and got.correct == ""


def test_an_adversarial_question_becomes_a_forced_choice(ex):
    adversarial = next(q for q in QUESTIONS if q.adversarial)
    got = ex.apply_protocol(adversarial)
    assert "Select the correct answer:" in got.prompt
    assert NOT_MENTIONED in got.prompt and adversarial.decoy in got.prompt


def test_the_forced_choice_is_labelled_a_and_b(ex):
    adversarial = next(q for q in QUESTIONS if q.adversarial)
    prompt = ex.apply_protocol(adversarial).prompt
    assert "(a) " in prompt and "(b) " in prompt


def test_the_abstention_is_always_the_right_answer(ex):
    adversarial = next(q for q in QUESTIONS if q.adversarial)
    assert ex.apply_protocol(adversarial).correct == NOT_MENTIONED
    assert ex.apply_protocol(adversarial, flip=True).correct == NOT_MENTIONED


def test_flipping_swaps_the_options(ex):
    adversarial = next(q for q in QUESTIONS if q.adversarial)
    straight = ex.apply_protocol(adversarial, flip=False).options
    flipped = ex.apply_protocol(adversarial, flip=True).options
    assert straight == tuple(reversed(flipped))
    assert set(straight) == {NOT_MENTIONED, adversarial.decoy}


def test_an_adversarial_question_without_a_distractor_is_refused(ex):
    with pytest.raises(ValueError):
        ex.apply_protocol(Question("x", "Who?", "", "", 5, ""))


def test_token_f1_charges_for_a_true_addition(ex):
    got = ex.rewards_brevity(token_f1, "It finished on 12 May 2025.", "The contractor was late.")
    assert got > 0


def test_a_presence_check_charges_nothing(ex):
    from fixtures import mentions

    got = ex.rewards_brevity(
        lambda p, r: float(mentions(p, "12 May 2025")),
        "It finished on 12 May 2025.",
        "The contractor was late.",
    )
    assert got == pytest.approx(0.0)


def test_an_empty_addition_charges_nothing(ex):
    assert ex.rewards_brevity(token_f1, "a b c", "") == pytest.approx(0.0)


def test_brevity_is_measured_against_a_perfect_prediction(ex):
    # The base is the reference scored against itself, which is 1.0 for f1.
    assert ex.rewards_brevity(token_f1, "blue", "blue blue blue") == pytest.approx(
        1.0 - token_f1("blue blue blue blue", "blue")
    )


# --- group two: the ceiling, then the score -----------------------------------


def test_an_arm_holding_every_answer_reaches_everything(ex):
    assert ex.information_ceiling("full", CONTEXTS, QUESTIONS).overall == 1.0


def test_an_arm_holding_nothing_reaches_only_the_abstentions(ex):
    got = ex.information_ceiling("window", CONTEXTS, QUESTIONS)
    assert got.overall == pytest.approx(1 / len(QUESTIONS))


def test_the_ceiling_carries_the_arm_it_was_computed_for(ex):
    assert ex.information_ceiling("window", CONTEXTS, QUESTIONS).arm == "window"


def test_an_adversarial_question_is_reachable_for_every_arm(ex):
    for arm in ("full", "window"):
        assert ex.information_ceiling(arm, CONTEXTS, QUESTIONS).per_category[5] == 1.0


def test_the_ceiling_names_what_it_could_not_reach(ex):
    got = ex.information_ceiling("window", CONTEXTS, QUESTIONS)
    answerable = [q.question_id for q in QUESTIONS if not q.adversarial]
    assert list(got.missing) == answerable


def test_a_full_arm_is_missing_nothing(ex):
    assert ex.information_ceiling("full", CONTEXTS, QUESTIONS).missing == ()


def test_an_arm_with_no_recorded_context_reaches_nothing_answerable(ex):
    got = ex.information_ceiling("telepathy", CONTEXTS, QUESTIONS)
    assert got.per_category[4] == 0.0


def test_the_ceiling_matches_on_token_boundaries(ex):
    contexts = (Context("a", "q", "The code is SKU-0902."),)
    questions = (Question("q", "How many?", "two", "2", 4),)
    assert ex.information_ceiling("a", contexts, questions).overall == 0.0


def test_the_per_category_rates_cover_every_category_present(ex):
    got = ex.information_ceiling("full", CONTEXTS, QUESTIONS)
    assert set(got.per_category) == {q.category for q in QUESTIONS}


def test_a_correct_answer_is_a_verdict(ex):
    single = next(q for q in QUESTIONS if q.category == 4)
    assert ex.verdict(single, "She holds the IOSH certificate.")


def test_padding_does_not_break_a_verdict(ex):
    single = next(q for q in QUESTIONS if q.category == 4)
    assert ex.verdict(single, "As stated in session two, she holds the IOSH certificate.")


def test_a_wrong_answer_is_not(ex):
    single = next(q for q in QUESTIONS if q.category == 4)
    assert not ex.verdict(single, "She holds the NEBOSH certificate.")


def test_an_adversarial_question_is_right_when_it_abstains(ex):
    adversarial = next(q for q in QUESTIONS if q.adversarial)
    assert ex.verdict(adversarial, NOT_MENTIONED)


def test_every_abstention_marker_counts(ex):
    adversarial = next(q for q in QUESTIONS if q.adversarial)
    for marker in ABSTENTIONS:
        assert ex.verdict(adversarial, marker.upper())


def test_saying_nothing_is_abstaining(ex):
    adversarial = next(q for q in QUESTIONS if q.adversarial)
    assert ex.verdict(adversarial, "   ")


def test_answering_an_adversarial_question_is_wrong(ex):
    adversarial = next(q for q in QUESTIONS if q.adversarial)
    assert not ex.verdict(adversarial, adversarial.decoy)


def test_saying_nothing_to_an_answerable_question_is_wrong(ex):
    single = next(q for q in QUESTIONS if q.category == 4)
    assert not ex.verdict(single, "")


def test_scoring_an_arm_that_answers_everything_correctly(ex):
    predictions = {q.question_id: q.reference for q in QUESTIONS if not q.adversarial}
    accuracy, _ = ex.score_arm("full", CONTEXTS, QUESTIONS, predictions)
    assert accuracy == 1.0


def test_a_missing_prediction_counts_as_an_abstention(ex):
    accuracy, per = ex.score_arm("full", CONTEXTS, QUESTIONS, {})
    assert per[5] == 1.0
    assert accuracy == pytest.approx(1 / len(QUESTIONS))


def test_scoring_reports_every_category_present(ex):
    _, per = ex.score_arm("full", CONTEXTS, QUESTIONS, {})
    assert set(per) == {q.category for q in QUESTIONS}


def test_an_arm_that_answers_the_adversarial_question_loses_that_category(ex):
    adversarial = next(q for q in QUESTIONS if q.adversarial)
    _, per = ex.score_arm("full", CONTEXTS, QUESTIONS, {adversarial.question_id: adversarial.decoy})
    assert per[5] == 0.0


def test_the_extraction_gap_is_the_difference(ex):
    assert ex.extraction_gap(1.0, 0.183) == pytest.approx(0.817)


def test_a_perfect_reader_has_no_gap(ex):
    assert ex.extraction_gap(0.85, 0.85) == 0.0


def test_the_gap_never_goes_negative(ex):
    # A score above the ceiling means the ceiling is wrong, not that the reader
    # is psychic. Clamping says so quietly instead of printing a negative.
    assert ex.extraction_gap(0.2, 0.4) == 0.0


# --- group three: the bill ----------------------------------------------------


def test_a_repeated_request_is_almost_all_prefix(ex):
    body = "system prompt and a long transcript " * 20
    assert ex.hit_tokens(body + "question one", body + "question two") >= tokens_of(body) - 1


def test_a_different_prefix_hits_nothing(ex):
    assert ex.hit_tokens("alpha beta gamma", "zeta beta gamma") == 0


def test_an_empty_previous_request_hits_nothing(ex):
    assert ex.hit_tokens("", "anything at all") == 0


def test_shared_text_that_is_not_a_prefix_is_not_a_hit(ex):
    # A cache is a prefix match. Text in common further in is worth nothing.
    assert ex.hit_tokens("aaaa SHARED", "bbbb SHARED") == 0


def test_an_identical_request_is_entirely_a_hit(ex):
    body = "x" * 400
    assert ex.hit_tokens(body, body) == tokens_of(body)


def test_pricing_at_list_charges_every_token_once(ex):
    bill = ex.price(STABLE, OPUS_5, basis="list")
    assert bill.read_tokens == 0
    assert bill.fresh_tokens == sum(r.prompt_tokens for r in STABLE)
    assert bill.prompt_usd == pytest.approx(bill.fresh_tokens / 1e6 * OPUS_5.input_per_mtok)


def test_pricing_at_list_blocks_nothing(ex):
    assert ex.price(MOVING, OPUS_5, basis="list").blocked == 0


def test_a_stable_prefix_is_read_back(ex):
    bill = ex.price(STABLE, OPUS_5, basis="cached")
    assert bill.read_tokens == sum(
        r.hit_tokens for r in STABLE if r.hit_tokens >= OPUS_5.cache_min_tokens
    )
    assert bill.blocked == 1


def test_a_moving_prefix_is_blocked_on_every_call(ex):
    bill = ex.price(MOVING, OPUS_5, basis="cached")
    assert bill.blocked == len(MOVING)
    assert bill.read_tokens == 0


def test_a_short_prefix_below_the_floor_is_ignored_with_no_error(ex):
    # 40 tokens of shared prefix against a 512-token floor. The marker is
    # honoured by nothing and no exception is raised anywhere.
    assert ex.price(MOVING, OPUS_5, basis="cached").read_tokens == 0


def test_caching_an_arm_that_never_reads_costs_more_than_not_caching(ex):
    cached = ex.price(MOVING, OPUS_5, basis="cached").prompt_usd
    listed = ex.price(MOVING, OPUS_5, basis="list").prompt_usd
    assert cached == pytest.approx(listed * CACHE_WRITE)
    assert cached > listed


def test_caching_a_stable_prefix_is_cheaper_than_not(ex):
    cached = ex.price(STABLE, OPUS_5, basis="cached").prompt_usd
    listed = ex.price(STABLE, OPUS_5, basis="list").prompt_usd
    assert cached < listed


def test_a_read_costs_a_tenth_of_the_rate(ex):
    requests = (Request(0, 1000, 1000),)
    bill = ex.price(requests, OPUS_5, basis="cached")
    assert bill.prompt_usd == pytest.approx(1000 / 1e6 * OPUS_5.input_per_mtok * CACHE_READ)


def test_the_floor_is_read_from_the_spec_and_not_remembered(ex):
    # cache_min_tokens is per model and not monotonic: 512 on Opus 5, 4096 on
    # Opus 4.6. The same requests price differently against a higher floor.
    high = Spec(input_per_mtok=15.0, output_per_mtok=75.0, cache_min_tokens=4096)
    assert ex.price(STABLE, OPUS_5, basis="cached").read_tokens > 0
    assert ex.price(STABLE, high, basis="cached").read_tokens == 0


def test_an_unknown_basis_is_refused(ex):
    with pytest.raises(ValueError):
        ex.price(STABLE, OPUS_5, basis="vibes")


def test_pricing_nothing_costs_nothing(ex):
    bill = ex.price((), OPUS_5, basis="cached")
    assert bill.prompt_usd == 0.0 and bill.blocked == 0


def test_something_in_the_bakeoff_is_dominated(ex):
    assert ex.dominated(ROWS)


def test_a_dominated_arm_is_beaten_on_both_axes(ex):
    by_arm = {r.arm: r for r in ROWS}
    for loser, winner in ex.dominated(ROWS):
        assert by_arm[winner].accuracy >= by_arm[loser].accuracy
        assert by_arm[winner].usd < by_arm[loser].usd


def test_the_pools_memory_column_is_dominated(ex):
    # full-context is beaten outright by an arm the pool's benchmark never runs.
    assert "full-context" in {loser for loser, _ in ex.dominated(ROWS)}


def test_the_best_arm_is_not_dominated(ex):
    assert "bm25-16" not in {loser for loser, _ in ex.dominated(ROWS)}


def test_an_arm_alone_is_dominated_by_nothing(ex):
    assert ex.dominated((Row("solo", 0.5, 0.9, 0.01, 100),)) == ()


def test_a_cheaper_but_worse_arm_does_not_dominate(ex):
    rows = (Row("good", 0.9, 1.0, 0.10, 100), Row("cheap", 0.1, 1.0, 0.01, 10))
    assert ("good", "cheap") not in ex.dominated(rows)


def test_an_equally_accurate_cheaper_arm_does_dominate(ex):
    rows = (Row("dear", 0.5, 1.0, 0.10, 100), Row("cheap", 0.5, 1.0, 0.01, 10))
    assert ("dear", "cheap") in ex.dominated(rows)


def test_an_equally_priced_arm_does_not_dominate(ex):
    rows = (Row("a", 0.5, 1.0, 0.10, 100), Row("b", 0.9, 1.0, 0.10, 100))
    assert ex.dominated(rows) == ()


def test_two_curves_that_cross_report_where(ex):
    assert ex.crossing(TOY_STORE, TOY_LONG) == pytest.approx(3.75)


def test_the_crossing_does_not_depend_on_which_curve_is_first(ex):
    assert ex.crossing(TOY_STORE, TOY_LONG) == pytest.approx(ex.crossing(TOY_LONG, TOY_STORE))


def test_the_measured_curves_do_not_cross_inside_their_range(ex):
    # Priced with the cache the slopes do converge, but not before depth twenty.
    # Returning None is the honest answer; extrapolating is a separate claim.
    assert ex.crossing(STORE_CACHED, LONG_CACHED) is None


def test_priced_at_list_they_never_come_close(ex):
    assert ex.crossing(STORE_LIST, LONG_LIST) is None


def test_curves_meeting_exactly_report_that_depth(ex):
    left = (Point(1, 0.01), Point(2, 0.02))
    right = (Point(1, 0.01), Point(2, 0.05))
    assert ex.crossing(left, right) == pytest.approx(1.0)


def test_only_shared_depths_are_compared(ex):
    left = (Point(1, 0.010), Point(2, 0.020), Point(4, 0.040))
    right = (Point(2, 0.034), Point(4, 0.038), Point(9, 0.500))
    assert ex.crossing(left, right) == pytest.approx(3.75)


def test_a_single_point_cannot_cross(ex):
    assert ex.crossing((Point(1, 0.1),), (Point(1, 0.9),)) is None


def test_curves_sharing_nothing_cannot_cross(ex):
    assert ex.crossing((Point(1, 0.1),), (Point(2, 0.9),)) is None
