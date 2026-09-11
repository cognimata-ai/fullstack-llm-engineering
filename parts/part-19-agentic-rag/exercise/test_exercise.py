"""The grader for exercise 19. Red against `starter.py`, green against `solution.py`.

Every check takes its facts as arguments or reads a committed fixture. Nothing
here opens a socket, starts a subprocess or reads the real environment, which is
what makes a graded exercise reproducible on a laptop with no key.
"""

from __future__ import annotations

from itertools import pairwise
from types import ModuleType

import pytest
from fixtures import (
    EVIDENCE,
    POLICIES,
    TEMPLATES,
    Arm,
    Case,
    Confusion,
    Cost,
    Reach,
    always_relevant,
    length_grader,
    load_cases,
    load_questions,
    load_reaches,
)

ANSWERS = "[1] supplier-terms\nMeridian Components replace a failed unit within nine working days."
NOISE = "[1] delivery-uk-mainland\nDelivery to the UK mainland is free over fifty pounds."
Q = "What is the replacement lead time on SKU-0907?"


def reach(qid: str, narrow: bool, second: bool, wider: bool) -> Reach:
    return Reach(qid=qid, narrow=narrow, second=second, wider=wider)


def case(qid: str, gold: bool, context: str, layer: str = "derived", question: str = Q) -> Case:
    return Case(qid=qid, question=question, context=context, gold=gold, layer=layer)


def confusion(tt: int = 0, tf: int = 0, ft: int = 0, ff: int = 0) -> Confusion:
    """``tt`` = can answer and said so; ``ft`` = cannot answer and said it could."""
    counts = {(True, True): tt, (True, False): tf, (False, True): ft, (False, False): ff}
    return Confusion({key: n for key, n in counts.items() if n})


def arm(
    name: str, *, k: int = 5, retrievals: int = 1, bound: str = "1 retrieval", tools: bool = False
) -> Arm:
    return Arm(name=name, k=k, retrievals=retrievals, bound=bound, tools=tools)


COST = Cost(prefix=86, question=13, passage=87, k=5, wide=20, cap=2, accumulate=True)


# --- group one: what there is to win ------------------------------------------


def test_a_question_the_first_retrieval_answers_is_single(ex: ModuleType) -> None:
    assert ex.classify(reach("q", narrow=True, second=True, wider=True)) == "single"


def test_single_wins_over_join_when_both_could_apply(ex: ModuleType) -> None:
    # A second query would also answer it. That does not make it a join: the
    # loop has nothing to win on a question the first retrieval settled.
    assert ex.classify(reach("q", narrow=True, second=True, wider=False)) == "single"


def test_a_question_only_a_second_query_answers_is_a_join(ex: ModuleType) -> None:
    assert ex.classify(reach("q", narrow=False, second=True, wider=False)) == "join"


def test_a_question_nothing_answers_is_absent(ex: ModuleType) -> None:
    assert ex.classify(reach("q", narrow=False, second=False, wider=False)) == "absent"


def test_a_wider_retrieval_alone_does_not_make_a_join(ex: ModuleType) -> None:
    # `wider` is a column about the cheap alternative, not about reachability by
    # a loop. A question only a wider first call reaches is still absent to a
    # loop that never widens.
    assert ex.classify(reach("q", narrow=False, second=False, wider=True)) == "absent"


def test_the_ceiling_is_the_join_share(ex: ModuleType) -> None:
    rows = [
        reach("a", True, True, True),
        reach("b", False, True, False),
        reach("c", False, False, False),
        reach("d", False, True, True),
    ]
    assert ex.ceiling(rows) == pytest.approx(0.5)


def test_a_saturated_corpus_leaves_a_loop_nothing_to_win(ex: ModuleType) -> None:
    rows = [reach(str(i), True, True, True) for i in range(6)]
    assert ex.ceiling(rows) == pytest.approx(0.0)


def test_an_empty_set_has_no_ceiling_rather_than_a_crash(ex: ModuleType) -> None:
    assert ex.ceiling([]) == pytest.approx(0.0)


def test_the_wider_column_counts_only_joins(ex: ModuleType) -> None:
    rows = [
        reach("a", True, True, True),  # single, wider true: not counted
        reach("b", False, True, True),  # join, wider true: counted
        reach("c", False, True, False),  # join, wider false
    ]
    assert ex.also_wider(rows) == 1


def test_the_ceiling_on_the_committed_question_set(ex: ModuleType) -> None:
    rows = load_reaches()
    assert len(rows) == 24
    assert ex.ceiling(rows) == pytest.approx(0.25)
    assert ex.also_wider(rows) == 4


# --- group two: the grader is a classifier ------------------------------------


def test_a_grader_that_always_says_yes_has_no_true_negatives(ex: ModuleType) -> None:
    cases = [case("a", True, ANSWERS), case("b", False, NOISE)]
    got = ex.confuse(always_relevant, cases)
    assert got.get(True, True) == 1
    assert got.get(False, True) == 1
    assert got.get(False, False) == 0


def test_the_audited_fallback_accepts_anything_longer_than_a_sentence(ex: ModuleType) -> None:
    cases = [case("a", False, NOISE), case("b", False, "no.")]
    got = ex.confuse(length_grader, cases)
    assert got.get(False, True) == 1
    assert got.get(False, False) == 1


def test_the_confusion_counts_every_case(ex: ModuleType) -> None:
    cases = [case(str(i), i % 2 == 0, ANSWERS) for i in range(7)]
    assert ex.confuse(always_relevant, cases).total == 7


def test_the_false_accept_rate_is_over_the_unanswerable_contexts(ex: ModuleType) -> None:
    assert ex.false_accept_rate(confusion(tt=5, ft=3, ff=1)) == pytest.approx(0.75)


def test_the_false_reject_rate_is_over_the_answerable_contexts(ex: ModuleType) -> None:
    assert ex.false_reject_rate(confusion(tt=3, tf=1, ff=4)) == pytest.approx(0.25)


def test_an_error_rate_with_no_denominator_is_zero_rather_than_a_crash(ex: ModuleType) -> None:
    assert ex.false_accept_rate(confusion(tt=4)) == pytest.approx(0.0)
    assert ex.false_reject_rate(confusion(ff=4)) == pytest.approx(0.0)


def test_the_two_error_rates_are_not_the_same_number(ex: ModuleType) -> None:
    both = confusion(tt=2, tf=2, ft=1, ff=3)
    assert ex.false_accept_rate(both) != ex.false_reject_rate(both)


def test_the_retry_rate_counts_every_rejection_whichever_way_it_was_wrong(
    ex: ModuleType,
) -> None:
    # The cost model does not care whether a rejection was correct; the loop
    # spends the same calls either way.
    assert ex.retry_rate(confusion(tt=1, tf=1, ft=1, ff=1)) == pytest.approx(0.5)


def test_a_grader_that_never_rejects_has_a_retry_rate_of_zero(ex: ModuleType) -> None:
    assert ex.retry_rate(confusion(tt=3, ft=2)) == pytest.approx(0.0)


def test_a_grader_that_always_rejects_runs_the_loop_to_its_cap(ex: ModuleType) -> None:
    assert ex.retry_rate(confusion(tf=3, ff=2)) == pytest.approx(1.0)


def test_an_empty_confusion_has_no_retry_rate_rather_than_a_crash(ex: ModuleType) -> None:
    assert ex.retry_rate(Confusion({})) == pytest.approx(0.0)


def test_the_two_errors_are_priced_separately(ex: ModuleType) -> None:
    got = confusion(tf=2, ft=3)
    assert ex.priced(got, retry=600, wrong=25_000) == 2 * 600 + 3 * 25_000


def test_pricing_ignores_the_cases_the_grader_got_right(ex: ModuleType) -> None:
    assert ex.priced(confusion(tt=9, ff=9), retry=600, wrong=25_000) == 0


def test_a_free_wrong_answer_makes_the_cheap_error_look_expensive(ex: ModuleType) -> None:
    # The default nobody should accept: if a wrong answer costs nothing, a
    # grader that never rejects is free and the arithmetic says to ship it.
    got = confusion(tf=1, ft=10)
    assert ex.priced(got, retry=600, wrong=0) == 600


def test_the_committed_grading_set_scores_the_audited_fallback_badly(ex: ModuleType) -> None:
    cases = load_cases()
    assert len(cases) == 54
    got = ex.confuse(length_grader, cases)
    assert ex.false_accept_rate(got) > 0.9
    assert ex.retry_rate(got) < 0.05


# --- group three: what the shape costs ----------------------------------------


def test_one_attempt_is_a_grade_and_an_answer(ex: ModuleType) -> None:
    assert ex.calls_for(1) == 2


def test_each_retry_adds_a_rewrite_and_a_grade(ex: ModuleType) -> None:
    assert ex.calls_for(2) == 4
    assert ex.calls_for(3) == 6


def test_a_cap_below_one_is_refused(ex: ModuleType) -> None:
    with pytest.raises(ValueError, match="at least one"):
        ex.calls_for(0)


def test_replacing_sends_each_attempt_and_the_answer(ex: ModuleType) -> None:
    # Two grades at k, one answer at k.
    assert ex.passage_sends(5, 2, "replace") == 15


def test_accumulating_sends_the_triangle_plus_the_answer(ex: ModuleType) -> None:
    # Grades carry 5 then 10; the answer carries 10.
    assert ex.passage_sends(5, 2, "accumulate") == 25


def test_the_two_policies_agree_on_a_single_attempt(ex: ModuleType) -> None:
    assert ex.passage_sends(5, 1, "replace") == ex.passage_sends(5, 1, "accumulate") == 10


def test_accumulating_grows_faster_than_replacing(ex: ModuleType) -> None:
    flat = [ex.passage_sends(5, c, "replace") for c in (1, 2, 3, 4)]
    grows = [ex.passage_sends(5, c, "accumulate") for c in (1, 2, 3, 4)]
    flat_steps = [b - a for a, b in pairwise(flat)]
    grow_steps = [b - a for a, b in pairwise(grows)]
    assert len(set(flat_steps)) == 1
    assert grow_steps == sorted(grow_steps) and len(set(grow_steps)) > 1


def test_an_unknown_policy_is_refused(ex: ModuleType) -> None:
    with pytest.raises(ValueError, match="policy"):
        ex.passage_sends(5, 2, "keep")


def test_both_policies_are_named_and_both_are_priced(ex: ModuleType) -> None:
    assert POLICIES == ("replace", "accumulate")
    assert {ex.passage_sends(5, 2, policy) for policy in POLICIES} == {15, 25}


def test_one_wide_call_is_one_call_and_its_context(ex: ModuleType) -> None:
    assert ex.wide_cost(COST) == pytest.approx(99 + 20 * 87)


def test_a_loop_that_never_retries_still_pays_two_calls(ex: ModuleType) -> None:
    # The grade is a call. This is why an equal-budget comparison can favour one
    # wide call at every rate.
    assert ex.loop_cost(COST, 0.0) == pytest.approx(2 * 99 + 10 * 87)


def test_the_loop_costs_more_as_it_retries_more(ex: ModuleType) -> None:
    rising = [ex.loop_cost(COST, p) for p in (0.0, 0.25, 0.5, 0.75, 1.0)]
    assert rising == sorted(rising)
    assert rising[0] < rising[-1]


def test_a_retry_rate_outside_a_share_is_refused(ex: ModuleType) -> None:
    with pytest.raises(ValueError, match="share"):
        ex.loop_cost(COST, 1.5)


def test_accumulating_costs_more_than_replacing_when_it_retries(ex: ModuleType) -> None:
    from dataclasses import replace as _replace

    dropping = _replace(COST, accumulate=False)
    assert ex.loop_cost(COST, 1.0) > ex.loop_cost(dropping, 1.0)
    assert ex.loop_cost(COST, 0.0) == pytest.approx(ex.loop_cost(dropping, 0.0))


def test_the_expected_cost_is_not_the_cost_of_the_expected_attempt_count(
    ex: ModuleType,
) -> None:
    # The accumulating branch is quadratic in attempts, so averaging the attempt
    # count first and pricing that is a different -- and lower -- number.
    from dataclasses import replace as _replace

    deep = _replace(COST, cap=4)
    naive = (
        ex.calls_for(2) * deep.overhead + ex.passage_sends(deep.k, 2, "accumulate") * deep.passage
    )
    assert ex.loop_cost(deep, 0.5) != pytest.approx(naive)


def test_the_crossing_is_where_the_two_arms_cost_the_same(ex: ModuleType) -> None:
    rate = ex.crossing(COST)
    assert rate is not None
    assert 0.0 < rate < 1.0
    assert ex.loop_cost(COST, rate) == pytest.approx(ex.wide_cost(COST), rel=1e-3)


def test_the_loop_is_cheaper_below_the_crossing_and_dearer_above_it(ex: ModuleType) -> None:
    rate = ex.crossing(COST)
    assert rate is not None
    assert ex.loop_cost(COST, max(0.0, rate - 0.2)) < ex.wide_cost(COST)
    assert ex.loop_cost(COST, min(1.0, rate + 0.2)) > ex.wide_cost(COST)


def test_no_crossing_is_none_rather_than_zero(ex: ModuleType) -> None:
    # An equal-budget comparison: the loop pays two calls minimum, so one wide
    # call is cheaper at every rate and there is nothing to cross. Reporting 0.0
    # would claim a crossing that is not there.
    from dataclasses import replace as _replace

    assert ex.crossing(_replace(COST, wide=10)) is None


# --- group four: what broke, and what may be compared -------------------------


def test_a_whole_chain_has_no_broken_links(ex: ModuleType) -> None:
    context = "SKU-0907 comes from Meridian Components. They replace within nine working days."
    assert ex.broken_links(context, ["SKU-0907", "nine working days"]) == ()


def test_the_far_end_alone_is_a_broken_chain(ex: ModuleType) -> None:
    # Right figure, nothing tying it to the question. This is what a replacing
    # policy produces on a two-hop question, and the answer reads as correct.
    assert ex.broken_links(ANSWERS, ["SKU-0907", "nine working days"]) == ("SKU-0907",)


def test_broken_links_keep_the_order_they_were_given_in(ex: ModuleType) -> None:
    assert ex.broken_links("", ["a-one", "b-two"]) == ("a-one", "b-two")


def test_a_chain_check_matches_on_token_boundaries(ex: ModuleType) -> None:
    # A plain `in` finds `2` inside `SKU-0902`. Four claims in Part 10 were
    # reported unsupported against their own source sentence for this.
    assert ex.broken_links("The reference is SKU-09072 exactly.", ["SKU-0907"]) == ("SKU-0907",)


def test_two_arms_that_read_the_same_passages_are_comparable(ex: ModuleType) -> None:
    left = arm("single-shot k=10", k=10, retrievals=1)
    right = arm("loop", k=5, retrievals=2, bound="2 retrievals")
    assert ex.comparable(left, right) == "comparable"


def test_a_different_passage_budget_is_refused(ex: ModuleType) -> None:
    left = arm("single-shot k=5", k=5, retrievals=1)
    right = arm("loop", k=5, retrievals=2, bound="2 retrievals")
    assert "budget" in ex.comparable(left, right)


def test_more_of_the_same_bound_is_the_treatment_and_is_not_refused(ex: ModuleType) -> None:
    # One retrieval against two is what the comparison is about. Refusing on it
    # would fire the refusal on the only question the exercise exists to answer.
    left = arm("single-shot k=10", k=10, retrievals=1, bound="1 retrieval")
    right = arm("loop", k=5, retrievals=2, bound="2 retrievals")
    assert ex.comparable(left, right) == "comparable"


def test_a_bound_in_a_different_unit_is_refused(ex: ModuleType) -> None:
    left = arm("single-shot k=10", k=10, retrievals=1, bound="1 retrieval")
    right = arm("agent", k=5, retrievals=2, bound="2 steps")
    assert "bound" in ex.comparable(left, right)


def test_a_tool_loop_is_refused_against_an_arm_with_no_tools(ex: ModuleType) -> None:
    left = arm("single-shot k=10", k=10, retrievals=1)
    right = arm("agent", k=10, retrievals=1, tools=True)
    assert "tool" in ex.comparable(left, right)


def test_every_refusal_is_reported_not_just_the_first(ex: ModuleType) -> None:
    left = arm("single-shot k=5", k=5, retrievals=1)
    right = arm("agent", k=5, retrievals=3, bound="3 steps", tools=True)
    verdict = ex.comparable(left, right)
    assert "budget" in verdict and "bound" in verdict and "tool" in verdict


def test_the_shipped_rewrite_template_is_blind_to_five_of_six(ex: ModuleType) -> None:
    missing = ex.blind_to("jamwithai")
    assert len(missing) == 5
    assert "question" not in missing
    assert set(missing) == set(EVIDENCE) - {"question"}


def test_blindness_is_reported_in_evidence_order(ex: ModuleType) -> None:
    assert ex.blind_to("jamwithai") == tuple(f for f in EVIDENCE if f != "question")


def test_a_template_with_every_slot_is_blind_to_nothing(ex: ModuleType) -> None:
    assert ex.blind_to("informed") == ()


def test_a_template_with_no_slots_is_blind_to_everything(ex: ModuleType) -> None:
    assert ex.blind_to("fixed") == EVIDENCE


def test_one_extra_slot_is_what_separates_repeating_from_not(ex: ModuleType) -> None:
    # `attempt-aware` is the shipped template plus one field the loop already
    # has. That is the whole difference between a rewriter that must return the
    # same query every time and one that need not.
    assert "attempt" not in ex.blind_to("attempt-aware")
    assert "attempt" in ex.blind_to("jamwithai")


def test_an_unknown_template_raises(ex: ModuleType) -> None:
    with pytest.raises(KeyError):
        ex.blind_to("no-such-template")


def test_every_committed_template_is_measurable(ex: ModuleType) -> None:
    for name in TEMPLATES:
        missing = ex.blind_to(name)
        assert set(missing) <= set(EVIDENCE)


# --- the committed fixtures, end to end ---------------------------------------


def test_the_committed_question_set_has_all_four_classes(ex: ModuleType) -> None:
    kinds = {row["kind"] for row in load_questions()}
    assert kinds == {"single", "join", "absent", "none"}
    # `none` turns are excluded from the reachability rows on purpose: a greeting
    # has nothing to reach, and averaging it into a retrieval table dilutes every
    # other column. The three a loop can be scored on must all be present.
    assert {ex.classify(row) for row in load_reaches()} == {"single", "join", "absent"}


def test_every_join_in_the_committed_set_carries_a_two_link_chain(ex: ModuleType) -> None:
    joins = [row for row in load_questions() if row["kind"] == "join"]
    assert joins
    for row in joins:
        assert len(row["links"]) == 2
        # Both ends of the chain, and an empty context loses both of them.
        assert ex.broken_links("", row["links"]) == tuple(row["links"])


def test_the_committed_set_classifies_back_to_what_it_records(ex: ModuleType) -> None:
    recorded = {row["qid"]: row["kind"] for row in load_questions() if row["kind"] != "none"}
    for row in load_reaches():
        assert ex.classify(row) == recorded[row.qid]


def test_the_wider_count_never_exceeds_the_headroom(ex: ModuleType) -> None:
    rows = load_reaches()
    joins = sum(1 for row in rows if ex.classify(row) == "join")
    assert 0 <= ex.also_wider(rows) <= joins


def test_a_grader_that_reads_the_question_is_not_a_constant(ex: ModuleType) -> None:
    def lexical(question: str, context: str) -> bool:
        wanted = {w.strip("?.,").lower() for w in question.split() if len(w) > 4}
        found = {w.strip("?.,").lower() for w in context.split()}
        return len(wanted & found) >= 2

    cases = [
        case("a", True, ANSWERS, question="Which supplier replace a failed unit?"),
        case("b", False, NOISE, question="Which supplier replace a failed unit?"),
    ]
    got = ex.confuse(lexical, cases)
    assert got.get(True, True) == 1
    assert got.get(False, False) == 1


def test_pricing_both_errors_the_same_makes_it_a_plain_error_count(ex: ModuleType) -> None:
    got = confusion(tt=4, tf=2, ft=3, ff=1)
    assert ex.priced(got, retry=1, wrong=1) == 5


def test_each_extra_attempt_is_exactly_two_more_calls(ex: ModuleType) -> None:
    steps = [ex.calls_for(c) for c in (1, 2, 3, 4, 5)]
    assert [b - a for a, b in pairwise(steps)] == [2, 2, 2, 2]


def test_a_retrieval_that_returns_nothing_sends_nothing(ex: ModuleType) -> None:
    assert ex.passage_sends(0, 3, "accumulate") == 0
    assert ex.passage_sends(0, 3, "replace") == 0


def test_a_cap_of_one_has_no_retry_term_at_all(ex: ModuleType) -> None:
    from dataclasses import replace as _replace

    once = _replace(COST, cap=1)
    # With one attempt permitted, the retry rate cannot change anything: there
    # is nowhere for a rejection to go.
    assert ex.loop_cost(once, 0.0) == pytest.approx(ex.loop_cost(once, 1.0))


def test_a_wide_call_that_reads_what_one_attempt_reads_is_the_cheaper_arm(
    ex: ModuleType,
) -> None:
    from dataclasses import replace as _replace

    # Same passages, one call against two. The grade call is the whole
    # difference, and it is why an equal-budget table does not flatter a loop.
    matched = _replace(COST, wide=COST.k, cap=1)
    assert ex.wide_cost(matched) < ex.loop_cost(matched, 0.0)


def test_the_cheapest_arm_is_the_one_that_breaks_the_chain(ex: ModuleType) -> None:
    from dataclasses import replace as _replace

    # A replacing loop never holds more than k passages, so against a wide call
    # it is cheaper at *every* retry rate and there is no crossing at all. It is
    # also the policy that answers a two-hop question with the far end and none
    # of the chain. Read the two facts together or the cost table recommends it.
    keeping = ex.crossing(COST)
    assert keeping is not None
    assert ex.crossing(_replace(COST, accumulate=False)) is None
    dropping = _replace(COST, accumulate=False)
    assert ex.loop_cost(dropping, 1.0) < ex.wide_cost(dropping)


def test_an_empty_chain_cannot_be_broken(ex: ModuleType) -> None:
    # Nothing to ground means nothing to lose. Reporting a broken chain here
    # would make every single-hop question look ungrounded.
    assert ex.broken_links("", []) == ()


def test_comparability_does_not_depend_on_which_arm_is_named_first(ex: ModuleType) -> None:
    left = arm("single-shot k=5", k=5, retrievals=1)
    right = arm("loop", k=5, retrievals=3, bound="3 retrievals")
    assert (ex.comparable(left, right) == "comparable") == (
        ex.comparable(right, left) == "comparable"
    )


def test_an_arm_compared_with_itself_is_comparable(ex: ModuleType) -> None:
    only = arm("loop", k=5, retrievals=2, bound="2 retrievals")
    assert ex.comparable(only, only) == "comparable"


def test_the_attempt_aware_template_is_blind_to_four(ex: ModuleType) -> None:
    assert ex.blind_to("attempt-aware") == ("failed_query", "grade_why", "passages", "tried")


def test_the_committed_grading_set_declares_both_layers(ex: ModuleType) -> None:
    layers = {row.layer for row in load_cases()}
    assert layers == {"derived", "authored"}
    for layer in layers:
        rows = [row for row in load_cases() if row.layer == layer]
        golds = {row.gold for row in rows}
        assert golds == {True, False}, f"the {layer} layer is all one class"
        # And every layer must move a grader, or the split buys nothing: a
        # constant scores the same on both and the two numbers say one thing.
        assert 0.0 < ex.false_accept_rate(ex.confuse(length_grader, rows)) <= 1.0


def test_no_committed_context_holds_an_absent_questions_fact(ex: ModuleType) -> None:
    absent = {row["question"]: row["fact"] for row in load_questions() if row["kind"] == "absent"}
    assert absent
    for row in load_cases():
        fact = absent.get(row.question)
        if fact is None:
            continue
        assert ex.broken_links(row.context, [fact]) == (fact,)
