"""The four decisions, the graders that make them, and the break-even that prices them."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fsllm.decide import (
    EVIDENCE,
    POINTS,
    TEMPLATES,
    AlwaysRelevant,
    AuthoredGrader,
    Decision,
    FactGrader,
    Grade,
    GradeCase,
    GradeCost,
    LengthGrader,
    NeverRelevant,
    OverlapGrader,
    Reach,
    RewritePrompt,
    blind,
    break_even,
    expected_attempts,
    headroom,
    informed,
    load_grades,
    repeats,
    score_grader,
    slots_of,
)
from fsllm.errors import ConfigError

CTX = "Meridian Components replace a failed unit within nine working days of the claim."
BARE = "Delivery to the UK mainland is free on orders over fifty pounds."


def case(qid: str, question: str, context: str, gold: bool, layer: str = "derived") -> GradeCase:
    return GradeCase(qid=qid, question=question, context=context, gold=gold, layer=layer)


# --- the decision points -------------------------------------------------------


def test_the_four_points_are_named_in_the_order_a_loop_reaches_them() -> None:
    assert POINTS == ("scope", "retrieve", "enough", "again")


def test_a_decision_carries_the_step_it_was_made_at() -> None:
    # Part 15's `lead` column: a decision made at step four has already paid for
    # steps one to three, and no confusion matrix says so.
    decision = Decision("again", True, 3, "retrying")
    assert decision.step == 3


# --- the graders ---------------------------------------------------------------


def test_single_shot_is_the_loop_with_a_grader_that_always_says_yes() -> None:
    assert AlwaysRelevant().grade("anything", "").relevant is True


def test_the_positive_control_always_rejects() -> None:
    assert NeverRelevant().grade("anything", CTX).relevant is False


def test_the_audited_fallback_grader_is_always_relevant_above_its_floor() -> None:
    # `is_relevant = len(context.strip()) > 50` -- reproduced from the `except`
    # branch. Fifty characters is nine words, so any retrieval that returned
    # anything at all is graded relevant and the loop is single-shot RAG again.
    grader = LengthGrader()
    assert grader.grade("who supplies it?", BARE).relevant is True
    assert grader.grade("who supplies it?", "no.").relevant is False


def test_the_fallback_grader_cannot_tell_a_wrong_document_from_a_right_one() -> None:
    grader = LengthGrader()
    right = grader.grade("What is the lead time?", CTX)
    wrong = grader.grade("What is the lead time?", BARE)
    assert right.relevant == wrong.relevant is True


def test_the_overlap_grader_reads_the_question() -> None:
    grader = OverlapGrader(threshold=0.5)
    assert grader.grade("Which supplier replaces a failed unit?", CTX).relevant is True
    assert grader.grade("Which supplier replaces a failed unit?", BARE).relevant is False


def test_the_overlap_grader_abstains_upward_on_a_question_with_no_content_words() -> None:
    # A metric has a domain of validity: "is it?" has nothing to look for, and
    # scoring it 0.0 would send a greeting round the loop.
    assert OverlapGrader().grade("is it?", "").relevant is True


def test_the_oracle_grades_on_the_fact_and_on_token_boundaries() -> None:
    grader = FactGrader({"q": "14.00"})
    assert grader.grade("q", "The surcharge is 14.00 for the islands.").relevant is True
    # A plain substring check finds 14.00 inside 114.005; fact_in does not.
    assert grader.grade("q", "The reference is 114.005 exactly.").relevant is False


def test_the_oracle_refuses_a_question_it_has_no_answer_for() -> None:
    with pytest.raises(ConfigError, match="no gold fact"):
        FactGrader({}).grade("unknown", CTX)


def test_an_authored_grader_refuses_a_context_it_was_not_written_for() -> None:
    grader = AuthoredGrader({})
    with pytest.raises(ConfigError, match="no authored grade"):
        grader.grade("q", CTX)


# --- the grader as a classifier ------------------------------------------------


def test_a_constant_grader_scores_the_majority_and_a_kappa_of_zero() -> None:
    cases = [
        case("a", "q", CTX, True),
        case("b", "q", CTX, True),
        case("c", "q", BARE, True),
        case("d", "q", BARE, False),
    ]
    report = score_grader(AlwaysRelevant(), cases)
    assert report.accuracy == pytest.approx(0.75)
    assert report.majority == pytest.approx(0.75)
    assert report.lift == pytest.approx(0.0)
    assert report.agreement.kappa == pytest.approx(0.0)


def test_both_error_rates_are_reported_and_are_not_the_same_number() -> None:
    cases = [
        case("a", "Which supplier replaces a failed unit?", CTX, True),
        case("b", "Which supplier replaces a failed unit?", BARE, False),
        case("c", "Which supplier replaces a failed unit?", BARE, True),
    ]
    report = score_grader(OverlapGrader(), cases)
    assert report.false_accepts + report.false_rejects >= 1
    assert 0.0 <= report.false_accept_rate <= 1.0
    assert 0.0 <= report.false_reject_rate <= 1.0


def test_the_retry_rate_is_what_the_cost_model_needs() -> None:
    cases = [case(str(i), "q", CTX, True) for i in range(4)]
    assert score_grader(AlwaysRelevant(), cases).retry_rate == pytest.approx(0.0)
    assert score_grader(NeverRelevant(), cases).retry_rate == pytest.approx(1.0)


def test_the_two_errors_are_priced_separately_because_they_cost_different_things() -> None:
    cases = [
        case("a", "q", BARE, True),  # can answer, overlap says no  -> false reject
        case("b", "q", CTX, False),  # cannot answer, overlap says yes -> false accept
    ]
    report = score_grader(LengthGrader(), cases)
    cheap = report.priced(GradeCost(retry=600))
    dear = report.priced(GradeCost(retry=600, wrong=50_000))
    assert dear > cheap


def test_layers_are_reported_rather_than_blended() -> None:
    cases = [
        case("a", "q", CTX, True, layer="derived"),
        case("b", "q", BARE, True, layer="authored"),
    ]
    report = score_grader(LengthGrader(), cases)
    assert set(report.layers) == {"derived", "authored"}


def test_a_grader_cannot_be_scored_on_no_cases() -> None:
    with pytest.raises(ValueError, match="no cases"):
        score_grader(AlwaysRelevant(), [])


def test_a_grade_set_must_declare_its_source(tmp_path: Path) -> None:
    path = tmp_path / "grades.json"
    path.write_text(json.dumps({"cases": []}), encoding="utf-8")
    with pytest.raises(ConfigError, match="does not declare"):
        load_grades(path)


def test_a_grade_set_refuses_an_undeclared_layer(tmp_path: Path) -> None:
    path = tmp_path / "grades.json"
    path.write_text(
        json.dumps(
            {
                "source": "derived",
                "cases": [
                    {"qid": "a", "question": "q", "context": "c", "gold": True, "layer": "authored"}
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match=r"undeclared|does not declare"):
        load_grades(path)


def test_a_grade_set_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "grades.json"
    path.write_text(
        json.dumps(
            {
                "source": "derived+authored",
                "cases": [
                    {"qid": "a", "question": "q", "context": CTX, "gold": True},
                    {
                        "qid": "b",
                        "question": "q",
                        "context": BARE,
                        "gold": False,
                        "layer": "authored",
                        "note": "right topic, no figure",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    cases = load_grades(path)
    assert [c.layer for c in cases] == ["derived", "authored"]
    assert cases[1].note


# --- headroom ------------------------------------------------------------------


def test_headroom_is_zero_when_the_first_retrieval_already_answers() -> None:
    rows = [Reach(qid=str(i), already=True, reachable=True, wider=True) for i in range(5)]
    room = headroom(rows)
    assert room.ceiling == pytest.approx(0.0)
    assert room.already == 5


def test_headroom_counts_only_what_a_second_retrieval_could_add() -> None:
    rows = [
        Reach("a", already=True, reachable=True, wider=True),
        Reach("b", already=False, reachable=True, wider=False),
        Reach("c", already=False, reachable=False, wider=False),
    ]
    room = headroom(rows)
    assert (room.already, room.reachable, room.unreachable) == (1, 1, 1)
    assert room.ceiling == pytest.approx(1 / 3)


def test_headroom_reports_how_much_of_it_a_wider_retrieval_also_reaches() -> None:
    # The column that turns "the loop helps" into "the loop helps, and so does a
    # bigger k, for one call instead of three".
    rows = [
        Reach("a", already=False, reachable=True, wider=True),
        Reach("b", already=False, reachable=True, wider=False),
    ]
    assert headroom(rows).wider_covers == 1


# --- the break-even ------------------------------------------------------------


def test_the_loop_is_cheaper_when_it_is_rarely_needed() -> None:
    model = break_even(prefix=250, question=20, passage=95, narrow=5, wide=20)
    assert model.loop_cost(0.0) < model.wide_cost()
    assert model.loop_cost(1.0) > model.wide_cost()
    rate = model.rate
    assert rate is not None
    assert 0.0 < rate < 1.0


def test_the_crossing_is_where_the_two_costs_meet() -> None:
    model = break_even(prefix=250, question=20, passage=95, narrow=5, wide=20)
    rate = model.rate
    assert rate is not None
    assert model.loop_cost(rate) == pytest.approx(model.wide_cost(), rel=1e-3)


def test_no_crossing_is_reported_as_none_rather_than_zero() -> None:
    # An equal-budget comparison: the loop pays two calls minimum, so one wide
    # call is cheaper at every rate and there is nothing to cross.
    model = break_even(prefix=250, question=20, passage=95, narrow=5, wide=10)
    assert model.rate is None


def test_accumulating_costs_more_than_replacing_at_the_same_retry_rate() -> None:
    shared = dict(prefix=250, question=20, passage=95, narrow=5, wide=20)
    keeping = break_even(**shared, accumulate=True)
    dropping = break_even(**shared, accumulate=False)
    assert keeping.loop_cost(1.0) > dropping.loop_cost(1.0)
    assert keeping.loop_cost(0.0) == pytest.approx(dropping.loop_cost(0.0))


def test_a_wide_arm_that_reads_less_than_the_narrow_one_is_refused() -> None:
    with pytest.raises(ValueError, match="fewer than the narrow"):
        break_even(prefix=1, question=1, passage=1, narrow=5, wide=2)


def test_a_retry_rate_outside_zero_to_one_is_refused() -> None:
    model = break_even(prefix=1, question=1, passage=1, narrow=1, wide=2)
    with pytest.raises(ValueError, match="share"):
        model.loop_cost(1.5)


def test_the_cap_is_not_the_cost() -> None:
    # Part 15's `horizon` rule: the edge of a simulation is not a bound that fired.
    assert expected_attempts(0.5, 3) == pytest.approx(1.75)
    assert expected_attempts(1.0, 3) == pytest.approx(3.0)
    assert expected_attempts(0.0, 3) == pytest.approx(1.0)


def test_an_attempt_cap_below_one_is_refused() -> None:
    with pytest.raises(ValueError, match="at least one"):
        expected_attempts(0.5, 0)


# --- what a rewrite is allowed to know -----------------------------------------


def test_the_shipped_template_has_a_slot_for_one_of_six_things() -> None:
    shipped = TEMPLATES[0]
    assert shipped.name == "jamwithai"
    assert slots_of(shipped) == ("question",)
    assert len(blind(shipped)) == len(EVIDENCE) - 1 == 5


def test_a_template_blind_to_everything_that_changes_must_repeat_itself() -> None:
    # This is the mechanism, not an observation: a rewrite that is a function of
    # the original question alone is the same rewrite on every attempt, so the
    # loop ends by exhausting its cap rather than by converging.
    assert repeats(TEMPLATES[0]) is True
    assert repeats(TEMPLATES[1]) is False


def test_the_informed_template_carries_every_field_the_loop_already_computes() -> None:
    assert set(slots_of(TEMPLATES[1])) == set(EVIDENCE)
    assert blind(TEMPLATES[1]) == ()


def test_rendering_refuses_evidence_the_template_cannot_carry() -> None:
    # Computing a field a prompt cannot carry is how a loop comes to look as
    # though it acts on a grade it silently discards.
    with pytest.raises(ConfigError, match="no slot for"):
        informed(TEMPLATES[0], {"question": "q", "grade_why": "too vague"})


def test_rendering_refuses_a_slot_with_no_value() -> None:
    with pytest.raises(ConfigError, match="needs"):
        informed(TEMPLATES[1], {"question": "q"})


def test_rendering_a_complete_template_produces_the_prompt() -> None:
    text = informed(
        TEMPLATES[1],
        {
            "question": "q",
            "failed_query": "q",
            "grade_why": "no figure",
            "passages": "...",
            "attempt": 2,
            "tried": "q",
        },
    )
    assert "no figure" in text and "Attempt 2" in text


def test_a_template_with_no_placeholders_is_blind_to_everything() -> None:
    assert slots_of(RewritePrompt("fixed", "Try again.")) == ()
    assert repeats(RewritePrompt("fixed", "Try again.")) is True


def test_a_grade_carries_its_reason() -> None:
    assert Grade(False, "no figure in any passage").why
