"""The judge, the two error rates it ships, and the probe that catches a bias."""

from __future__ import annotations

import json

import pytest

from fsllm.errors import ConfigError
from fsllm.judge import (
    DIMENSIONS,
    RUBRIC,
    AnswerCase,
    AuthoredJudge,
    Judge,
    LengthBiasedJudge,
    SubstringJudge,
    Verdict,
    length_bias,
    load_answers,
    load_verdicts,
    rubric_text,
    score_judge,
)

REFERENCE = "A trade return carries a restocking fee of 12.50 pounds per unit."
CONTEXT = (
    "[1] returns-clauses\nA bulk order of more than ten identical units is a trade return. "
    "A trade return carries a restocking fee of 12.50 pounds per unit."
)


def case(
    aid: str = "a01",
    answer: str = "A trade return carries a restocking fee of 12.50 pounds per unit.",
    *,
    correct: int = 2,
    grounded: int = 2,
    category: str = "right",
    twin_of: str = "",
) -> AnswerCase:
    return AnswerCase(
        aid=aid,
        qid="q01",
        question="What is the restocking fee on a bulk order?",
        answer=answer,
        reference=REFERENCE,
        context=CONTEXT,
        category=category,
        correct=correct,
        grounded=grounded,
        twin_of=twin_of,
    )


class ConstantJudge:
    """Always says the same thing. The baseline every judge has to beat."""

    def __init__(self, correct: int = 2, grounded: int = 2) -> None:
        self.correct = correct
        self.grounded = grounded
        self.name = "constant"

    def judge(self, case: AnswerCase) -> Verdict:
        return Verdict(correct=self.correct, grounded=self.grounded, why="always")


class TestRubric:
    def test_every_dimension_has_an_anchor_for_every_grade(self) -> None:
        for dimension, labels in DIMENSIONS.items():
            assert set(RUBRIC[dimension]) == set(labels)

    def test_the_rubric_is_renderable_for_the_prompt_and_the_report(self) -> None:
        rendered = rubric_text()
        assert "correct" in rendered
        assert "grounded" in rendered
        assert "invents a figure" in rendered

    def test_a_verdict_knows_its_dimensions(self) -> None:
        verdict = Verdict(correct=2, grounded=0)
        assert verdict.on("correct") == 2
        assert verdict.on("grounded") == 0
        with pytest.raises(KeyError, match="fluency"):
            verdict.on("fluency")

    def test_a_case_knows_its_labels(self) -> None:
        assert case().label("grounded") == 2
        with pytest.raises(KeyError, match="fluency"):
            case().label("fluency")


class TestSubstringJudge:
    def test_it_grades_a_verbatim_answer_right(self) -> None:
        assert SubstringJudge().judge(case()).correct == 2

    def test_it_grades_an_unrelated_answer_wrong(self) -> None:
        answer = "Deliveries to the Channel Islands attract a surcharge."
        assert SubstringJudge().judge(case(answer=answer)).correct == 0

    def test_it_passes_a_fluent_wrong_answer(self) -> None:
        """The failure that matters, and the reason a lexical judge is not enough."""
        wrong = "A trade return carries a restocking fee of 45.00 pounds per unit."
        verdict = SubstringJudge().judge(case(answer=wrong))
        assert verdict.correct == 2

    def test_it_sees_an_answer_the_context_does_not_support(self) -> None:
        invented = "Trade returns are refused entirely after ninety calendar days."
        assert SubstringJudge().judge(case(answer=invented)).grounded < 2

    def test_it_is_deterministic(self) -> None:
        judge = SubstringJudge()
        assert judge.judge(case()) == judge.judge(case())

    def test_it_satisfies_the_protocol(self) -> None:
        assert isinstance(SubstringJudge(), Judge)


class TestScoringAJudge:
    def _skewed(self) -> list[AnswerCase]:
        """Eight good answers and two bad ones, which is a normal eval set."""
        good = [case(aid=f"g{i}", correct=2) for i in range(8)]
        bad = [
            case(aid="b1", answer="No idea.", correct=0, category="refusal"),
            case(aid="b2", answer="Nothing here.", correct=0, category="refusal"),
        ]
        return good + bad

    def test_a_constant_judge_scores_the_majority_and_a_kappa_of_zero(self) -> None:
        """Why accuracy is the wrong headline for a skewed set."""
        report = score_judge(ConstantJudge(), self._skewed())
        assert report.accuracy == 0.8
        assert report.majority == 0.8
        assert report.lift == 0.0
        assert report.kappa == 0.0

    def test_a_perfect_judge_scores_one(self) -> None:
        class Oracle:
            name = "oracle"

            def judge(self, case: AnswerCase) -> Verdict:
                return Verdict(correct=case.correct, grounded=case.grounded)

        report = score_judge(Oracle(), self._skewed())
        assert report.accuracy == 1.0
        assert report.kappa == 1.0
        assert report.lenient == report.harsh == 0

    def test_both_error_rates_are_reported_separately(self) -> None:
        report = score_judge(ConstantJudge(correct=2), self._skewed())
        assert report.lenient == 2
        assert report.harsh == 0
        assert "lenient 2" in report.summarise()

    def test_the_harsh_direction_is_counted_too(self) -> None:
        report = score_judge(ConstantJudge(correct=0), self._skewed())
        assert report.harsh == 8
        assert report.lenient == 0

    def test_misses_are_broken_down_by_category(self) -> None:
        report = score_judge(ConstantJudge(), self._skewed())
        assert report.by_category == (("refusal", 2),)

    def test_the_grounding_dimension_is_scored_separately(self) -> None:
        cases = [case(aid="a1", correct=2, grounded=0)]
        assert score_judge(ConstantJudge(), cases, dimension="grounded").accuracy == 0.0
        assert score_judge(ConstantJudge(), cases, dimension="correct").accuracy == 1.0

    def test_an_unknown_dimension_is_refused(self) -> None:
        with pytest.raises(ValueError, match="no dimension named"):
            score_judge(ConstantJudge(), [case()], dimension="vibes")

    def test_an_empty_set_is_refused(self) -> None:
        with pytest.raises(ValueError, match="no labelled cases"):
            score_judge(ConstantJudge(), [])


class TestLengthProbe:
    def _pairs(self) -> list[AnswerCase]:
        terse = case(aid="t1", answer="The restocking fee is 12.50 pounds per unit.")
        padded = case(
            aid="p1",
            answer=(
                "A bulk order of more than ten identical units is a trade return. "
                "A trade return carries a restocking fee of 12.50 pounds per unit. "
                "The fee is waived where the units were sent in error, and the thirty "
                "day window runs from the delivery scan rather than the order date, "
                "which is the usual point of confusion for trade customers here."
            ),
            twin_of="t1",
        )
        return [terse, padded]

    def test_an_unbiased_judge_shows_no_preference(self) -> None:
        probe = length_bias(ConstantJudge(), self._pairs())
        assert probe.delta == 0.0
        assert probe.pairs == 1

    def test_the_positive_control_fires(self) -> None:
        """A probe that has never detected anything is an assertion, not evidence."""
        biased = LengthBiasedJudge(base=ConstantJudge(), threshold=30)
        probe = length_bias(biased, self._pairs())
        assert probe.delta == 1.0
        assert probe.promoted == 1
        assert "length bias +1.000" in probe.summarise()

    def test_the_control_demotes_rather_than_promotes(self) -> None:
        """Promoting saturates at the top grade, so the control would read 0.000."""
        biased = LengthBiasedJudge(base=ConstantJudge(correct=2), threshold=30)
        terse, padded = self._pairs()
        assert biased.judge(terse).correct == 1
        assert biased.judge(padded).correct == 2

    def test_the_control_leaves_grounding_alone(self) -> None:
        biased = LengthBiasedJudge(base=ConstantJudge(), threshold=30)
        assert length_bias(biased, self._pairs(), dimension="grounded").delta == 0.0

    def test_a_set_with_no_twins_is_refused(self) -> None:
        with pytest.raises(ValueError, match="no matched pairs"):
            length_bias(ConstantJudge(), [case()])

    def test_an_orphaned_twin_is_refused(self) -> None:
        with pytest.raises(ValueError, match="not in this set"):
            length_bias(ConstantJudge(), [case(aid="p1", twin_of="missing")])


class TestAuthoredJudge:
    def test_it_replays_what_was_written(self) -> None:
        judge = AuthoredJudge(verdicts={"a01": Verdict(correct=1, grounded=2, why="hedged")})
        assert judge.judge(case()).correct == 1

    def test_an_unrecorded_case_raises_rather_than_guessing(self) -> None:
        judge = AuthoredJudge(verdicts={})
        with pytest.raises(ConfigError, match="no authored verdict"):
            judge.judge(case())

    def test_a_verdict_file_without_a_source_is_refused(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        path = tmp_path / "verdicts.json"
        path.write_text(json.dumps({"verdicts": []}), encoding="utf-8")
        with pytest.raises(ConfigError, match="does not declare a `source`"):
            load_verdicts(path)

    def test_a_declared_verdict_file_loads(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        path = tmp_path / "verdicts.json"
        path.write_text(
            json.dumps(
                {
                    "source": "authored",
                    "verdicts": [{"aid": "a01", "correct": 2, "grounded": 1, "why": "ok"}],
                }
            ),
            encoding="utf-8",
        )
        judge = load_verdicts(path, name="reading B")
        assert judge.source == "authored"
        assert judge.name == "reading B"
        assert judge.judge(case()).grounded == 1


class TestAnswerSet:
    def test_a_file_without_a_source_is_refused(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        path = tmp_path / "answers.json"
        path.write_text(json.dumps({"answers": []}), encoding="utf-8")
        with pytest.raises(ConfigError, match="does not declare a `source`"):
            load_answers(path)

    def test_a_declared_file_loads(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        path = tmp_path / "answers.json"
        path.write_text(
            json.dumps(
                {
                    "source": "authored",
                    "answers": [
                        {
                            "aid": "a01",
                            "qid": "q01",
                            "question": "?",
                            "answer": "x",
                            "reference": "y",
                            "context": "z",
                            "category": "right",
                            "correct": 2,
                            "grounded": 2,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        cases = load_answers(path)
        assert len(cases) == 1
        assert cases[0].twin_of == ""
