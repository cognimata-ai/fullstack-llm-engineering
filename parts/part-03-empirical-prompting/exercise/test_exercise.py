"""Grader for Exercise 03.

No model, no network, no randomness that is not seeded. Every assertion is
arithmetic over a recorded eval log, which is why this runs in seconds and gives
the same verdict on every machine -- the same property the exercise is teaching
you to want from an eval.

Several tests are named after the specific mistake they catch. Those are the
ones worth reading when you are stuck.
"""

from __future__ import annotations

import pytest
from fixtures import (
    BASELINE,
    CANDIDATE,
    DROPPED_CASE_LOG,
    DUPLICATE_LOG,
    IDENTICAL_LOG,
    RAGGED_LOG,
    REVIEWER_1,
    REVIEWER_2,
    ROUTER_LOG,
    ROUTER_PATTERNS,
    expand,
)


def one_pass(log, repeat=1):
    """The view almost every published eval reports: a single run, no repeats."""
    return [o for o in log if o.repeat == repeat]


def raw_agreement(a, b):
    return sum(1 for x, y in zip(a, b, strict=True) if x == y) / len(a)


# --- success_rates ----------------------------------------------------------


class TestSuccessRates:
    def test_scores_every_case(self, pf) -> None:
        rates = pf.success_rates(ROUTER_LOG, variant=BASELINE)
        assert len(rates) == 30

    def test_reports_the_repeat_count(self, pf) -> None:
        rates = pf.success_rates(ROUTER_LOG, variant=BASELINE)
        assert all(repeats == 5 for _, repeats in rates.values())

    def test_a_perfect_case_rates_one(self, pf) -> None:
        assert pf.success_rates(ROUTER_LOG, variant=BASELINE)["TC001"] == (1.0, 5)

    def test_a_hopeless_case_rates_zero(self, pf) -> None:
        assert pf.success_rates(ROUTER_LOG, variant=BASELINE)["TC008"] == (0.0, 5)

    def test_a_flaky_case_rates_in_between(self, pf) -> None:
        """TC013 is 11111 for the baseline and 10100 for the candidate."""
        assert pf.success_rates(ROUTER_LOG, variant=CANDIDATE)["TC013"][0] == pytest.approx(0.4)

    def test_ignores_the_other_variant(self, pf) -> None:
        assert pf.success_rates(ROUTER_LOG, variant=BASELINE)["TC013"][0] == pytest.approx(1.0)

    def test_rejects_a_duplicated_repeat(self, pf) -> None:
        """Two logs concatenated. Left alone, that case counts twice."""
        with pytest.raises(pf.UnpairedEval):
            pf.success_rates(DUPLICATE_LOG, variant=BASELINE)


# --- paired_cases -----------------------------------------------------------


class TestPairing:
    def test_pairs_every_case(self, pf) -> None:
        pairs = pf.paired_cases(ROUTER_LOG, baseline=BASELINE, candidate=CANDIDATE)
        assert len(pairs) == 30

    def test_is_sorted_by_case_id(self, pf) -> None:
        pairs = pf.paired_cases(ROUTER_LOG, baseline=BASELINE, candidate=CANDIDATE)
        assert [p.case_id for p in pairs] == sorted(p.case_id for p in pairs)

    def test_delta_is_candidate_minus_baseline(self, pf) -> None:
        pairs = {
            p.case_id: p
            for p in pf.paired_cases(ROUTER_LOG, baseline=BASELINE, candidate=CANDIDATE)
        }
        assert pairs["TC008"].delta == pytest.approx(1.0)  # 0.0 -> 1.0, a genuine fix
        assert pairs["TC013"].delta == pytest.approx(-0.6)  # 1.0 -> 0.4, a regression

    def test_rejects_a_case_dropped_from_one_run(self, pf) -> None:
        """The expensive one.

        Two calls errored out of the candidate run, on cases the candidate
        handles badly. Compared anyway, its mean rate reads 90.0% instead of
        86.7% -- three points of improvement conjured by two missing rows.
        """
        with pytest.raises(pf.UnpairedEval):
            pf.paired_cases(DROPPED_CASE_LOG, baseline=BASELINE, candidate=CANDIDATE)

    def test_rejects_unequal_repeat_counts(self, pf) -> None:
        """A case measured three times is a noisier estimate than one measured five."""
        with pytest.raises(pf.UnpairedEval):
            pf.paired_cases(RAGGED_LOG, baseline=BASELINE, candidate=CANDIDATE)

    def test_rejects_a_variant_that_is_not_in_the_log(self, pf) -> None:
        with pytest.raises(pf.UnpairedEval):
            pf.paired_cases(ROUTER_LOG, baseline=BASELINE, candidate="sp-999")

    def test_a_single_pass_still_pairs(self, pf) -> None:
        pairs = pf.paired_cases(one_pass(ROUTER_LOG), baseline=BASELINE, candidate=CANDIDATE)
        assert len(pairs) == 30
        assert all(p.repeats == 1 for p in pairs)


# --- discordant_counts ------------------------------------------------------


class TestDiscordantCounts:
    def test_a_single_pass_gives_two_and_eight(self, pf) -> None:
        pairs = pf.paired_cases(one_pass(ROUTER_LOG), baseline=BASELINE, candidate=CANDIDATE)
        assert pf.discordant_counts(pairs) == (2, 8)

    def test_five_repeats_give_three_and_four(self, pf) -> None:
        """Majority vote over the repeats. Most of that 2-versus-8 was the roll."""
        pairs = pf.paired_cases(ROUTER_LOG, baseline=BASELINE, candidate=CANDIDATE)
        assert pf.discordant_counts(pairs) == (3, 4)

    def test_identical_variants_disagree_about_nothing(self, pf) -> None:
        pairs = pf.paired_cases(IDENTICAL_LOG, baseline=BASELINE, candidate=CANDIDATE)
        assert pf.discordant_counts(pairs) == (0, 0)

    def test_concordant_cases_are_discarded(self, pf) -> None:
        """Adding cases both prompts always get right must change nothing."""
        padded = ROUTER_LOG + expand({f"PAD{i:02}": ("11111", "11111") for i in range(40)})
        base = pf.discordant_counts(
            pf.paired_cases(ROUTER_LOG, baseline=BASELINE, candidate=CANDIDATE)
        )
        grown = pf.discordant_counts(
            pf.paired_cases(padded, baseline=BASELINE, candidate=CANDIDATE)
        )
        assert base == grown

    def test_a_tie_at_the_threshold_is_not_a_majority(self, pf) -> None:
        """Four repeats, two right. That is not 'the prompt gets this case'."""
        pairs = pf.paired_cases(
            expand({"T1": ("1010", "1111")}), baseline=BASELINE, candidate=CANDIDATE
        )
        assert pf.discordant_counts(pairs) == (0, 1)


# --- mcnemar_exact ----------------------------------------------------------


class TestMcNemar:
    def test_no_disagreements_is_not_evidence(self, pf) -> None:
        assert pf.mcnemar_exact(0, 0) == 1.0

    def test_an_even_split_is_not_evidence(self, pf) -> None:
        assert pf.mcnemar_exact(5, 5) == pytest.approx(1.0)

    def test_is_symmetric(self, pf) -> None:
        assert pf.mcnemar_exact(2, 8) == pytest.approx(pf.mcnemar_exact(8, 2))

    def test_never_exceeds_one(self, pf) -> None:
        """Twice the smaller tail overshoots on small n. Cap it."""
        assert all(pf.mcnemar_exact(k, k) <= 1.0 for k in range(1, 12))

    def test_a_clean_sweep_of_six_is_significant(self, pf) -> None:
        """2 * P(X <= 0 | n=6) = 2/64."""
        assert pf.mcnemar_exact(0, 6) == pytest.approx(0.03125)

    def test_two_against_eight_is_not(self, pf) -> None:
        """2 * (C(10,0) + C(10,1) + C(10,2)) / 2**10 = 112/1024.

        This is the single run's twenty-point improvement, priced.
        """
        assert pf.mcnemar_exact(2, 8) == pytest.approx(0.109375)

    def test_the_p_value_ignores_how_many_cases_there_were(self, pf) -> None:
        """The bug this test exists for: using the case count as n.

        Forty cases that both prompts always get right add no evidence, so they
        must not move the p-value. An implementation that reaches for
        ``len(pairs)`` instead of ``b + c`` fails here and nowhere else.
        """
        padded = ROUTER_LOG + expand({f"PAD{i:02}": ("11111", "11111") for i in range(40)})
        small = pf.paired_cases(ROUTER_LOG, baseline=BASELINE, candidate=CANDIDATE)
        large = pf.paired_cases(padded, baseline=BASELINE, candidate=CANDIDATE)
        assert pf.mcnemar_exact(*pf.discordant_counts(small)) == pytest.approx(
            pf.mcnemar_exact(*pf.discordant_counts(large))
        )

    def test_more_lopsided_is_more_significant(self, pf) -> None:
        assert pf.mcnemar_exact(1, 9) < pf.mcnemar_exact(3, 7) < pf.mcnemar_exact(5, 5)

    def test_rejects_negative_counts(self, pf) -> None:
        with pytest.raises(ValueError):
            pf.mcnemar_exact(-1, 4)


# --- bootstrap_delta_ci -----------------------------------------------------


class TestBootstrap:
    def test_brackets_the_point_estimate(self, pf) -> None:
        pairs = pf.paired_cases(ROUTER_LOG, baseline=BASELINE, candidate=CANDIDATE)
        low, high = pf.bootstrap_delta_ci(pairs, n_resamples=2000)
        assert low <= pf.mean_delta(pairs) <= high

    def test_resamples_cases_not_observations(self, pf) -> None:
        """The pairing test.

        Both variants behave identically on every case, so every paired delta is
        exactly zero and every resample of *cases* averages exactly zero. An
        implementation that resamples the two arms independently sees non-zero
        deltas immediately and returns a wider interval.
        """
        pairs = pf.paired_cases(IDENTICAL_LOG, baseline=BASELINE, candidate=CANDIDATE)
        assert pf.bootstrap_delta_ci(pairs, n_resamples=500) == (0.0, 0.0)

    def test_the_same_seed_gives_the_same_interval(self, pf) -> None:
        pairs = pf.paired_cases(ROUTER_LOG, baseline=BASELINE, candidate=CANDIDATE)
        assert pf.bootstrap_delta_ci(pairs, n_resamples=1000, seed=4) == pf.bootstrap_delta_ci(
            pairs, n_resamples=1000, seed=4
        )

    def test_uses_its_own_generator_not_the_global_one(self, pf) -> None:
        """Seeding `random` outside must not change the answer."""
        import random

        pairs = pf.paired_cases(ROUTER_LOG, baseline=BASELINE, candidate=CANDIDATE)
        random.seed(1)
        first = pf.bootstrap_delta_ci(pairs, n_resamples=800, seed=0)
        random.seed(999)
        assert pf.bootstrap_delta_ci(pairs, n_resamples=800, seed=0) == first

    def test_a_wider_confidence_gives_a_wider_interval(self, pf) -> None:
        pairs = pf.paired_cases(ROUTER_LOG, baseline=BASELINE, candidate=CANDIDATE)
        narrow = pf.bootstrap_delta_ci(pairs, n_resamples=4000, confidence=0.80)
        wide = pf.bootstrap_delta_ci(pairs, n_resamples=4000, confidence=0.99)
        assert wide[0] <= narrow[0] and narrow[1] <= wide[1]

    def test_the_router_interval_spans_zero(self, pf) -> None:
        """+9.3 points, and the interval reaches below zero. Nothing is proved."""
        pairs = pf.paired_cases(ROUTER_LOG, baseline=BASELINE, candidate=CANDIDATE)
        low, high = pf.bootstrap_delta_ci(pairs, n_resamples=4000)
        assert low < 0.0 < high

    def test_rejects_an_empty_comparison(self, pf) -> None:
        with pytest.raises(ValueError):
            pf.bootstrap_delta_ci([], n_resamples=100)


# --- cohens_kappa -----------------------------------------------------------


class TestKappa:
    def test_perfect_agreement_is_one(self, pf) -> None:
        labels = ["a", "b", "c", "a", "b"]
        assert pf.cohens_kappa(labels, list(labels)) == pytest.approx(1.0)

    def test_total_disagreement_on_two_labels_is_minus_one(self, pf) -> None:
        assert pf.cohens_kappa(["a", "b", "a", "b"], ["b", "a", "b", "a"]) == pytest.approx(-1.0)

    def test_one_label_everywhere_is_not_a_divide_by_zero(self, pf) -> None:
        assert pf.cohens_kappa(["ok"] * 5, ["ok"] * 5) == pytest.approx(1.0)

    def test_high_raw_agreement_can_still_be_poor(self, pf) -> None:
        """The reason kappa exists.

        Two reviewers agree on 88 of 100 borderline routings. Both answer
        'acceptable' about nine times in ten, so most of that is arithmetic:
        kappa lands near 0.27, which is 'fair' at best.
        """
        assert raw_agreement(REVIEWER_1, REVIEWER_2) == pytest.approx(0.88)
        assert pf.cohens_kappa(REVIEWER_1, REVIEWER_2) == pytest.approx(0.268, abs=0.005)

    def test_rejects_mismatched_lengths(self, pf) -> None:
        with pytest.raises(ValueError):
            pf.cohens_kappa(["a", "b"], ["a"])

    def test_rejects_nothing_to_compare(self, pf) -> None:
        with pytest.raises(ValueError):
            pf.cohens_kappa([], [])


# --- power_at ---------------------------------------------------------------


class TestPower:
    def test_more_cases_means_more_power(self, pf) -> None:
        small = pf.power_at(30, p_improved=0.15, p_regressed=0.05, trials=600, seed=1)
        large = pf.power_at(200, p_improved=0.15, p_regressed=0.05, trials=600, seed=1)
        assert large > small + 0.3

    def test_a_bigger_effect_is_easier_to_see(self, pf) -> None:
        weak = pf.power_at(100, p_improved=0.08, p_regressed=0.02, trials=600, seed=2)
        strong = pf.power_at(100, p_improved=0.25, p_regressed=0.05, trials=600, seed=2)
        assert strong > weak

    def test_the_false_positive_rate_respects_alpha(self, pf) -> None:
        """No real effect. The exact test is conservative, so this sits under 0.05."""
        null = pf.power_at(100, p_improved=0.10, p_regressed=0.10, trials=1500, seed=3)
        assert null <= 0.05

    def test_thirty_cases_cannot_see_a_ten_point_gain(self, pf) -> None:
        """The headline. A genuinely better prompt, and the eval shrugs."""
        assert pf.power_at(30, p_improved=0.15, p_regressed=0.05, trials=1500, seed=1) < 0.25

    def test_the_same_seed_gives_the_same_answer(self, pf) -> None:
        args = dict(p_improved=0.15, p_regressed=0.05, trials=400, seed=9)
        assert pf.power_at(80, **args) == pf.power_at(80, **args)

    def test_rejects_impossible_probabilities(self, pf) -> None:
        with pytest.raises(ValueError):
            pf.power_at(50, p_improved=0.7, p_regressed=0.6)


# --- the whole protocol -----------------------------------------------------


class TestTheVerdict:
    def test_a_single_pass_shows_twenty_points(self, pf) -> None:
        """The number that would have shipped."""
        pairs = pf.paired_cases(one_pass(ROUTER_LOG), baseline=BASELINE, candidate=CANDIDATE)
        assert pf.mean_delta(pairs) == pytest.approx(0.2)

    def test_and_twenty_points_is_not_established(self, pf) -> None:
        pairs = pf.paired_cases(one_pass(ROUTER_LOG), baseline=BASELINE, candidate=CANDIDATE)
        assert pf.mcnemar_exact(*pf.discordant_counts(pairs)) > 0.05

    def test_five_repeats_shrink_it_to_nine(self, pf) -> None:
        pairs = pf.paired_cases(ROUTER_LOG, baseline=BASELINE, candidate=CANDIDATE)
        assert pf.mean_delta(pairs) == pytest.approx(0.0933, abs=0.001)

    def test_the_report_refuses_to_claim_it(self, pf) -> None:
        pairs = pf.paired_cases(ROUTER_LOG, baseline=BASELINE, candidate=CANDIDATE)
        line = pf.report(pairs)
        assert "NOT ESTABLISHED" in line
        assert "+9.3%" in line

    def test_a_real_improvement_is_still_reported_as_one(self, pf) -> None:
        """The grader would be worthless if it only ever said no.

        Twelve cases fixed outright, none broken, on a 40-case set.
        """
        log = expand(
            {f"FIX{i:02}": ("00000", "11111") for i in range(12)}
            | {f"SAME{i:02}": ("11111", "11111") for i in range(28)}
        )
        pairs = pf.paired_cases(log, baseline=BASELINE, candidate=CANDIDATE)
        assert "NOT ESTABLISHED" not in pf.report(pairs)


@pytest.mark.parametrize(
    "name",
    [
        "success_rates",
        "paired_cases",
        "discordant_counts",
        "mcnemar_exact",
        "bootstrap_delta_ci",
        "cohens_kappa",
        "power_at",
    ],
)
def test_nothing_is_left_unimplemented(pf, name: str) -> None:
    import inspect

    assert "NotImplementedError" not in inspect.getsource(getattr(pf, name)), f"{name} is a stub"


def test_the_fixture_log_is_the_one_the_chapter_quotes() -> None:
    """Guards the numbers above against a fixture edit."""
    assert len(ROUTER_PATTERNS) == 30
    assert len(ROUTER_LOG) == 300
    run1 = one_pass(ROUTER_LOG)
    assert sum(1 for o in run1 if o.variant == BASELINE and o.correct) == 22
    assert sum(1 for o in run1 if o.variant == CANDIDATE and o.correct) == 28
