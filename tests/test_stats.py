"""Paired comparison: the interval that stops noise being reported as a winner."""

from __future__ import annotations

import pytest

from fsllm.stats import (
    bootstrap_delta_ci,
    cohen_kappa,
    compare,
    discordant,
    mcnemar_exact,
)


class TestMcNemar:
    def test_no_disagreement_is_no_evidence(self) -> None:
        assert mcnemar_exact(0, 0) == 1.0

    def test_a_perfectly_split_disagreement_is_no_evidence(self) -> None:
        assert mcnemar_exact(10, 10) == pytest.approx(1.0)

    def test_a_one_sided_disagreement_is_evidence(self) -> None:
        assert mcnemar_exact(0, 10) < 0.01

    def test_it_counts_disagreements_not_cases(self) -> None:
        """The commonest way to get this wrong calls almost anything significant."""
        assert mcnemar_exact(1, 4) == pytest.approx(0.375)

    def test_it_is_symmetric(self) -> None:
        assert mcnemar_exact(3, 9) == mcnemar_exact(9, 3)

    def test_negative_counts_are_refused(self) -> None:
        with pytest.raises(ValueError, match="negative"):
            mcnemar_exact(-1, 2)


class TestBootstrap:
    def test_the_interval_brackets_the_mean(self) -> None:
        deltas = [0.1] * 20 + [-0.1] * 10
        low, high = bootstrap_delta_ci(deltas)
        assert low < sum(deltas) / len(deltas) < high

    def test_no_difference_gives_an_interval_containing_zero(self) -> None:
        low, high = bootstrap_delta_ci([0.0] * 40)
        assert low == high == 0.0

    def test_a_consistent_difference_excludes_zero(self) -> None:
        low, _ = bootstrap_delta_ci([1.0] * 50)
        assert low > 0.0

    def test_more_cases_narrow_the_interval(self) -> None:
        pattern = [1.0, 0.0, 1.0, -1.0]
        narrow = bootstrap_delta_ci(pattern * 100)
        wide = bootstrap_delta_ci(pattern * 5)
        assert (narrow[1] - narrow[0]) < (wide[1] - wide[0])

    def test_it_is_reproducible(self) -> None:
        """A bootstrap with a random seed gets rerun until it says the right thing."""
        deltas = [1.0, 0.0, -1.0, 1.0, 0.0] * 8
        assert bootstrap_delta_ci(deltas) == bootstrap_delta_ci(deltas)

    def test_an_empty_comparison_is_refused(self) -> None:
        with pytest.raises(ValueError, match="no paired cases"):
            bootstrap_delta_ci([])


class TestDiscordant:
    def test_it_counts_each_direction(self) -> None:
        assert discordant([1, 0, 1, 0], [0, 1, 1, 0]) == (1, 1)

    def test_agreement_is_not_discordance(self) -> None:
        assert discordant([1, 1, 0], [1, 1, 0]) == (0, 0)

    def test_lengths_must_match(self) -> None:
        with pytest.raises(ValueError, match="same length"):
            discordant([1, 0], [1])


class TestCompare:
    def test_a_real_difference_is_reported_as_one(self) -> None:
        result = compare("weak", [0.0] * 40, "strong", [1.0] * 40, binary=True)
        assert result.delta == 1.0
        assert result.significant
        assert result.p_value is not None and result.p_value < 0.01

    def test_a_coin_toss_difference_is_inside_the_noise(self) -> None:
        baseline = [1.0, 0.0] * 25
        candidate = [1.0, 0.0] * 24 + [0.0, 1.0]
        result = compare("a", baseline, "b", candidate, binary=True)
        assert not result.significant

    def test_a_non_binary_metric_gets_no_p_value(self) -> None:
        """McNemar is for hit or miss. MRR is not."""
        result = compare("a", [0.5, 0.3], "b", [0.6, 0.4])
        assert result.p_value is None
        assert result.cases == 2

    def test_unequal_arms_are_refused_with_the_reason(self) -> None:
        with pytest.raises(ValueError, match="freezing the eval set"):
            compare("a", [1.0, 0.0], "b", [1.0])

    def test_the_summary_names_both_arms_and_the_interval(self) -> None:
        line = compare("fixed", [1.0, 0.0], "structural", [1.0, 1.0]).summarise()
        assert "structural - fixed" in line
        assert "[" in line and "]" in line

    def test_significance_is_the_interval_not_the_p_value(self) -> None:
        """The interval says how big the difference might be, which is the
        question somebody choosing a chunker actually has."""
        result = compare("a", [1.0] * 30, "b", [1.0] * 30, binary=True)
        assert result.p_value == 1.0
        assert not result.significant


class TestCohenKappa:
    def test_perfect_agreement_is_one(self) -> None:
        assert cohen_kappa([0, 1, 2, 2], [0, 1, 2, 2]).kappa == 1.0

    def test_a_constant_assessor_learns_nothing(self) -> None:
        """0.80 accuracy on a skewed set, and a kappa of exactly zero."""
        human = [2] * 8 + [0] * 2
        constant = [2] * 10
        result = cohen_kappa(human, constant)
        assert result.observed == 0.8
        assert result.kappa == 0.0

    def test_agreement_below_chance_is_negative(self) -> None:
        assert cohen_kappa([0, 0, 1, 1], [1, 1, 0, 0]).kappa < 0.0

    def test_linear_weights_forgive_a_near_miss(self) -> None:
        """The scale is ordinal, so calling a 2 a 1 is not calling it a 0."""
        human = [2, 2, 0, 0]
        near = [1, 2, 0, 0]
        far = [0, 2, 0, 0]
        assert cohen_kappa(human, near, weighted=True).kappa > cohen_kappa(human, near).kappa
        assert (
            cohen_kappa(human, near, weighted=True).kappa
            > cohen_kappa(human, far, weighted=True).kappa
        )

    def test_it_reports_the_chance_rate_it_corrected_for(self) -> None:
        result = cohen_kappa([2] * 8 + [0] * 2, [2] * 10)
        assert result.expected == pytest.approx(0.8)
        assert "kappa" in result.summarise()

    def test_mismatched_lengths_are_refused(self) -> None:
        with pytest.raises(ValueError, match="same cases"):
            cohen_kappa([1, 2], [1])

    def test_an_empty_comparison_is_refused(self) -> None:
        with pytest.raises(ValueError, match="no cases"):
            cohen_kappa([], [])
