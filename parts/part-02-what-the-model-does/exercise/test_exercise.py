"""Grader for Exercise 02.

No model, no network, no randomness that is not seeded. Every assertion is
arithmetic over a nine-element vector, which is why this runs in milliseconds
and gives the same verdict on every machine.

Several tests are named after the specific bug they catch. Those are the ones
worth reading when you are stuck.
"""

from __future__ import annotations

import math
from collections import Counter

import pytest

UNIFORM = [1.0, 1.0, 1.0, 1.0]
PEAKED = [10.0, 1.0, 0.5, 0.1]


def entropy(probs: list[float]) -> float:
    return -sum(p * math.log(p) for p in probs if p > 0)


def survivors(probs: list[float]) -> int:
    return sum(1 for p in probs if p > 0)


# --- softmax ----------------------------------------------------------------


class TestSoftmax:
    def test_sums_to_one(self, pf) -> None:
        assert sum(pf.softmax(list(pf.LOGITS))) == pytest.approx(1.0)

    def test_every_probability_is_positive(self, pf) -> None:
        assert all(p > 0 for p in pf.softmax(list(pf.LOGITS)))

    def test_preserves_order(self, pf) -> None:
        probs = pf.softmax(PEAKED)
        assert probs == sorted(probs, reverse=True)

    def test_uniform_logits_give_uniform_probabilities(self, pf) -> None:
        assert pf.softmax(UNIFORM) == pytest.approx([0.25] * 4)

    def test_is_shift_invariant(self, pf) -> None:
        """softmax(x) == softmax(x + c). If this fails, the max was not subtracted."""
        base = pf.softmax(PEAKED)
        shifted = pf.softmax([v + 100.0 for v in PEAKED])
        assert shifted == pytest.approx(base)

    def test_survives_a_huge_logit(self, pf) -> None:
        """exp(1000) overflows. exp(1000 - 1000) does not."""
        probs = pf.softmax([1000.0, 999.0, 1.0])
        assert sum(probs) == pytest.approx(1.0)

    def test_lower_temperature_sharpens(self, pf) -> None:
        assert entropy(pf.softmax(PEAKED, 0.5)) < entropy(pf.softmax(PEAKED, 1.0))

    def test_higher_temperature_flattens(self, pf) -> None:
        assert entropy(pf.softmax(PEAKED, 2.0)) > entropy(pf.softmax(PEAKED, 1.0))

    def test_temperature_scales_logits_not_probabilities(self, pf) -> None:
        """Applying temperature after softmax gives a different, wrong answer."""
        got = pf.softmax([2.0, 1.0], 2.0)
        expected_top = math.exp(1.0) / (math.exp(1.0) + math.exp(0.5))
        assert got[0] == pytest.approx(expected_top)

    def test_rejects_non_positive_temperature(self, pf) -> None:
        """Greedy is sample()'s job. Dividing by zero here is not the answer."""
        with pytest.raises(ValueError):
            pf.softmax(PEAKED, 0.0)


# --- top-k ------------------------------------------------------------------


class TestTopK:
    def test_keeps_exactly_k(self, pf) -> None:
        assert survivors(pf.top_k_filter(pf.softmax(list(pf.LOGITS)), 3)) == 3

    def test_keeps_the_most_likely_ones(self, pf) -> None:
        filtered = pf.top_k_filter(pf.softmax(PEAKED), 2)
        assert filtered[0] > 0 and filtered[1] > 0
        assert filtered[2] == 0 and filtered[3] == 0

    def test_renormalises(self, pf) -> None:
        assert sum(pf.top_k_filter(pf.softmax(list(pf.LOGITS)), 2)) == pytest.approx(1.0)

    def test_k_of_zero_disables_it(self, pf) -> None:
        probs = pf.softmax(list(pf.LOGITS))
        assert pf.top_k_filter(probs, 0) == pytest.approx(probs)

    def test_k_larger_than_the_vocabulary_disables_it(self, pf) -> None:
        probs = pf.softmax(PEAKED)
        assert pf.top_k_filter(probs, 99) == pytest.approx(probs)

    def test_k_of_one_is_a_point_mass(self, pf) -> None:
        filtered = pf.top_k_filter(pf.softmax(PEAKED), 1)
        assert filtered[0] == pytest.approx(1.0)


# --- top-p ------------------------------------------------------------------


class TestTopP:
    def test_renormalises(self, pf) -> None:
        assert sum(pf.top_p_filter(pf.softmax(list(pf.LOGITS)), 0.9)) == pytest.approx(1.0)

    def test_p_of_one_disables_it(self, pf) -> None:
        probs = pf.softmax(list(pf.LOGITS))
        assert pf.top_p_filter(probs, 1.0) == pytest.approx(probs)

    def test_keeps_the_token_that_crosses_the_threshold(self, pf) -> None:
        """Stopping *before* the crossing token retains less than p of the mass."""
        probs = [0.5, 0.3, 0.15, 0.05]
        assert survivors(pf.top_p_filter(probs, 0.7)) == 2

    def test_never_returns_an_empty_distribution(self, pf) -> None:
        """The classic bug: `while cumulative < p` drops everything when the top
        token alone already exceeds p -- the model's most confident call."""
        filtered = pf.top_p_filter([0.9, 0.05, 0.03, 0.02], 0.5)
        assert survivors(filtered) == 1
        assert filtered[0] == pytest.approx(1.0)

    def test_is_cumulative_not_per_token(self, pf) -> None:
        """Filtering on `p_i >= p` is a different algorithm that happens to look
        right on peaked distributions."""
        filtered = pf.top_p_filter([0.3, 0.3, 0.3, 0.1], 0.85)
        assert survivors(filtered) == 3

    def test_narrower_p_keeps_no_more_tokens(self, pf) -> None:
        probs = pf.softmax(list(pf.LOGITS))
        assert survivors(pf.top_p_filter(probs, 0.5)) <= survivors(pf.top_p_filter(probs, 0.95))


# --- min-p ------------------------------------------------------------------


class TestMinP:
    def test_zero_disables_it(self, pf) -> None:
        probs = pf.softmax(list(pf.LOGITS))
        assert pf.min_p_filter(probs, 0.0) == pytest.approx(probs)

    def test_renormalises(self, pf) -> None:
        assert sum(pf.min_p_filter(pf.softmax(PEAKED), 0.1)) == pytest.approx(1.0)

    def test_threshold_is_relative_to_the_peak(self, pf) -> None:
        """min_p=0.5 against a peak of 0.6 is an absolute bar of 0.3, not 0.5."""
        assert survivors(pf.min_p_filter([0.6, 0.35, 0.05], 0.5)) == 2

    def test_the_maximum_always_survives(self, pf) -> None:
        assert pf.min_p_filter([0.4, 0.3, 0.3], 1.0)[0] == pytest.approx(1.0)

    def test_a_confident_distribution_keeps_fewer(self, pf) -> None:
        """The point of min-p: the bar rises and falls with the model's confidence."""
        confident = pf.min_p_filter(pf.softmax([10.0, 1.0, 1.0, 1.0]), 0.2)
        unsure = pf.min_p_filter(pf.softmax([1.0, 0.9, 0.8, 0.7]), 0.2)
        assert survivors(confident) < survivors(unsure)


# --- sample -----------------------------------------------------------------


class TestSample:
    def test_temperature_zero_is_argmax(self, pf) -> None:
        logits = list(pf.LOGITS)
        assert pf.sample(logits, temperature=0) == logits.index(max(logits))

    def test_greedy_ignores_the_seed(self, pf) -> None:
        logits = list(pf.LOGITS)
        assert len({pf.sample(logits, temperature=0, seed=s) for s in range(20)}) == 1

    def test_the_same_seed_gives_the_same_token(self, pf) -> None:
        logits = list(pf.LOGITS)
        assert pf.sample(logits, temperature=1.0, seed=7) == pf.sample(
            logits, temperature=1.0, seed=7
        )

    def test_different_seeds_can_differ(self, pf) -> None:
        logits = list(pf.LOGITS)
        assert len({pf.sample(logits, temperature=2.0, seed=s) for s in range(60)}) > 1

    def test_top_k_one_collapses_to_greedy(self, pf) -> None:
        logits = list(pf.LOGITS)
        greedy = pf.sample(logits, temperature=0)
        assert {pf.sample(logits, temperature=2.0, top_k=1, seed=s) for s in range(30)} == {greedy}

    def test_returns_a_valid_index(self, pf) -> None:
        logits = list(pf.LOGITS)
        assert all(0 <= pf.sample(logits, temperature=1.5, seed=s) < len(logits) for s in range(30))

    def test_filters_actually_bound_the_outcome(self, pf) -> None:
        """Nothing outside the top 2 may ever be drawn, at any temperature."""
        logits = list(pf.LOGITS)
        allowed = set(sorted(range(len(logits)), key=logits.__getitem__, reverse=True)[:2])
        assert {pf.sample(logits, temperature=5.0, top_k=2, seed=s) for s in range(200)} <= allowed

    def test_the_empirical_distribution_matches_the_probabilities(self, pf) -> None:
        """The real check: over many draws, frequencies track softmax."""
        logits = [2.0, 1.0, 0.0]
        expected = pf.softmax(logits, 1.0)
        counts = Counter(pf.sample(logits, temperature=1.0, seed=s) for s in range(4000))
        for index, want in enumerate(expected):
            assert counts[index] / 4000 == pytest.approx(want, abs=0.03)

    def test_higher_temperature_is_more_varied(self, pf) -> None:
        logits = list(pf.LOGITS)
        cold = {pf.sample(logits, temperature=0.3, seed=s) for s in range(120)}
        hot = {pf.sample(logits, temperature=3.0, seed=s) for s in range(120)}
        assert len(hot) > len(cold)


@pytest.mark.parametrize(
    "name", ["softmax", "top_k_filter", "top_p_filter", "min_p_filter", "sample"]
)
def test_nothing_is_left_unimplemented(pf, name: str) -> None:
    import inspect

    assert "NotImplementedError" not in inspect.getsource(getattr(pf, name)), f"{name} is a stub"
