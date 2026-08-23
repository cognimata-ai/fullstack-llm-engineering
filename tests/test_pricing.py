"""Prices and capability gating."""

from __future__ import annotations

import pytest

from fsllm.pricing import (
    CACHE_READ_MULTIPLIER,
    CACHE_WRITE_MULTIPLIER,
    FRONTIER_MODELS,
    cost_usd,
    estimate_tokens,
    spec_for,
)
from fsllm.types import Usage


class TestCost:
    def test_prices_a_million_tokens_at_the_listed_rate(self) -> None:
        usage = Usage(input_tokens=1_000_000, output_tokens=1_000_000)
        assert cost_usd("claude-opus-5", usage, path="frontier") == pytest.approx(30.0)

    def test_cached_reads_are_a_tenth(self) -> None:
        spec = FRONTIER_MODELS["claude-opus-5"]
        assert spec.cache_read_per_mtok == pytest.approx(
            spec.input_per_mtok * CACHE_READ_MULTIPLIER
        )
        cached = cost_usd("claude-opus-5", Usage(cache_read_tokens=1_000_000), path="frontier")
        uncached = cost_usd("claude-opus-5", Usage(input_tokens=1_000_000), path="frontier")
        assert cached == pytest.approx(uncached * CACHE_READ_MULTIPLIER)

    def test_cache_writes_carry_a_premium(self) -> None:
        spec = FRONTIER_MODELS["claude-opus-5"]
        assert spec.cache_write_per_mtok == pytest.approx(
            spec.input_per_mtok * CACHE_WRITE_MULTIPLIER
        )

    def test_local_is_free(self) -> None:
        usage = Usage(input_tokens=10_000_000, output_tokens=10_000_000)
        assert cost_usd("llama3.2:1b", usage, path="local") == 0.0

    def test_unknown_local_model_falls_back_to_free(self) -> None:
        assert cost_usd("some-new-tag:7b", Usage(input_tokens=100), path="local") == 0.0

    def test_unknown_frontier_model_raises_rather_than_quoting_zero(self) -> None:
        """A silent $0.00 on a paid call would make the budget gate a no-op."""
        with pytest.raises(KeyError):
            cost_usd("claude-imaginary-9", Usage(input_tokens=100), path="frontier")


class TestCapabilities:
    @pytest.mark.parametrize(
        "model",
        [
            "claude-opus-5",
            "claude-opus-4-8",
            "claude-opus-4-7",
            "claude-sonnet-5",
            "claude-fable-5",
        ],
    )
    def test_current_models_reject_sampling(self, model: str) -> None:
        assert spec_for(model, path="frontier").supports_sampling is False

    @pytest.mark.parametrize("model", ["claude-opus-4-6", "claude-sonnet-4-6", "claude-haiku-4-5"])
    def test_older_models_still_accept_sampling(self, model: str) -> None:
        assert spec_for(model, path="frontier").supports_sampling is True

    def test_local_models_accept_sampling(self) -> None:
        assert spec_for("llama3.2:1b", path="local").supports_sampling is True


class TestUsageRecord:
    def test_prompt_tokens_include_cache(self) -> None:
        usage = Usage(input_tokens=10, cache_read_tokens=90, cache_write_tokens=0)
        assert usage.prompt_tokens == 100
        assert usage.cache_hit_rate == pytest.approx(0.9)

    def test_cache_hit_rate_of_an_empty_prompt_is_zero(self) -> None:
        assert Usage().cache_hit_rate == 0.0

    def test_usages_add(self) -> None:
        total = Usage(input_tokens=1, output_tokens=2) + Usage(input_tokens=3, cache_read_tokens=4)
        assert (total.input_tokens, total.output_tokens, total.cache_read_tokens) == (4, 2, 4)


def test_token_estimate_is_roughly_four_characters() -> None:
    assert estimate_tokens("a" * 400) == 100
    assert estimate_tokens("") == 1  # never zero: a reservation must reserve something
