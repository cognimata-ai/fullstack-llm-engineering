"""Counting tokens, and saying which counts are measurements."""

from __future__ import annotations

import pytest

from fsllm import TokenCount, ToolSpec, calibrate, count_tokens, observed
from fsllm.tokens import DEFAULT_CHARS_PER_TOKEN, estimate
from fsllm.types import Completion, Message, Usage

TURNS = [Message("user", "a" * 400), Message("assistant", "b" * 400)]

SPEC = ToolSpec(
    name="lookup_order",
    description="Use to read the status of one order. Do not use it to change one.",
    parameters={
        "type": "object",
        "properties": {"order_id": {"type": "string", "description": "The id."}},
        "required": ["order_id"],
    },
)


def completion(prompt_tokens: int) -> Completion:
    return Completion(
        text="",
        model="m",
        provider="fake",
        path="fake",
        usage=Usage(input_tokens=prompt_tokens),
        cost_usd=0.0,
        latency_s=0.0,
    )


class TestEstimate:
    def test_scales_with_characters(self) -> None:
        assert estimate(TURNS).tokens == pytest.approx(800 / DEFAULT_CHARS_PER_TOKEN, rel=0.05)

    def test_counts_the_system_prompt(self) -> None:
        """A budget that ignores the system prompt is under by it on every turn."""
        assert estimate(TURNS, system="s" * 400).tokens > estimate(TURNS).tokens

    def test_counts_the_tool_definitions(self) -> None:
        """Tools are re-sent every request (Part 04), so they are per-turn cost."""
        assert estimate(TURNS, tools=[SPEC]).tokens > estimate(TURNS).tokens

    def test_is_never_zero(self) -> None:
        assert estimate([]).tokens >= 1

    def test_says_it_is_an_estimate(self) -> None:
        count = estimate(TURNS)
        assert count.exact is False and "chars" in count.source

    def test_a_lower_ratio_means_more_tokens(self) -> None:
        """Code and non-Latin text pack fewer characters per token."""
        assert estimate(TURNS, chars_per_token=2.5).tokens > estimate(TURNS).tokens


class TestCountTokens:
    def test_the_local_path_is_honest_about_guessing(self) -> None:
        count = count_tokens(TURNS, path="local")
        assert count.exact is False

    def test_the_fake_path_is_deterministic(self) -> None:
        assert count_tokens(TURNS, path="fake") == count_tokens(TURNS, path="fake")

    def test_renders_with_a_tilde_when_inexact(self) -> None:
        assert str(count_tokens(TURNS, path="fake")).startswith("~")

    def test_renders_without_one_when_exact(self) -> None:
        assert not str(TokenCount(10, exact=True, source="count_tokens")).startswith("~")

    def test_int_gives_the_number(self) -> None:
        assert int(TokenCount(42, exact=True, source="x")) == 42


class TestObserved:
    def test_reads_the_billed_prompt_size(self) -> None:
        count = observed(completion(1234))
        assert count.tokens == 1234 and count.exact is True

    def test_includes_cached_tokens(self) -> None:
        """input_tokens is the uncached remainder; prompt_tokens is the total."""
        c = Completion(
            text="",
            model="m",
            provider="fake",
            path="fake",
            usage=Usage(input_tokens=100, cache_read_tokens=900),
            cost_usd=0.0,
            latency_s=0.0,
        )
        assert observed(c).tokens == 1000


class TestCalibrate:
    def test_fits_the_observed_ratio(self) -> None:
        """400 characters that billed as 200 tokens is 2.0, not 4.0."""
        assert calibrate([completion(200)], ["x" * 400]) == pytest.approx(2.0)

    def test_falls_back_when_there_is_nothing_to_fit(self) -> None:
        assert calibrate([], []) == DEFAULT_CHARS_PER_TOKEN

    def test_rejects_mismatched_inputs(self) -> None:
        with pytest.raises(ValueError):
            calibrate([completion(10)], ["a", "b"])
