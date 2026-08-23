"""Prompt caching: the two silent failures, and the counterfactual."""

from __future__ import annotations

import pytest

from fsllm import NO_CACHE, CachePolicy, break_even_calls
from fsllm.caching import MAX_BREAKPOINTS, report
from fsllm.errors import ConfigError
from fsllm.pricing import spec_for
from fsllm.types import Completion, Usage


def completion(*, fresh=0, read=0, write=0, out=0, model="claude-opus-5") -> Completion:
    usage = Usage(
        input_tokens=fresh, cache_read_tokens=read, cache_write_tokens=write, output_tokens=out
    )
    from fsllm.pricing import cost_usd

    return Completion(
        text="",
        model=model,
        provider="anthropic",
        path="frontier",
        usage=usage,
        cost_usd=cost_usd(model, usage, path="frontier"),
        latency_s=0.0,
    )


class TestPolicy:
    def test_the_default_caches_tools_and_system(self) -> None:
        assert CachePolicy().breakpoints == 2

    def test_no_cache_places_nothing(self) -> None:
        assert NO_CACHE.breakpoints == 0

    def test_the_marker_omits_the_default_ttl(self) -> None:
        assert CachePolicy().marker() == {"type": "ephemeral"}

    def test_an_hour_is_spelled_out(self) -> None:
        assert CachePolicy(ttl="1h").marker() == {"type": "ephemeral", "ttl": "1h"}

    def test_rejects_an_unknown_ttl(self) -> None:
        with pytest.raises(ConfigError):
            CachePolicy(ttl="30s")


class TestTooShortToCache:
    """Below the minimum a marker is ignored with no error at all."""

    def test_refuses_a_prefix_below_the_model_minimum(self) -> None:
        with pytest.raises(ConfigError, match="cache minimum"):
            CachePolicy().check(200, model="claude-opus-5")

    def test_accepts_one_above_it(self) -> None:
        CachePolicy().check(600, model="claude-opus-5")

    def test_the_minimum_is_not_the_same_across_models(self) -> None:
        """512 on Opus 5, 4096 on Haiku 4.5 -- and not monotonic by generation."""
        CachePolicy().check(600, model="claude-opus-5")
        with pytest.raises(ConfigError):
            CachePolicy().check(600, model="claude-haiku-4-5")

    def test_the_minimum_is_not_monotonic(self) -> None:
        assert (
            spec_for("claude-opus-5", path="frontier").cache_min_tokens
            < spec_for("claude-opus-4-6", path="frontier").cache_min_tokens
        )

    def test_the_local_path_has_no_minimum_to_miss(self) -> None:
        CachePolicy().check(10, model="llama3.2:1b", path="local")

    def test_refuses_more_breakpoints_than_the_api_allows(self) -> None:
        class Greedy(CachePolicy):
            @property
            def breakpoints(self) -> int:
                return MAX_BREAKPOINTS + 1

        with pytest.raises(ConfigError, match="breakpoints"):
            Greedy().check(10_000, model="claude-opus-5")


class TestBreakEven:
    def test_five_minutes_pays_from_the_second_call(self) -> None:
        """write 1.25x + read 0.1x = 1.35x against 2x uncached."""
        assert break_even_calls() == 2

    def test_an_hour_needs_a_third(self) -> None:
        """write 2x + read 0.2x = 2.2x against 3x."""
        assert break_even_calls(ttl="1h") == 3

    def test_the_hour_write_really_does_cost_more(self) -> None:
        spec = spec_for("claude-opus-5", path="frontier")
        assert spec.cache_write_rate(ttl="1h") > spec.cache_write_rate()


class TestReport:
    def test_empty_is_not_a_crash(self) -> None:
        assert report([]).calls == 0

    def test_prompt_tokens_is_the_sum_of_all_three(self) -> None:
        """`input_tokens` is the uncached remainder only -- the classic misread."""
        r = report([completion(fresh=100, read=900, write=0)])
        assert r.input_tokens == 100
        assert r.prompt_tokens == 1000

    def test_hit_rate_is_reads_over_the_total(self) -> None:
        assert report([completion(fresh=100, read=900)]).hit_rate == pytest.approx(0.9)

    def test_a_good_run_saves_money(self) -> None:
        calls = [completion(fresh=1000, write=10_000)] + [
            completion(fresh=50, read=10_000) for _ in range(9)
        ]
        assert report(calls).saved_usd > 0

    def test_writing_without_reading_costs_money(self) -> None:
        """A breakpoint on a tail that changes every request writes forever."""
        calls = [completion(fresh=100, write=10_000) for _ in range(5)]
        r = report(calls)
        assert r.saved_usd < 0
        assert "COST" in r.summarise()

    def test_the_summary_reports_the_hit_rate(self) -> None:
        assert "hit rate" in report([completion(fresh=100, read=900)]).summarise()
