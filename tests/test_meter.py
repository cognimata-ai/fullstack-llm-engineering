"""The budget gate must refuse *before* the money is spent."""

from __future__ import annotations

import pytest

from fsllm.errors import BudgetExceeded
from fsllm.meter import CostMeter, budget, session_meter
from fsllm.types import Completion, Usage


def _completion(cost: float) -> Completion:
    return Completion(
        text="x",
        model="claude-opus-5",
        provider="anthropic",
        path="frontier",
        usage=Usage(input_tokens=100, output_tokens=50),
        cost_usd=cost,
        latency_s=0.1,
    )


class TestReserve:
    def test_no_limit_never_blocks(self) -> None:
        CostMeter().reserve(1_000_000.0)  # does not raise

    def test_allows_a_call_inside_the_limit(self) -> None:
        meter = CostMeter(limit_usd=1.0)
        meter.reserve(0.5)
        assert meter.spent_usd == 0.0  # a reservation is not a charge

    def test_blocks_a_call_that_would_breach(self) -> None:
        meter = CostMeter(limit_usd=1.0)
        meter.record(_completion(0.90))
        with pytest.raises(BudgetExceeded) as excinfo:
            meter.reserve(0.20)
        assert excinfo.value.limit_usd == 1.0
        assert excinfo.value.spent_usd == pytest.approx(0.90)

    def test_blocks_a_single_call_larger_than_the_whole_budget(self) -> None:
        with pytest.raises(BudgetExceeded):
            CostMeter(limit_usd=0.01).reserve(5.0)

    def test_exact_limit_is_allowed(self) -> None:
        """The gate is `>`, not `>=`: spending the last cent is not a breach."""
        meter = CostMeter(limit_usd=1.0)
        meter.record(_completion(0.75))
        meter.reserve(0.25)


class TestLedger:
    def test_accumulates_cost_and_usage(self) -> None:
        meter = CostMeter()
        meter.record(_completion(0.10))
        meter.record(_completion(0.05))
        assert meter.calls == 2
        assert meter.spent_usd == pytest.approx(0.15)
        assert meter.usage.total_tokens == 300

    def test_remaining_is_never_negative(self) -> None:
        meter = CostMeter(limit_usd=0.10)
        meter.record(_completion(0.30))  # an over-spend recorded after the fact
        assert meter.remaining_usd == 0.0

    def test_remaining_is_none_without_a_limit(self) -> None:
        assert CostMeter().remaining_usd is None

    def test_reset_clears_records_but_keeps_the_limit(self) -> None:
        meter = CostMeter(limit_usd=2.0)
        meter.record(_completion(1.0))
        meter.reset()
        assert (meter.calls, meter.spent_usd, meter.limit_usd) == (0, 0.0, 2.0)

    def test_tag_is_recorded(self) -> None:
        meter = CostMeter()
        record = meter.record(_completion(0.01), tag="part-01/exercise-a")
        assert record.tag == "part-01/exercise-a"

    def test_summary_mentions_the_limit(self) -> None:
        meter = CostMeter(limit_usd=5.0)
        meter.record(_completion(0.25))
        assert "$0.2500 of $5.00" in meter.summary()


class TestSessionMeter:
    def test_takes_its_limit_from_the_environment(self, monkeypatch) -> None:
        """A documented budget variable that nothing reads is worse than none."""
        from fsllm.config import reload_settings

        monkeypatch.setenv("FSLLM_BUDGET__LIMIT_USD", "1.25")
        reload_settings()
        assert session_meter().limit_usd == 1.25

    def test_reload_settings_picks_up_a_new_limit(self, monkeypatch) -> None:
        from fsllm.config import reload_settings

        monkeypatch.setenv("FSLLM_BUDGET__LIMIT_USD", "1.00")
        reload_settings()
        assert session_meter().limit_usd == 1.00

        monkeypatch.setenv("FSLLM_BUDGET__LIMIT_USD", "2.00")
        reload_settings()
        assert session_meter().limit_usd == 2.00

    def test_no_limit_when_unset(self) -> None:
        from fsllm.config import reload_settings

        reload_settings()
        assert session_meter().limit_usd is None


class TestBudgetContextManager:
    def test_scopes_the_limit_and_restores_the_previous_meter(self) -> None:
        outer = session_meter()
        with budget(0.50) as scoped:
            assert session_meter() is scoped
            assert scoped.limit_usd == 0.50
        assert session_meter() is outer

    def test_restores_even_when_the_block_raises(self) -> None:
        outer = session_meter()
        with pytest.raises(BudgetExceeded), budget(0.01) as scoped:
            scoped.reserve(1.0)
        assert session_meter() is outer
