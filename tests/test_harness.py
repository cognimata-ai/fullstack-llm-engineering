"""End-to-end behaviour of the facade, driven through the offline provider."""

from __future__ import annotations

import pytest

from fsllm import llm_call
from fsllm.config import Path, Settings
from fsllm.errors import BudgetExceeded, ConfigError, PermanentError, RetryExhausted
from fsllm.meter import CostMeter
from fsllm.providers.fake import FakeProvider
from fsllm.types import Message


@pytest.fixture
def settings() -> Settings:
    return Settings(
        path=Path.FAKE,
        retry={"max_attempts": 3, "base_delay_s": 0.0, "jitter": "none"},
    )


class TestUniformRecord:
    def test_returns_a_completion_with_usage_and_zero_cost(self, settings: Settings) -> None:
        result = llm_call("hello", provider=FakeProvider(), settings=settings, meter=CostMeter())
        assert result.text.startswith("[fake:")
        assert result.path == "fake"
        assert result.provider == "fake"
        assert result.usage.output_tokens > 0
        assert result.cost_usd == 0.0
        assert result.attempts == 1

    def test_is_deterministic(self, settings: Settings) -> None:
        a = llm_call("same prompt", provider=FakeProvider(), settings=settings, meter=CostMeter())
        b = llm_call("same prompt", provider=FakeProvider(), settings=settings, meter=CostMeter())
        assert a.text == b.text

    def test_str_of_a_completion_is_its_text(self, settings: Settings) -> None:
        result = llm_call("hi", provider=FakeProvider(), settings=settings, meter=CostMeter())
        assert str(result) == result.text


class TestPromptForms:
    def test_accepts_a_bare_string(self, settings: Settings) -> None:
        fake = FakeProvider()
        llm_call("hi", provider=fake, settings=settings, meter=CostMeter())
        assert fake.calls[0] == [Message("user", "hi")]

    def test_accepts_message_objects(self, settings: Settings) -> None:
        fake = FakeProvider()
        turns = [Message("user", "a"), Message("assistant", "b"), Message("user", "c")]
        llm_call(turns, provider=fake, settings=settings, meter=CostMeter())
        assert fake.calls[0] == turns

    def test_accepts_openai_style_dicts(self, settings: Settings) -> None:
        fake = FakeProvider()
        llm_call(
            [{"role": "user", "content": "a"}],
            provider=fake,
            settings=settings,
            meter=CostMeter(),
        )
        assert fake.calls[0] == [Message("user", "a")]

    def test_system_is_prepended(self, settings: Settings) -> None:
        fake = FakeProvider()
        llm_call("q", system="be terse", provider=fake, settings=settings, meter=CostMeter())
        assert fake.calls[0][0] == Message("system", "be terse")

    def test_empty_prompt_is_rejected(self, settings: Settings) -> None:
        with pytest.raises(ConfigError):
            llm_call([], provider=FakeProvider(), settings=settings, meter=CostMeter())


class TestRetryIntegration:
    def test_transient_failures_are_retried_and_counted(self, settings: Settings) -> None:
        fake = FakeProvider(fail_times=2)
        result = llm_call("hi", provider=fake, settings=settings, meter=CostMeter())
        assert result.attempts == 3
        assert len(fake.calls) == 3

    def test_exhaustion_surfaces_as_retry_exhausted(self, settings: Settings) -> None:
        fake = FakeProvider(fail_times=99)
        with pytest.raises(RetryExhausted):
            llm_call("hi", provider=fake, settings=settings, meter=CostMeter())
        assert len(fake.calls) == 3

    def test_permanent_failure_is_not_retried(self, settings: Settings) -> None:
        fake = FakeProvider(fail_permanently=True)
        with pytest.raises(PermanentError):
            llm_call("hi", provider=fake, settings=settings, meter=CostMeter())
        assert len(fake.calls) == 1

    def test_a_failed_call_is_not_recorded_in_the_ledger(self, settings: Settings) -> None:
        meter = CostMeter()
        with pytest.raises(PermanentError):
            llm_call(
                "hi", provider=FakeProvider(fail_permanently=True), settings=settings, meter=meter
            )
        assert meter.calls == 0


class TestBudgetGate:
    def test_records_each_call(self, settings: Settings) -> None:
        meter = CostMeter()
        for _ in range(3):
            llm_call("hi", provider=FakeProvider(), settings=settings, meter=meter)
        assert meter.calls == 3

    def test_refuses_before_the_provider_is_touched(self) -> None:
        """The gate must fire before the request, not after the bill."""
        frontier = Settings(path=Path.FRONTIER, frontier={"model": "claude-opus-5"})
        fake = FakeProvider()
        meter = CostMeter(limit_usd=0.000_001)
        with pytest.raises(BudgetExceeded):
            llm_call(
                "an expensive question",
                provider=fake,
                settings=frontier,
                meter=meter,
                max_tokens=4096,
            )
        assert fake.calls == []  # nothing was sent
        assert meter.calls == 0

    def test_local_path_is_free_so_the_gate_never_fires(self) -> None:
        local = Settings(path=Path.LOCAL)
        meter = CostMeter(limit_usd=0.0)
        result = llm_call("hi", provider=FakeProvider(), settings=local, meter=meter)
        assert result.cost_usd == 0.0


class TestPathSelection:
    def test_frontier_path_prices_the_call(self) -> None:
        frontier = Settings(path=Path.FRONTIER, frontier={"model": "claude-haiku-4-5"})
        meter = CostMeter()
        fake = FakeProvider(script=["a reply"])
        result = llm_call("hi", provider=fake, settings=frontier, meter=meter, max_tokens=100)
        # Priced at haiku rates: $1/MTok in, $5/MTok out.
        expected = (result.usage.input_tokens * 1.0 + result.usage.output_tokens * 5.0) / 1e6
        assert result.cost_usd == pytest.approx(expected)
        assert result.cost_usd > 0

    def test_per_call_path_override(self) -> None:
        local = Settings(path=Path.LOCAL)
        result = llm_call(
            "hi", path="fake", provider=FakeProvider(), settings=local, meter=CostMeter()
        )
        assert result.path == "fake"

    def test_tolerates_a_path_set_without_validation(self) -> None:
        """`model_copy` skips validation and leaves `path` a bare str."""
        unvalidated = Settings(path=Path.LOCAL).model_copy(update={"path": "fake"})
        assert isinstance(unvalidated.path, str)
        result = llm_call("hi", provider=FakeProvider(), settings=unvalidated, meter=CostMeter())
        assert result.path == "fake"

    def test_unknown_frontier_model_refuses_to_guess_a_price(self) -> None:
        frontier = Settings(path=Path.FRONTIER, frontier={"model": "claude-imaginary-9"})
        with pytest.raises(KeyError):
            llm_call("hi", provider=FakeProvider(), settings=frontier, meter=CostMeter())
