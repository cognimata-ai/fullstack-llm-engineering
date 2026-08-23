"""The retry ladder is the part most likely to be wrong, so it is tested hardest.

Time is injected, so these assertions are about the ladder's real arithmetic and
not about a mock's call count.
"""

from __future__ import annotations

import pytest

from fsllm.errors import PermanentError, RetryExhausted, TransientError
from fsllm.retry import RetryPolicy, backoff_delay, retry_call


class TestBackoffDelay:
    def test_grows_exponentially(self) -> None:
        policy = RetryPolicy(base_delay_s=1.0, multiplier=2.0, jitter="none")
        assert [backoff_delay(n, policy)[0] for n in (1, 2, 3, 4)] == [1.0, 2.0, 4.0, 8.0]

    def test_is_capped(self) -> None:
        policy = RetryPolicy(base_delay_s=1.0, multiplier=10.0, max_delay_s=5.0, jitter="none")
        assert backoff_delay(4, policy)[0] == 5.0

    def test_full_jitter_spans_zero_to_delay(self) -> None:
        """Full jitter samples the whole interval -- that is what decorrelates a herd."""
        policy = RetryPolicy(base_delay_s=2.0, multiplier=1.0, jitter="full")
        bounds: list[tuple[float, float]] = []

        def spy(lo: float, hi: float) -> float:
            bounds.append((lo, hi))
            return lo

        assert backoff_delay(1, policy, rand=spy)[0] == 0.0
        assert bounds == [(0.0, 2.0)]

    def test_equal_jitter_never_returns_zero(self) -> None:
        policy = RetryPolicy(base_delay_s=4.0, multiplier=1.0, jitter="equal")
        # Worst case for equal jitter is half the delay, never nothing at all.
        assert backoff_delay(1, policy, rand=lambda lo, hi: lo)[0] == 2.0

    def test_retry_after_overrides_backoff(self) -> None:
        policy = RetryPolicy(base_delay_s=1.0, jitter="none")
        delay, honoured = backoff_delay(3, policy, retry_after_s=0.25)
        assert (delay, honoured) == (0.25, True)

    def test_retry_after_is_capped(self) -> None:
        """A hostile or broken header must not park the process."""
        policy = RetryPolicy(max_retry_after_s=30.0, jitter="none")
        delay, honoured = backoff_delay(1, policy, retry_after_s=86_400.0)
        assert (delay, honoured) == (30.0, True)

    def test_retry_after_ignored_when_disabled(self) -> None:
        policy = RetryPolicy(base_delay_s=1.0, jitter="none", respect_retry_after=False)
        delay, honoured = backoff_delay(1, policy, retry_after_s=99.0)
        assert (delay, honoured) == (1.0, False)


class TestRetryCall:
    def test_returns_on_first_success(self, clock) -> None:
        result, attempts = retry_call(lambda: "ok", sleep=clock)
        assert (result, attempts) == ("ok", 1)
        assert clock.slept == []

    def test_retries_transient_then_succeeds(self, clock) -> None:
        calls = {"n": 0}

        def flaky() -> str:
            calls["n"] += 1
            if calls["n"] < 3:
                raise TransientError("429", status_code=429)
            return "ok"

        result, attempts = retry_call(
            flaky,
            policy=RetryPolicy(max_attempts=4, base_delay_s=1.0, jitter="none"),
            sleep=clock,
        )
        assert (result, attempts) == ("ok", 3)
        assert clock.slept == [1.0, 2.0]

    def test_never_retries_permanent(self, clock) -> None:
        calls = {"n": 0}

        def bad() -> str:
            calls["n"] += 1
            raise PermanentError("400", status_code=400)

        with pytest.raises(PermanentError):
            retry_call(bad, policy=RetryPolicy(max_attempts=5), sleep=clock)
        assert calls["n"] == 1
        assert clock.slept == []

    def test_never_retries_unclassified_exception(self, clock) -> None:
        """An adapter that forgot to classify must not get free retries."""
        calls = {"n": 0}

        def boom() -> str:
            calls["n"] += 1
            raise ValueError("some library exploded")

        with pytest.raises(ValueError):
            retry_call(boom, policy=RetryPolicy(max_attempts=5), sleep=clock)
        assert calls["n"] == 1

    def test_exhaustion_raises_with_cause(self, clock) -> None:
        def always() -> str:
            raise TransientError("529 overloaded", status_code=529)

        with pytest.raises(RetryExhausted) as excinfo:
            retry_call(always, policy=RetryPolicy(max_attempts=3, jitter="none"), sleep=clock)
        assert excinfo.value.attempts == 3
        assert isinstance(excinfo.value.last_error, TransientError)

    def test_does_not_sleep_after_the_final_attempt(self, clock) -> None:
        """The classic off-by-one: 3 attempts means 2 sleeps, not 3."""

        def always() -> str:
            raise TransientError("429", status_code=429)

        with pytest.raises(RetryExhausted):
            retry_call(
                always,
                policy=RetryPolicy(max_attempts=3, base_delay_s=1.0, jitter="none"),
                sleep=clock,
            )
        assert len(clock.slept) == 2

    def test_max_attempts_one_means_no_retry(self, clock) -> None:
        def always() -> str:
            raise TransientError("429")

        with pytest.raises(RetryExhausted):
            retry_call(always, policy=RetryPolicy(max_attempts=1), sleep=clock)
        assert clock.slept == []

    def test_honours_server_retry_after(self, clock) -> None:
        calls = {"n": 0}

        def rate_limited() -> str:
            calls["n"] += 1
            if calls["n"] == 1:
                raise TransientError("429", status_code=429, retry_after_s=7.0)
            return "ok"

        _, attempts = retry_call(
            rate_limited,
            policy=RetryPolicy(base_delay_s=1.0, jitter="none"),
            sleep=clock,
        )
        assert attempts == 2
        assert clock.slept == [7.0]

    def test_on_retry_callback_sees_each_failure(self, clock) -> None:
        seen = []

        def always() -> str:
            raise TransientError("429", retry_after_s=2.0)

        with pytest.raises(RetryExhausted):
            retry_call(
                always,
                policy=RetryPolicy(max_attempts=3),
                on_retry=seen.append,
                sleep=clock,
            )
        assert [e.attempt for e in seen] == [1, 2]
        assert all(e.honoured_retry_after for e in seen)


def test_policy_rejects_nonsense() -> None:
    with pytest.raises(ValueError):
        RetryPolicy(max_attempts=0)
    with pytest.raises(ValueError):
        RetryPolicy(multiplier=0.5)
