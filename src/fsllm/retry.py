"""The retry ladder.

Authored from scratch. ``tenacity`` appears in zero of the 41 audited
repositories and not one of them retries an LLM call at all, so there was
nothing to adapt -- see ``THIRD_PARTY_NOTICES.md``.

Five rules, and every one of them is a bug in somebody's production code:

1. **Classify before you retry.** A 400 retried four times is a 400, four times
   as slowly. Only :class:`~fsllm.errors.TransientError` is retried; anything
   else -- including an exception the provider adapter failed to classify --
   propagates on the first occurrence.
2. **Bound the ladder.** ``max_attempts`` counts *total* attempts, not retries,
   so ``max_attempts=1`` means "try once, never retry" and cannot be misread.
3. **Jitter the backoff.** Without jitter, every client that hit the same rate
   limit at the same moment retries at the same moment. Full jitter --
   ``uniform(0, capped_delay)`` -- is the default because it is the variant that
   actually decorrelates the herd.
4. **Honour ``Retry-After``.** When the server states a delay it knows something
   the client does not. It overrides the computed backoff, capped by
   ``max_retry_after_s`` so a hostile or broken header cannot park the process
   for an hour.
5. **Never retry past the commit point.** A streamed call hands text over as it
   arrives. Once any has been handed over, a re-sent request would stream its
   answer from the first word again, underneath the half already shown.
   ``committed`` reports that moment, and after it the ladder re-raises instead
   of sleeping. Added in Part 31, when the harness began to stream.

``sleep`` and ``rand`` are injected so the tests exercise the real ladder
without real time passing. A retry policy verified only by a mock that asserts
"was called three times" is not verified.
"""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from fsllm.errors import RetryExhausted, TransientError

log = logging.getLogger("fsllm.retry")

Jitter = Literal["full", "equal", "none"]


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """How hard, and how patiently, to try again.

    Attributes:
        max_attempts: Total attempts including the first. ``1`` disables retry.
        base_delay_s: Delay before the second attempt, before jitter.
        max_delay_s: Ceiling on the computed exponential delay.
        multiplier: Exponential growth factor per attempt.
        jitter: ``"full"`` -> ``uniform(0, d)``; ``"equal"`` -> ``d/2 +
            uniform(0, d/2)``; ``"none"`` -> ``d`` (deterministic; for tests and
            teaching, not for a fleet).
        respect_retry_after: Whether a server-advertised delay wins.
        max_retry_after_s: Ceiling on a server-advertised delay.
    """

    max_attempts: int = 4
    base_delay_s: float = 0.5
    max_delay_s: float = 30.0
    multiplier: float = 2.0
    jitter: Jitter = "full"
    respect_retry_after: bool = True
    max_retry_after_s: float = 60.0

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if self.base_delay_s < 0 or self.max_delay_s < 0:
            raise ValueError("delays must be non-negative")
        if self.multiplier < 1:
            raise ValueError("multiplier must be >= 1")


@dataclass(frozen=True, slots=True)
class RetryEvent:
    """Handed to the ``on_retry`` callback just before the ladder sleeps."""

    attempt: int
    """1-based number of the attempt that just failed."""
    error: BaseException
    delay_s: float
    """What the ladder is about to sleep, jitter and Retry-After applied."""
    honoured_retry_after: bool


def backoff_delay(
    attempt: int,
    policy: RetryPolicy,
    *,
    retry_after_s: float | None = None,
    rand: Callable[[float, float], float] = random.uniform,
) -> tuple[float, bool]:
    """Compute the sleep before the next attempt.

    Args:
        attempt: 1-based number of the attempt that just failed. The first
            failure is ``1``, so the first backoff is ``base_delay_s``.
        policy: The ladder's configuration.
        retry_after_s: Server-advertised delay, if the response carried one.
        rand: Injected uniform sampler, so tests are deterministic.

    Returns:
        ``(delay_seconds, honoured_retry_after)``.
    """
    if policy.respect_retry_after and retry_after_s is not None and retry_after_s >= 0:
        return min(retry_after_s, policy.max_retry_after_s), True

    raw = policy.base_delay_s * (policy.multiplier ** (attempt - 1))
    capped = min(raw, policy.max_delay_s)

    if policy.jitter == "full":
        return rand(0.0, capped), False
    if policy.jitter == "equal":
        half = capped / 2
        return half + rand(0.0, half), False
    return capped, False


def retry_call[T](
    fn: Callable[[], T],
    *,
    policy: RetryPolicy | None = None,
    on_retry: Callable[[RetryEvent], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    rand: Callable[[float, float], float] = random.uniform,
    committed: Callable[[], bool] | None = None,
) -> tuple[T, int]:
    """Run ``fn``, retrying only :class:`~fsllm.errors.TransientError`.

    Args:
        fn: A zero-argument callable that performs one attempt.
        policy: Ladder configuration; a default :class:`RetryPolicy` if omitted.
        on_retry: Called with a :class:`RetryEvent` before each sleep.
        sleep: Injected sleeper.
        rand: Injected uniform sampler.
        committed: Asked after a transient failure. ``True`` means the attempt
            had already handed output to somebody, and the ladder re-raises
            rather than sending the request again.

    Returns:
        ``(result, attempts_made)``. ``attempts_made`` is ``1`` when the first
        attempt succeeded, and is recorded on every
        :class:`~fsllm.types.Completion` so a suspiciously slow call is
        traceable to the retries that caused it.

    Raises:
        RetryExhausted: Every attempt raised a transient error.
        TransientError: A transient failure after ``committed()`` became true,
            re-raised unchanged and never retried.
        Exception: Any non-transient error, re-raised unchanged from attempt 1.
    """
    policy = policy or RetryPolicy()
    last: BaseException | None = None

    for attempt in range(1, policy.max_attempts + 1):
        try:
            return fn(), attempt
        except TransientError as exc:
            last = exc
            if committed is not None and committed():
                raise
            # No sleep after the final attempt: it delays the exception and
            # buys nothing. This off-by-one is the most common bug in
            # hand-rolled ladders.
            if attempt == policy.max_attempts:
                break
            delay, honoured = backoff_delay(
                attempt, policy, retry_after_s=exc.retry_after_s, rand=rand
            )
            event = RetryEvent(
                attempt=attempt, error=exc, delay_s=delay, honoured_retry_after=honoured
            )
            log.warning(
                "attempt %d/%d failed (%s); sleeping %.2fs%s",
                attempt,
                policy.max_attempts,
                exc,
                delay,
                " [Retry-After]" if honoured else "",
            )
            if on_retry is not None:
                on_retry(event)
            sleep(delay)

    assert last is not None
    raise RetryExhausted(policy.max_attempts, last) from last
