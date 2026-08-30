"""Exception hierarchy for the harness.

The split that matters is :class:`TransientError` versus :class:`PermanentError`.
Every provider adapter is responsible for classifying its own SDK's failures into
one of the two before they reach :mod:`fsllm.retry`, because the retry ladder
refuses to guess: an unclassified exception is never retried.

That refusal is deliberate. Retrying a 400 wastes money and latency to receive
the same 400 four times; retrying a 429 is the whole point of having a ladder.
Silently retrying everything is the common bug, and it is expensive.
"""

from __future__ import annotations


class FsllmError(Exception):
    """Base class for everything this package raises."""


class ConfigError(FsllmError):
    """Settings are missing, contradictory, or unsupported by the chosen model."""


class ExtractError(FsllmError):
    """A document could not be read at all -- wrong format, or damaged.

    Distinct from a *bad* extraction, which is not an exception: an extractor
    that returns garbage has succeeded at its job and failed at the task, and
    that difference is what :mod:`fsllm.ingest.quality` exists to judge. This is
    raised only when there is nothing to judge.
    """


class ProviderError(FsllmError):
    """A call to a provider failed.

    Args:
        message: Human-readable description.
        provider: Provider name (``"ollama"``, ``"anthropic"``, ``"fake"``).
        status_code: HTTP status, when the failure carried one.
        retry_after_s: Server-advertised delay from a ``Retry-After`` header.
    """

    def __init__(
        self,
        message: str,
        *,
        provider: str = "unknown",
        status_code: int | None = None,
        retry_after_s: float | None = None,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.status_code = status_code
        self.retry_after_s = retry_after_s


class TransientError(ProviderError):
    """Failed for a reason that may not recur: 429, 5xx, timeout, connection reset.

    Worth retrying after a backoff.
    """


class PermanentError(ProviderError):
    """Failed for a reason that will recur identically: 400, 401, 403, 404, 413.

    Retrying is pure waste, so the ladder re-raises on the first occurrence.
    """


class RefusalError(PermanentError):
    """The model declined the request.

    This is not an HTTP error. Claude Opus 5 and Fable 5 return HTTP 200 with
    ``stop_reason == "refusal"`` and no usable content, so code that only checks
    the status code reads a refusal as a successful empty answer.
    """

    def __init__(
        self,
        message: str,
        *,
        provider: str = "anthropic",
        category: str | None = None,
    ) -> None:
        super().__init__(message, provider=provider)
        self.category = category


class BudgetExceeded(FsllmError):
    """The pending call would push cumulative spend past the configured budget.

    Raised *before* the request is sent, so the money is never spent. The
    reservation uses a worst-case estimate; see :mod:`fsllm.meter`.
    """

    def __init__(self, *, spent_usd: float, estimate_usd: float, limit_usd: float) -> None:
        super().__init__(
            f"budget would be exceeded: spent ${spent_usd:.4f} "
            f"+ estimate ${estimate_usd:.4f} > limit ${limit_usd:.4f}"
        )
        self.spent_usd = spent_usd
        self.estimate_usd = estimate_usd
        self.limit_usd = limit_usd


class RetryExhausted(FsllmError):
    """Every attempt in the ladder failed. The final provider error is the cause."""

    def __init__(self, attempts: int, last_error: BaseException) -> None:
        super().__init__(f"all {attempts} attempts failed; last error: {last_error}")
        self.attempts = attempts
        self.last_error = last_error
