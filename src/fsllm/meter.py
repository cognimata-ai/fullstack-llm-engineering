"""Session cost meter with a pre-call hard stop.

A meter that only *reports* spend tells you about the money after it is gone.
This one reserves before each call: it prices the worst case of the pending
request and refuses to send it if that would cross the limit. The refusal is a
:class:`~fsllm.errors.BudgetExceeded`, raised before any network traffic.

"Worst case" means the prompt as measured plus the full ``max_tokens`` at the
output rate, because output length is unknown until the response arrives and a
budget that assumes short answers is not a budget. The reservation is discarded
once the real usage lands, so the ledger reports actual spend and only the
gate is pessimistic.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

from fsllm.errors import BudgetExceeded
from fsllm.types import Completion, Usage


@dataclass(frozen=True, slots=True)
class CallRecord:
    """One completed call, as the meter saw it."""

    provider: str
    path: str
    model: str
    usage: Usage
    cost_usd: float
    latency_s: float
    attempts: int
    tag: str | None = None


@dataclass
class CostMeter:
    """Accumulates spend and refuses calls that would breach the limit.

    Thread-safe: the curriculum's agent parts fan out concurrent calls, and a
    budget that races is not a budget.

    Attributes:
        limit_usd: Hard ceiling. ``None`` disables the gate but not the ledger.
    """

    limit_usd: float | None = None
    _records: list[CallRecord] = field(default_factory=list, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    # -- gate ---------------------------------------------------------------
    def reserve(self, estimate_usd: float, *, tag: str | None = None) -> None:
        """Check a pending call against the limit.

        Args:
            estimate_usd: Worst-case cost of the call about to be sent.
            tag: Label used only in the error message.

        Raises:
            BudgetExceeded: Spending it would cross ``limit_usd``. Nothing is
                recorded and no request should be sent.
        """
        if self.limit_usd is None:
            return
        with self._lock:
            spent = self._spent_locked()
            if spent + estimate_usd > self.limit_usd:
                raise BudgetExceeded(
                    spent_usd=spent,
                    estimate_usd=estimate_usd,
                    limit_usd=self.limit_usd,
                )

    # -- ledger -------------------------------------------------------------
    def record(self, completion: Completion, *, tag: str | None = None) -> CallRecord:
        """Add a finished call to the ledger and return its record."""
        record = CallRecord(
            provider=completion.provider,
            path=completion.path,
            model=completion.model,
            usage=completion.usage,
            cost_usd=completion.cost_usd,
            latency_s=completion.latency_s,
            attempts=completion.attempts,
            tag=tag,
        )
        with self._lock:
            self._records.append(record)
        return record

    def _spent_locked(self) -> float:
        return sum(r.cost_usd for r in self._records)

    @property
    def spent_usd(self) -> float:
        with self._lock:
            return self._spent_locked()

    @property
    def remaining_usd(self) -> float | None:
        """``None`` when no limit is set. Never negative."""
        if self.limit_usd is None:
            return None
        return max(0.0, self.limit_usd - self.spent_usd)

    @property
    def calls(self) -> int:
        with self._lock:
            return len(self._records)

    @property
    def usage(self) -> Usage:
        """Token totals across every recorded call."""
        with self._lock:
            total = Usage()
            for r in self._records:
                total = total + r.usage
            return total

    @property
    def records(self) -> tuple[CallRecord, ...]:
        with self._lock:
            return tuple(self._records)

    def reset(self) -> None:
        """Clear the ledger. The limit is kept."""
        with self._lock:
            self._records.clear()

    def summary(self) -> str:
        """A one-line session report, the kind that belongs at the end of a notebook."""
        usage = self.usage
        limit = f" of ${self.limit_usd:.2f}" if self.limit_usd is not None else ""
        return (
            f"{self.calls} calls | {usage.prompt_tokens} in / {usage.output_tokens} out"
            f" | ${self.spent_usd:.4f}{limit}"
        )


_session_meter: CostMeter | None = None


def session_meter() -> CostMeter:
    """The process-wide meter that :func:`fsllm.llm_call` uses by default.

    Built lazily from ``FSLLM_BUDGET__LIMIT_USD`` on first use. Lazily, because
    constructing it at import time would read the environment before a notebook
    has had the chance to set it -- and a budget variable that is documented but
    silently ignored is worse than no budget variable at all.
    """
    global _session_meter
    if _session_meter is None:
        from fsllm.config import get_settings

        _session_meter = CostMeter(limit_usd=get_settings().budget.limit_usd)
    return _session_meter


def reset_session_meter() -> None:
    """Drop the process meter so the next call rebuilds it from current settings."""
    global _session_meter
    _session_meter = None


@contextmanager
def budget(limit_usd: float | None) -> Iterator[CostMeter]:
    """Run a block against a fresh meter with its own limit.

    The previous session meter is restored on exit, so a notebook cell that
    caps itself at fifty cents cannot leak that cap into the next cell.

    Example:
        >>> with budget(0.50) as meter:
        ...     ...  # calls here are gated at $0.50
        >>> meter.summary()  # doctest: +SKIP
    """
    global _session_meter
    previous = session_meter()
    scoped = CostMeter(limit_usd=limit_usd)
    _session_meter = scoped
    try:
        yield scoped
    finally:
        _session_meter = previous
