"""An offline provider that behaves like a real one.

Re-authored in English from the ``FakeProvider`` pattern in
``Haozhe-Xing/agent_learning`` (MIT), whose canned responses are Chinese-only.

It exists so the test suite and CI run with no key, no network and no model
download, and so a notebook can demonstrate the *shape* of a call on a laptop
in a plane. Two properties make it more than a stub:

* **Deterministic.** The reply is derived from a hash of the request, so the
  same prompt returns the same text on every machine and in every CI run.
  A committed notebook output stays true.
* **Programmably hostile.** It can be told to fail the first *n* attempts with
  a transient error, or to advertise a ``Retry-After``. That is how the retry
  ladder is tested against something that behaves like a rate limiter rather
  than against a mock that only counts calls.
"""

from __future__ import annotations

import hashlib
from collections import deque
from collections.abc import Iterable

from fsllm.errors import PermanentError, TransientError
from fsllm.pricing import estimate_tokens
from fsllm.providers.base import split_system
from fsllm.types import Message, ProviderResult, Usage

_WORDS = (
    "retrieval",
    "context",
    "token",
    "budget",
    "latency",
    "eval",
    "chunk",
    "agent",
    "trace",
    "cache",
)


def _canned_reply(prompt: str, model: str) -> str:
    """A stable, prompt-derived sentence. Deterministic across machines."""
    digest = hashlib.sha256(f"{model}\x00{prompt}".encode()).digest()
    picks = [_WORDS[b % len(_WORDS)] for b in digest[:4]]
    return f"[fake:{model}] {' '.join(picks)}."


class FakeProvider:
    """Offline stand-in for a real provider.

    Args:
        script: Replies to hand out in order, ahead of the deterministic ones.
            Useful for pinning a notebook to exact prose.
        fail_times: Raise :class:`~fsllm.errors.TransientError` this many times
            before the first success, resetting per :meth:`complete` sequence.
        retry_after_s: Advertise this delay on the transient failures.
        fail_permanently: Raise :class:`~fsllm.errors.PermanentError` instead,
            to prove the ladder does not retry it.
        latency_s: Fake think time, in case you want the meter to see one.
    """

    name = "fake"

    def __init__(
        self,
        script: Iterable[str] | None = None,
        *,
        fail_times: int = 0,
        retry_after_s: float | None = None,
        fail_permanently: bool = False,
        latency_s: float = 0.0,
    ) -> None:
        self._script: deque[str] = deque(script or ())
        self._remaining_failures = fail_times
        self._retry_after_s = retry_after_s
        self._fail_permanently = fail_permanently
        self._latency_s = latency_s
        self.calls: list[list[Message]] = []
        """Every request the provider saw, in order. Assert against it in tests."""

    def complete(
        self,
        messages: list[Message],
        *,
        model: str,
        max_tokens: int,
        temperature: float | None = None,
        seed: int | None = None,
        stop: list[str] | None = None,
        timeout_s: float | None = None,
    ) -> ProviderResult:
        self.calls.append(list(messages))

        if self._fail_permanently:
            raise PermanentError(
                "fake permanent failure (400)", provider=self.name, status_code=400
            )
        if self._remaining_failures > 0:
            self._remaining_failures -= 1
            raise TransientError(
                "fake rate limit (429)",
                provider=self.name,
                status_code=429,
                retry_after_s=self._retry_after_s,
            )

        if self._latency_s:  # pragma: no cover - only used interactively
            import time

            time.sleep(self._latency_s)

        system, rest = split_system(messages)
        prompt = "\n".join(m.content for m in rest)
        text = self._script.popleft() if self._script else _canned_reply(prompt, model)

        prompt_tokens = estimate_tokens((system or "") + prompt)
        output_tokens = min(estimate_tokens(text), max_tokens)
        return ProviderResult(
            text=text,
            model=model,
            usage=Usage(input_tokens=prompt_tokens, output_tokens=output_tokens),
            finish_reason="length" if output_tokens >= max_tokens else "stop",
            raw={"fake": True, "system": system, "messages": [m.to_dict() for m in rest]},
        )
