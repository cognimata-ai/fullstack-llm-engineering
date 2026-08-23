"""The uniform records every provider must produce.

The point of the harness is that a local 1B model and Claude Opus 5 come back
wearing the same shape. Everything downstream in the curriculum -- the cost
meter, the eval harnesses in Part 11, the trace spans in Part 26 -- reads these
records and never a provider-native response.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

Role = Literal["system", "user", "assistant"]


@dataclass(frozen=True, slots=True)
class Message:
    """One turn of a conversation."""

    role: Role
    content: str

    def to_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


def user(content: str) -> Message:
    """Shorthand for a user turn."""
    return Message("user", content)


def assistant(content: str) -> Message:
    """Shorthand for an assistant turn."""
    return Message("assistant", content)


def system(content: str) -> Message:
    """Shorthand for a system turn."""
    return Message("system", content)


@dataclass(frozen=True, slots=True)
class Usage:
    """Token accounting, normalised across providers.

    The two cache fields are the reason this record exists in the form it does.
    Prompt caching is the highest-leverage cost technique in production and no
    repository in the audited pool reads ``cache_read_input_tokens`` off a
    response at all -- so a usage record that collapses cached and uncached
    input into one number cannot express the saving it is supposed to teach.

    Attributes:
        input_tokens: Uncached prompt tokens, billed at full input rate.
        output_tokens: Generated tokens.
        cache_read_tokens: Prompt tokens served from cache (~0.1x input rate).
        cache_write_tokens: Prompt tokens written to cache (~1.25x input rate).
    """

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    @property
    def prompt_tokens(self) -> int:
        """Every token that went in, cached or not."""
        return self.input_tokens + self.cache_read_tokens + self.cache_write_tokens

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.output_tokens

    @property
    def cache_hit_rate(self) -> float:
        """Share of prompt tokens served from cache. ``0.0`` when nothing went in."""
        return self.cache_read_tokens / self.prompt_tokens if self.prompt_tokens else 0.0

    def __add__(self, other: Usage) -> Usage:
        if not isinstance(other, Usage):
            return NotImplemented
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
        )


FinishReason = Literal["stop", "length", "tool_use", "refusal", "unknown"]


@dataclass(frozen=True, slots=True)
class ProviderResult:
    """What a provider adapter returns. Cost and timing are added by the facade."""

    text: str
    model: str
    usage: Usage
    finish_reason: FinishReason = "unknown"
    raw: Any = field(default=None, repr=False, compare=False)


@dataclass(frozen=True, slots=True)
class Completion:
    """The uniform record :func:`fsllm.llm_call` returns.

    Attributes:
        text: The assistant's reply.
        model: The model that actually served the request. On the frontier path
            with server-side fallbacks enabled this can differ from the model
            requested, which is exactly why it is recorded rather than assumed.
        provider: ``"ollama"``, ``"anthropic"`` or ``"fake"``.
        path: The dual-path selector that produced it -- ``"local"``,
            ``"frontier"`` or ``"fake"``.
        usage: Normalised token counts.
        cost_usd: Computed from :mod:`fsllm.pricing`. Always ``0.0`` locally,
            which is the honest number and the point of the free path.
        latency_s: Wall clock for the whole ladder, retries and sleeps included.
        attempts: How many requests were actually sent. ``1`` means no retry.
        finish_reason: Why generation stopped.
        raw: The provider-native response, kept for the escape hatch.
    """

    text: str
    model: str
    provider: str
    path: str
    usage: Usage
    cost_usd: float
    latency_s: float
    attempts: int = 1
    finish_reason: FinishReason = "unknown"
    raw: Any = field(default=None, repr=False, compare=False)

    def __str__(self) -> str:
        return self.text

    def summary(self) -> str:
        """One line fit for a notebook cell or a log."""
        cached = (
            f" cache {self.usage.cache_read_tokens}r/{self.usage.cache_write_tokens}w"
            if self.usage.cache_read_tokens or self.usage.cache_write_tokens
            else ""
        )
        retried = f" attempts={self.attempts}" if self.attempts > 1 else ""
        return (
            f"[{self.path}:{self.provider}/{self.model}] "
            f"{self.usage.prompt_tokens} in -> {self.usage.output_tokens} out{cached} "
            f"${self.cost_usd:.6f} {self.latency_s:.2f}s{retried}"
        )
