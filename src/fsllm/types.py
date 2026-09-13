"""The uniform records every provider must produce.

The point of the harness is that a local 1B model and Claude Opus 5 come back
wearing the same shape. Everything downstream in the curriculum -- the cost
meter, the eval harnesses in Part 11, the trace spans in Part 26 -- reads these
records and never a provider-native response.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

Role = Literal["system", "user", "assistant", "tool"]


@dataclass(frozen=True, slots=True)
class ToolCall:
    """A tool the model asked to run, normalised across providers.

    The two wire formats disagree about almost everything here. OpenAI nests the
    call under ``message.tool_calls[].function`` and hands back ``arguments`` as
    a **JSON string**; Anthropic emits a ``tool_use`` content block whose
    ``input`` is already a decoded object. Downstream code should never have to
    know which, so the adapters decode into this shape and the ``id`` is
    whatever that provider needs echoed back with the result.

    Attributes:
        id: Provider-issued identifier. Must be returned verbatim on the
            matching tool result or the provider rejects the follow-up turn.
        name: Tool name.
        arguments: Decoded arguments. **Not validated** -- the model is free to
            emit a string where the schema said number, and finding that out is
            :mod:`fsllm.structured`'s job, not the adapter's.
        raw_arguments: The undecoded text, kept when a provider sent a string
            that failed to parse. A tool call that arrives as broken JSON is a
            real and common failure, and discarding the text would leave nothing
            to put in a repair prompt.
    """

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    raw_arguments: str | None = None


@dataclass(frozen=True, slots=True)
class Message:
    """One turn of a conversation.

    ``tool_calls`` is populated on an assistant turn the model ended by asking
    for a tool; ``tool_call_id`` marks a ``"tool"`` turn carrying that tool's
    result. Both default to empty, so every message written before tools existed
    still means exactly what it meant.
    """

    role: Role
    content: str
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None

    def to_dict(self) -> dict[str, str]:
        """The plain ``{role, content}`` form. Tool metadata is dropped.

        Adapters must not use this for a turn carrying tool metadata -- each
        provider needs its own encoding, and silently flattening a tool result
        into prose is how a conversation stops making sense two turns later.
        """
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


def tool_result(call: ToolCall | str, content: str) -> Message:
    """A turn carrying what a tool returned.

    Args:
        call: The :class:`ToolCall` being answered, or its bare id.
        content: The result, already serialised. Tools return objects; the wire
            takes text. Serialise with ``json.dumps`` rather than ``str()`` so
            the model reads JSON instead of a Python repr.
    """
    return Message(
        "tool",
        content,
        tool_call_id=call.id if isinstance(call, ToolCall) else call,
    )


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
    tool_calls: tuple[ToolCall, ...] = ()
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
            This counts *transport* attempts only. A schema repair sends a
            different request, so it is counted separately -- see
            :class:`fsllm.structured.Structured`.
        finish_reason: Why generation stopped.
        tool_calls: Tools the model asked for, normalised. Empty unless
            ``tools`` was passed and the model chose to use one.
        raw: The provider-native response, kept for the escape hatch.
        first_text_s: Seconds from the start of the ladder to the first piece of
            text handed to ``on_text``, retries and sleeps before it included.
            ``None`` when the call was not streamed: a caller that is not
            streamed sees nothing until the end, so the moment does not exist.
            Added in Part 31; Part 27's :func:`fsllm.latency.absent` had found
            time to first token recorded nowhere.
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
    tool_calls: tuple[ToolCall, ...] = ()
    raw: Any = field(default=None, repr=False, compare=False)
    first_text_s: float | None = None

    @property
    def wants_tool(self) -> bool:
        """Whether the model ended its turn asking for a tool."""
        return bool(self.tool_calls)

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
        tools = " tools=" + ",".join(c.name for c in self.tool_calls) if self.tool_calls else ""
        streamed = f" first text {self.first_text_s:.2f}s" if self.first_text_s is not None else ""
        return (
            f"[{self.path}:{self.provider}/{self.model}] "
            f"{self.usage.prompt_tokens} in -> {self.usage.output_tokens} out{cached} "
            f"${self.cost_usd:.6f} {self.latency_s:.2f}s{streamed}{retried}{tools}"
        )
