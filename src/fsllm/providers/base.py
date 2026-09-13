"""The contract every provider adapter implements.

An adapter has exactly two jobs beyond making the call:

1. Return a :class:`~fsllm.types.ProviderResult` -- normalised text, model,
   usage, finish reason and any tool calls, with the arguments already decoded.
   Cost, latency and attempt count are the facade's business, not the adapter's.
   Whether the arguments *validate* is nobody's business here: an adapter that
   raises on a bad argument denies the caller the one thing that fixes it, which
   is showing the model its own mistake (see :mod:`fsllm.structured`).
2. Classify its own SDK's failures into
   :class:`~fsllm.errors.TransientError` or
   :class:`~fsllm.errors.PermanentError`. The retry ladder will not guess, and
   an unclassified exception is never retried.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Protocol, runtime_checkable

from fsllm.caching import CachePolicy
from fsllm.errors import ConfigError
from fsllm.tools import ToolSpec
from fsllm.types import Message, ProviderResult


@runtime_checkable
class Provider(Protocol):
    """Structural type for a provider adapter."""

    name: str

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
        tools: Sequence[ToolSpec] | None = None,
        tool_choice: str | None = None,
        output_schema: dict[str, Any] | None = None,
        cache: CachePolicy | None = None,
        on_text: Callable[[str], None] | None = None,
    ) -> ProviderResult:
        """Perform one attempt. Must raise a classified
        :class:`~fsllm.errors.ProviderError` on failure.

        With ``on_text``, hand each piece of text to it as it arrives, so that
        joining the pieces gives ``ProviderResult.text`` exactly."""
        ...


def split_system(messages: list[Message]) -> tuple[str | None, list[Message]]:
    """Peel leading system turns off, joined with blank lines.

    The Anthropic Messages API takes the system prompt as a top-level field
    rather than a message, so the adapter needs it separated. Ollama's
    OpenAI-compatible endpoint does not, but doing the split in one place keeps
    the two adapters honest about receiving the same input.
    """
    system_parts = [m.content for m in messages if m.role == "system"]
    rest = [m for m in messages if m.role != "system"]
    return ("\n\n".join(system_parts) if system_parts else None), rest


def check_tool_turns(messages: Sequence[Message]) -> None:
    """Refuse a conversation whose tool results do not answer a tool call.

    Both providers reject an orphan tool result, and both do it with a message
    about content-block ordering rather than about the missing call. Catching it
    here costs nothing and names the actual problem: an id that was never
    issued, or a tool result appended without the assistant turn that asked
    for it.

    Raises:
        ConfigError: A ``"tool"`` turn has no id, or its id matches no preceding
            tool call.
    """
    issued: set[str] = set()
    for message in messages:
        if message.role == "assistant":
            issued.update(call.id for call in message.tool_calls)
            continue
        if message.role != "tool":
            continue
        if not message.tool_call_id:
            raise ConfigError(
                "a tool result needs the id of the call it answers; "
                "build it with fsllm.tool_result(call, ...)"
            )
        if message.tool_call_id not in issued:
            raise ConfigError(
                f"tool result {message.tool_call_id!r} answers a call that was "
                "never made. Append the assistant turn carrying the tool call "
                "before the result -- the provider needs both halves."
            )
