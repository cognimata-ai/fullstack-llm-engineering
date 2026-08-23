"""The contract every provider adapter implements.

An adapter has exactly two jobs beyond making the call:

1. Return a :class:`~fsllm.types.ProviderResult` -- normalised text, model,
   usage and finish reason. Cost, latency and attempt count are the facade's
   business, not the adapter's.
2. Classify its own SDK's failures into
   :class:`~fsllm.errors.TransientError` or
   :class:`~fsllm.errors.PermanentError`. The retry ladder will not guess, and
   an unclassified exception is never retried.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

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
    ) -> ProviderResult:
        """Perform one attempt. Must raise a classified
        :class:`~fsllm.errors.ProviderError` on failure."""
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
