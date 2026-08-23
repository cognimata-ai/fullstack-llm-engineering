"""The free path: Ollama over its OpenAI-compatible endpoint.

Adapted from ``jamwithai/production-agentic-rag-course`` (MIT),
``src/services/ollama/client.py``. What we changed: the error classification
below (the source raises the SDK's exceptions straight through, so nothing
downstream can tell a 429 from a 400), the normalised usage record, and
``num_ctx`` passthrough so Part 05 can make the context budget bind for real.

Ollama serves the OpenAI wire format at ``/v1``, so this adapter also works
unchanged against llama.cpp's server, vLLM and LM Studio -- which is why the
setting is called ``base_url`` and not ``ollama_url``.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from fsllm.caching import CachePolicy
from fsllm.errors import PermanentError, TransientError
from fsllm.providers.base import check_tool_turns, split_system
from fsllm.tools import ToolSpec, decode_arguments, encode_tool_choice, encode_tools
from fsllm.types import FinishReason, Message, ProviderResult, ToolCall, Usage

_FINISH: dict[str, FinishReason] = {
    "stop": "stop",
    "length": "length",
    "tool_calls": "tool_use",
    "content_filter": "refusal",
}


class OllamaProvider:
    """OpenAI-compatible local server adapter."""

    name = "ollama"

    def __init__(
        self,
        *,
        base_url: str = "http://localhost:11434/v1",
        api_key: str = "ollama",
        timeout_s: float = 120.0,
        num_ctx: int | None = None,
    ) -> None:
        from openai import OpenAI

        self._client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout_s, max_retries=0)
        self._num_ctx = num_ctx
        self.base_url = base_url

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
    ) -> ProviderResult:
        # max_retries=0 above is not an oversight. The SDK has its own retry
        # loop, and letting both ladders run means the observed attempt count
        # is a lie and the effective backoff is the product of two policies.
        # One ladder, ours, in fsllm.retry.
        import openai

        check_tool_turns(messages)
        system, rest = split_system(messages)
        payload: list[dict[str, Any]] = []
        if system:
            payload.append({"role": "system", "content": system})
        payload.extend(_encode_turn(m) for m in rest)

        kwargs: dict[str, Any] = {
            "model": model,
            "messages": payload,
            "max_tokens": max_tokens,
        }
        if tools:
            kwargs["tools"] = encode_tools(tools, wire="openai")
            choice = encode_tool_choice(tool_choice, wire="openai", tools=tools)
            if choice is not None:
                kwargs["tool_choice"] = choice
        if output_schema is not None:
            # Ollama implements the OpenAI `json_schema` response format. Older
            # local servers only understand `{"type": "json_object"}`, which
            # constrains the output to *some* JSON and not to yours -- worth
            # knowing when a schema appears to be ignored rather than rejected.
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "output", "strict": True, "schema": output_schema},
            }
        if temperature is not None:
            kwargs["temperature"] = temperature
        if seed is not None:
            kwargs["seed"] = seed
        if stop:
            kwargs["stop"] = stop
        if timeout_s is not None:
            kwargs["timeout"] = timeout_s
        if self._num_ctx is not None:
            # Ollama-specific; ignored by other OpenAI-compatible servers.
            kwargs["extra_body"] = {"options": {"num_ctx": self._num_ctx}}

        try:
            response = self._client.chat.completions.create(**kwargs)
        except openai.APIConnectionError as exc:
            raise TransientError(
                f"cannot reach {self.base_url} -- is `ollama serve` running?",
                provider=self.name,
            ) from exc
        except openai.APIStatusError as exc:
            raise self._classify(exc) from exc

        first = response.choices[0]
        raw_usage = response.usage
        usage = Usage(
            input_tokens=getattr(raw_usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(raw_usage, "completion_tokens", 0) or 0,
        )
        return ProviderResult(
            text=first.message.content or "",
            model=response.model or model,
            usage=usage,
            finish_reason=_FINISH.get(first.finish_reason or "", "unknown"),
            tool_calls=_decode_tool_calls(first.message),
            raw=response,
        )

    def _classify(self, exc: Any) -> Exception:
        """Map an HTTP status onto the retry ladder's two categories."""
        status = getattr(exc, "status_code", None)
        retry_after = _retry_after_seconds(getattr(exc, "response", None))
        if status == 429 or (status is not None and status >= 500):
            return TransientError(
                f"{self.name} returned {status}",
                provider=self.name,
                status_code=status,
                retry_after_s=retry_after,
            )
        if status == 404:
            return PermanentError(
                f"model not found on {self.base_url} -- try `ollama pull <model>`",
                provider=self.name,
                status_code=404,
            )
        return PermanentError(
            f"{self.name} returned {status}: {exc}", provider=self.name, status_code=status
        )


def _retry_after_seconds(response: Any) -> float | None:
    """Read a ``Retry-After`` header, tolerating its absence and its junk."""
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if raw is None:
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        # The header may be an HTTP-date rather than a delta-seconds. Falling
        # back to the computed backoff is safer than parsing it wrong.
        return None


def _encode_turn(message: Message) -> dict[str, Any]:
    """One message in the OpenAI wire format, tool metadata included."""
    if message.role == "tool":
        return {
            "role": "tool",
            "tool_call_id": message.tool_call_id,
            "content": message.content,
        }
    turn: dict[str, Any] = {"role": message.role, "content": message.content}
    if message.tool_calls:
        # `arguments` goes back as a JSON *string*, which is how it arrived.
        turn["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": call.raw_arguments
                    if call.raw_arguments is not None
                    else json.dumps(call.arguments),
                },
            }
            for call in message.tool_calls
        ]
    return turn


def _decode_tool_calls(message: Any) -> tuple[ToolCall, ...]:
    """Pull tool calls off an OpenAI-shaped message, arguments decoded."""
    raw_calls = getattr(message, "tool_calls", None) or ()
    out: list[ToolCall] = []
    for call in raw_calls:
        function = getattr(call, "function", None)
        if function is None:
            continue
        arguments, unparsed = decode_arguments(getattr(function, "arguments", None))
        out.append(
            ToolCall(
                id=getattr(call, "id", "") or "",
                name=getattr(function, "name", "") or "",
                arguments=arguments,
                raw_arguments=unparsed,
            )
        )
    return tuple(out)
