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
from collections.abc import Callable, Sequence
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
        on_text: Callable[[str], None] | None = None,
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

        if on_text is not None:
            return self._stream(kwargs, model=model, on_text=on_text)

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

    def _stream(
        self, kwargs: dict[str, Any], *, model: str, on_text: Callable[[str], None]
    ) -> ProviderResult:
        """One attempt with ``stream=True``, handing each text delta over as it arrives.

        A tool call arrives as fragments -- the id and name once, the arguments
        a few characters at a time, all keyed by the call's ``index`` -- and means
        nothing until it is reassembled, so fragments are collected and never
        handed to ``on_text``.

        Two more things differ from the plain call, and both are about failure. The
        server can report an error *inside* a stream that already answered 200,
        which the SDK raises as a bare ``openai.APIError`` -- neither a status
        error nor a connection error, so the plain call's two handlers would let
        it escape unclassified and it would never be retried even before the
        first word. And a connection can break mid-body, which the SDK does not
        wrap while a stream is being iterated. Both are classified here.
        """
        import httpx2
        import openai

        request = {**kwargs, "stream": True, "stream_options": {"include_usage": True}}
        parts: list[str] = []
        finish = ""
        served = ""
        raw_usage: Any = None
        chunks = 0
        calls: dict[int, dict[str, str]] = {}
        try:
            stream: Any = self._client.chat.completions.create(**request)
            for chunk in stream:
                chunks += 1
                served = chunk.model or served
                if chunk.usage is not None:
                    raw_usage = chunk.usage
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                delta = choice.delta
                piece = delta.content if delta is not None else None
                if piece:
                    parts.append(piece)
                    on_text(piece)
                for fragment in (delta.tool_calls or ()) if delta is not None else ():
                    slot = calls.setdefault(fragment.index, {"id": "", "name": "", "arguments": ""})
                    slot["id"] = slot["id"] or (fragment.id or "")
                    if fragment.function is not None:
                        slot["name"] = slot["name"] or (fragment.function.name or "")
                        slot["arguments"] += fragment.function.arguments or ""
                if choice.finish_reason:
                    finish = choice.finish_reason
        except openai.APIConnectionError as exc:
            raise TransientError(
                f"cannot reach {self.base_url} -- is `ollama serve` running?",
                provider=self.name,
            ) from exc
        except openai.APIStatusError as exc:
            raise self._classify(exc) from exc
        except openai.APIError as exc:
            raise _classify_stream_error(exc, provider=self.name) from exc
        except httpx2.TransportError as exc:
            raise TransientError(
                f"the stream from {self.base_url} broke off: {exc}", provider=self.name
            ) from exc

        usage = Usage(
            input_tokens=getattr(raw_usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(raw_usage, "completion_tokens", 0) or 0,
        )
        tool_calls: list[ToolCall] = []
        for index in sorted(calls):
            slot = calls[index]
            arguments, unparsed = decode_arguments(slot["arguments"] or None)
            tool_calls.append(
                ToolCall(
                    id=slot["id"], name=slot["name"], arguments=arguments, raw_arguments=unparsed
                )
            )
        return ProviderResult(
            text="".join(parts),
            model=served or model,
            usage=usage,
            finish_reason=_FINISH.get(finish, "unknown"),
            tool_calls=tuple(tool_calls),
            raw={"streamed": True, "chunks": chunks},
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


_TRANSIENT_STREAM_ERRORS = frozenset(
    {
        "rate_limit_exceeded",
        "rate_limit_error",
        "overloaded",
        "overloaded_error",
        "server_error",
        "api_error",
        "timeout",
    }
)


def _classify_stream_error(exc: Any, *, provider: str) -> Exception:
    """Classify an error reported inside a stream, where there is no status to read.

    The status line said 200 before the error was written, so the only evidence
    left is the error object's own ``type`` or ``code``. A value this function
    does not recognise is permanent -- the rule :mod:`fsllm.retry` already keeps
    for any failure nobody classified.
    """
    kind = getattr(exc, "type", None) or getattr(exc, "code", None)
    message = getattr(exc, "message", None) or str(exc)
    if kind in _TRANSIENT_STREAM_ERRORS:
        return TransientError(f"{provider} stream reported {kind}: {message}", provider=provider)
    return PermanentError(
        f"{provider} stream reported {kind or 'an error'}: {message}", provider=provider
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
