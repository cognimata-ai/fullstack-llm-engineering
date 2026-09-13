"""The paid path: the Anthropic Messages API.

Authored here. The audited pool reaches Claude through OpenAI-compatible shims
or through LangChain wrappers, and none of it handles the three things below,
each of which is a live failure on current models rather than a nicety.

**Sampling is gone.** ``temperature``, ``top_p`` and ``top_k`` are *removed* on
Claude Opus 5, Sonnet 5, Fable 5 and the Opus 4.7/4.8 family -- sending one
returns a 400. A dual-path harness that forwards its ``temperature`` knob to
both paths therefore works locally and fails on every frontier call. Rather
than drop the parameter silently, this adapter raises a
:class:`~fsllm.errors.ConfigError` naming ``effort`` as the replacement, because
a knob that is quietly ignored is worse than one that is refused.

**Refusal is an HTTP 200.** A policy decline comes back with status 200 and
``stop_reason == "refusal"``. Code that only inspects the status code reads it
as a successful empty answer. We raise :class:`~fsllm.errors.RefusalError`, and
opt into server-side fallbacks by default so the rescue happens inside the same
call.

**Thinking is configured, not budgeted.** ``budget_tokens`` is rejected with a
400 on every model this harness targets; the current form is
``thinking={"type": "adaptive"}`` with depth controlled by
``output_config.effort``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

from fsllm.caching import CachePolicy
from fsllm.errors import ConfigError, PermanentError, RefusalError, TransientError
from fsllm.pricing import FRONTIER_MODELS, spec_for
from fsllm.providers.base import check_tool_turns, split_system
from fsllm.tools import ToolSpec, encode_tool_choice, encode_tools
from fsllm.types import FinishReason, Message, ProviderResult, ToolCall, Usage

if TYPE_CHECKING:  # pragma: no cover - import cycle: tokens imports this module
    from fsllm.tokens import TokenCount

_FINISH: dict[str, FinishReason] = {
    "end_turn": "stop",
    "max_tokens": "length",
    "stop_sequence": "stop",
    "tool_use": "tool_use",
    "refusal": "refusal",
}

# The scalar `fallbacks: "default"` form pairs with this beta and no other;
# crossing the two forms is a 400.
_FALLBACK_BETA = "server-side-fallback-2026-07-01"

_TRANSIENT_TYPES = frozenset({"overloaded_error", "api_error", "rate_limit_error", "timeout_error"})
"""Error ``type`` values worth retrying, for a failure whose status says nothing.

An ``error`` event inside a stream arrives after the status line said 200.
Measured on ``anthropic`` 1.0.0: the SDK raises it as a base ``APIStatusError``
whose ``status_code`` is that 200, so a classifier keyed on the status reads a
mid-stream ``overloaded_error`` as permanent."""


class AnthropicProvider:
    """Anthropic Messages API adapter."""

    name = "anthropic"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        timeout_s: float = 120.0,
        effort: str | None = "medium",
        adaptive_thinking: bool = True,
        server_fallbacks: bool = True,
    ) -> None:
        import anthropic

        # max_retries=0: one retry ladder, ours. See the note in ollama.py.
        self._client = (
            anthropic.Anthropic(api_key=api_key, timeout=timeout_s, max_retries=0)
            if api_key
            else anthropic.Anthropic(timeout=timeout_s, max_retries=0)
        )
        self._effort = effort
        self._adaptive_thinking = adaptive_thinking
        self._server_fallbacks = server_fallbacks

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
        import anthropic
        import httpx2

        try:
            spec = spec_for(model, path="frontier")
        except KeyError:
            raise ConfigError(
                f"unknown frontier model {model!r}. Known: "
                f"{', '.join(sorted(FRONTIER_MODELS))}. Add it to fsllm.pricing "
                "with its rates -- an unpriced paid call makes the budget gate a no-op."
            ) from None

        if temperature is not None and not spec.supports_sampling:
            raise ConfigError(
                f"{model} does not accept `temperature` (the API returns 400). "
                "Sampling parameters were removed on Opus 4.7 and later. Control "
                "depth with `FSLLM_FRONTIER__EFFORT` instead, or use the local "
                "path where temperature is real."
            )
        if seed is not None:
            raise ConfigError(
                f"{model} has no seed parameter. Determinism on the frontier path "
                "is not available; pin behaviour with the local path or the fake provider."
            )

        check_tool_turns(messages)
        system, rest = split_system(messages)
        if not rest:
            raise ConfigError("the Messages API needs at least one non-system turn")

        kwargs: dict[str, Any] = {
            "model": model,
            "max_tokens": min(max_tokens, spec.max_output_tokens),
            "messages": _encode_turns(rest),
        }
        if system:
            # A cached system prompt has to be a *block*, because that is where
            # `cache_control` goes. A bare string cannot carry one.
            kwargs["system"] = (
                [{"type": "text", "text": system, "cache_control": cache.marker()}]
                if cache and cache.system
                else system
            )
        if temperature is not None:
            kwargs["temperature"] = temperature
        if stop:
            kwargs["stop_sequences"] = stop
        if self._adaptive_thinking and spec.supports_adaptive_thinking:
            kwargs["thinking"] = {"type": "adaptive"}

        # `effort` and `format` share one `output_config` object. Assigning it
        # twice drops whichever went first, silently -- the request succeeds and
        # one of the two settings simply never happened.
        output_config: dict[str, Any] = {}
        if self._effort and spec.supports_effort:
            output_config["effort"] = self._effort
        if output_schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": output_schema}
        if output_config:
            kwargs["output_config"] = output_config

        if tools:
            encoded = encode_tools(tools, wire="anthropic")
            if cache and cache.tools and encoded:
                # Tools render first, so a marker on the last one caches the
                # whole tool list. Sorting is the caller's job -- reordering
                # tools between requests invalidates everything.
                encoded[-1] = {**encoded[-1], "cache_control": cache.marker()}
            kwargs["tools"] = encoded
            choice = encode_tool_choice(tool_choice, wire="anthropic", tools=tools)
            if choice is not None:
                kwargs["tool_choice"] = choice

        use_beta = self._server_fallbacks and spec.supports_server_fallbacks
        if use_beta:
            kwargs["fallbacks"] = "default"
            kwargs["betas"] = [_FALLBACK_BETA]

        client = self._client.beta.messages if use_beta else self._client.messages
        if timeout_s is not None:
            client = (
                self._client.with_options(timeout=timeout_s).beta.messages
                if use_beta
                else self._client.with_options(timeout=timeout_s).messages
            )

        response: Any
        try:
            if on_text is None:
                response = client.create(**kwargs)
            else:
                with client.stream(**kwargs) as stream:
                    for piece in stream.text_stream:
                        if piece:
                            on_text(piece)
                    response = stream.get_final_message()
        except TypeError as exc:
            # The SDK raises a bare TypeError when it cannot resolve any
            # credential. Left unclassified it escapes the ladder as a stack
            # trace about HTTP headers, which names neither the cause nor the fix.
            if "authentication" not in str(exc).lower():
                raise
            raise ConfigError(
                "no Anthropic credentials found. Set ANTHROPIC_API_KEY in .env, "
                "run `ant auth login`, or use FSLLM_PATH=local for the free path."
            ) from exc
        except anthropic.APIConnectionError as exc:
            raise TransientError("could not reach the Anthropic API", provider=self.name) from exc
        except anthropic.APIStatusError as exc:
            raise self._classify(exc) from exc
        except httpx2.TransportError as exc:
            # A connection that breaks mid-body is not wrapped by the SDK while a
            # stream is being iterated. Left unclassified it would never be
            # retried -- and before the first delta, retrying is exactly right.
            raise TransientError(
                f"the stream from the Anthropic API broke off: {exc}", provider=self.name
            ) from exc

        # Order matters: check stop_reason before reading content. A refusal
        # carries no usable text, and stop_details is populated only here.
        if response.stop_reason == "refusal":
            details = getattr(response, "stop_details", None)
            raise RefusalError(
                "the model declined the request"
                + (f" ({details.category})" if details is not None else ""),
                provider=self.name,
                category=getattr(details, "category", None),
            )

        text = "".join(
            block.text for block in response.content if getattr(block, "type", None) == "text"
        )
        tool_calls = tuple(
            ToolCall(
                id=getattr(block, "id", "") or "",
                name=getattr(block, "name", "") or "",
                # Anthropic hands back a decoded object, not a JSON string.
                arguments=dict(getattr(block, "input", {}) or {}),
            )
            for block in response.content
            if getattr(block, "type", None) == "tool_use"
        )
        raw_usage = response.usage
        usage = Usage(
            input_tokens=raw_usage.input_tokens or 0,
            output_tokens=raw_usage.output_tokens or 0,
            cache_read_tokens=getattr(raw_usage, "cache_read_input_tokens", 0) or 0,
            cache_write_tokens=getattr(raw_usage, "cache_creation_input_tokens", 0) or 0,
        )
        return ProviderResult(
            text=text,
            # response.model, not `model`: with fallbacks enabled a refusal can
            # be rescued by a different model, and the ledger should say which
            # one actually billed.
            model=response.model or model,
            usage=usage,
            finish_reason=_FINISH.get(response.stop_reason or "", "unknown"),
            tool_calls=tool_calls,
            raw=response,
        )

    def count_tokens(
        self,
        messages: list[Message],
        *,
        model: str,
        system: str | None = None,
        tools: Sequence[ToolSpec] | None = None,
    ) -> TokenCount:
        """Exact prompt size from ``POST /v1/messages/count_tokens``.

        Counts what will actually be sent -- the system prompt and the tool
        definitions included, since both are prompt tokens and both are billed
        on every turn. Free, and a real round trip.
        """
        import anthropic

        kwargs: dict[str, Any] = {"model": model, "messages": _encode_turns(messages)}
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = encode_tools(tools, wire="anthropic")
        try:
            response = self._client.messages.count_tokens(**kwargs)
        except anthropic.APIConnectionError as exc:
            raise TransientError("could not reach the Anthropic API", provider=self.name) from exc
        except anthropic.APIStatusError as exc:
            raise self._classify(exc) from exc
        return TokenCount(int(response.input_tokens), exact=True, source="count_tokens")

    def _classify(self, exc: Any) -> Exception:
        status = getattr(exc, "status_code", None)
        retry_after = _retry_after_seconds(getattr(exc, "response", None))
        kind = getattr(exc, "type", None)
        if status is not None and status < 400:
            # An error event inside a stream: the status is the 200 the stream
            # opened with, so the event's own type is the only evidence left.
            if kind in _TRANSIENT_TYPES:
                return TransientError(
                    f"anthropic stream reported {kind}", provider=self.name, status_code=status
                )
            return PermanentError(
                f"anthropic stream reported {kind or 'an error'}: {exc}",
                provider=self.name,
                status_code=status,
            )
        # 429 rate limit, 500 api_error, 529 overloaded_error are the retryable
        # three. Everything else -- 400, 401, 403, 404, 413 -- recurs identically.
        if status == 429 or (status is not None and status >= 500):
            return TransientError(
                f"anthropic returned {status}: {getattr(exc, 'type', '')}",
                provider=self.name,
                status_code=status,
                retry_after_s=retry_after,
            )
        return PermanentError(
            f"anthropic returned {status}: {exc}", provider=self.name, status_code=status
        )


def _retry_after_seconds(response: Any) -> float | None:
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if raw is None:
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def _encode_turns(messages: list[Message]) -> list[dict[str, Any]]:
    """Encode turns as Anthropic content blocks.

    Two shape differences from the OpenAI wire format, and both bite:

    * A tool call is a ``tool_use`` **content block on the assistant turn**, not
      a sibling field. It has to be replayed alongside the text, or the follow-up
      turn refers to a call the API has no record of.
    * A tool result is a ``tool_result`` block on a **user** turn -- there is no
      ``"tool"`` role. Consecutive results are merged into one user turn, which
      the API requires and which is also what parallel tool use looks like.
    """
    out: list[dict[str, Any]] = []
    for message in messages:
        if message.role == "tool":
            block = {
                "type": "tool_result",
                "tool_use_id": message.tool_call_id,
                "content": message.content,
            }
            if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                out[-1]["content"].append(block)
            else:
                out.append({"role": "user", "content": [block]})
            continue

        if message.role == "assistant" and message.tool_calls:
            blocks: list[dict[str, Any]] = []
            if message.content:
                blocks.append({"type": "text", "text": message.content})
            blocks.extend(
                {"type": "tool_use", "id": call.id, "name": call.name, "input": call.arguments}
                for call in message.tool_calls
            )
            out.append({"role": "assistant", "content": blocks})
            continue

        out.append({"role": message.role, "content": message.content})
    return out
