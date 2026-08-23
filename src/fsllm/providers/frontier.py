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

from typing import Any

from fsllm.errors import ConfigError, PermanentError, RefusalError, TransientError
from fsllm.pricing import FRONTIER_MODELS, spec_for
from fsllm.providers.base import split_system
from fsllm.types import FinishReason, Message, ProviderResult, Usage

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
    ) -> ProviderResult:
        import anthropic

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

        system, rest = split_system(messages)
        if not rest:
            raise ConfigError("the Messages API needs at least one non-system turn")

        kwargs: dict[str, Any] = {
            "model": model,
            "max_tokens": min(max_tokens, spec.max_output_tokens),
            "messages": [m.to_dict() for m in rest],
        }
        if system:
            kwargs["system"] = system
        if temperature is not None:
            kwargs["temperature"] = temperature
        if stop:
            kwargs["stop_sequences"] = stop
        if self._adaptive_thinking and spec.supports_adaptive_thinking:
            kwargs["thinking"] = {"type": "adaptive"}
        if self._effort and spec.supports_effort:
            kwargs["output_config"] = {"effort": self._effort}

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

        try:
            response = client.create(**kwargs)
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
            raw=response,
        )

    def _classify(self, exc: Any) -> Exception:
        status = getattr(exc, "status_code", None)
        retry_after = _retry_after_seconds(getattr(exc, "response", None))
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
