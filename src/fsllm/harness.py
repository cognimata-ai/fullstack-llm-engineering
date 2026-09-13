"""``llm_call()`` -- the facade the whole curriculum is written against.

One function. It picks the provider from a single environment variable, runs the
retry ladder, reserves and records against the cost meter, and returns the same
:class:`~fsllm.types.Completion` record whichever path served the request.

Authored here. Every repository in the audited pool shows the local/frontier
substitution as a manual edit -- change the client, change the base URL, change
the model string, hope the usage fields line up. None of them wraps it, so
none of them can report cost across both paths or retry either one.

    >>> from fsllm import llm_call
    >>> r = llm_call("Name one failure mode of naive RAG.")   # doctest: +SKIP
    >>> r.text, r.cost_usd, r.usage.total_tokens              # doctest: +SKIP

The ordering inside is deliberate:

1. Resolve settings, path and model.
2. Reserve worst-case cost with the meter -- **before** any network traffic, so
   a budget breach costs nothing.
3. Run the ladder.
4. Price the real usage and record it.

Reserving after the call would make the gate a report.

From Part 31 the call can be streamed, and that adds one rule to the ladder:
**the commit point precedes the retry**. The first piece of text handed to
``on_text`` is the moment the caller may have shown somebody an answer, and a
re-sent request streams its answer from the first word again. So the ladder
retries freely up to that piece and never after it.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any

from fsllm.caching import CachePolicy
from fsllm.config import Path, Settings, get_settings
from fsllm.errors import ConfigError, ProviderError, StreamInterrupted
from fsllm.meter import CostMeter, session_meter
from fsllm.pricing import cost_usd, estimate_tokens, spec_for
from fsllm.providers import Provider, get_provider
from fsllm.retry import RetryPolicy, retry_call
from fsllm.tools import ToolSpec
from fsllm.types import Completion, Message, Usage

PromptLike = str | Sequence[Message] | Sequence[dict[str, str]]


def _as_messages(prompt: PromptLike, system: str | None) -> list[Message]:
    """Accept a bare string, Message objects, or OpenAI-style dicts."""
    if isinstance(prompt, str):
        messages = [Message("user", prompt)]
    else:
        messages = [
            item if isinstance(item, Message) else Message(item["role"], item["content"])  # type: ignore[arg-type]
            for item in prompt
        ]
    if system is not None:
        messages = [Message("system", system), *messages]
    if not messages:
        raise ConfigError("llm_call() needs at least one message")
    return messages


def _policy(settings: Settings) -> RetryPolicy:
    r = settings.retry
    return RetryPolicy(
        max_attempts=r.max_attempts,
        base_delay_s=r.base_delay_s,
        max_delay_s=r.max_delay_s,
        multiplier=r.multiplier,
        jitter=r.jitter,  # type: ignore[arg-type]
        respect_retry_after=r.respect_retry_after,
        max_retry_after_s=r.max_retry_after_s,
    )


def _worst_case_usd(messages: list[Message], model: str, max_tokens: int, path: str) -> float:
    """Price the most expensive outcome of the pending call.

    Prompt as measured, plus the full ``max_tokens`` at the output rate. Output
    length is unknown until the response arrives, and a gate that assumes short
    answers is not a gate.
    """
    prompt_tokens = sum(estimate_tokens(m.content) for m in messages)
    usage = Usage(input_tokens=prompt_tokens, output_tokens=max_tokens)
    return cost_usd(model, usage, path=path)


def llm_call(
    prompt: PromptLike,
    *,
    system: str | None = None,
    model: str | None = None,
    path: Path | str | None = None,
    max_tokens: int | None = None,
    temperature: float | None = None,
    seed: int | None = None,
    stop: list[str] | None = None,
    timeout_s: float | None = None,
    tools: Sequence[ToolSpec] | None = None,
    tool_choice: str | None = None,
    output_schema: dict[str, Any] | None = None,
    cache: CachePolicy | None = None,
    meter: CostMeter | None = None,
    tag: str | None = None,
    provider: Provider | None = None,
    settings: Settings | None = None,
    on_text: Callable[[str], None] | None = None,
) -> Completion:
    """Call a model on whichever path is configured, and account for it.

    Args:
        prompt: A string, a sequence of :class:`~fsllm.types.Message`, or a
            sequence of ``{"role": ..., "content": ...}`` dicts.
        system: Prepended as a system turn.
        model: Override the path's configured model.
        path: Override ``FSLLM_PATH`` for this call.
        max_tokens: Output cap. Defaults to the frontier setting on the paid
            path and to the local model spec otherwise.
        temperature: Sampling temperature. **Rejected by current Claude models**
            -- see :mod:`fsllm.providers.frontier`.
        seed: Local path only.
        stop: Stop sequences.
        timeout_s: Per-request timeout.
        tools: Tools to offer, as :class:`~fsllm.tools.ToolSpec`. Encoded per
            provider on the way out; chosen calls come back on
            ``Completion.tool_calls`` with arguments already decoded.
        tool_choice: ``"auto"``, ``"none"``, ``"required"``, or a tool name.
        output_schema: A JSON Schema the reply must satisfy. Sent as
            ``output_config.format`` on the frontier path and as
            ``response_format`` locally. Constraining the shape is not the same
            as validating it -- use :func:`fsllm.structured.call_structured`
            when you need a Python object you can rely on.
        cache: Where to place prompt-cache breakpoints. Frontier path only --
            the local path has no cache to address, so the policy is accepted
            and does nothing, and ``usage.cache_read_tokens`` stays 0, which is
            the truth rather than a silence.
        meter: Meter to gate and record against. Defaults to the session meter.
        tag: Label recorded in the ledger, e.g. ``"part-04/exercise-2"``.
        provider: Inject an adapter directly, bypassing path selection. This is
            how tests drive the harness without touching the environment.
        settings: Inject settings, likewise.
        on_text: Called with each piece of text as the model produces it, which
            makes the call streamed. Joining every piece gives
            ``Completion.text``, and ``Completion.first_text_s`` records when the
            first one arrived. Tool calls are assembled from their fragments and
            never handed to it.

    Returns:
        A :class:`~fsllm.types.Completion`.

    Raises:
        BudgetExceeded: Before the request is sent, when it would breach the cap.
        RetryExhausted: Every attempt raised a transient error.
        StreamInterrupted: A provider failure after text had already been handed
            to ``on_text``. Never retried: see the module docstring.
        ProviderError: A non-retryable provider failure.
        ConfigError: The request is invalid for the chosen model or path.
    """
    settings = settings or get_settings()
    # Normalise both sources through the enum. `settings.path` is usually already
    # a Path, but `Settings.model_copy(update={"path": "frontier"})` skips
    # validation and leaves a bare str behind -- a very easy thing to reach for
    # in a notebook, and it would otherwise fail deep inside pricing lookup.
    resolved_path = Path(path) if path is not None else Path(settings.path)

    if model is None:
        model = {
            Path.FRONTIER: settings.frontier.model,
            Path.LOCAL: settings.local.model,
            Path.FAKE: "fake-echo",
        }[resolved_path]

    if max_tokens is None:
        max_tokens = (
            settings.frontier.max_tokens
            if resolved_path is Path.FRONTIER
            else spec_for(model, path=resolved_path.value).max_output_tokens
        )

    messages = _as_messages(prompt, system)
    meter = meter if meter is not None else session_meter()

    # Gate first. Nothing has been sent yet, so a breach here costs nothing.
    meter.reserve(
        _worst_case_usd(messages, model, max_tokens, resolved_path.value),
        tag=tag,
    )

    if provider is None:
        scoped = settings if path is None else settings.model_copy(update={"path": resolved_path})
        provider = get_provider(scoped)

    delivered: list[str] = []
    first_at: list[float] = []
    started = time.perf_counter()

    def emit(piece: str) -> None:
        # The first piece handed over is the commit point. From here the caller
        # may have shown somebody text, and nothing may be sent again.
        if not piece:
            return
        if not first_at:
            first_at.append(time.perf_counter() - started)
        delivered.append(piece)
        if on_text is not None:
            on_text(piece)

    streaming: dict[str, Any] = {} if on_text is None else {"on_text": emit}
    try:
        result, attempts = retry_call(
            lambda: provider.complete(
                messages,
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                seed=seed,
                stop=stop,
                timeout_s=timeout_s,
                tools=tools,
                tool_choice=tool_choice,
                output_schema=output_schema,
                cache=cache,
                **streaming,
            ),
            policy=_policy(settings),
            committed=lambda: bool(delivered),
        )
    except ProviderError as exc:
        if not delivered or isinstance(exc, StreamInterrupted):
            raise
        raise StreamInterrupted(
            f"the stream failed after {len(delivered)} piece(s) of text had been "
            f"delivered, so it was not retried: {exc}",
            provider=exc.provider,
            delivered="".join(delivered),
            deltas=len(delivered),
            cause=exc,
        ) from exc
    elapsed = time.perf_counter() - started

    completion = Completion(
        text=result.text,
        model=result.model,
        provider=provider.name,
        path=resolved_path.value,
        usage=result.usage,
        cost_usd=cost_usd(result.model, result.usage, path=resolved_path.value),
        latency_s=elapsed,
        attempts=attempts,
        finish_reason=result.finish_reason,
        tool_calls=result.tool_calls,
        raw=result.raw,
        first_text_s=first_at[0] if first_at else None,
    )
    meter.record(completion, tag=tag)
    return completion
