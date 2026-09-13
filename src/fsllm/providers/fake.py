"""An offline provider that behaves like a real one.

Re-authored in English from the ``FakeProvider`` pattern in
``Haozhe-Xing/agent_learning`` (MIT), whose canned responses are Chinese-only.

It exists so the test suite and CI run with no key, no network and no model
download, and so a notebook can demonstrate the *shape* of a call on a laptop
in a plane. Three properties make it more than a stub:

* **Deterministic.** The reply is derived from a hash of the request, so the
  same prompt returns the same text on every machine and in every CI run.
  A committed notebook output stays true.
* **Programmably hostile.** It can be told to fail the first *n* attempts with
  a transient error, or to advertise a ``Retry-After``. That is how the retry
  ladder is tested against something that behaves like a rate limiter rather
  than against a mock that only counts calls.
* **Schema-aware, and optionally schema-*breaking*.** Given an
  ``output_schema`` it synthesises a valid instance; given ``invalid_times`` it
  breaks the schema that many times first. The second half is the point: the
  validate-and-repair loop in :mod:`fsllm.structured` needs a model that gets
  it wrong before it gets it right, and hiring a weak one to do that on demand
  is neither cheap nor reproducible.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from typing import Any

from fsllm.caching import CachePolicy
from fsllm.errors import PermanentError, TransientError
from fsllm.pricing import estimate_tokens
from fsllm.providers.base import check_tool_turns, split_system
from fsllm.tools import ToolSpec
from fsllm.types import FinishReason, Message, ProviderResult, ToolCall, Usage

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


def _digest(prompt: str, model: str) -> bytes:
    return hashlib.sha256(f"{model}\x00{prompt}".encode()).digest()


def _canned_reply(prompt: str, model: str) -> str:
    """A stable, prompt-derived sentence. Deterministic across machines."""
    picks = [_WORDS[b % len(_WORDS)] for b in _digest(prompt, model)[:4]]
    return f"[fake:{model}] {' '.join(picks)}."


def synthesize(schema: dict[str, Any], seed: bytes, *, valid: bool = True) -> Any:
    """Build a deterministic instance of a JSON Schema.

    Covers the subset a tool argument or a structured output actually uses:
    objects, arrays, strings, numbers, integers, booleans and enums. Unknown
    keywords are ignored rather than guessed at.

    Args:
        schema: The schema to satisfy.
        seed: Bytes driving the (deterministic) choices.
        valid: When ``False``, deliberately violate the schema -- a string where
            a number was asked for, an enum value that is not in the enum, and
            a required property left out. This is how the repair loop gets
            something to repair without paying a real model to misbehave.
    """
    kind = schema.get("type")
    if "enum" in schema:
        options = schema["enum"]
        if not valid:
            return "not-a-valid-enum-member"
        return options[seed[0] % len(options)] if options else None
    if kind == "object":
        properties: dict[str, Any] = schema.get("properties", {})
        required = list(schema.get("required", properties.keys()))
        out: dict[str, Any] = {}
        for index, (key, sub) in enumerate(properties.items()):
            if not valid and key in required and index == len(properties) - 1:
                continue  # drop the last required field
            out[key] = synthesize(sub, seed[index + 1 :] + seed, valid=valid)
        return out
    if kind == "array":
        item = schema.get("items", {"type": "string"})
        return [synthesize(item, seed[1:] + seed, valid=valid)]
    if kind in {"number", "integer"}:
        if not valid:
            return "twelve"  # the classic: a number arrives as a word
        # Respect the bounds. A synthesiser that ignores `minimum`/`maximum`
        # emits instances the schema rejects, which turns every constrained
        # field into a phantom repair and makes the fake useless for the loop
        # it exists to exercise.
        low = schema.get("minimum", schema.get("exclusiveMinimum", 0) + 1)
        high = schema.get("maximum", schema.get("exclusiveMaximum", low + 99) - 1)
        if high < low:
            low, high = high, low
        span = int(high) - int(low) + 1
        value = int(low) + (seed[0] % max(1, span))
        return value if kind == "integer" else value + 0.5 if value + 0.5 <= high else float(value)
    if kind == "boolean":
        return bool(seed[0] % 2) if valid else "yes"
    if kind == "string":
        # A string cannot violate `type: string`. Strings are broken through
        # `enum` and `required`, both handled above.
        return _WORDS[seed[0] % len(_WORDS)]
    return None


_DELTA = re.compile(r"\s*\S+")


def split_deltas(text: str) -> tuple[str, ...]:
    """The pieces the fake hands to ``on_text``: a word at a time, whitespace in front.

    Joining them gives the text back exactly, newlines and runs of spaces
    included -- the property Part 29's cached replay path did not have, because
    it split on whitespace and rejoined with single spaces.
    """
    pieces = _DELTA.findall(text)
    tail = text[len("".join(pieces)) :]
    return (*pieces, tail) if tail else tuple(pieces)


class FakeProvider:
    """Offline stand-in for a real provider.

    Args:
        script: Replies to hand out in order, ahead of the deterministic ones.
            Useful for pinning a notebook to exact prose.
        tool_script: Tool calls to hand out in order. Each entry is one turn's
            worth: a single :class:`~fsllm.types.ToolCall`, a list of them for a
            parallel turn, or ``None`` for a turn that answers in prose.
        fail_times: Raise :class:`~fsllm.errors.TransientError` this many times
            before the first success, resetting per :meth:`complete` sequence.
        retry_after_s: Advertise this delay on the transient failures.
        fail_permanently: Raise :class:`~fsllm.errors.PermanentError` instead,
            to prove the ladder does not retry it.
        invalid_times: Violate ``output_schema`` this many times before
            producing a valid instance. Models the weak model that needs to be
            shown its own error before it complies.
        latency_s: Fake think time, in case you want the meter to see one.
        interrupt_after: Make a failure arrive *during* generation: after this
            many pieces of text have been handed to ``on_text``, raise a
            :class:`~fsllm.errors.TransientError`. A caller that did not stream
            sees an ordinary transient failure, which the ladder retries; a
            caller that did has already been handed the pieces.
        interrupt_times: How many calls the interruption applies to.
        delta_latency_s: Fake time between streamed pieces, so a front end can
            be watched rendering progressively.
    """

    name = "fake"

    def __init__(
        self,
        script: Iterable[str] | None = None,
        *,
        tool_script: Iterable[ToolCall | Sequence[ToolCall] | None] | None = None,
        fail_times: int = 0,
        retry_after_s: float | None = None,
        fail_permanently: bool = False,
        invalid_times: int = 0,
        latency_s: float = 0.0,
        interrupt_after: int | None = None,
        interrupt_times: int = 1,
        delta_latency_s: float = 0.0,
    ) -> None:
        self._script: deque[str] = deque(script or ())
        self._tool_script: deque[ToolCall | Sequence[ToolCall] | None] = deque(tool_script or ())
        self._remaining_failures = fail_times
        self._retry_after_s = retry_after_s
        self._fail_permanently = fail_permanently
        self._remaining_invalid = invalid_times
        self._latency_s = latency_s
        self._interrupt_after = interrupt_after
        self._remaining_interrupts = interrupt_times if interrupt_after is not None else 0
        self._delta_latency_s = delta_latency_s
        self.calls: list[list[Message]] = []
        """Every request the provider saw, in order. Assert against it in tests."""
        self.tool_specs: list[list[ToolSpec]] = []
        """The tool list on every request, so a test can assert what was offered."""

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
        self.calls.append(list(messages))
        self.tool_specs.append(list(tools or ()))
        check_tool_turns(messages)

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
        digest = _digest(prompt, model)

        finish: FinishReason
        tool_calls = self._next_tool_calls(tools, tool_choice, digest)
        if tool_calls:
            text = ""
            finish = "tool_use"
        elif output_schema is not None:
            valid = self._remaining_invalid <= 0
            if not valid:
                self._remaining_invalid -= 1
            text = json.dumps(synthesize(output_schema, digest, valid=valid))
            finish = "stop"
        elif self._script:
            text = self._script.popleft()
            finish = "stop"
        else:
            text = _canned_reply(prompt, model)
            finish = "stop"

        prompt_tokens = estimate_tokens((system or "") + prompt)
        output_tokens = min(estimate_tokens(text) if text else 1, max_tokens)
        if output_tokens >= max_tokens and finish == "stop":
            finish = "length"
        if self._remaining_interrupts > 0:
            self._remaining_interrupts -= 1
            if on_text is not None:
                for piece in split_deltas(text)[: self._interrupt_after]:
                    on_text(piece)
            raise TransientError("fake overloaded_error during generation", provider=self.name)
        if on_text is not None:
            for piece in split_deltas(text):
                if self._delta_latency_s:  # pragma: no cover - only used interactively
                    import time

                    time.sleep(self._delta_latency_s)
                on_text(piece)
        return ProviderResult(
            text=text,
            model=model,
            usage=Usage(input_tokens=prompt_tokens, output_tokens=output_tokens),
            finish_reason=finish,
            tool_calls=tool_calls,
            raw={"fake": True, "system": system, "messages": [m.to_dict() for m in rest]},
        )

    def _next_tool_calls(
        self,
        tools: Sequence[ToolSpec] | None,
        tool_choice: str | None,
        digest: bytes,
    ) -> tuple[ToolCall, ...]:
        """Scripted calls first; otherwise only when the caller forced one."""
        if self._tool_script:
            entry = self._tool_script.popleft()
            if entry is None:
                return ()
            return (entry,) if isinstance(entry, ToolCall) else tuple(entry)
        if not tools or tool_choice in {None, "auto", "none"}:
            # Unforced, the fake answers in prose. Guessing which tool a real
            # model would have chosen is exactly the judgement it cannot make,
            # and a plausible-looking guess would make an eval read as if it
            # measured something.
            return ()
        chosen = (
            next((t for t in tools if t.name == tool_choice), None) or tools[digest[0] % len(tools)]
        )
        arguments = synthesize(chosen.parameters, digest)
        return (
            ToolCall(
                id=f"fake_{digest[:6].hex()}",
                name=chosen.name,
                arguments=arguments if isinstance(arguments, dict) else {},
            ),
        )
