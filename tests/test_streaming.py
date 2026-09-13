"""Streaming through the facade, and the commit point it adds to the retry ladder.

Every test here is offline. The SDK-level tests drive the real ``anthropic`` and
``openai`` clients through a mock transport, so the SSE parsing -- and the
exception each SDK raises for a failure *inside* a stream -- are the SDKs' own
rather than a stub's idea of them. That is where both findings live: ``anthropic``
raises a mid-stream ``overloaded_error`` with ``status_code == 200``, and
``openai`` raises a bare ``APIError`` that neither of the plain call's handlers
catches.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import httpx2
import pytest

from fsllm import llm_call
from fsllm.config import Path, Settings
from fsllm.errors import (
    PermanentError,
    ProviderError,
    RetryExhausted,
    StreamInterrupted,
    TransientError,
)
from fsllm.meter import CostMeter
from fsllm.providers.fake import FakeProvider, split_deltas
from fsllm.retry import RetryPolicy, retry_call
from fsllm.serve import replay
from fsllm.tools import ToolSpec
from fsllm.types import Message, ProviderResult, ToolCall, Usage

FAST = {"max_attempts": 3, "base_delay_s": 0.0, "jitter": "none"}


@pytest.fixture
def settings() -> Settings:
    return Settings(path=Path.FAKE, retry=FAST)


def stream(prompt: str, settings: Settings, provider: Any, **kwargs: Any) -> tuple[list[str], Any]:
    pieces: list[str] = []
    completion = llm_call(
        prompt,
        provider=provider,
        settings=settings,
        meter=kwargs.pop("meter", CostMeter()),
        on_text=pieces.append,
        **kwargs,
    )
    return pieces, completion


# --- the fake's pieces ----------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    ["", "one", "a  b\nc ", "  leading", "tab\tseparated", "Two things:\n  - a\n  - b\n"],
)
def test_split_deltas_gives_the_text_back_exactly(text: str) -> None:
    assert "".join(split_deltas(text)) == text


def test_every_piece_but_a_trailing_one_carries_a_word() -> None:
    pieces = split_deltas("Two things:\n  - the lead time\n  - the certification\n")
    assert all(piece.strip() for piece in pieces[:-1])
    assert pieces[-1] == "\n"


def test_the_pieces_keep_what_part_29s_cached_replay_destroyed() -> None:
    answer = "Two things:\n  - the lead time\n  - the certification"
    assert "".join(split_deltas(answer)) == answer
    assert "".join(replay(answer)) != answer


# --- the facade, streamed -----------------------------------------------------------


def test_the_pieces_join_to_the_completion_text(settings: Settings) -> None:
    pieces, completion = stream("hello there", settings, FakeProvider())
    assert len(pieces) > 1
    assert "".join(pieces) == completion.text


def test_streaming_does_not_change_the_answer(settings: Settings) -> None:
    _, streamed = stream("same prompt", settings, FakeProvider())
    plain = llm_call("same prompt", provider=FakeProvider(), settings=settings, meter=CostMeter())
    assert streamed.text == plain.text
    assert streamed.usage == plain.usage


def test_first_text_is_recorded_only_when_streamed(settings: Settings) -> None:
    _, streamed = stream("hi", settings, FakeProvider())
    plain = llm_call("hi", provider=FakeProvider(), settings=settings, meter=CostMeter())
    assert streamed.first_text_s is not None
    assert 0.0 <= streamed.first_text_s <= streamed.latency_s
    assert plain.first_text_s is None
    assert "first text" in streamed.summary()
    assert "first text" not in plain.summary()


def test_a_tool_turn_streams_no_text(settings: Settings) -> None:
    call = ToolCall(id="c1", name="lookup", arguments={"q": "x"})
    pieces, completion = stream("look it up", settings, FakeProvider(tool_script=[call]))
    assert pieces == []
    assert completion.first_text_s is None
    assert completion.tool_calls == (call,)


def test_an_empty_reply_streams_nothing(settings: Settings) -> None:
    pieces, completion = stream("say nothing", settings, FakeProvider(script=[""]))
    assert pieces == []
    assert completion.text == ""
    assert completion.first_text_s is None


# --- the commit point -----------------------------------------------------------------


def test_a_failure_during_generation_is_retried_when_nothing_was_streamed(
    settings: Settings,
) -> None:
    fake = FakeProvider(interrupt_after=2)
    completion = llm_call("hello there", provider=fake, settings=settings, meter=CostMeter())
    assert completion.attempts == 2
    assert len(fake.calls) == 2


def test_a_failure_before_the_first_piece_is_still_retried(settings: Settings) -> None:
    fake = FakeProvider(interrupt_after=0, interrupt_times=2)
    pieces, completion = stream("hello there", settings, fake)
    assert completion.attempts == 3
    assert "".join(pieces) == completion.text


def test_a_failure_after_the_first_piece_is_never_retried(settings: Settings) -> None:
    fake = FakeProvider(interrupt_after=2)
    pieces: list[str] = []
    with pytest.raises(StreamInterrupted) as caught:
        llm_call(
            "hello there",
            provider=fake,
            settings=settings,
            meter=CostMeter(),
            on_text=pieces.append,
        )
    error = caught.value
    assert len(fake.calls) == 1
    assert len(pieces) == 2
    assert error.delivered == "".join(pieces)
    assert error.deltas == 2
    assert error.transient is True
    assert isinstance(error.cause, TransientError)
    assert error.provider == "fake"


def test_without_the_commit_point_the_screen_shows_two_answers() -> None:
    """What rule 5 prevents, reproduced with the ladder the facade used to run."""
    fake = FakeProvider(interrupt_after=2)
    shown: list[str] = []
    result, attempts = retry_call(
        lambda: fake.complete(
            [Message("user", "hello there")],
            model="fake-echo",
            max_tokens=64,
            on_text=shown.append,
        ),
        policy=RetryPolicy(max_attempts=3, base_delay_s=0.0, jitter="none"),
    )
    screen = "".join(shown)
    assert attempts == 2
    assert screen != result.text
    assert screen == "".join(split_deltas(result.text)[:2]) + result.text


def test_exhausting_the_ladder_before_the_first_piece_is_still_exhaustion(
    settings: Settings,
) -> None:
    fake = FakeProvider(interrupt_after=0, interrupt_times=5)
    with pytest.raises(RetryExhausted):
        stream("hello there", settings, fake)


class _EmitsThenFails:
    """A provider that streams two words and then raises what it is given."""

    name = "scripted"

    def __init__(self, error: ProviderError, emit: int = 2) -> None:
        self.error = error
        self.emit = emit
        self.calls = 0

    def complete(
        self, messages: list[Message], *, on_text: Callable[[str], None] | None = None, **_: Any
    ) -> ProviderResult:
        self.calls += 1
        if on_text is not None:
            for piece in ("The ", "answer ")[: self.emit]:
                on_text(piece)
        raise self.error


def test_a_permanent_failure_after_delivery_is_reported_as_an_interruption(
    settings: Settings,
) -> None:
    provider = _EmitsThenFails(PermanentError("refused", provider="scripted", status_code=400))
    with pytest.raises(StreamInterrupted) as caught:
        stream("q", settings, provider)
    assert caught.value.transient is False
    assert caught.value.delivered == "The answer "
    assert caught.value.status_code == 400


def test_a_permanent_failure_before_delivery_is_not_wrapped(settings: Settings) -> None:
    provider = _EmitsThenFails(PermanentError("refused", provider="scripted"), emit=0)
    with pytest.raises(PermanentError) as caught:
        stream("q", settings, provider)
    assert not isinstance(caught.value, StreamInterrupted)
    assert provider.calls == 1


def test_a_callback_that_raises_is_not_a_provider_failure(settings: Settings) -> None:
    class ClientGone(Exception):
        pass

    def gone(_: str) -> None:
        raise ClientGone

    fake = FakeProvider()
    with pytest.raises(ClientGone):
        llm_call("hi", provider=fake, settings=settings, meter=CostMeter(), on_text=gone)
    assert len(fake.calls) == 1


def test_an_interrupted_stream_records_nothing(settings: Settings) -> None:
    meter = CostMeter()
    with pytest.raises(StreamInterrupted):
        stream("hello there", settings, FakeProvider(interrupt_after=1), meter=meter)
    assert len(meter.records) == 0


# --- the ladder's fifth rule ------------------------------------------------------------


def test_retry_call_reraises_once_committed() -> None:
    slept: list[float] = []
    events: list[object] = []

    def attempt() -> str:
        raise TransientError("overloaded", provider="t")

    with pytest.raises(TransientError):
        retry_call(
            attempt,
            policy=RetryPolicy(max_attempts=4, base_delay_s=1.0, jitter="none"),
            sleep=slept.append,
            on_retry=events.append,
            committed=lambda: True,
        )
    assert slept == []
    assert events == []


def test_retry_call_retries_until_committed() -> None:
    state = {"n": 0}

    def attempt() -> str:
        state["n"] += 1
        raise TransientError("overloaded", provider="t")

    with pytest.raises(TransientError):
        retry_call(
            attempt,
            policy=RetryPolicy(max_attempts=5, base_delay_s=0.0, jitter="none"),
            sleep=lambda _: None,
            committed=lambda: state["n"] >= 2,
        )
    assert state["n"] == 2


# --- the frontier adapter, with a stub client -------------------------------------------


class _StubStream:
    def __init__(self, pieces: list[str], message: Any) -> None:
        self.text_stream = iter(pieces)
        self._message = message

    def get_final_message(self) -> Any:
        return self._message


class _StubMessages:
    def __init__(self, pieces: list[str], message: Any) -> None:
        self.pieces = pieces
        self.message = message
        self.stream_kwargs: dict[str, Any] | None = None
        self.create_kwargs: dict[str, Any] | None = None

    @contextmanager
    def stream(self, **kwargs: Any) -> Iterator[_StubStream]:
        self.stream_kwargs = kwargs
        yield _StubStream(self.pieces, self.message)

    def create(self, **kwargs: Any) -> Any:
        self.create_kwargs = kwargs
        return self.message


def _message(text: str) -> Any:
    return SimpleNamespace(
        stop_reason="end_turn",
        model="claude-opus-5",
        content=[SimpleNamespace(type="text", text=text)],
        usage=SimpleNamespace(
            input_tokens=11,
            output_tokens=3,
            cache_read_input_tokens=0,
            cache_creation_input_tokens=0,
        ),
    )


@pytest.fixture
def frontier() -> Any:
    from fsllm.providers.frontier import AnthropicProvider

    return AnthropicProvider(api_key="test-key-not-real", server_fallbacks=False)


def test_frontier_streams_through_the_same_request(frontier: Any) -> None:
    messages = _StubMessages(["Four ", "weeks."], _message("Four weeks."))
    frontier._client = SimpleNamespace(messages=messages)
    pieces: list[str] = []
    streamed = frontier.complete(
        [Message("user", "lead time?")], model="claude-opus-5", max_tokens=64, on_text=pieces.append
    )
    frontier.complete([Message("user", "lead time?")], model="claude-opus-5", max_tokens=64)
    assert pieces == ["Four ", "weeks."]
    assert streamed.text == "Four weeks."
    assert streamed.usage == Usage(input_tokens=11, output_tokens=3)
    assert messages.stream_kwargs == messages.create_kwargs


@pytest.mark.parametrize(
    ("status", "kind", "expected"),
    [
        (200, "overloaded_error", TransientError),
        (200, "api_error", TransientError),
        (200, "invalid_request_error", PermanentError),
        (200, None, PermanentError),
        (529, "overloaded_error", TransientError),
        (400, "invalid_request_error", PermanentError),
    ],
)
def test_frontier_classifies_a_stream_error_by_its_type(
    frontier: Any, status: int, kind: str | None, expected: type[Exception]
) -> None:
    error = frontier._classify(SimpleNamespace(status_code=status, type=kind, response=None))
    assert type(error) is expected


# --- the real SDKs, through a mock transport ---------------------------------------------


def _sse(events: list[tuple[str | None, dict[str, Any]]]) -> bytes:
    lines = []
    for name, data in events:
        if name:
            lines.append(f"event: {name}")
        lines.append("data: " + json.dumps(data))
        lines.append("")
    return ("\n".join(lines) + "\n").encode()


def _anthropic_body(pieces: list[str], *, error_after: int | None = None) -> bytes:
    events: list[tuple[str | None, dict[str, Any]]] = [
        (
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-opus-5",
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 9, "output_tokens": 1},
                },
            },
        ),
        (
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
        ),
    ]
    for index, piece in enumerate(pieces):
        if error_after is not None and index == error_after:
            break
        events.append(
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": piece},
                },
            )
        )
    if error_after is not None:
        events.append(
            (
                "error",
                {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}},
            )
        )
        return _sse(events)
    events += [
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                "usage": {"output_tokens": len(pieces)},
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    ]
    return _sse(events)


def _anthropic_provider(bodies: list[bytes]) -> Any:
    import anthropic

    from fsllm.providers.frontier import AnthropicProvider

    served: list[int] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        body = bodies[min(len(served), len(bodies) - 1)]
        served.append(1)
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    provider = AnthropicProvider(api_key="test-key-not-real", server_fallbacks=False)
    provider._client = anthropic.Anthropic(
        api_key="test-key-not-real",
        max_retries=0,
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)),
    )
    provider.served = served  # type: ignore[attr-defined]
    return provider


def test_the_anthropic_sdk_reports_a_mid_stream_overload_with_status_200() -> None:
    """The measurement behind ``_TRANSIENT_TYPES``, taken through the real SDK."""
    import anthropic

    provider = _anthropic_provider([_anthropic_body(["Hel", "lo"], error_after=1)])
    with (
        pytest.raises(anthropic.APIStatusError) as caught,
        provider._client.messages.stream(
            model="claude-opus-5", max_tokens=64, messages=[{"role": "user", "content": "hi"}]
        ) as live,
    ):
        for _ in live.text_stream:
            pass
    assert caught.value.status_code == 200
    assert type(caught.value) is anthropic.APIStatusError
    assert caught.value.type == "overloaded_error"


def test_a_mid_stream_overload_after_text_is_an_interruption_not_a_retry() -> None:
    provider = _anthropic_provider(
        [_anthropic_body(["Hel", "lo"], error_after=1), _anthropic_body(["Hel", "lo"])]
    )
    pieces: list[str] = []
    with pytest.raises(StreamInterrupted) as caught:
        llm_call(
            "hi",
            provider=provider,
            settings=Settings(path=Path.FRONTIER, retry=FAST),
            meter=CostMeter(),
            on_text=pieces.append,
        )
    assert pieces == ["Hel"]
    assert caught.value.transient is True
    assert caught.value.status_code == 200
    assert len(provider.served) == 1


def test_a_mid_stream_overload_before_text_is_retried() -> None:
    provider = _anthropic_provider(
        [_anthropic_body(["Hel", "lo"], error_after=0), _anthropic_body(["Hel", "lo"])]
    )
    pieces: list[str] = []
    completion = llm_call(
        "hi",
        provider=provider,
        settings=Settings(path=Path.FRONTIER, retry=FAST),
        meter=CostMeter(),
        on_text=pieces.append,
    )
    assert completion.text == "Hello"
    assert pieces == ["Hel", "lo"]
    assert completion.attempts == 2
    assert completion.usage.input_tokens == 9


def _openai_chunk(content: str | None, *, finish: str | None = None) -> dict[str, Any]:
    delta: dict[str, Any] = {} if content is None else {"content": content}
    return {
        "id": "c1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "llama3.2:1b",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }


def _ollama_provider(body: bytes) -> Any:
    import openai

    from fsllm.providers.ollama import OllamaProvider

    served: list[int] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        served.append(1)
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    provider = OllamaProvider()
    provider._client = openai.OpenAI(
        base_url="http://ollama.test/v1",
        api_key="ollama",
        max_retries=0,
        http_client=openai.DefaultHttpxClient(transport=httpx2.MockTransport(handler)),
    )
    provider.served = served  # type: ignore[attr-defined]
    return provider


def test_the_local_path_streams_text_and_reads_usage_from_the_last_chunk() -> None:
    body = (
        _sse(
            [
                (None, _openai_chunk("Four ")),
                (None, _openai_chunk("weeks.", finish="stop")),
                (
                    None,
                    {
                        "id": "c1",
                        "object": "chat.completion.chunk",
                        "created": 1,
                        "model": "llama3.2:1b",
                        "choices": [],
                        "usage": {"prompt_tokens": 7, "completion_tokens": 2, "total_tokens": 9},
                    },
                ),
            ]
        )
        + b"data: [DONE]\n\n"
    )
    provider = _ollama_provider(body)
    pieces: list[str] = []
    result = provider.complete(
        [Message("user", "lead time?")], model="llama3.2:1b", max_tokens=64, on_text=pieces.append
    )
    assert pieces == ["Four ", "weeks."]
    assert result.text == "Four weeks."
    assert result.usage == Usage(input_tokens=7, output_tokens=2)
    assert result.finish_reason == "stop"


def test_the_openai_sdk_raises_a_bare_api_error_inside_a_stream() -> None:
    """Neither ``APIStatusError`` nor ``APIConnectionError`` -- the plain call's two handlers."""
    import openai

    body = _sse([(None, {"error": {"message": "model runner crashed", "type": "api_error"}})])
    provider = _ollama_provider(body)
    with pytest.raises(openai.APIError) as caught:
        for _ in provider._client.chat.completions.create(
            model="llama3.2:1b", messages=[{"role": "user", "content": "hi"}], stream=True
        ):
            pass
    assert not isinstance(caught.value, openai.APIStatusError | openai.APIConnectionError)


def test_a_local_stream_error_after_text_is_classified_and_not_retried() -> None:
    body = _sse(
        [
            (None, _openai_chunk("Four ")),
            (None, {"error": {"message": "model runner crashed", "type": "api_error"}}),
        ]
    )
    provider = _ollama_provider(body)
    pieces: list[str] = []
    with pytest.raises(StreamInterrupted) as caught:
        llm_call(
            "lead time?",
            provider=provider,
            settings=Settings(path=Path.LOCAL, retry=FAST),
            meter=CostMeter(),
            on_text=pieces.append,
        )
    assert pieces == ["Four "]
    assert caught.value.transient is True
    assert len(provider.served) == 1


def test_an_unrecognised_local_stream_error_is_permanent() -> None:
    body = _sse([(None, {"error": {"message": "no such model", "type": "not_found"}})])
    provider = _ollama_provider(body)
    with pytest.raises(PermanentError):
        llm_call(
            "lead time?",
            provider=provider,
            settings=Settings(path=Path.LOCAL, retry=FAST),
            meter=CostMeter(),
            on_text=lambda _: None,
        )
    assert len(provider.served) == 1


def test_the_local_path_assembles_a_streamed_tool_call() -> None:
    def call_chunk(fragment: dict[str, Any], *, finish: str | None = None) -> dict[str, Any]:
        return {
            "id": "c1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "llama3.2:1b",
            "choices": [{"index": 0, "delta": {"tool_calls": [fragment]}, "finish_reason": finish}],
        }

    body = (
        _sse(
            [
                (None, _openai_chunk("Let me check. ")),
                (
                    None,
                    call_chunk(
                        {
                            "index": 0,
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "lookup", "arguments": '{"sku": '},
                        }
                    ),
                ),
                (None, call_chunk({"index": 0, "function": {"arguments": '"SKU-0908"}'}})),
                (
                    None,
                    call_chunk(
                        {
                            "index": 1,
                            "id": "call_2",
                            "type": "function",
                            "function": {"name": "price", "arguments": "{}"},
                        },
                        finish="tool_calls",
                    ),
                ),
            ]
        )
        + b"data: [DONE]\n\n"
    )
    provider = _ollama_provider(body)
    spec = ToolSpec(
        name="lookup",
        description="Look something up.",
        parameters={"type": "object", "properties": {"sku": {"type": "string"}}},
    )
    pieces: list[str] = []
    result = provider.complete(
        [Message("user", "price of SKU-0908?")],
        model="llama3.2:1b",
        max_tokens=64,
        tools=[spec],
        on_text=pieces.append,
    )
    assert pieces == ["Let me check. "]
    assert result.finish_reason == "tool_use"
    assert [(c.id, c.name, c.arguments) for c in result.tool_calls] == [
        ("call_1", "lookup", {"sku": "SKU-0908"}),
        ("call_2", "price", {}),
    ]
