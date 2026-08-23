"""The offline provider is what keeps CI keyless, so it gets tested like a real one."""

from __future__ import annotations

import pytest

from fsllm.errors import PermanentError, TransientError
from fsllm.providers.base import Provider, split_system
from fsllm.providers.fake import FakeProvider
from fsllm.types import Message


def _complete(provider: FakeProvider, text: str = "hello"):
    return provider.complete([Message("user", text)], model="fake-echo", max_tokens=128)


def test_satisfies_the_provider_protocol() -> None:
    assert isinstance(FakeProvider(), Provider)


def test_reply_is_stable_across_instances() -> None:
    assert _complete(FakeProvider()).text == _complete(FakeProvider()).text


def test_different_prompts_give_different_replies() -> None:
    assert _complete(FakeProvider(), "a").text != _complete(FakeProvider(), "b").text


def test_script_takes_precedence() -> None:
    provider = FakeProvider(script=["pinned answer"])
    assert _complete(provider).text == "pinned answer"
    assert _complete(provider).text.startswith("[fake:")  # script exhausted


def test_reports_usage() -> None:
    result = _complete(FakeProvider())
    assert result.usage.input_tokens > 0
    assert result.usage.output_tokens > 0


def test_finish_reason_is_length_when_capped() -> None:
    provider = FakeProvider(script=["a very long answer indeed"])
    result = provider.complete([Message("user", "hi")], model="fake-echo", max_tokens=2)
    assert result.finish_reason == "length"


def test_transient_failures_are_classified() -> None:
    provider = FakeProvider(fail_times=1, retry_after_s=3.0)
    with pytest.raises(TransientError) as excinfo:
        _complete(provider)
    assert excinfo.value.status_code == 429
    assert excinfo.value.retry_after_s == 3.0
    assert _complete(provider).text  # recovers afterwards


def test_permanent_failures_are_classified() -> None:
    with pytest.raises(PermanentError):
        _complete(FakeProvider(fail_permanently=True))


def test_records_what_it_was_asked() -> None:
    provider = FakeProvider()
    _complete(provider, "inspect me")
    assert provider.calls == [[Message("user", "inspect me")]]


class TestSplitSystem:
    def test_peels_system_turns_off(self) -> None:
        system, rest = split_system(
            [Message("system", "a"), Message("user", "b"), Message("assistant", "c")]
        )
        assert system == "a"
        assert rest == [Message("user", "b"), Message("assistant", "c")]

    def test_joins_multiple_system_turns(self) -> None:
        system, _ = split_system([Message("system", "a"), Message("system", "b")])
        assert system == "a\n\nb"

    def test_none_when_there_is_no_system_turn(self) -> None:
        system, rest = split_system([Message("user", "b")])
        assert system is None
        assert len(rest) == 1
