"""The frontier adapter's guard rails, exercised without a network.

Every assertion here fires *before* an HTTP request is made, which is the point:
a parameter the API rejects should be refused locally with an explanation, not
discovered as a 400 in production.
"""

from __future__ import annotations

import pytest

from fsllm.errors import ConfigError
from fsllm.providers.base import Provider
from fsllm.providers.frontier import AnthropicProvider
from fsllm.types import Message

DUMMY_KEY = "test-key-not-real"


@pytest.fixture
def provider() -> AnthropicProvider:
    return AnthropicProvider(api_key=DUMMY_KEY)


def _complete(provider: AnthropicProvider, **kwargs: object):
    return provider.complete(
        [Message("user", "hi")],
        model=kwargs.pop("model", "claude-opus-5"),  # type: ignore[arg-type]
        max_tokens=64,
        **kwargs,  # type: ignore[arg-type]
    )


def test_satisfies_the_provider_protocol(provider: AnthropicProvider) -> None:
    assert isinstance(provider, Provider)


class TestSamplingIsRemoved:
    """`temperature` returns a 400 on current models. Catch it here, not there."""

    @pytest.mark.parametrize(
        "model", ["claude-opus-5", "claude-sonnet-5", "claude-opus-4-7", "claude-fable-5"]
    )
    def test_temperature_is_refused_with_an_explanation(
        self, provider: AnthropicProvider, model: str
    ) -> None:
        with pytest.raises(ConfigError, match="temperature"):
            _complete(provider, model=model, temperature=0.7)

    def test_the_message_names_the_replacement(self, provider: AnthropicProvider) -> None:
        with pytest.raises(ConfigError, match="EFFORT"):
            _complete(provider, temperature=0.0)

    def test_temperature_zero_is_still_a_temperature(self, provider: AnthropicProvider) -> None:
        """0.0 is falsy; a truthiness check here would let it through to a 400."""
        with pytest.raises(ConfigError):
            _complete(provider, temperature=0.0)


class TestOtherGuards:
    def test_seed_is_refused(self, provider: AnthropicProvider) -> None:
        with pytest.raises(ConfigError, match="seed"):
            _complete(provider, seed=42)

    def test_unknown_model_refuses_rather_than_guessing_a_price(
        self, provider: AnthropicProvider
    ) -> None:
        with pytest.raises(ConfigError, match="unknown frontier model"):
            _complete(provider, model="claude-imaginary-9")

    def test_missing_credentials_are_explained_not_dumped(self) -> None:
        """The SDK raises a bare TypeError about headers. Say what is wrong instead."""
        keyless = AnthropicProvider()
        with pytest.raises(ConfigError, match="ANTHROPIC_API_KEY"):
            keyless.complete([Message("user", "hi")], model="claude-opus-5", max_tokens=8)

    def test_a_system_only_conversation_is_refused(self, provider: AnthropicProvider) -> None:
        with pytest.raises(ConfigError, match="non-system turn"):
            provider.complete([Message("system", "be terse")], model="claude-opus-5", max_tokens=8)


class TestToolsAndSchema:
    """Request construction for tools and structured output, without a network.

    These assert on the kwargs the adapter builds. The alternative is finding
    out from a 400, which names the field and not the reason.
    """

    def _kwargs(self, provider: AnthropicProvider, **kwargs: object) -> dict:
        """Capture what the adapter would send, by intercepting `create`."""
        captured: dict = {}

        class _Stub:
            def create(self, **payload: object) -> None:
                captured.update(payload)
                raise _Stop

        class _Stop(Exception):
            pass

        provider._client.messages = _Stub()  # type: ignore[assignment]
        provider._client.beta.messages = _Stub()  # type: ignore[assignment]
        with pytest.raises(_Stop):
            _complete(provider, **kwargs)
        return captured

    def test_effort_and_format_share_one_output_config(self, provider: AnthropicProvider) -> None:
        """The bug this guards: assigning `output_config` twice drops the first.

        The request still succeeds, and one of the two settings simply never
        happened -- silently, on every call.
        """
        schema = {"type": "object", "properties": {"a": {"type": "string"}}}
        sent = self._kwargs(provider, output_schema=schema)
        assert sent["output_config"]["effort"] == "medium"
        assert sent["output_config"]["format"]["type"] == "json_schema"

    def test_tools_are_encoded_with_input_schema(self, provider: AnthropicProvider) -> None:
        from fsllm import ToolSpec

        spec = ToolSpec(
            name="get_weather",
            description="Fetch a forecast for a named city.",
            parameters={"type": "object", "properties": {"city": {"type": "string"}}},
        )
        sent = self._kwargs(provider, tools=[spec])
        assert sent["tools"][0]["input_schema"]["additionalProperties"] is False
        assert sent["tools"][0]["strict"] is True

    def test_a_tool_result_becomes_a_user_turn_with_a_tool_result_block(
        self, provider: AnthropicProvider
    ) -> None:
        """There is no `"tool"` role on the Messages API."""
        from fsllm.providers.frontier import _encode_turns
        from fsllm.types import Message, ToolCall, tool_result

        call = ToolCall(id="tu_1", name="get_weather", arguments={"city": "Berlin"})
        turns = _encode_turns(
            [
                Message("user", "weather?"),
                Message("assistant", "", tool_calls=(call,)),
                tool_result(call, '{"c": 12}'),
            ]
        )
        assert turns[1]["role"] == "assistant"
        assert turns[1]["content"][0]["type"] == "tool_use"
        assert turns[2]["role"] == "user"
        assert turns[2]["content"][0]["tool_use_id"] == "tu_1"

    def test_parallel_tool_results_merge_into_one_user_turn(self) -> None:
        """The API requires it, and it is what parallel tool use looks like."""
        from fsllm.providers.frontier import _encode_turns
        from fsllm.types import Message, ToolCall, tool_result

        a = ToolCall(id="tu_1", name="f")
        b = ToolCall(id="tu_2", name="g")
        turns = _encode_turns(
            [
                Message("user", "do both"),
                Message("assistant", "", tool_calls=(a, b)),
                tool_result(a, "1"),
                tool_result(b, "2"),
            ]
        )
        assert len(turns) == 3
        assert [block["tool_use_id"] for block in turns[2]["content"]] == ["tu_1", "tu_2"]
