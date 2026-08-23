"""Tool specs, their two encodings, and the tool-turn bookkeeping."""

from __future__ import annotations

import pytest
from pydantic import BaseModel, Field

from fsllm import ConfigError, Message, ToolCall, ToolSpec, harden, tool_result
from fsllm.providers.base import check_tool_turns
from fsllm.tools import decode_arguments, encode_tool_choice, encode_tools

CONVERT = ToolSpec(
    name="convert_temperature",
    description="Use when the user asks to convert between Celsius and Fahrenheit.",
    parameters={
        "type": "object",
        "properties": {
            "value": {"type": "number", "description": "Temperature to convert"},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
        },
        "required": ["value", "unit"],
    },
)


class TestToolSpec:
    def test_rejects_a_name_with_spaces(self) -> None:
        with pytest.raises(ConfigError):
            ToolSpec(name="convert temperature", description="x")

    def test_rejects_a_non_object_parameter_schema(self) -> None:
        """Both providers require the argument root to be an object."""
        with pytest.raises(ConfigError):
            ToolSpec(name="f", description="x", parameters={"type": "string"})

    def test_from_model_drops_the_pydantic_title(self) -> None:
        class Args(BaseModel):
            city: str = Field(description="City name")

        spec = ToolSpec.from_model("get_weather", "Fetch a forecast.", Args)
        assert "title" not in spec.parameters
        assert spec.parameters["properties"]["city"]["type"] == "string"


class TestHarden:
    def test_closes_the_object(self) -> None:
        assert (
            harden({"type": "object", "properties": {"a": {"type": "string"}}})[
                "additionalProperties"
            ]
            is False
        )

    def test_fills_in_required_when_absent(self) -> None:
        out = harden(
            {"type": "object", "properties": {"b": {"type": "string"}, "a": {"type": "string"}}}
        )
        assert out["required"] == ["a", "b"]

    def test_keeps_an_explicit_required_list(self) -> None:
        out = harden(
            {
                "type": "object",
                "properties": {"a": {"type": "string"}, "b": {"type": "string"}},
                "required": ["a"],
            }
        )
        assert out["required"] == ["a"]

    def test_closes_nested_objects_too(self) -> None:
        """An open nested object reopens the hole the top level just closed."""
        out = harden(
            {
                "type": "object",
                "properties": {
                    "who": {"type": "object", "properties": {"name": {"type": "string"}}}
                },
            }
        )
        assert out["properties"]["who"]["additionalProperties"] is False

    def test_leaves_non_objects_alone(self) -> None:
        assert harden({"type": "string"}) == {"type": "string"}

    def test_does_not_mutate_its_input(self) -> None:
        schema = {"type": "object", "properties": {"a": {"type": "string"}}}
        harden(schema)
        assert "additionalProperties" not in schema


class TestEncoding:
    def test_openai_nests_under_function(self) -> None:
        encoded = CONVERT.to_openai()
        assert encoded["type"] == "function"
        assert encoded["function"]["name"] == "convert_temperature"
        assert "parameters" in encoded["function"]

    def test_anthropic_uses_input_schema_at_the_top_level(self) -> None:
        encoded = CONVERT.to_anthropic()
        assert encoded["name"] == "convert_temperature"
        assert "input_schema" in encoded
        assert "parameters" not in encoded

    def test_strict_implies_a_closed_schema(self) -> None:
        """`strict` is only honoured on a closed schema, so encoding hardens."""
        encoded = CONVERT.to_anthropic()
        assert encoded["strict"] is True
        assert encoded["input_schema"]["additionalProperties"] is False

    def test_non_strict_leaves_the_schema_as_written(self) -> None:
        loose = ToolSpec(
            name="f", description="x", parameters={"type": "object", "properties": {}}, strict=False
        )
        assert "additionalProperties" not in loose.to_anthropic()["input_schema"]
        assert "strict" not in loose.to_anthropic()

    def test_encode_tools_rejects_an_unknown_wire(self) -> None:
        with pytest.raises(ConfigError):
            encode_tools([CONVERT], wire="grpc")


class TestToolChoice:
    def test_none_stays_none(self) -> None:
        assert encode_tool_choice(None, wire="openai", tools=[CONVERT]) is None

    def test_required_and_any_are_the_same_intent(self) -> None:
        """OpenAI spells it `required`, Anthropic spells it `any`."""
        assert encode_tool_choice("required", wire="openai", tools=[CONVERT]) == "required"
        assert encode_tool_choice("required", wire="anthropic", tools=[CONVERT]) == {"type": "any"}
        assert encode_tool_choice("any", wire="openai", tools=[CONVERT]) == "required"

    def test_naming_a_tool_differs_in_shape(self) -> None:
        assert encode_tool_choice("convert_temperature", wire="openai", tools=[CONVERT]) == {
            "type": "function",
            "function": {"name": "convert_temperature"},
        }
        assert encode_tool_choice("convert_temperature", wire="anthropic", tools=[CONVERT]) == {
            "type": "tool",
            "name": "convert_temperature",
        }

    def test_rejects_a_tool_that_was_not_offered(self) -> None:
        """A typo here otherwise becomes a 400 with a much worse message."""
        with pytest.raises(ConfigError, match="neither a mode"):
            encode_tool_choice("convert_temp", wire="openai", tools=[CONVERT])


class TestDecodeArguments:
    def test_a_dict_passes_through(self) -> None:
        assert decode_arguments({"a": 1}) == ({"a": 1}, None)

    def test_a_json_string_is_decoded(self) -> None:
        """OpenAI-compatible servers send arguments as a string."""
        assert decode_arguments('{"a": 1}') == ({"a": 1}, None)

    def test_broken_json_is_kept_rather_than_raised(self) -> None:
        """Discarding the text leaves nothing to put in a repair prompt."""
        decoded, unparsed = decode_arguments('{"a": 1,,}')
        assert decoded == {}
        assert unparsed == '{"a": 1,,}'

    def test_a_json_scalar_is_not_arguments(self) -> None:
        decoded, unparsed = decode_arguments("42")
        assert decoded == {} and unparsed == "42"

    def test_none_is_empty(self) -> None:
        assert decode_arguments(None) == ({}, None)


class TestToolTurns:
    def test_a_matched_pair_is_accepted(self) -> None:
        call = ToolCall(id="t1", name="convert_temperature", arguments={"value": 32})
        check_tool_turns(
            [
                Message("user", "convert 32C"),
                Message("assistant", "", tool_calls=(call,)),
                tool_result(call, '{"value": 89.6}'),
            ]
        )

    def test_a_result_with_no_id_is_refused(self) -> None:
        with pytest.raises(ConfigError, match="needs the id"):
            check_tool_turns([Message("tool", "{}")])

    def test_an_orphan_result_is_refused(self) -> None:
        """The provider's own error names content-block ordering, not this."""
        with pytest.raises(ConfigError, match="never made"):
            check_tool_turns([Message("user", "hi"), tool_result("t9", "{}")])

    def test_tool_result_accepts_a_bare_id(self) -> None:
        assert tool_result("t1", "{}").tool_call_id == "t1"

    def test_tool_result_accepts_a_call(self) -> None:
        call = ToolCall(id="t2", name="f")
        assert tool_result(call, "{}").tool_call_id == "t2"
