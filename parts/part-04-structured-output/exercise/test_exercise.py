"""Grader for Exercise 04.

No model, no network, no randomness. The repair loop takes its caller as an
argument, so every assertion here is a scripted conversation checked in
milliseconds — which is also the reason you can trust the verdict.

Several tests are named after the specific mistake they catch. Those are the
ones worth reading when you are stuck.
"""

from __future__ import annotations

import json

import pytest
from fixtures import (
    AMBIGUOUS_TOOLS,
    BAD_TOOLS,
    CLEAN_TOOLS,
    ENUM_PARAMETERS,
    NUMERIC_PARAMETERS,
    REQUIRED_CAPABILITIES,
    GaveUp,
    rate_limited,
    scripted,
)
from pydantic import BaseModel, ValidationError

from fsllm import ToolSpec
from fsllm.errors import PermanentError

SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
    "required": ["city", "days"],
    "additionalProperties": False,
}

VALID = '{"city": "Berlin", "days": 3}'
INVALID = '{"city": "Berlin", "days": "three"}'
ALSO_INVALID = '{"city": "Berlin"}'


class Forecast(BaseModel):
    city: str
    days: int


def parse(text: str) -> Forecast:
    return Forecast.model_validate_json(text)


def codes(findings) -> set[str]:
    return {f.code for f in findings}


def for_tool(findings, name: str) -> set[str]:
    return {f.code for f in findings if f.tool == name}


def written(pf) -> list:
    """`pf.TOOLS`, refusing to let a `for` loop over an empty list pass as green."""
    assert pf.TOOLS, "TOOLS is empty -- write the four hardened specs"
    return list(pf.TOOLS)


# --- lint_tools -------------------------------------------------------------


class TestLinterOnABadSpec:
    def test_finds_something_wrong_with_every_tool(self, pf) -> None:
        findings = pf.lint_tools(BAD_TOOLS)
        assert {t.name for t in BAD_TOOLS} <= {f.tool for f in findings}

    def test_flags_a_three_word_description(self, pf) -> None:
        assert pf.VAGUE_DESCRIPTION in for_tool(pf.lint_tools(BAD_TOOLS), "convert_temperature")

    def test_flags_a_description_that_never_says_when_not_to(self, pf) -> None:
        assert pf.NO_DISAMBIGUATION in for_tool(pf.lint_tools(BAD_TOOLS), "send_message")

    def test_flags_the_god_tool_by_its_name(self, pf) -> None:
        """`process_data` is a verb with no object. It fits any question."""
        assert pf.GOD_TOOL in for_tool(pf.lint_tools(BAD_TOOLS), "process_data")

    def test_flags_the_god_tool_by_its_lone_generic_argument(self, pf) -> None:
        """`lookup_order(query: string)` has no shape, so nothing can fail to fit."""
        assert pf.GOD_TOOL in for_tool(pf.lint_tools(BAD_TOOLS), "lookup_order")

    def test_flags_undescribed_parameters(self, pf) -> None:
        assert pf.UNDESCRIBED_PARAM in for_tool(pf.lint_tools(BAD_TOOLS), "convert_temperature")

    def test_flags_a_missing_required_list(self, pf) -> None:
        assert pf.NO_REQUIRED in for_tool(pf.lint_tools(BAD_TOOLS), "process_data")

    def test_flags_an_open_object(self, pf) -> None:
        """`strict` is silently downgraded on a schema that is not closed."""
        assert pf.OPEN_OBJECT in for_tool(pf.lint_tools(BAD_TOOLS), "send_message")

    def test_flags_an_untyped_parameter(self, pf) -> None:
        untyped = [
            ToolSpec(
                name="fetch_invoice",
                description="Use to fetch one invoice by id. Do not use to send it.",
                parameters={
                    "type": "object",
                    "properties": {"invoice_id": {"description": "The invoice id."}},
                    "required": ["invoice_id"],
                    "additionalProperties": False,
                },
            )
        ]
        assert pf.UNTYPED_PARAM in codes(pf.lint_tools(untyped))


class TestLinterRestraint:
    def test_says_nothing_about_a_clean_spec(self, pf) -> None:
        """A linter that always complains gets turned off."""
        assert pf.lint_tools(CLEAN_TOOLS) == []

    def test_a_lone_specific_string_is_not_a_god_tool(self, pf) -> None:
        """`lookup_order(order_id)` is one string argument, and it is fine."""
        assert pf.GOD_TOOL not in codes(pf.lint_tools(CLEAN_TOOLS))

    def test_flags_two_tools_that_say_the_same_thing(self, pf) -> None:
        """Each is fine alone; a model offered both has no basis to choose."""
        findings = pf.lint_tools(AMBIGUOUS_TOOLS)
        assert codes(findings) == {pf.OVERLAPPING_TOOLS}

    def test_reports_the_overlap_once_naming_both_tools(self, pf) -> None:
        findings = pf.lint_tools(AMBIGUOUS_TOOLS)
        assert len(findings) == 1
        assert findings[0].tool == "check_order / get_order_status"

    def test_an_empty_spec_is_not_a_crash(self, pf) -> None:
        assert pf.lint_tools([]) == []


# --- should_repair ----------------------------------------------------------


class TestShouldRepair:
    def test_a_validation_failure_is_repairable(self, pf) -> None:
        with pytest.raises(ValidationError) as caught:
            parse(INVALID)
        assert pf.should_repair(caught.value) is True

    def test_a_rate_limit_is_not(self, pf) -> None:
        """Re-asking a 429 to try harder buys a second 429."""
        assert pf.should_repair(rate_limited()) is False

    def test_a_permanent_provider_error_is_not(self, pf) -> None:
        assert pf.should_repair(PermanentError("400", provider="fake")) is False

    def test_a_plain_value_error_is(self, pf) -> None:
        assert pf.should_repair(ValueError("not json")) is True


# --- repair_prompt ----------------------------------------------------------


class TestRepairPrompt:
    def test_carries_the_complaint_verbatim(self, pf) -> None:
        prompt = pf.repair_prompt(INVALID, "days: must be an integer", SCHEMA)
        assert "days: must be an integer" in prompt

    def test_carries_the_schema(self, pf) -> None:
        """Asking a model to comply from memory is asking it to guess."""
        prompt = pf.repair_prompt(INVALID, "x", SCHEMA)
        assert "additionalProperties" in prompt and "city" in prompt

    def test_asks_for_json_only(self, pf) -> None:
        assert "json" in pf.repair_prompt(INVALID, "x", SCHEMA).lower()

    def test_does_not_repeat_the_bad_output(self, pf) -> None:
        """The model's own words belong in the assistant turn, not this one."""
        assert INVALID not in pf.repair_prompt(INVALID, "x", SCHEMA)


# --- call_with_repair -------------------------------------------------------


class TestRepairLoop:
    def test_a_valid_first_reply_costs_nothing(self, pf) -> None:
        result = pf.call_with_repair(scripted(VALID), parse, prompt="p", schema=SCHEMA)
        assert result.value.city == "Berlin"
        assert result.repairs == 0 and result.calls == 1

    def test_repairs_once(self, pf) -> None:
        result = pf.call_with_repair(scripted(INVALID, VALID), parse, prompt="p", schema=SCHEMA)
        assert result.value.days == 3
        assert result.repairs == 1 and result.calls == 2

    def test_repairs_twice(self, pf) -> None:
        result = pf.call_with_repair(
            scripted(INVALID, ALSO_INVALID, VALID), parse, prompt="p", schema=SCHEMA
        )
        assert result.repairs == 2 and len(result.complaints) == 2

    def test_the_second_request_is_not_the_first_one_again(self, pf) -> None:
        """Re-sending the original asks the model to repeat its mistake."""
        model = scripted(INVALID, VALID)
        pf.call_with_repair(model, parse, prompt="p", schema=SCHEMA)
        assert model.seen[1] != model.seen[0]
        assert len(model.seen[1]) > len(model.seen[0])

    def test_the_repair_replays_the_bad_output_as_an_assistant_turn(self, pf) -> None:
        """Sending only the complaint asks the model to fix what it cannot see."""
        model = scripted(INVALID, VALID)
        pf.call_with_repair(model, parse, prompt="p", schema=SCHEMA)
        second = model.seen[1]
        assert any(t.role == "assistant" and t.content == INVALID for t in second)

    def test_the_repair_ends_on_a_user_turn(self, pf) -> None:
        model = scripted(INVALID, VALID)
        pf.call_with_repair(model, parse, prompt="p", schema=SCHEMA)
        assert model.seen[1][-1].role == "user"

    def test_gives_up_after_max_repairs(self, pf) -> None:
        with pytest.raises(GaveUp) as caught:
            pf.call_with_repair(
                scripted(INVALID, INVALID, INVALID), parse, prompt="p", schema=SCHEMA, max_repairs=2
            )
        assert caught.value.repairs == 2
        assert len(caught.value.complaints) == 3
        assert caught.value.last_output == INVALID

    def test_max_repairs_zero_never_repairs(self, pf) -> None:
        model = scripted(INVALID, VALID)
        with pytest.raises(GaveUp):
            pf.call_with_repair(model, parse, prompt="p", schema=SCHEMA, max_repairs=0)
        assert len(model.seen) == 1

    def test_a_transport_error_is_re_raised_unchanged(self, pf) -> None:
        """The one that matters.

        A 429 is not the model's mistake. Repairing it wastes a call to get the
        same 429, and wrapping it in a schema error loses the status code and
        the `Retry-After` that the ladder above needs.
        """
        model = scripted(rate_limited(), VALID)
        with pytest.raises(Exception) as caught:
            pf.call_with_repair(model, parse, prompt="p", schema=SCHEMA)
        assert caught.value.status_code == 429
        assert not isinstance(caught.value, GaveUp)
        assert len(model.seen) == 1

    def test_a_parse_error_that_is_not_repairable_propagates(self, pf) -> None:
        def refuse(text: str) -> None:
            raise PermanentError("model unavailable", provider="fake", status_code=404)

        with pytest.raises(PermanentError):
            pf.call_with_repair(scripted(VALID), refuse, prompt="p", schema=SCHEMA)

    def test_the_prompt_is_the_first_turn(self, pf) -> None:
        model = scripted(VALID)
        pf.call_with_repair(model, parse, prompt="what is the forecast?", schema=SCHEMA)
        assert model.seen[0][0].role == "user"
        assert model.seen[0][0].content == "what is the forecast?"


# --- the hardened spec ------------------------------------------------------


class TestHardenedTools:
    def test_covers_every_capability(self, pf) -> None:
        assert {t.name for t in pf.TOOLS} == set(REQUIRED_CAPABILITIES)

    def test_the_god_tool_became_a_specific_one(self, pf) -> None:
        """`process_data` is not deleted, it is bounded."""
        assert "process_data" not in {t.name for t in pf.TOOLS}
        assert "summarize_table" in {t.name for t in pf.TOOLS}

    @pytest.mark.parametrize("name", sorted(REQUIRED_CAPABILITIES))
    def test_every_parameter_is_present_and_required(self, pf, name: str) -> None:
        spec = next(t for t in pf.TOOLS if t.name == name)
        expected = set(REQUIRED_CAPABILITIES[name])
        assert set(spec.parameters.get("properties", {})) == expected
        assert set(spec.parameters.get("required", [])) == expected

    @pytest.mark.parametrize("name", sorted(ENUM_PARAMETERS))
    def test_closed_sets_are_enums(self, pf, name: str) -> None:
        """A string where an enum belongs accepts 'Celsius' and mis-converts."""
        spec = next(t for t in pf.TOOLS if t.name == name)
        for param, options in ENUM_PARAMETERS[name].items():
            schema = spec.parameters["properties"][param]
            assert set(schema.get("enum", [])) == set(options)

    def test_numbers_are_typed_as_numbers(self, pf) -> None:
        written(pf)
        for name, params in NUMERIC_PARAMETERS.items():
            spec = next(t for t in pf.TOOLS if t.name == name)
            for param in params:
                assert spec.parameters["properties"][param]["type"] in {"number", "integer"}

    def test_every_parameter_is_described(self, pf) -> None:
        for spec in written(pf):
            for param, schema in spec.parameters.get("properties", {}).items():
                assert schema.get("description"), f"{spec.name}.{param} is undocumented"

    def test_every_description_says_when_not_to_use_the_tool(self, pf) -> None:
        for spec in written(pf):
            lowered = spec.description.lower()
            assert any(marker in lowered for marker in pf.DISAMBIGUATORS), spec.name

    def test_every_schema_is_closed(self, pf) -> None:
        for spec in written(pf):
            assert spec.parameters.get("additionalProperties") is False, spec.name

    def test_your_own_linter_is_satisfied(self, pf) -> None:
        assert pf.lint_tools(pf.TOOLS) == [], pf.render(pf.lint_tools(pf.TOOLS))

    def test_it_survives_both_wire_formats(self, pf) -> None:
        """The spec has to encode for whichever path is configured."""
        for spec in written(pf):
            assert spec.to_openai()["function"]["name"] == spec.name
            assert spec.to_anthropic()["input_schema"]["additionalProperties"] is False
            json.dumps(spec.to_openai())
            json.dumps(spec.to_anthropic())


@pytest.mark.parametrize(
    "name", ["lint_tools", "should_repair", "repair_prompt", "call_with_repair"]
)
def test_nothing_is_left_unimplemented(pf, name: str) -> None:
    import inspect

    assert "NotImplementedError" not in inspect.getsource(getattr(pf, name)), f"{name} is a stub"


def test_the_bad_spec_is_the_one_the_chapter_quotes() -> None:
    """Guards the numbers above against a fixture edit."""
    assert len(BAD_TOOLS) == 4
    assert {t.name for t in BAD_TOOLS} == {
        "process_data",
        "convert_temperature",
        "lookup_order",
        "send_message",
    }
    assert all(t.parameters.get("required") is None for t in BAD_TOOLS)
