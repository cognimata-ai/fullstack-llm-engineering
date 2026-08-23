"""The validate-and-repair loop, and the line between it and the retry ladder."""

from __future__ import annotations

from typing import Literal

import pytest
from pydantic import BaseModel, Field, ValidationError

from fsllm import (
    CostMeter,
    RetryExhausted,
    SchemaViolation,
    ToolCall,
    call_structured,
    describe_errors,
    schema_of,
    validate_text,
    validate_tool_call,
)
from fsllm.providers.fake import FakeProvider, synthesize
from fsllm.structured import extract_json, repair_turns


class Ticket(BaseModel):
    summary: str = Field(description="One line")
    priority: int = Field(ge=1, le=5)
    area: Literal["billing", "infra"]


VALID = '{"summary": "disk full on db-3", "priority": 2, "area": "infra"}'
WRONG_TYPE = '{"summary": "disk full", "priority": "two", "area": "infra"}'
BAD_ENUM = '{"summary": "disk full", "priority": 2, "area": "Infra"}'
MISSING = '{"summary": "disk full", "priority": 2}'


def fake(*replies: str, **kwargs: object) -> FakeProvider:
    return FakeProvider(script=list(replies), **kwargs)  # type: ignore[arg-type]


class TestSchemaOf:
    def test_is_closed_and_titleless(self) -> None:
        schema = schema_of(Ticket)
        assert schema["additionalProperties"] is False
        assert "title" not in schema
        assert set(schema["required"]) == {"summary", "priority", "area"}


class TestExtractJson:
    def test_passes_bare_json_through(self) -> None:
        assert extract_json(VALID) == VALID

    def test_strips_a_markdown_fence(self) -> None:
        assert extract_json(f"```json\n{VALID}\n```") == VALID

    def test_strips_leading_prose(self) -> None:
        """Spending a repair on 'Here you go:' is spending it on a habit."""
        assert extract_json(f"Sure, here you go:\n{VALID}") == VALID

    def test_leaves_something_unparseable_alone(self) -> None:
        assert extract_json("no json here") == "no json here"


class TestDescribeErrors:
    def test_names_the_field_the_rule_and_the_value(self) -> None:
        """`str(error)` says '1 validation error for Ticket', which helps nobody."""
        with pytest.raises(ValidationError) as caught:
            validate_text(WRONG_TYPE, Ticket)
        described = describe_errors(caught.value)
        assert "priority" in described
        assert "two" in described

    def test_truncates_a_long_value(self) -> None:
        with pytest.raises(ValidationError) as caught:
            validate_text(
                '{"summary": "x", "priority": "%s", "area": "infra"}' % ("y" * 300), Ticket
            )
        assert len(describe_errors(caught.value)) < 300

    def test_caps_the_number_of_complaints(self) -> None:
        with pytest.raises(ValidationError) as caught:
            validate_text("{}", Ticket)
        assert len(describe_errors(caught.value, limit=1).splitlines()) <= 2


class TestRepairTurns:
    def test_replays_the_bad_output(self) -> None:
        """Sending only the complaint asks the model to fix what it cannot see."""
        turns = repair_turns(WRONG_TYPE, "priority: bad", Ticket)
        assert turns[0].role == "assistant" and turns[0].content == WRONG_TYPE

    def test_carries_the_complaint_and_the_schema(self) -> None:
        turns = repair_turns(WRONG_TYPE, "priority: must be an integer", Ticket)
        assert "must be an integer" in turns[1].content
        assert "priority" in turns[1].content


class TestCallStructured:
    def test_valid_first_time_costs_no_repairs(self) -> None:
        result = call_structured("x", Ticket, provider=fake(VALID), constrain=False)
        assert result.value.priority == 2
        assert result.repairs == 0 and result.calls == 1

    def test_repairs_a_wrong_type(self) -> None:
        result = call_structured("x", Ticket, provider=fake(WRONG_TYPE, VALID), constrain=False)
        assert result.value.priority == 2
        assert result.repairs == 1 and result.calls == 2

    def test_repairs_a_bad_enum(self) -> None:
        result = call_structured("x", Ticket, provider=fake(BAD_ENUM, VALID), constrain=False)
        assert result.value.area == "infra" and result.repairs == 1

    def test_repairs_a_missing_required_field(self) -> None:
        result = call_structured("x", Ticket, provider=fake(MISSING, VALID), constrain=False)
        assert result.repairs == 1

    def test_the_repair_shows_the_model_its_own_error(self) -> None:
        provider = fake(WRONG_TYPE, VALID)
        call_structured("x", Ticket, provider=provider, constrain=False)
        second_request = provider.calls[1]
        assert second_request[-2].role == "assistant"
        assert second_request[-2].content == WRONG_TYPE
        assert "priority" in second_request[-1].content

    def test_gives_up_after_max_repairs(self) -> None:
        with pytest.raises(SchemaViolation) as caught:
            call_structured(
                "x",
                Ticket,
                provider=fake(WRONG_TYPE, WRONG_TYPE, WRONG_TYPE),
                max_repairs=2,
                constrain=False,
            )
        assert caught.value.repairs == 2
        assert len(caught.value.errors) == 3
        assert caught.value.last_text == WRONG_TYPE

    def test_max_repairs_zero_raises_immediately(self) -> None:
        provider = fake(WRONG_TYPE, VALID)
        with pytest.raises(SchemaViolation):
            call_structured("x", Ticket, provider=provider, max_repairs=0, constrain=False)
        assert len(provider.calls) == 1

    def test_a_transport_failure_is_the_ladders_job_not_the_repair_loops(self) -> None:
        """A 429 is not a schema problem; re-sending the same request is correct.

        The repair loop must not see it at all, and the retry ladder must not be
        credited with a repair.
        """
        provider = FakeProvider(script=[VALID], fail_times=1, retry_after_s=0)
        result = call_structured("x", Ticket, provider=provider, constrain=False)
        assert result.repairs == 0
        assert result.completion.attempts == 2

    def test_an_exhausted_ladder_propagates(self) -> None:
        provider = FakeProvider(fail_times=99, retry_after_s=0)
        with pytest.raises(RetryExhausted):
            call_structured("x", Ticket, provider=provider, constrain=False)

    def test_cost_accumulates_over_repairs(self) -> None:
        """`completion` carries only the last call; reporting that understates."""
        meter = CostMeter()
        result = call_structured(
            "x", Ticket, provider=fake(WRONG_TYPE, VALID), meter=meter, constrain=False
        )
        assert result.calls == 2
        assert len(meter.records) == 2

    def test_each_repair_is_tagged_separately(self) -> None:
        meter = CostMeter()
        call_structured(
            "x",
            Ticket,
            provider=fake(WRONG_TYPE, VALID),
            meter=meter,
            tag="extract",
            constrain=False,
        )
        assert [r.tag for r in meter.records] == ["extract", "extract/repair-1"]

    def test_constrain_sends_the_schema_to_the_provider(self) -> None:
        """The fake synthesises against `output_schema`, so a valid instance
        comes back without any script at all."""
        result = call_structured("x", Ticket, provider=FakeProvider())
        assert result.repairs == 0
        assert result.value.area in {"billing", "infra"}

    def test_a_constrained_provider_that_still_breaks_the_schema_is_repaired(self) -> None:
        """Constraining is not validating -- that is the whole point of the loop."""
        result = call_structured("x", Ticket, provider=FakeProvider(invalid_times=1))
        assert result.repairs == 1


class TestValidateToolCall:
    class Args(BaseModel):
        value: float
        unit: Literal["celsius", "fahrenheit"]

    def test_validates_decoded_arguments(self) -> None:
        call = ToolCall(id="t", name="convert", arguments={"value": 32, "unit": "celsius"})
        assert validate_tool_call(call, self.Args).value == 32

    def test_rejects_a_wrong_enum(self) -> None:
        call = ToolCall(id="t", name="convert", arguments={"value": 32, "unit": "Celsius"})
        with pytest.raises(ValidationError):
            validate_tool_call(call, self.Args)

    def test_falls_back_to_the_unparsed_text(self) -> None:
        """A local server can send arguments that never decoded."""
        call = ToolCall(id="t", name="convert", raw_arguments='{"value": 32, "unit": "celsius"}')
        assert validate_tool_call(call, self.Args).unit == "celsius"


class TestFakeSynthesis:
    def test_a_valid_instance_satisfies_the_schema(self) -> None:
        assert Ticket.model_validate(synthesize(schema_of(Ticket), b"\x01" * 32))

    def test_an_invalid_instance_does_not(self) -> None:
        with pytest.raises(ValidationError):
            Ticket.model_validate(synthesize(schema_of(Ticket), b"\x01" * 32, valid=False))

    def test_is_deterministic(self) -> None:
        schema = schema_of(Ticket)
        assert synthesize(schema, b"\x07" * 32) == synthesize(schema, b"\x07" * 32)

    def test_respects_numeric_bounds(self) -> None:
        """A synthesiser that ignores `minimum`/`maximum` turns every bounded
        field into a phantom repair."""
        schema = schema_of(Ticket)
        for byte in range(0, 256, 7):
            instance = synthesize(schema, bytes([byte]) * 32)
            assert 1 <= instance["priority"] <= 5
