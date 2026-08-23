"""Four tools, twice: written badly, then hardened — and the repair loop.

Two halves, mirroring the chapter.

**Schema design.** ``BAD_TOOLS`` and ``GOOD_TOOLS`` describe the same four
capabilities. The first is the spec people actually ship: a God Tool, every
parameter a string, no ``required``, no enums, descriptions of three words. The
second says when to use each tool and when not to, types the numbers as numbers
and closes the enums. Nothing else differs — same model, same questions.

**The repair loop.** ``extract_ticket()`` asks for a Pydantic object and, when
the reply does not validate, shows the model its own output plus the validator's
complaint. On the fake path the provider can be told to get it wrong first, so
the loop is visible with no key and no model.

Run it with nothing installed but this repository:

    uv run python parts/part-04-structured-output/worked_example.py

Or against a real small model, which is where bad schemas actually hurt:

    FSLLM_PATH=local uv run python parts/part-04-structured-output/worked_example.py

Schema-design pairing adapted from ``WenyuChiou/awesome-agentic-ai-zh`` (MIT),
``examples/stage-3/06-schema-design/starter_{bad,good}.py`` — re-authored in
English, widened from two tools to four, and moved onto ``llm_call`` so the same
spec runs on all three paths. See REFERENCES.md.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from fsllm import (
    CostMeter,
    SchemaViolation,
    ToolCall,
    ToolSpec,
    call_structured,
    describe_errors,
    llm_call,
    tool_result,
    validate_tool_call,
)
from fsllm.providers.fake import FakeProvider
from fsllm.types import Message

# --- the four capabilities, described badly ---------------------------------
# Every anti-pattern here is one somebody shipped: a tool whose name is a verb
# with no object, parameters that are all `string` because that always parses,
# no `required` because the model "usually" fills them in, and descriptions
# written for whoever already knew what the tool did.

BAD_TOOLS: list[ToolSpec] = [
    ToolSpec(
        name="process_data",
        description="Process data.",
        parameters={"type": "object", "properties": {"data": {"type": "string"}}},
        strict=False,
    ),
    ToolSpec(
        name="convert_temperature",
        description="Convert a value.",
        parameters={
            "type": "object",
            "properties": {"value": {"type": "string"}, "unit": {"type": "string"}},
        },
        strict=False,
    ),
    ToolSpec(
        name="lookup_order",
        description="Get order info.",
        parameters={"type": "object", "properties": {"query": {"type": "string"}}},
        strict=False,
    ),
    ToolSpec(
        name="send_message",
        description="Send a message.",
        parameters={
            "type": "object",
            "properties": {"text": {"type": "string"}, "to": {"type": "string"}},
        },
        strict=False,
    ),
]


# --- the same four, hardened ------------------------------------------------
# The God Tool is not deleted -- it is bounded. `process_data` could plausibly
# swallow every question on the list; `summarize_table` cannot.


class SummarizeTableArgs(BaseModel):
    """Arguments for :data:`GOOD_TOOLS`' table summariser."""

    rows: list[dict[str, Any]] = Field(description="The JSON table rows to inspect.")
    operation: Literal["count_rows", "list_columns"] = Field(
        description="Which summary to compute."
    )


class ConvertTemperatureArgs(BaseModel):
    value: float = Field(description="The numeric temperature to convert.")
    from_unit: Literal["celsius", "fahrenheit"] = Field(
        description="The unit the value is currently in."
    )


class LookupOrderArgs(BaseModel):
    order_id: str = Field(description="The order identifier, e.g. ORD-4417.")


class NotifyCustomerArgs(BaseModel):
    order_id: str = Field(description="The order the message is about.")
    body: str = Field(description="The message text to send.")
    channel: Literal["email", "sms"] = Field(description="How to deliver it.")


GOOD_TOOLS: list[ToolSpec] = [
    ToolSpec.from_model(
        "summarize_table",
        "Use only to summarise JSON table rows that are already in the "
        "conversation. Do not use it for temperature conversion, order lookup "
        "or messaging.",
        SummarizeTableArgs,
    ),
    ToolSpec.from_model(
        "convert_temperature",
        "Use when the user asks to convert a temperature between Celsius and "
        "Fahrenheit. Do not use it for any other kind of unit conversion.",
        ConvertTemperatureArgs,
    ),
    ToolSpec.from_model(
        "lookup_order",
        "Use to read the current status of one order, given its order id. Do "
        "not use it to change an order or to contact the customer.",
        LookupOrderArgs,
    ),
    ToolSpec.from_model(
        "notify_customer",
        "Use to send the customer a message about an existing order. Do not "
        "use it to reply to the user in this conversation.",
        NotifyCustomerArgs,
    ),
]

ARGUMENT_MODELS: dict[str, type[BaseModel]] = {
    "summarize_table": SummarizeTableArgs,
    "convert_temperature": ConvertTemperatureArgs,
    "lookup_order": LookupOrderArgs,
    "notify_customer": NotifyCustomerArgs,
}


# --- the implementations ----------------------------------------------------


def run_tool(call: ToolCall) -> str:
    """Execute a tool call, validating its arguments first.

    Returns a JSON string either way. A tool that raises on bad arguments ends
    the conversation; a tool that returns ``{"error": ..., "retry_hint": ...}``
    hands the model something it can act on, which is the difference between a
    dead turn and a recovered one.
    """
    model = ARGUMENT_MODELS.get(call.name)
    if model is None:
        return json.dumps({"error": f"no such tool {call.name!r}", "retry_hint": "pick another"})
    try:
        args = validate_tool_call(call, model)
    except ValidationError as exc:
        # `str(exc)` here would be "1 validation error for ConvertTemperatureArgs",
        # naming neither the field nor the value. `describe_errors` is the same
        # complaint, made into something the model can act on.
        return json.dumps(
            {
                "error": "arguments failed validation",
                "detail": describe_errors(exc),
                "retry_hint": "call the tool again with arguments matching its schema",
            }
        )

    if isinstance(args, ConvertTemperatureArgs):
        if args.from_unit == "celsius":
            return json.dumps({"value": round(args.value * 9 / 5 + 32, 2), "unit": "fahrenheit"})
        return json.dumps({"value": round((args.value - 32) * 5 / 9, 2), "unit": "celsius"})
    if isinstance(args, SummarizeTableArgs):
        if args.operation == "count_rows":
            return json.dumps({"rows": len(args.rows)})
        return json.dumps({"columns": sorted({k for row in args.rows for k in row})})
    if isinstance(args, LookupOrderArgs):
        return json.dumps({"order_id": args.order_id, "status": "in transit", "eta_days": 2})
    if isinstance(args, NotifyCustomerArgs):
        return json.dumps({"sent": True, "channel": args.channel, "order_id": args.order_id})
    return json.dumps({"error": "unreachable"})


# --- one turn of tool use ---------------------------------------------------


@dataclass(frozen=True, slots=True)
class ToolTurn:
    """What happened when the model was offered a tool set."""

    question: str
    chosen: str | None
    arguments: dict[str, Any]
    valid: bool
    observation: str | None
    answer: str

    @property
    def used_a_tool(self) -> bool:
        return self.chosen is not None


def ask_with_tools(
    question: str,
    tools: list[ToolSpec],
    *,
    meter: CostMeter | None = None,
    tag: str = "part-04",
    **kwargs: Any,
) -> ToolTurn:
    """Offer the tools, run whichever one the model picks, and let it answer.

    One round trip, not an agent loop. Part 13 makes it a loop and bounds it;
    here the point is the shape of the two turns and where each provider puts
    the tool result.
    """
    first = llm_call(question, tools=tools, meter=meter, tag=f"{tag}/select", **kwargs)
    if not first.tool_calls:
        return ToolTurn(question, None, {}, True, None, first.text)

    call = first.tool_calls[0]
    model = ARGUMENT_MODELS.get(call.name)
    valid = True
    if model is not None:
        try:
            validate_tool_call(call, model)
        except ValidationError:
            valid = False

    observation = run_tool(call)
    turns: list[Message] = [
        Message("user", question),
        Message("assistant", first.text, tool_calls=(call,)),
        tool_result(call, observation),
    ]
    second = llm_call(turns, tools=tools, meter=meter, tag=f"{tag}/answer", **kwargs)
    return ToolTurn(question, call.name, call.arguments, valid, observation, second.text)


# --- the eval set -----------------------------------------------------------
# Twelve questions, three per tool. Written so that a *reader* can tell which
# tool is right; whether the model can is the measurement.

EVAL: list[tuple[str, str]] = [
    ("Convert 32 Celsius to Fahrenheit.", "convert_temperature"),
    ("What is 100C in F?", "convert_temperature"),
    ("How warm is 75 Fahrenheit in Celsius?", "convert_temperature"),
    ("How many rows are in the table above?", "summarize_table"),
    ("List the column names in that JSON table.", "summarize_table"),
    ("Count the records in the data I pasted.", "summarize_table"),
    ("Where is order ORD-4417?", "lookup_order"),
    ("What is the status of ORD-2280?", "lookup_order"),
    ("Has ORD-9001 shipped yet?", "lookup_order"),
    ("Email the customer about ORD-4417 to say it is delayed.", "notify_customer"),
    ("Text the buyer of ORD-2280 that it arrives tomorrow.", "notify_customer"),
    ("Let the customer for ORD-9001 know we refunded them.", "notify_customer"),
]


def score_toolset(tools: list[ToolSpec], **kwargs: Any) -> tuple[int, int, list[ToolTurn]]:
    """Run the eval set against one tool spec. Returns ``(correct, total, turns)``."""
    turns = [ask_with_tools(question, tools, **kwargs) for question, _ in EVAL]
    correct = sum(1 for turn, (_, want) in zip(turns, EVAL, strict=True) if turn.chosen == want)
    return correct, len(EVAL), turns


# --- structured output ------------------------------------------------------


class Ticket(BaseModel):
    """What a support message should become before it enters your system."""

    summary: str = Field(description="One line, under 12 words.")
    priority: int = Field(ge=1, le=5, description="1 is highest.")
    area: Literal["billing", "returns", "technical", "orders"] = Field(
        description="Which queue it belongs in."
    )
    needs_human: bool = Field(description="True when a person must read it.")


def extract_ticket(message: str, *, max_repairs: int = 2, **kwargs: Any) -> Any:
    """Turn a support message into a validated :class:`Ticket`."""
    return call_structured(
        f"Turn this customer message into a ticket:\n\n{message}",
        Ticket,
        max_repairs=max_repairs,
        tag="part-04/extract",
        **kwargs,
    )


# --- the demonstration ------------------------------------------------------


def _bad_vs_good() -> None:
    print("1. The same four capabilities, described two ways\n")
    for label, tools in (("BAD_TOOLS", BAD_TOOLS), ("GOOD_TOOLS", GOOD_TOOLS)):
        spec = next(t for t in tools if t.name in {"process_data", "summarize_table"})
        print(f"   {label} — the tool that swallows everything")
        print(f"     name        {spec.name}")
        print(
            f"     description {spec.description[:66]}{'...' if len(spec.description) > 66 else ''}"
        )
        props = spec.parameters.get("properties", {})
        print(
            f"     parameters  {', '.join(f'{k}: {v.get("type", "?")}' for k, v in props.items())}"
        )
        print(f"     required    {spec.parameters.get('required', '— none —')}")
        print()


def _wire_formats() -> None:
    print("2. One spec, two wire formats\n")
    spec = next(t for t in GOOD_TOOLS if t.name == "convert_temperature")
    openai = spec.to_openai()
    anthropic = spec.to_anthropic()
    print(f"   openai     top-level keys: {sorted(openai)}")
    print("              schema lives at function.parameters")
    print(f"   anthropic  top-level keys: {sorted(anthropic)}")
    print("              schema lives at input_schema, and `strict` sits beside it")
    print("\n   Same ToolSpec. Authoring against either one directly means")
    print("   rewriting every tool when the path changes.\n")


def _tool_turn() -> None:
    print("3. A tool call, executed, answered\n")
    call = ToolCall(
        id="c1", name="convert_temperature", arguments={"value": 32, "from_unit": "celsius"}
    )
    provider = FakeProvider(tool_script=[call, None], script=["32C is 89.6F."])
    turn = ask_with_tools("Convert 32 Celsius to Fahrenheit.", GOOD_TOOLS, provider=provider)
    print(f"   question    {turn.question}")
    print(f"   chose       {turn.chosen}({json.dumps(turn.arguments)})")
    print(f"   arguments   {'valid' if turn.valid else 'INVALID'}")
    print(f"   observation {turn.observation}")
    print(f"   answer      {turn.answer}\n")


def _bad_arguments() -> None:
    print("4. What a weak model actually sends\n")
    wrong = [
        ToolCall(
            id="c1", name="convert_temperature", arguments={"value": "32", "from_unit": "Celsius"}
        ),
        ToolCall(id="c2", name="convert_temperature", arguments={"value": 32.0}),
        ToolCall(id="c3", name="lookup_order", arguments={"query": "ORD-4417"}),
    ]
    for call in wrong:
        print(f"   {json.dumps(call.arguments)}")
        print(f"     -> {run_tool(call)}")
    print('\n   Note which half fails. Pydantic coerces the string "32" to 32.0')
    print("   without complaint, so the stringly-typed number is not what breaks --")
    print('   the capitalised "Celsius" is. A schema with no enum would have taken')
    print("   it and mis-converted in silence.")
    print("   Returning the failure as data is what lets the model fix it.\n")


def _repair_loop() -> None:
    print("5. The repair loop, with a model that gets it wrong first\n")
    for invalid in (0, 1, 2):
        provider = FakeProvider(invalid_times=invalid)
        meter = CostMeter()
        try:
            result = extract_ticket(
                "I was charged twice and nobody has replied in a week.",
                provider=provider,
                meter=meter,
            )
        except SchemaViolation as exc:
            print(f"   invalid_times={invalid}  gave up after {exc.repairs} repair(s)")
            continue
        print(
            f"   invalid_times={invalid}  repairs={result.repairs}  calls={result.calls}  "
            f"area={result.value.area}"
        )
        if result.errors:
            print(f"       first complaint: {result.errors[0].splitlines()[0]}")
    print()

    provider = FakeProvider(invalid_times=3)
    try:
        extract_ticket("...", provider=provider, max_repairs=2)
    except SchemaViolation as exc:
        print(f"   Bounded: {exc}")
    print("   Three strikes is not a retry policy, it is a schema you should fix.\n")


def _repairs_are_not_retries() -> None:
    print("6. A repair is not a retry\n")
    provider = FakeProvider(fail_times=2, retry_after_s=0)
    result = extract_ticket("Where is my order?", provider=provider)
    print(
        f"   two 429s then success:  attempts={result.completion.attempts}  repairs={result.repairs}"
    )
    provider = FakeProvider(invalid_times=1)
    result = extract_ticket("Where is my order?", provider=provider)
    print(
        f"   one invalid then valid: attempts={result.completion.attempts}  repairs={result.repairs}"
    )
    print("\n   The ladder re-sends the same request; a 429 may not recur.")
    print("   The repair sends a different one, because the same request would")
    print("   produce the same invalid output. Two counters, two meanings.\n")


def main() -> int:
    print("=" * 72)
    print("Schema hardening, and getting an object back")
    print("=" * 72)
    print()
    _bad_vs_good()
    _wire_formats()
    _tool_turn()
    _bad_arguments()
    _repair_loop()
    _repairs_are_not_retries()
    print("On FSLLM_PATH=local the tool-selection eval is the real measurement:")
    print("  score_toolset(BAD_TOOLS) vs score_toolset(GOOD_TOOLS)")
    print("The fake provider does not choose tools, so it cannot answer that —")
    print("which is the honest limit of an offline demonstration.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
