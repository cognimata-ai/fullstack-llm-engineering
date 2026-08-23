"""Getting an object back, not a hope.

Constraining a reply to a schema and *validating* it are different things, and
conflating them is why so much production code parses JSON inside a `try` and
shrugs. Even with `output_config.format` set, a reply can arrive truncated at
`max_tokens`, wrapped in prose, or -- on a small local model, constantly --
shaped almost right: a number as `"twelve"`, an enum as `"Celsius"` when the
schema said `"celsius"`, a required field simply absent.

So there are two loops, and telling them apart is the whole idea.

**The retry ladder** (:mod:`fsllm.retry`) re-sends *the same request* after a
transport failure. A 429 is worth repeating because the next second may differ.

**The repair loop** (here) sends *a different request*: the model's own bad
output, the validator's complaint about it, and an instruction to try again.
Re-sending the original unchanged would produce the same invalid output, because
nothing about the request caused it to fail -- the model did.

Counting them together would make both numbers meaningless, so
:class:`Structured` reports ``attempts`` (transport) and ``repairs`` (schema)
separately.

    >>> from pydantic import BaseModel
    >>> class Ticket(BaseModel):
    ...     summary: str
    ...     priority: int
    >>> result = call_structured("Summarise: disk full on db-3", Ticket)  # doctest: +SKIP
    >>> result.value.priority, result.repairs                            # doctest: +SKIP

Authored here. Nothing in the audited pool of 41 repositories feeds a validation
error back to the model; the ones that validate at all either raise or fall back
to a regex.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

from fsllm.config import Path, Settings
from fsllm.errors import FsllmError
from fsllm.harness import PromptLike, llm_call
from fsllm.meter import CostMeter
from fsllm.providers import Provider
from fsllm.tools import ToolSpec
from fsllm.types import Completion, Message, ToolCall

DEFAULT_MAX_REPAIRS = 2
"""Two. A third rarely helps and every one is a billed call -- see the chapter."""


class SchemaViolation(FsllmError):
    """The model never produced output the schema accepts.

    Attributes:
        repairs: How many repair attempts were spent before giving up.
        errors: The validation complaint from each attempt, oldest first.
        last_text: The final raw reply, so the failure can be inspected rather
            than guessed at.
    """

    def __init__(self, *, repairs: int, errors: Sequence[str], last_text: str) -> None:
        super().__init__(
            f"output still invalid after {repairs} repair(s): {errors[-1] if errors else 'n/a'}"
        )
        self.repairs = repairs
        self.errors = tuple(errors)
        self.last_text = last_text


@dataclass(frozen=True, slots=True)
class Structured[TModel: BaseModel]:
    """A validated object, and what it cost to get one.

    Attributes:
        value: The parsed, validated model instance.
        completion: The final :class:`~fsllm.types.Completion`.
        repairs: Extra calls spent showing the model its own errors. ``0`` is
            the happy path and the number to watch: a schema that needs a repair
            on a third of calls is a schema to fix, not a loop to lengthen.
        errors: Validation complaints, oldest first. Empty when ``repairs`` is 0.
        cost_usd: Total across every call, repairs included. ``completion``
            carries only the last one, and reporting that as the cost of the
            operation understates it by exactly the amount you care about.
        calls: How many requests were sent in total.
    """

    value: TModel
    completion: Completion
    repairs: int = 0
    errors: tuple[str, ...] = ()
    cost_usd: float = 0.0
    calls: int = 1

    def __str__(self) -> str:
        return str(self.value)


def schema_of(model: type[BaseModel]) -> dict[str, Any]:
    """The JSON Schema a provider needs, hardened for strict mode."""
    from fsllm.tools import harden

    schema = model.model_json_schema()
    schema.pop("title", None)
    return harden(schema)


def describe_errors(error: ValidationError, *, limit: int = 6) -> str:
    """Render a Pydantic failure as something a model can act on.

    Three properties matter, and Pydantic's default ``str(error)`` has none of
    them: name the field path, say what was expected, and quote what arrived.
    "1 validation error for Ticket" tells the model nothing it can use.
    """
    lines: list[str] = []
    for item in error.errors()[:limit]:
        location = ".".join(str(part) for part in item["loc"]) or "(root)"
        got = item.get("input")
        shown = json.dumps(got) if not isinstance(got, str) else f'"{got}"'
        if len(shown) > 60:
            shown = shown[:57] + '..."'
        lines.append(f"- {location}: {item['msg']} (received {shown})")
    remaining = len(error.errors()) - limit
    if remaining > 0:
        lines.append(f"- ...and {remaining} more")
    return "\n".join(lines)


def repair_turns(bad_output: str, complaint: str, model: type[BaseModel]) -> list[Message]:
    """The two turns that make up one repair.

    The assistant turn replays what the model said. Omitting it and sending only
    the complaint asks the model to fix something it can no longer see, which is
    how a repair loop produces a *second* different invalid answer instead of a
    correction.
    """
    return [
        Message("assistant", bad_output),
        Message(
            "user",
            "That response failed validation:\n"
            f"{complaint}\n\n"
            f"Return only a JSON object matching this schema, with no prose, no "
            f"markdown fence and no explanation:\n"
            f"{json.dumps(schema_of(model), indent=2)}",
        ),
    ]


def extract_json(text: str) -> str:
    """Pull the JSON object out of a reply that may be wrapped in prose.

    Not a parser -- a bracket scan. A model told to emit JSON will sometimes emit
    ``Here you go:`` first, or fence it in triple backticks, and refusing that
    reply outright spends a repair on a formatting habit rather than on a real
    schema failure.
    """
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.split("```")[1] if "```" in stripped[3:] else stripped[3:]
        if stripped.startswith("json"):
            stripped = stripped[4:]
        stripped = stripped.strip()
    start, end = stripped.find("{"), stripped.rfind("}")
    if start == -1 or end <= start:
        return stripped
    return stripped[start : end + 1]


def validate_text[T: BaseModel](text: str, model: type[T]) -> T:
    """Parse and validate a reply, or raise :class:`pydantic.ValidationError`.

    A reply that is not JSON at all is reported as a validation error rather
    than a ``JSONDecodeError``, so the repair loop has one thing to catch and
    one way to describe the problem.
    """
    return model.model_validate_json(extract_json(text))


def validate_tool_call[T: BaseModel](call: ToolCall, model: type[T]) -> T:
    """Validate a tool call's arguments against the model that defined them.

    ``strict`` tool use makes this redundant on the frontier path and does
    nothing at all on a small local model, which is the path where the arguments
    actually arrive wrong.
    """
    if call.raw_arguments is not None:
        return model.model_validate_json(extract_json(call.raw_arguments))
    return model.model_validate(call.arguments)


def call_structured[TModel: BaseModel](
    prompt: PromptLike,
    schema: type[TModel],
    *,
    system: str | None = None,
    max_repairs: int = DEFAULT_MAX_REPAIRS,
    model: str | None = None,
    path: Path | str | None = None,
    max_tokens: int | None = None,
    temperature: float | None = None,
    tools: Sequence[ToolSpec] | None = None,
    meter: CostMeter | None = None,
    tag: str | None = None,
    provider: Provider | None = None,
    settings: Settings | None = None,
    constrain: bool = True,
) -> Structured[TModel]:
    """Call a model and come back with a validated instance of ``schema``.

    Args:
        prompt: As :func:`fsllm.llm_call`.
        schema: A Pydantic model describing the reply.
        max_repairs: How many times to show the model its own validation error
            and re-ask. ``0`` disables repair and raises on the first failure.
        constrain: Also send the schema to the provider, so the reply is
            constrained as well as checked. Turn it off to see how much the
            constraint was doing -- on a small local model, a great deal.
        system, model, path, max_tokens, temperature, tools, meter, tag,
            provider, settings: Passed to :func:`fsllm.llm_call`.

    Returns:
        A :class:`Structured` carrying the value, the repair count and the
        total cost.

    Raises:
        SchemaViolation: Still invalid after ``max_repairs``.
        BudgetExceeded: A repair would breach the budget. Repairs are billed
            calls and the gate applies to each one, which is the correct
            behaviour and occasionally a surprising one.
    """
    output_schema = schema_of(schema) if constrain else None
    turns: list[Message] = list(_as_turns(prompt))
    errors: list[str] = []
    total_cost = 0.0
    calls = 0

    for repair in range(max_repairs + 1):
        completion = llm_call(
            turns,
            system=system,
            model=model,
            path=path,
            max_tokens=max_tokens,
            temperature=temperature,
            tools=tools,
            output_schema=output_schema,
            meter=meter,
            tag=tag if repair == 0 else f"{tag or 'structured'}/repair-{repair}",
            provider=provider,
            settings=settings,
        )
        calls += 1
        total_cost += completion.cost_usd

        try:
            value = validate_text(completion.text, schema)
        except ValidationError as exc:
            complaint = describe_errors(exc)
            errors.append(complaint)
            if repair == max_repairs:
                raise SchemaViolation(
                    repairs=repair, errors=errors, last_text=completion.text
                ) from exc
            turns = [*turns, *repair_turns(completion.text, complaint, schema)]
            continue

        return Structured(
            value=value,
            completion=completion,
            repairs=repair,
            errors=tuple(errors),
            cost_usd=total_cost,
            calls=calls,
        )

    raise AssertionError("unreachable: the loop returns or raises")  # pragma: no cover


def _as_turns(prompt: PromptLike) -> list[Message]:
    if isinstance(prompt, str):
        return [Message("user", prompt)]
    return [
        item if isinstance(item, Message) else Message(item["role"], item["content"])  # type: ignore[arg-type]
        for item in prompt
    ]
