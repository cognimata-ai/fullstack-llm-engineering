"""Exercise 04 — schema hardening. Reference solution.

Two halves: a linter that names what is wrong with a tool spec, and the loop
that shows a model its own invalid output and asks again -- plus the classifier
that keeps that loop away from a rate limit, which is the part worth arguing
about.

Nothing here calls a model. Read it after your own attempt passes.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from fixtures import Asker, Finding, GaveUp, Parser, Repaired

from fsllm import ToolSpec
from fsllm.errors import ProviderError
from fsllm.types import Message

__all__ = [
    "TOOLS",
    "Finding",
    "GaveUp",
    "Repaired",
    "call_with_repair",
    "lint_tools",
    "repair_prompt",
    "should_repair",
]

# Codes your linter must emit. Using these exact strings is what lets the grader
# tell "found the God Tool" from "found something".
GOD_TOOL = "GOD_TOOL"
VAGUE_DESCRIPTION = "VAGUE_DESCRIPTION"
NO_DISAMBIGUATION = "NO_DISAMBIGUATION"
UNDESCRIBED_PARAM = "UNDESCRIBED_PARAM"
UNTYPED_PARAM = "UNTYPED_PARAM"
NO_REQUIRED = "NO_REQUIRED"
OPEN_OBJECT = "OPEN_OBJECT"
OVERLAPPING_TOOLS = "OVERLAPPING_TOOLS"

MIN_DESCRIPTION_WORDS = 8
"""Under this, a description is a label rather than an instruction."""

DISAMBIGUATORS = ("do not", "don't", "not for", "instead of", "rather than", "only")
"""A description that never says when *not* to reach for the tool is half written."""

GENERIC_VERBS = ("process", "handle", "execute", "run", "do", "manage", "perform")
"""A tool named after one of these has no object, and will swallow anything."""

GENERIC_PARAMS = ("data", "input", "query", "text", "value", "args", "payload", "content")
"""A lone argument with one of these names describes nothing about the call."""


# --- your work --------------------------------------------------------------


def lint_tools(tools: Sequence[ToolSpec]) -> list[Finding]:
    """Report every defect in a tool spec.

    Eight checks. Seven look at one tool; the last compares tools to each other.

    Per tool:

    * ``VAGUE_DESCRIPTION`` — the description is missing or shorter than
      :data:`MIN_DESCRIPTION_WORDS` words.
    * ``NO_DISAMBIGUATION`` — the description never says when not to use the
      tool. None of :data:`DISAMBIGUATORS` appears in it, case-insensitively.
    * ``GOD_TOOL`` — the tool's name begins with one of :data:`GENERIC_VERBS`,
      **or** it has exactly one property which is an unconstrained ``string``
      (no ``enum``, ``pattern`` or ``format``) named in :data:`GENERIC_PARAMS`.
      Either way it is a tool that can be argued into any question.
    * ``UNTYPED_PARAM`` — a property with neither ``type`` nor ``enum``. The
      model is guessing, and so is your validator.
    * ``UNDESCRIBED_PARAM`` — a property with no ``description``. The parameter
      name is not documentation; ``value`` could be anything.
    * ``NO_REQUIRED`` — the schema has properties but no ``required`` list. The
      model will omit whichever one it finds hardest.
    * ``OPEN_OBJECT`` — ``additionalProperties`` is not ``False``. Strict mode
      is silently downgraded, and the model may invent fields.

    Across the set:

    * ``OVERLAPPING_TOOLS`` — two tools whose descriptions share most of their
      significant words. Nothing is wrong with either one alone; a model offered
      both has no basis to choose. Emit **one** finding per colliding pair, with
      ``tool`` naming both, sorted and joined by ``" / "``.

    Args:
        tools: The spec to review.

    Returns:
        Findings in whatever order you like — the grader sorts by code.

    Note:
        The one-parameter God Tool test is the interesting one, and note what it
        does *not* flag: ``lookup_order(order_id: string)`` is a single string
        argument too, and it is fine. ``query`` fits any question; ``order_id``
        does not. The name is the whole difference.
    """
    findings: list[Finding] = []

    for tool in tools:
        description = tool.description or ""
        words = description.split()
        if len(words) < MIN_DESCRIPTION_WORDS:
            findings.append(
                Finding(
                    VAGUE_DESCRIPTION,
                    tool.name,
                    f"{len(words)} word(s); say what the tool is for",
                )
            )
        lowered = description.lower()
        if not any(marker in lowered for marker in DISAMBIGUATORS):
            findings.append(
                Finding(NO_DISAMBIGUATION, tool.name, "never says when not to use this tool")
            )

        properties: dict[str, Any] = tool.parameters.get("properties", {})

        if tool.name.split("_")[0].lower() in GENERIC_VERBS:
            findings.append(
                Finding(GOD_TOOL, tool.name, "named after a generic verb with no object")
            )
        elif len(properties) == 1:
            only_name, only_schema = next(iter(properties.items()))
            unconstrained = only_schema.get("type") == "string" and not (
                only_schema.keys() & {"enum", "pattern", "format"}
            )
            if unconstrained and only_name.lower() in GENERIC_PARAMS:
                findings.append(
                    Finding(
                        GOD_TOOL,
                        tool.name,
                        f"one unconstrained string named {only_name!r} fits any question",
                    )
                )

        for name, schema in properties.items():
            if "type" not in schema and "enum" not in schema:
                findings.append(
                    Finding(UNTYPED_PARAM, tool.name, f"{name} declares neither type nor enum")
                )
            if not schema.get("description"):
                findings.append(Finding(UNDESCRIBED_PARAM, tool.name, f"{name} has no description"))

        if properties and not tool.parameters.get("required"):
            findings.append(Finding(NO_REQUIRED, tool.name, "properties but no required list"))
        if tool.parameters.get("additionalProperties") is not False:
            findings.append(Finding(OPEN_OBJECT, tool.name, "additionalProperties is not false"))

    for index, left in enumerate(tools):
        for right in tools[index + 1 :]:
            if overlap(left.description, right.description) >= OVERLAP_THRESHOLD:
                findings.append(
                    Finding(
                        OVERLAPPING_TOOLS,
                        " / ".join(sorted((left.name, right.name))),
                        "descriptions say the same thing; the model cannot choose",
                    )
                )
    return findings


def should_repair(error: Exception) -> bool:
    """Decide whether showing the model its own error could possibly help.

    Repairing means sending a **different** request: the bad output plus the
    complaint about it. That is worth doing when the model produced something
    invalid, and worth nothing at all when the transport failed — a 429 is not
    the model's mistake, and re-asking it to try harder wastes a call to get the
    same 429.

    Args:
        error: Whatever ``parse`` or the caller raised.

    Returns:
        ``True`` for a validation failure, ``False`` for a
        :class:`~fsllm.errors.ProviderError` of any kind.

    Note:
        Get this backwards and the two failure modes swap costumes: transport
        errors get retried by a loop that cannot fix them, and real schema
        failures escape to the caller as if they were network trouble.
    """
    # A ProviderError is the transport's problem, and the retry ladder already
    # owns it. Everything else got here because `parse` refused what the model
    # said, which is the one failure a differently-worded request can fix.
    return not isinstance(error, ProviderError)


def repair_prompt(bad_output: str, complaint: str, schema: dict[str, Any]) -> str:
    """Write the user turn that asks the model to fix its output.

    Must contain, because a repair that omits any of them usually fails again:

    * the validator's ``complaint``, verbatim -- the field, the rule, the value;
    * the ``schema``, as JSON, so the model is not working from memory;
    * an instruction to return **only** JSON, with no prose and no fence.

    It must **not** contain the bad output -- that goes in the assistant turn
    :func:`call_with_repair` puts before this one, because that is where the
    model's own words belong.

    Args:
        bad_output: What the model said. Available for context; you do not have
            to include it, and the grader checks that you did not.
        complaint: The validator's message.
        schema: JSON Schema of the expected shape.
    """
    return (
        "That response failed validation:\n"
        f"{complaint}\n\n"
        "Return only a JSON object matching this schema. No prose, no markdown "
        "fence, no explanation:\n"
        f"{json.dumps(schema, indent=2)}"
    )


def call_with_repair(
    ask: Asker,
    parse: Parser,
    *,
    prompt: str,
    schema: dict[str, Any],
    max_repairs: int = 2,
) -> Repaired:
    """Ask, validate, and on failure show the model its mistake and ask again.

    The loop:

    1. Send the turns so far to ``ask``.
    2. ``parse`` the reply. If it returns, you are done.
    3. If it raises and :func:`should_repair` says no, re-raise unchanged.
    4. Otherwise append **two** turns -- an assistant turn carrying the bad
       output verbatim, and a user turn from :func:`repair_prompt` -- and go
       back to 1.
    5. After ``max_repairs`` repairs, raise :class:`GaveUp`.

    Args:
        ask: Called with the turns; returns the model's text. May raise.
        parse: Called with that text; returns a value or raises.
        prompt: The initial user turn.
        schema: Passed through to :func:`repair_prompt`.
        max_repairs: ``0`` disables repair entirely.

    Returns:
        A :class:`Repaired` carrying the value, the repair count, the
        complaints in order, and the total number of calls.

    Raises:
        GaveUp: Still invalid after ``max_repairs``.
        Exception: Anything :func:`should_repair` rejected, unchanged. Wrapping
            a transport error in a schema error loses the status code and the
            ``Retry-After``, and the retry ladder needs both.

    Note:
        Step 4 is the one to get right. Appending only the complaint asks the
        model to fix something it can no longer see, and re-sending the original
        prompt unchanged asks it to make the same mistake again. The grader
        checks that the second request differs from the first and that the bad
        output is in it.
    """
    turns: list[Message] = [Message("user", prompt)]
    complaints: list[str] = []
    last_output = ""

    for repair in range(max_repairs + 1):
        # `ask` may raise a transport error. It is not caught here: the retry
        # ladder above us owns that, and swallowing it would hide a 429 behind
        # a schema error.
        last_output = ask(turns)
        try:
            value = parse(last_output)
        except Exception as error:
            if not should_repair(error):
                raise
            complaints.append(str(error))
            if repair == max_repairs:
                raise GaveUp(
                    repairs=repair, complaints=complaints, last_output=last_output
                ) from error
            turns = [
                *turns,
                Message("assistant", last_output),
                Message("user", repair_prompt(last_output, str(error), schema)),
            ]
            continue
        return Repaired(
            value=value,
            repairs=repair,
            complaints=tuple(complaints),
            calls=repair + 1,
        )

    raise AssertionError("unreachable: the loop returns or raises")


# --- your hardened spec -----------------------------------------------------

# Written as JSON Schema rather than derived from Pydantic models, so that
# every property the linter checks is visible in one place. `worked_example.py`
# shows the `ToolSpec.from_model` form, which is what you would ship.
TOOLS: list[ToolSpec] = [
    ToolSpec(
        name="summarize_table",
        description=(
            "Use only to summarise JSON table rows that are already in this "
            "conversation. Do not use it for temperature conversion, order "
            "lookup or messaging."
        ),
        parameters={
            "type": "object",
            "properties": {
                "rows": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": "The JSON table rows to inspect.",
                },
                "operation": {
                    "type": "string",
                    "enum": ["count_rows", "list_columns"],
                    "description": "Which summary to compute.",
                },
            },
            "required": ["rows", "operation"],
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        name="convert_temperature",
        description=(
            "Use when the user asks to convert a temperature between Celsius "
            "and Fahrenheit. Do not use it for any other unit conversion."
        ),
        parameters={
            "type": "object",
            "properties": {
                "value": {
                    "type": "number",
                    "description": "The numeric temperature to convert.",
                },
                "from_unit": {
                    "type": "string",
                    "enum": ["celsius", "fahrenheit"],
                    "description": "The unit the value is currently in.",
                },
            },
            "required": ["value", "from_unit"],
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        name="lookup_order",
        description=(
            "Use to read the current status of one order, given its order id. "
            "Do not use it to change an order or to contact the customer."
        ),
        parameters={
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "description": "The order identifier, e.g. ORD-4417.",
                }
            },
            "required": ["order_id"],
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        name="notify_customer",
        description=(
            "Use to send the customer a message about an existing order. Do "
            "not use it to reply to the user in this conversation."
        ),
        parameters={
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "description": "The order the message is about.",
                },
                "body": {"type": "string", "description": "The message text to send."},
                "channel": {
                    "type": "string",
                    "enum": ["email", "sms"],
                    "description": "How to deliver the message.",
                },
            },
            "required": ["order_id", "body", "channel"],
            "additionalProperties": False,
        },
    ),
]


# --- provided ---------------------------------------------------------------


def significant_words(text: str) -> set[str]:
    """Content words in a description, for the overlap check. Provided."""
    stop = {
        "a", "an", "and", "are", "as", "at", "be", "by", "do", "for", "from",
        "in", "is", "it", "its", "not", "of", "on", "or", "the", "this", "to",
        "use", "used", "user", "when", "with", "you",
    }  # fmt: skip
    words = {w.strip(".,;:()").lower() for w in text.split()}
    return {w for w in words if w and w not in stop and len(w) > 2}


def overlap(left: str, right: str) -> float:
    """Jaccard overlap of two descriptions' content words. Provided."""
    a, b = significant_words(left), significant_words(right)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


OVERLAP_THRESHOLD = 0.6
"""Above this, two descriptions are saying the same thing."""


def render(findings: Sequence[Finding]) -> str:
    """Findings as aligned lines. Provided -- you do not need to change it."""
    if not findings:
        return "clean"
    width = max(len(f.code) for f in findings)
    return "\n".join(
        f"  {f.code.ljust(width)}  {f.tool or '(set)':22} {f.detail}"
        for f in sorted(findings, key=lambda f: (f.code, f.tool))
    )
