"""Exercise 04 — schema hardening under a weak model. Edit this file.

You inherit a four-tool spec that a large model mostly copes with and a small
one mostly does not: a God Tool, every parameter a string, no `required`, no
enums, and descriptions of three words. Your job is in two halves.

**Find the defects.** Write `lint_tools`, a linter that names what is wrong with
a tool spec — the checks a reviewer would make if tool specs went through
review, which they do not.

**Handle the ones you cannot prevent.** Even a perfect schema gets invalid
output back sometimes. Write the loop that shows the model its own mistake and
re-asks, and — the part people get wrong — the classifier that keeps it from
repairing a rate limit.

Then write `TOOLS`: the same four capabilities, hardened.

Nothing here calls a model. The loop takes its caller as an argument, so the
grader runs offline in milliseconds.

Run `make grade PART=part-04-structured-output` to see how you are doing.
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
    raise NotImplementedError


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
    raise NotImplementedError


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
    raise NotImplementedError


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
    raise NotImplementedError


# --- your hardened spec -----------------------------------------------------

TOOLS: list[ToolSpec] = [
    # Replace this with the four capabilities from `fixtures.BAD_TOOLS`, fixed.
    #
    #   summarize_table     rows, operation      <- the God Tool, bounded
    #   convert_temperature value, from_unit
    #   lookup_order        order_id
    #   notify_customer     order_id, body, channel
    #
    # `fixtures.REQUIRED_CAPABILITIES`, `fixtures.ENUM_PARAMETERS` and
    # `fixtures.NUMERIC_PARAMETERS` say exactly what the grader expects. Your
    # own `lint_tools` should have nothing to say about the result, and neither
    # should the grader's independent checks.
    #
    # `ToolSpec.from_model(name, description, PydanticModel)` derives the schema
    # from a model, which is the way you would do this in production. Writing
    # the JSON Schema by hand is also fine and is more instructive once.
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


# The three names below are what the stubs above need. Keeping the imports
# visible rather than letting a linter decide they are unused.
_HINTS = (json.dumps, Message, ProviderError)
