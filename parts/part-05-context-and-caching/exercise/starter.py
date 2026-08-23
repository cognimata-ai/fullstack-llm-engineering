"""Exercise 05 — make the budget bind. Edit this file.

Sixty turns of support chat, an 8192-token window, and 1024 of that reserved for
the reply. The conversation is 9,138 tokens. Something has to give.

Four functions, and the interesting part is that two of them pull against each
other. Trimming keeps you inside the window; caching keeps you inside the
budget; and **trimming from the front destroys the cache**, because the cache is
a prefix match. Getting each one right in isolation is straightforward. The
grader checks that you have noticed they interact.

Nothing here calls a model. Every function is a conversation in and a number
out, so the grader runs offline in milliseconds.

Run `make grade PART=part-05-context-and-caching` to see how you are doing.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from fixtures import BUDGET, CannotFit, Finding, ToolSpec, TrimPlan, Verdict

from fsllm import Message
from fsllm.pricing import spec_for
from fsllm.tokens import estimate

__all__ = [
    "audit_prefix",
    "cache_verdict",
    "legal_cuts",
    "measure",
    "plan_trim",
]

# Codes your prefix audit must emit.
VOLATILE_DATE = "VOLATILE_DATE"
VOLATILE_ID = "VOLATILE_ID"
UNSORTED_JSON = "UNSORTED_JSON"
CONDITIONAL_SECTION = "CONDITIONAL_SECTION"
UNSTABLE_TOOL_ORDER = "UNSTABLE_TOOL_ORDER"

DATE_HINTS = ("today is", "current date", "generated at", "as of ")
ID_HINTS = ("session:", "request:", "trace:", "user id", "conversation:")
CONDITIONAL_HINTS = ("vip customer", "beta user", "experiment:", "variant:")


# --- your work --------------------------------------------------------------


def measure(
    messages: Sequence[Message],
    *,
    system: str | None = None,
    tools: Sequence[ToolSpec] | None = None,
) -> int:
    """Total prompt tokens for what would actually be sent.

    Three things count and people routinely count one of them:

    * the conversation,
    * the **system prompt**, which is not in ``messages`` and is sent every turn,
    * the **tool definitions**, which are re-sent every turn as well (Part 04).

    Use :func:`fsllm.tokens.estimate` rather than writing your own -- it already
    handles all three, and the point of this function is that you called it with
    everything.

    Args:
        messages: The conversation.
        system: The system prompt, if any.
        tools: The tools on offer, if any.

    Returns:
        The token count.

    Note:
        A budget that counts only the conversation is under by the system prompt
        plus the tool list, on every single turn, and the error grows with the
        size of the tool list rather than with the length of the chat.
    """
    raise NotImplementedError


def legal_cuts(messages: Sequence[Message]) -> set[int]:
    """Indices where the conversation may be cut without breaking it.

    A cut at index ``i`` keeps ``messages[:i]`` and ``messages[i:]``, dropping
    nothing yet -- this function only says *where* a boundary may fall.

    A boundary is illegal when the part that survives contains a ``"tool"`` turn
    whose ``tool_call_id`` matches no tool call in an assistant turn that also
    survives. Part 04 made that an orphan, and an orphan is a hard error on the
    frontier path rather than a degraded answer.

    Args:
        messages: The conversation.

    Returns:
        Every legal index, from ``0`` to ``len(messages)`` inclusive.

    Note:
        ``0`` and ``len(messages)`` are always legal -- keeping everything and
        keeping nothing both break nothing.
    """
    raise NotImplementedError


def plan_trim(
    messages: Sequence[Message],
    *,
    budget: int = BUDGET,
    system: str | None = None,
    tools: Sequence[ToolSpec] | None = None,
    keep_first: int = 2,
    keep_last: int = 6,
) -> TrimPlan:
    """Remove the smallest span from the middle that brings the prompt inside budget.

    Keep the first ``keep_first`` turns, keep the last ``keep_last``, and cut
    from the middle. Grow the cut one turn at a time from the smallest that
    could help and **stop at the first that fits**.

    Args:
        messages: The conversation.
        budget: Tokens the prompt may occupy.
        system: Counted, not dropped.
        tools: Counted, not dropped.
        keep_first: Protected opening turns.
        keep_last: Protected recent turns.

    Returns:
        A :class:`TrimPlan`. When nothing needs removing, ``dropped`` is empty
        and ``cut_at`` is ``(keep_first, keep_first)``.

    Raises:
        CannotFit: The protected turns alone exceed the budget. That is not a
            trimming problem and cannot be solved by trimming harder.

    Note:
        Take the **smallest** cut that works, not the largest. Growing the cut
        from the biggest allowed and returning the first fit also terminates,
        and throws away fifty turns to save two thousand tokens. This exact bug
        shipped in the reference implementation and was caught by running it.

        Every cut must land on a boundary :func:`legal_cuts` allows.
    """
    raise NotImplementedError


def audit_prefix(
    system: str,
    tools: Sequence[ToolSpec] | None = None,
) -> list[Finding]:
    """Report everything in a prefix that will stop it caching.

    The cache is a prefix match on exact bytes. Anything that differs between
    two requests invalidates the cache from that byte onward, and none of it
    raises -- the only symptom is a hit rate of zero.

    Five checks:

    * ``VOLATILE_DATE`` -- the prompt contains one of :data:`DATE_HINTS`,
      case-insensitively. A date in the system prompt changes the prefix daily
      at best and per-request at worst.
    * ``VOLATILE_ID`` -- one of :data:`ID_HINTS`. A session or request id makes
      every single request a unique prefix.
    * ``UNSORTED_JSON`` -- the prompt contains a JSON object whose keys are not
      in sorted order. ``json.dumps`` without ``sort_keys=True`` serialises a
      dict in insertion order, which is stable within a process and not across
      deployments.
    * ``CONDITIONAL_SECTION`` -- one of :data:`CONDITIONAL_HINTS`. Every
      combination of flags is a distinct prefix, so a handful of booleans
      fragments the cache into a dozen entries that each get one hit.
    * ``UNSTABLE_TOOL_ORDER`` -- ``tools`` is not sorted by name. Tools render
      at position 0, before the system prompt, so reordering them invalidates
      absolutely everything.

    Args:
        system: The system prompt as it would be sent.
        tools: The tools as they would be sent, in order.

    Returns:
        Findings, in any order.

    Note:
        The JSON check is the fiddly one. Find a ``{...}`` span, try to parse
        it, and compare the key order you got against the sorted order. A prompt
        with no JSON in it is not a finding.
    """
    raise NotImplementedError


def cache_verdict(
    prefix_tokens: int,
    *,
    model: str = "claude-opus-5",
    calls: int,
    ttl: str = "5m",
    output_tokens: int = 150,
) -> Verdict:
    """Decide whether caching this prefix pays, and say why either way.

    Three reasons not to cache, checked in this order:

    1. **Below the model's minimum.** ``spec_for(model).cache_min_tokens`` is
       512 on Opus 5, 1024 on Sonnet 5, 4096 on Haiku 4.5 -- per model, and not
       monotonic across generations. Below it the marker is ignored silently.
    2. **Too few calls.** A write costs 1.25x at a five-minute TTL and 2x at an
       hour, a read costs 0.1x. So the break-even is **2** calls at ``"5m"`` and
       **3** at ``"1h"``. One call always loses.
    3. Otherwise it pays, and ``saved_usd`` says by how much.

    The arithmetic for ``saved_usd``, over ``calls`` requests sharing the prefix:

    * uncached: ``calls * prefix_tokens`` at the input rate
    * cached: ``prefix_tokens`` at the write rate, plus
      ``(calls - 1) * prefix_tokens`` at the read rate

    Output tokens are the same either way, so they cancel and you may ignore
    ``output_tokens`` entirely -- it is in the signature because leaving it out
    invites the reader to wonder whether it mattered.

    Args:
        prefix_tokens: Size of the shared prefix.
        model: Which model, for its minimum and its rates.
        calls: How many requests will share the prefix.
        ttl: ``"5m"`` or ``"1h"``.
        output_tokens: Ignored, deliberately. See above.

    Returns:
        A :class:`Verdict` whose ``reason`` is a sentence, not a code.

    Note:
        ``spec.cache_write_rate(ttl=ttl)`` gives the right write rate for the
        TTL; ``spec.cache_read_per_mtok`` and ``spec.input_per_mtok`` give the
        other two. Divide by 1,000,000 -- the rates are per million tokens.
    """
    raise NotImplementedError


# --- provided ---------------------------------------------------------------


def render(findings: Sequence[Finding]) -> str:
    """Findings as aligned lines. Provided."""
    if not findings:
        return "prefix is stable"
    width = max(len(f.code) for f in findings)
    return "\n".join(
        f"  {f.code.ljust(width)}  {f.detail}" for f in sorted(findings, key=lambda f: f.code)
    )


def first_json_object(text: str) -> dict[str, Any] | None:
    """The first ``{...}`` span in ``text``, parsed, or None. Provided.

    A bracket scan rather than a parser, which is enough for a lint.
    """
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        parsed = json.loads(text[start : end + 1])
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


# The four names below are what the stubs above need.
_HINTS = (estimate, spec_for, CannotFit, TrimPlan)
