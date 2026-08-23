"""Exercise 05 — make the budget bind. Reference solution.

Four functions: measure everything that is actually sent, find the boundaries a
cut may fall on, take the smallest cut that works, audit a prefix for the things
that silently stop it caching, and price the decision.

Read this after your own attempt passes.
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
    return estimate(messages, system=system, tools=tools).tokens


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
    legal: set[int] = set()
    for index in range(len(messages) + 1):
        issued: set[str] = set()
        orphaned = False
        for message in messages[index:]:
            if message.role == "assistant":
                issued.update(call.id for call in message.tool_calls)
            elif message.role == "tool" and message.tool_call_id not in issued:
                orphaned = True
                break
        if not orphaned:
            legal.add(index)
    return legal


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
    turns = list(messages)
    total = measure(turns, system=system, tools=tools)
    if total <= budget:
        return TrimPlan(keep=turns, dropped=[], cut_at=(keep_first, keep_first), tokens=total)

    head = keep_first
    tail_start = len(turns) - keep_last
    if tail_start <= head:
        raise CannotFit(
            f"the protected turns alone are {total} tokens against a budget of "
            f"{budget}; lower keep_first/keep_last or raise the limit"
        )

    legal = legal_cuts(turns)
    # Smallest cut first. Growing from the largest allowed also terminates and
    # throws away most of the conversation to save a little.
    for end in range(head + 1, tail_start + 1):
        if end not in legal:
            continue
        keep = [*turns[:head], *turns[end:]]
        tokens = measure(keep, system=system, tools=tools)
        if tokens <= budget:
            return TrimPlan(keep=keep, dropped=turns[head:end], cut_at=(head, end), tokens=tokens)

    keep = [*turns[:head], *turns[tail_start:]]
    raise CannotFit(
        f"even with {tail_start - head} turn(s) dropped the prompt is "
        f"{measure(keep, system=system, tools=tools)} tokens against a budget "
        f"of {budget}; the protected turns are too large"
    )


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
    findings: list[Finding] = []
    lowered = system.lower()

    for hint in DATE_HINTS:
        if hint in lowered:
            findings.append(
                Finding(VOLATILE_DATE, f"{hint!r} puts a date at the front of the prefix")
            )
            break
    for hint in ID_HINTS:
        if hint in lowered:
            findings.append(Finding(VOLATILE_ID, f"{hint!r} makes every request a unique prefix"))
            break
    for hint in CONDITIONAL_HINTS:
        if hint in lowered:
            findings.append(
                Finding(
                    CONDITIONAL_SECTION,
                    f"{hint!r} is a conditional section; each combination is its own prefix",
                )
            )
            break

    parsed = first_json_object(system)
    if parsed is not None:
        keys = list(parsed)
        if keys != sorted(keys):
            findings.append(
                Finding(
                    UNSORTED_JSON,
                    "embedded JSON keys are in insertion order; use sort_keys=True",
                )
            )

    names = [tool.name for tool in tools or ()]
    if names != sorted(names):
        findings.append(
            Finding(
                UNSTABLE_TOOL_ORDER,
                "tools render at position 0; sort them by name or nothing caches",
            )
        )
    return findings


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
    spec = spec_for(model, path="frontier")
    needed = 3 if ttl == "1h" else 2

    if prefix_tokens < spec.cache_min_tokens:
        return Verdict(
            worth_it=False,
            reason=(
                f"{prefix_tokens} tokens is below {model}'s "
                f"{spec.cache_min_tokens}-token minimum, so the marker would be "
                f"ignored without an error"
            ),
            break_even_calls=needed,
        )
    if calls < needed:
        return Verdict(
            worth_it=False,
            reason=(
                f"{calls} call(s) sharing the prefix; a {ttl} TTL needs {needed} "
                f"before the write premium pays for itself"
            ),
            break_even_calls=needed,
        )

    per_token = 1_000_000
    uncached = calls * prefix_tokens * spec.input_per_mtok / per_token
    cached = (
        prefix_tokens * spec.cache_write_rate(ttl=ttl)
        + (calls - 1) * prefix_tokens * spec.cache_read_per_mtok
    ) / per_token
    return Verdict(
        worth_it=True,
        reason=(
            f"{calls} calls over a {prefix_tokens}-token prefix at a {ttl} TTL: "
            f"${cached:.4f} cached against ${uncached:.4f} uncached"
        ),
        saved_usd=uncached - cached,
        break_even_calls=needed,
    )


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
