"""A 60-turn session against an 8k window, and what caching does about it.

Three demonstrations, in the order the chapter makes them.

**The window binds.** A synthetic support session grows past an 8192-token
window. Without management the request is rejected or silently truncated; with
:func:`fsllm.context.fit` it keeps running, and you can see exactly what was
given up.

**Trimming is not free.** Dropping the middle invalidates the prompt cache from
that point on, because the cache is a prefix match. Trimming every turn and
trimming every tenth turn cost different amounts, and it is not the amount
people expect.

**Caching is arithmetic, not a flag.** A write costs 1.25x and a read 0.1x, so
the break-even is two calls at a five-minute TTL and three at an hour. Below it,
turning caching on is a premium paid for nothing.

Everything runs offline:

    uv run python parts/part-05-context-and-caching/worked_example.py

Against a real small window, where truncation is a hard edge rather than an
abstraction:

    FSLLM_PATH=local uv run python parts/part-05-context-and-caching/worked_example.py

Context-manager architecture adapted from ``NirDiamant/Agent_Memory_Techniques``
(Apache-2.0). See REFERENCES.md for what changed and why the salience scorer
did not come with it.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path as FilePath

from fsllm import (
    CachePolicy,
    Completion,
    ContextPolicy,
    CostMeter,
    Message,
    ToolSpec,
    Usage,
    fit,
    llm_call,
    would_overflow,
)
from fsllm.caching import break_even_calls, report
from fsllm.context import Summariser
from fsllm.errors import ConfigError
from fsllm.pricing import cost_usd, spec_for
from fsllm.tokens import estimate

DATA = FilePath(__file__).parent / "data"

# The window an 8192-token local model actually gives you, minus room for a
# reply. Part 05's whole point is that this binds long before a 1M window does.
LOCAL_WINDOW = 8192
RESERVE = 1024

SYSTEM = (
    "You are a support agent for an online electronics retailer. Answer in at "
    "most three sentences. Confirm the order id before promising anything. "
    "Never invent a delivery date."
)

TOOLS: list[ToolSpec] = [
    ToolSpec(
        name="lookup_order",
        description=(
            "Use to read the current status of one order, given its order id. "
            "Do not use it to change an order or to contact the customer."
        ),
        parameters={
            "type": "object",
            "properties": {
                "order_id": {"type": "string", "description": "The order id, e.g. ORD-4417."}
            },
            "required": ["order_id"],
            "additionalProperties": False,
        },
    ),
]


# --- the session ------------------------------------------------------------


def load_session(path: FilePath | None = None) -> list[Message]:
    """The 60-turn support session. Synthetic, committed, and labelled as such."""
    path = path or DATA / "support_session.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [Message(t["role"], t["content"]) for t in payload["turns"]]


def growth_table(session: list[Message], *, every: int = 10) -> list[tuple[int, int, float]]:
    """Prompt tokens and cumulative cost as the session grows, unmanaged.

    Returns ``(turns, prompt_tokens, cumulative_usd)``. The point is the shape:
    prompt tokens grow linearly with turns, so cumulative cost grows with the
    *square* of them.
    """
    rows: list[tuple[int, int, float]] = []
    cumulative = 0.0
    for index in range(1, len(session) + 1):
        prefix = session[:index]
        tokens = estimate(prefix, system=SYSTEM, tools=TOOLS).tokens
        cumulative += cost_usd(
            "claude-opus-5", Usage(input_tokens=tokens, output_tokens=120), path="frontier"
        )
        if index % every == 0 or index == len(session):
            rows.append((index, tokens, cumulative))
    return rows


# --- compaction -------------------------------------------------------------


def make_summariser(*, live: bool = False, meter: CostMeter | None = None) -> Summariser:
    """A summariser for :func:`fsllm.context.fit`.

    Offline it returns a deterministic stand-in, so the notebook and the tests
    produce the same bytes on every machine. With ``live=True`` it is a real
    model call -- which is the honest cost of compaction and the reason
    ``min_compact_turns`` exists.
    """

    def offline(span: Sequence[Message]) -> str:
        users = [m.content for m in span if m.role == "user"]
        return (
            f"Earlier, over {len(span)} turns, the customer asked about "
            f"{len(users)} topics including: "
            + "; ".join(u[:48] for u in users[:3])
            + ". No delivery date was promised."
        )

    def online(span: Sequence[Message]) -> str:
        transcript = "\n".join(f"{m.role}: {m.content}" for m in span)
        completion = llm_call(
            "Summarise this support conversation in three sentences. Keep every "
            "order id, every commitment made, and every open question. Drop "
            "pleasantries.\n\n" + transcript,
            max_tokens=200,
            meter=meter,
            tag="part-05/compact",
        )
        return completion.text

    return online if live else offline


# --- caching ----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Scenario:
    """A cache scenario priced against its own counterfactual."""

    name: str
    calls: list[Completion]

    def summary(self) -> str:
        return f"{self.name:34} {report(self.calls).summarise()}"


def synth(*, fresh: int, read: int = 0, write: int = 0, out: int = 150) -> Completion:
    """A completion with a given usage shape, priced from the real table."""
    usage = Usage(
        input_tokens=fresh, cache_read_tokens=read, cache_write_tokens=write, output_tokens=out
    )
    return Completion(
        text="",
        model="claude-opus-5",
        provider="anthropic",
        path="frontier",
        usage=usage,
        cost_usd=cost_usd("claude-opus-5", usage, path="frontier"),
        latency_s=0.0,
    )


def cache_scenarios(prefix_tokens: int = 12_000, turns: int = 10) -> list[Scenario]:
    """Four ways to run the same ten turns over the same large prefix."""
    tail = 200
    no_cache = [synth(fresh=prefix_tokens + tail) for _ in range(turns)]
    warm = [synth(fresh=tail, write=prefix_tokens)] + [
        synth(fresh=tail, read=prefix_tokens) for _ in range(turns - 1)
    ]
    # A breakpoint placed after content that changes every request: every call
    # writes a new entry and reads none of them.
    thrash = [synth(fresh=tail, write=prefix_tokens) for _ in range(turns)]
    # Trimming the front every turn invalidates the prefix every turn, which is
    # the same thing by a different route.
    trimmed = [synth(fresh=tail, write=prefix_tokens) for _ in range(turns)]
    return [
        Scenario("no cache", no_cache),
        Scenario("cached, stable prefix", warm),
        Scenario("cached, volatile prefix", thrash),
        Scenario("cached, trimmed every turn", trimmed),
    ]


# --- the demonstration ------------------------------------------------------


def _the_window_binds(session: list[Message]) -> None:
    print("1. The window binds, and cost grows faster than turn count\n")
    print(f"   {'turns':>6} {'prompt tokens':>14} {'cumulative $':>13}")
    for turns, tokens, cumulative in growth_table(session):
        flag = "  <- past an 8k window" if tokens > LOCAL_WINDOW - RESERVE else ""
        print(f"   {turns:>6} {tokens:>14} {cumulative:>13.4f}{flag}")
    print("\n   Prompt tokens grow linearly with turns, so the running total")
    print("   grows with the square of them. Nothing is wrong; that is just")
    print("   what re-sending the whole conversation every turn costs.\n")


def _fitting(session: list[Message]) -> None:
    print("2. Three ways to make it fit\n")
    policy_drop = ContextPolicy(limit_tokens=LOCAL_WINDOW, reserve_output=RESERVE)
    policy_compact = ContextPolicy(limit_tokens=LOCAL_WINDOW, reserve_output=RESERVE, compact=True)

    unmanaged = estimate(session, system=SYSTEM, tools=TOOLS).tokens
    print(
        f"   unmanaged                  {unmanaged} tokens -- over budget by "
        f"{unmanaged - policy_drop.prompt_budget}"
    )

    dropped = fit(session, policy_drop, system=SYSTEM, tools=TOOLS)
    print(f"   keep the ends, drop middle {dropped.summarise()}")

    compacted = fit(
        session,
        policy_compact,
        system=SYSTEM,
        tools=TOOLS,
        summarise=make_summariser(),
    )
    print(f"   compact the middle         {compacted.summarise()}")
    print(f"\n   The summary that replaced {len(compacted.dropped)} turns:")
    print(f"     {(compacted.summary or '')[:150]}...")
    print("\n   Compaction keeps more and costs a model call. Dropping keeps")
    print("   less and costs nothing. Which is right depends on whether the")
    print("   middle contained an order number.\n")


def _tool_pairing(session: list[Message]) -> None:
    print("3. A trim that would orphan a tool result is not allowed\n")
    from fsllm.context import _cut_points
    from fsllm.types import ToolCall, tool_result

    call = ToolCall(id="t1", name="lookup_order", arguments={"order_id": "ORD-4417"})
    with_tools = [
        Message("user", "where is ORD-4417?"),
        Message("assistant", "", tool_calls=(call,)),
        tool_result(call, '{"status": "in transit"}'),
        Message("assistant", "It is in transit."),
    ]
    legal = _cut_points(with_tools)
    for index in range(len(with_tools) + 1):
        verdict = "legal" if index in legal else "ILLEGAL -- orphans the tool result"
        print(f"   cut at {index}: {verdict}")
    print("\n   Part 04 made an orphan tool_result a hard error. Trimming at an")
    print("   arbitrary index produces one about half the time, so fit() only")
    print("   cuts where the pairing survives.\n")


def _caching() -> None:
    print("4. Caching is arithmetic\n")
    for scenario in cache_scenarios():
        print(f"   {scenario.summary()}")
    print(
        f"\n   Break-even: {break_even_calls()} calls at a 5m TTL, "
        f"{break_even_calls(ttl='1h')} at 1h."
    )
    print("   The third row is the failure nobody notices: a respectable-looking")
    print("   run that writes every turn and reads nothing, costing 1.25x forever.")
    print("   The fourth is the same failure caused by trimming the front.\n")


def _minimums() -> None:
    print("5. Below the floor, the marker does nothing and says nothing\n")
    for model in ("claude-opus-5", "claude-sonnet-5", "claude-opus-4-7", "claude-haiku-4-5"):
        minimum = spec_for(model, path="frontier").cache_min_tokens
        print(f"   {model:20} minimum {minimum:5} tokens")
    print()
    for prefix in (200, 600, 5000):
        for model in ("claude-opus-5", "claude-haiku-4-5"):
            try:
                CachePolicy().check(prefix, model=model)
            except ConfigError:
                print(f"   {prefix:5}-token prefix on {model:20} -> refused")
            else:
                print(f"   {prefix:5}-token prefix on {model:20} -> caches")
    print("\n   The floor is not monotonic across generations: 512 on Opus 5,")
    print("   4096 on Opus 4.6 and Haiku 4.5. A prompt that caches on the newest")
    print("   model silently does not on an older one, with no error either way.\n")


def _stability(session: list[Message]) -> None:
    print("6. What breaks a prefix\n")
    policy = ContextPolicy(limit_tokens=LOCAL_WINDOW, reserve_output=RESERVE)
    print(f"   would_overflow at 10 turns: {would_overflow(session[:10], policy, system=SYSTEM)}")
    print(f"   would_overflow at 60 turns: {would_overflow(session, policy, system=SYSTEM)}")
    print()
    print("   Silent invalidators, all of which sit in the prefix:")
    for item in (
        'f"Today is {date.today()}" in the system prompt',
        "json.dumps(config) without sort_keys=True",
        "a per-user id interpolated into the system prompt",
        "tools=build_tools(user) -- tools render at position 0",
        "if flag: system += ... -- every combination is a distinct prefix",
    ):
        print(f"     - {item}")
    print("\n   None of these raise. They just make the hit rate zero.\n")


def main() -> int:
    session = load_session()
    print("=" * 72)
    print(f"Make the budget bind -- {len(session)} turns against an {LOCAL_WINDOW}-token window")
    print("=" * 72)
    print()
    _the_window_binds(session)
    _fitting(session)
    _tool_pairing(session)
    _caching()
    _minimums()
    _stability(session)
    print("The v0 milestone: a chat product that measures its own context,")
    print("refuses to overflow it, and can say what caching saved.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
