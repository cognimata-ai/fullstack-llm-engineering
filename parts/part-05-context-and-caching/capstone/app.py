"""The product, v0.5 — v0. A chat session that knows what it costs.

Changes from v0.4 (Part 04):

* the history **stops growing without bound**. Every turn is measured before it
  is sent; when the prompt would overflow, the session trims from the middle and
  says so.
* trimming happens on a **cadence**, not whenever it could. Every trim is a
  prompt-cache write, so shaving one turn off each turn is the worst of both
  worlds -- a comfortable window and a full cache write forever.
* the tool list is **sorted** and the system prompt is **frozen**, which is what
  makes the prefix cacheable at all. Both are enforced at startup rather than
  hoped for.
* ``/context`` shows the budget, ``/cache`` shows what caching actually did, and
  the closing line reports both.

This is the v0 milestone: a metered, multi-turn chat product that measures its
own context, refuses to overflow it, and can say at the end of a session what
caching saved and what it cost.

    FSLLM_PATH=local uv run python parts/part-05-context-and-caching/capstone/app.py
    FSLLM_PATH=fake  uv run python parts/part-05-context-and-caching/capstone/app.py --demo
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field, replace
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from fsllm import (
    BudgetExceeded,
    CachePolicy,
    Completion,
    ContextPolicy,
    CostMeter,
    FsllmError,
    Message,
    Path,
    ProviderError,
    RetryExhausted,
    ToolCall,
    ToolSpec,
    describe_errors,
    fit,
    get_settings,
    llm_call,
    tool_result,
    validate_tool_call,
)
from fsllm.caching import report
from fsllm.errors import ConfigError
from fsllm.pricing import spec_for
from fsllm.tokens import count_tokens

DEFAULT_LIMIT_USD = 0.25
MAX_TOOL_HOPS = 3

TRIM_EVERY = 5
"""Turns between trims.

Not a tuning knob so much as the lesson: every trim is a cache write, so a
session that trims whenever it *could* pays the write premium on every single
turn. Trim rarely, in large steps. See the chapter's cadence table.
"""

HEADROOM = 0.85
"""Trim when the prompt passes this fraction of the budget, not when it breaks it.

Waiting for the actual limit means the turn that discovers the problem is the
turn that fails. Leaving a margin means the trim happens on a turn that was
going to succeed anyway.
"""


def _default_meter() -> CostMeter:
    configured = get_settings().budget.limit_usd
    return CostMeter(limit_usd=configured if configured is not None else DEFAULT_LIMIT_USD)


# --- the frozen prefix -------------------------------------------------------
# Everything here is a module constant on purpose. A system prompt built at
# request time from a template, a date or a user id is a prefix that changes
# every request, and no cache_control marker anywhere recovers from that.

SYSTEM = (
    "You are a support agent for an online electronics retailer. Answer in at "
    "most three sentences. Confirm the order id before promising anything. "
    "Never invent a delivery date. Use a tool when one applies; answer "
    "directly when none does."
)


class LookupOrderArgs(BaseModel):
    order_id: str = Field(description="The order identifier, e.g. ORD-4417.")


class ConvertTemperatureArgs(BaseModel):
    value: float = Field(description="The numeric temperature to convert.")
    from_unit: Literal["celsius", "fahrenheit"] = Field(
        description="The unit the value is currently in."
    )


_TOOLS: list[ToolSpec] = [
    ToolSpec.from_model(
        "lookup_order",
        "Use to read the current status of one order, given its order id. Do "
        "not use it to change an order or to contact the customer.",
        LookupOrderArgs,
    ),
    ToolSpec.from_model(
        "convert_temperature",
        "Use when the user asks to convert a temperature between Celsius and "
        "Fahrenheit. Do not use it for any other kind of unit conversion.",
        ConvertTemperatureArgs,
    ),
]

TOOLS: list[ToolSpec] = sorted(_TOOLS, key=lambda t: t.name)
"""Sorted, and that is load-bearing.

Tools render at position 0, before the system prompt. Two requests that offer
the same tools in a different order share no prefix at all, so a tool list built
from a `set` or a dict iteration silently caches nothing.
"""

ARGUMENT_MODELS: dict[str, type[BaseModel]] = {
    "lookup_order": LookupOrderArgs,
    "convert_temperature": ConvertTemperatureArgs,
}


def run_tool(call: ToolCall) -> str:
    """Execute a tool call. Failures come back as data, with a hint (v0.4)."""
    model = ARGUMENT_MODELS.get(call.name)
    if model is None:
        return json.dumps(
            {"error": f"no tool named {call.name!r}", "retry_hint": "use one of the listed tools"}
        )
    try:
        args = validate_tool_call(call, model)
    except ValidationError as exc:
        return json.dumps(
            {
                "error": "arguments failed validation",
                "detail": describe_errors(exc),
                "retry_hint": "call the tool again with arguments matching its schema",
            }
        )
    if isinstance(args, LookupOrderArgs):
        return json.dumps({"order_id": args.order_id, "status": "in transit", "eta_days": 2})
    if isinstance(args, ConvertTemperatureArgs):
        if args.from_unit == "celsius":
            return json.dumps({"value": round(args.value * 9 / 5 + 32, 2), "unit": "fahrenheit"})
        return json.dumps({"value": round((args.value - 32) * 5 / 9, 2), "unit": "celsius"})
    return json.dumps({"error": "unreachable"})


# --- startup checks ----------------------------------------------------------


class UnstablePrefix(FsllmError):
    """The prefix would not cache, so saying it is cached would be a lie."""


def check_prefix(tools: list[ToolSpec], *, model: str, path: Path) -> str | None:
    """Refuse a prefix that cannot cache, or explain why caching is off.

    Returns a note to print when caching is unavailable rather than broken --
    the local path has no cache at all, and a short prefix is under the model's
    floor. Neither is an error; both are worth saying out loud, because a
    session that claims to be caching and is not is the failure this part is
    about.

    Raises:
        UnstablePrefix: The tool list is unsorted, which is a real defect.
    """
    names = [t.name for t in tools]
    if names != sorted(names):
        raise UnstablePrefix(
            "the tool list is not sorted by name.\n"
            "  Tools render at position 0, so any reordering between requests\n"
            "  invalidates the entire cache -- silently, with a 0% hit rate as\n"
            "  the only symptom. Sort them once, at import."
        )
    if path is not Path.FRONTIER:
        return f"caching: unavailable on the {path.value} path"

    prefix = count_tokens([], system=SYSTEM, tools=tools, model=model, path=path)
    minimum = spec_for(model, path=path.value).cache_min_tokens
    if prefix.tokens < minimum:
        return (
            f"caching: off -- the prefix is {prefix} against {model}'s "
            f"{minimum}-token floor, so a marker would be ignored silently"
        )
    return None


# --- the session -------------------------------------------------------------


@dataclass
class ChatSession:
    """A conversation that measures itself before it speaks."""

    system: str = SYSTEM
    tools: list[ToolSpec] = field(default_factory=lambda: list(TOOLS))
    policy: ContextPolicy = field(
        default_factory=lambda: ContextPolicy(
            limit_tokens=8192, reserve_output=1024, keep_first=4, keep_last=6
        )
    )
    cache: CachePolicy | None = field(default_factory=CachePolicy)
    max_tokens: int = 300
    meter: CostMeter = field(default_factory=_default_meter)
    history: list[Message] = field(default_factory=list)
    archived: list[Message] = field(default_factory=list)
    completions: list[Completion] = field(default_factory=list)
    last_tools: list[str] = field(default_factory=list)
    last_trim: str | None = None
    turns_since_trim: int = 0

    # Stage 2 (Parts 06-11): the context stops being only the conversation.

    @property
    def tokens(self) -> int:
        """What the next request would cost in prompt tokens."""
        return count_tokens(
            self.history, system=self.system, tools=self.tools, path=get_settings().path
        ).tokens

    def _maybe_trim(self) -> None:
        """Trim on a cadence, and only when the prompt is genuinely close.

        Two conditions, both needed. The headroom check stops us trimming a
        session that does not need it; the cadence check stops us trimming every
        turn once it does, because every trim is a cache write.
        """
        self.turns_since_trim += 1
        crowded = self.tokens > self.policy.prompt_budget * HEADROOM
        if not crowded:
            return
        if self.turns_since_trim < TRIM_EVERY and self.tokens <= self.policy.prompt_budget:
            return

        try:
            fitted = fit(self.history, self.policy, system=self.system, tools=self.tools)
        except ConfigError as exc:
            self.last_trim = f"cannot trim: {exc}"
            return
        if not fitted.trimmed:
            return
        # Archive rather than discard. A dropped turn is only gone if you throw
        # it away, and Part 22 turns this list into durable memory.
        self.archived.extend(fitted.dropped)
        self.history = fitted.messages
        self.turns_since_trim = 0
        self.last_trim = fitted.summarise()

    def ask(self, prompt: str) -> Completion:
        self.history.append(Message("user", prompt))
        self.last_tools = []
        self.last_trim = None
        self._maybe_trim()

        for hop in range(MAX_TOOL_HOPS + 1):
            completion = llm_call(
                self.history,
                system=self.system,
                tools=self.tools,
                cache=self.cache,
                max_tokens=self.max_tokens,
                meter=self.meter,
                tag=f"capstone/v0.5/{'tool' if hop else 'ask'}",
            )
            self.completions.append(completion)
            if not completion.tool_calls:
                self.history.append(Message("assistant", completion.text))
                return completion

            self.history.append(
                Message("assistant", completion.text, tool_calls=completion.tool_calls)
            )
            for call in completion.tool_calls:
                self.last_tools.append(call.name)
                self.history.append(tool_result(call, run_tool(call)))

        note = f"(stopped after {MAX_TOOL_HOPS} tool calls without an answer)"
        self.history.append(Message("assistant", note))
        return replace(completion, text=note)

    @property
    def user_turns(self) -> int:
        return sum(1 for m in self.history if m.role == "user")

    def context_line(self) -> str:
        used = self.tokens
        budget = self.policy.prompt_budget
        bar = "#" * int(20 * min(1.0, used / budget)) + "." * (
            20 - int(20 * min(1.0, used / budget))
        )
        return (
            f"context [{bar}] {used}/{budget} tokens "
            f"({len(self.history)} live, {len(self.archived)} archived)"
        )

    def cache_line(self) -> str:
        if not self.completions:
            return "cache: nothing to report yet"
        if self.completions[0].path != "frontier":
            return f"cache: not available on the {self.completions[0].path} path"
        return "cache: " + report(self.completions).summarise()


# --- the loop ----------------------------------------------------------------


def _apply_command(session: ChatSession, line: str) -> str | None:
    if not line.startswith("/"):
        return None
    parts = line.split(maxsplit=1)
    name, raw = parts[0], (parts[1].strip() if len(parts) > 1 else None)

    if name == "/context":
        lines = [session.context_line()]
        if session.archived:
            lines.append(f"    archived: {len(session.archived)} turn(s), recoverable")
        lines.append(f"    turns since last trim: {session.turns_since_trim}")
        return "\n".join(lines)
    if name == "/cache":
        return session.cache_line()
    if name == "/tools":
        return "tools (sorted, so the prefix is stable):\n" + "\n".join(
            f"    {t.name}" for t in session.tools
        )
    if name == "/archive":
        if not session.archived:
            return "nothing archived yet"
        return "archived turns:\n" + "\n".join(
            f"    {m.role:10} {m.content[:60]}" for m in session.archived[:8]
        )
    if name == "/trim":
        before = session.tokens
        session.turns_since_trim = TRIM_EVERY
        session._maybe_trim()
        return session.last_trim or f"nothing to trim ({before} tokens)"
    if raw is None:
        return f"unknown command {name}"
    return f"unknown command {name}"


def run(session: ChatSession) -> int:
    settings = get_settings()
    try:
        note = check_prefix(session.tools, model=settings.model, path=Path(settings.path))
    except UnstablePrefix as exc:
        print(f"{exc}", file=sys.stderr)
        return 1
    if note:
        session.cache = None

    print(f"path={settings.path.value}  model={settings.model}")
    limit = session.meter.limit_usd
    print(f"budget=${limit:.2f}" if limit else "budget=unlimited")
    print(f"window={session.policy.limit_tokens}  prompt budget={session.policy.prompt_budget}")
    print(note or f"caching: tools + system, {(session.cache or CachePolicy()).ttl} TTL")
    print("/context  /cache  /tools  /archive  /trim   ctrl-d to stop\n")

    code = 0
    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line in {"quit", "exit"}:
            break

        message = _apply_command(session, line)
        if message is not None:
            print(f"   {message}\n")
            continue

        try:
            completion = session.ask(line)
        except BudgetExceeded as exc:
            print(f"\nbudget reached: {exc}", file=sys.stderr)
            code = 1
            break
        except RetryExhausted as exc:
            print(f"\nprovider unavailable after retries: {exc.last_error}", file=sys.stderr)
            code = 1
            break
        except ProviderError as exc:
            print(f"\nrequest rejected: {exc}", file=sys.stderr)
            code = 1
            break
        except FsllmError as exc:
            print(f"\n{exc}", file=sys.stderr)
            code = 1
            break

        print(f"\n{completion.text}\n")
        if session.last_trim:
            print(f"   trimmed: {session.last_trim}")
        used = f"   tools: {', '.join(session.last_tools)}" if session.last_tools else ""
        print(f"   {completion.summary()}{used}")
        print(f"   {session.context_line()}")
        print(f"   session: {session.meter.summary()}\n")

    print(f"\n{session.user_turns} turns | {session.meter.summary()}")
    print(session.context_line())
    print(session.cache_line())
    return code


def demo() -> None:
    """Show the machinery without a model. Run with ``--demo``."""
    from pathlib import Path as FilePath

    data = FilePath(__file__).resolve().parents[1] / "data" / "support_session.json"
    turns = [Message(t["role"], t["content"]) for t in json.loads(data.read_text())["turns"]]

    session = ChatSession()
    session.history = list(turns)
    print("loaded the 60-turn session into a fresh v0.5 session\n")
    print(f"   {session.context_line()}")
    print(f"   over budget by {session.tokens - session.policy.prompt_budget} tokens\n")

    session.turns_since_trim = TRIM_EVERY
    session._maybe_trim()
    print(f"   after one trim: {session.last_trim}")
    print(f"   {session.context_line()}\n")

    print("the order id survives because keep_first=4 protects it:")
    kept = any("ORD-4417" in m.content for m in session.history)
    print(f"   ORD-4417 still in context: {kept}\n")

    print("an unsorted tool list is refused at startup:")
    try:
        check_prefix(list(reversed(TOOLS)), model="claude-opus-5", path=Path.FRONTIER)
    except UnstablePrefix as exc:
        print(f"   REFUSED: {exc}")


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if "--demo" in args:
        demo()
        return 0
    return run(ChatSession())


if __name__ == "__main__":
    raise SystemExit(main())
