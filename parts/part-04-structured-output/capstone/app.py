"""The product, v0.4 — the assistant can act, and its tools are reviewed.

Changes from v0.3 (Part 03):

* ``ask()`` offers tools. When the model picks one, the session runs it and
  hands the result back so the model can answer with it.
* Tool arguments are validated against the Pydantic model that produced their
  schema, and a failure comes back to the model **as data** with a hint rather
  than as an exception that ends the turn.
* Every tool passes a schema linter **at startup**. A spec with a God Tool, an
  undescribed parameter or an open object does not load.
* ``/tools`` lists what is offered, ``/lint`` shows the review, and the ledger
  tags each call with the phase it belonged to.

The startup lint is the argument of this version. A prompt is at least visible
in a diff; a tool schema is usually a dict three files away that nobody reads
after the day it was written, and the model's behaviour depends on it as much as
on the prompt. Everything else in this repository is reviewed. This reviews the
tools.

    FSLLM_PATH=local uv run python parts/part-04-structured-output/capstone/app.py
    FSLLM_PATH=fake  uv run python parts/part-04-structured-output/capstone/app.py --lint
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from fsllm import (
    BudgetExceeded,
    Completion,
    CostMeter,
    FsllmError,
    Message,
    Path,
    ProviderError,
    RetryExhausted,
    ToolCall,
    ToolSpec,
    describe_errors,
    get_settings,
    llm_call,
    tool_result,
    validate_tool_call,
)
from fsllm.pricing import spec_for

DEFAULT_LIMIT_USD = 0.25
MAX_TOOL_HOPS = 3
"""One question may need a couple of tools. It does not need thirty -- Part 13."""


def _default_meter() -> CostMeter:
    configured = get_settings().budget.limit_usd
    return CostMeter(limit_usd=configured if configured is not None else DEFAULT_LIMIT_USD)


# --- v0.2 and v0.3, carried forward -----------------------------------------


@dataclass(frozen=True, slots=True)
class Sampling:
    """The dials, and whether they have been touched."""

    temperature: float | None = None
    top_p: float | None = None
    seed: int | None = None

    @property
    def touched(self) -> bool:
        return any(v is not None for v in (self.temperature, self.top_p, self.seed))

    def describe(self) -> str:
        if not self.touched:
            return "provider defaults"
        return " ".join(
            f"{name}={value}"
            for name, value in (("T", self.temperature), ("top_p", self.top_p), ("seed", self.seed))
            if value is not None
        )


class UnsupportedDial(FsllmError):
    """The configured model rejects a dial the session has set."""


class UnreviewedTool(FsllmError):
    """A tool spec did not pass the startup lint."""


def check_dials(sampling: Sampling, *, path: Path, model: str) -> None:
    """Refuse at startup rather than 400 on the first turn."""
    if not sampling.touched or path is not Path.FRONTIER:
        return
    if spec_for(model, path=path.value).supports_sampling:
        return
    raise UnsupportedDial(
        f"{model} does not accept sampling parameters -- they were removed on "
        f"Opus 4.7 and later, and the API returns 400.\n"
        f"  set FSLLM_FRONTIER__EFFORT instead (low|medium|high|xhigh|max),\n"
        f"  or run the same session on FSLLM_PATH=local where the dials are real."
    )


SYSTEM_PROMPT = (
    "You are a terse assistant for software engineers. Answer in at most three "
    "sentences. Prefer concrete detail over hedging. Use a tool when one "
    "applies; answer directly when none does."
)


# --- v0.4: the tools --------------------------------------------------------


class LookupOrderArgs(BaseModel):
    order_id: str = Field(description="The order identifier, e.g. ORD-4417.")


class ConvertTemperatureArgs(BaseModel):
    value: float = Field(description="The numeric temperature to convert.")
    from_unit: Literal["celsius", "fahrenheit"] = Field(
        description="The unit the value is currently in."
    )


TOOLS: list[ToolSpec] = [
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

ARGUMENT_MODELS: dict[str, type[BaseModel]] = {
    "lookup_order": LookupOrderArgs,
    "convert_temperature": ConvertTemperatureArgs,
}


def run_tool(call: ToolCall) -> str:
    """Execute a tool call. Failures come back as data, with a hint.

    A tool that raises ends the turn and takes the conversation with it. A tool
    that returns ``{"error": ..., "retry_hint": ...}`` hands the model something
    it can act on -- once. The hop limit in :meth:`ChatSession.ask` is what stops
    "once" becoming "until the budget runs out".
    """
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


# --- the startup review -----------------------------------------------------

GENERIC_VERBS = ("process", "handle", "execute", "run", "do", "manage", "perform")
GENERIC_PARAMS = ("data", "input", "query", "text", "value", "args", "payload", "content")
DISAMBIGUATORS = ("do not", "don't", "not for", "instead of", "rather than", "only")
MIN_DESCRIPTION_WORDS = 8


def lint_tools(tools: list[ToolSpec]) -> list[str]:
    """The exercise's linter, trimmed to what a startup check needs.

    Deliberately the *whole* set of checks rather than a subset: a lint that
    only runs some of the rules teaches people the rules it skips do not matter.
    """
    problems: list[str] = []
    for tool in tools:
        words = (tool.description or "").split()
        lowered = (tool.description or "").lower()
        if len(words) < MIN_DESCRIPTION_WORDS:
            problems.append(f"{tool.name}: description is {len(words)} word(s)")
        if not any(marker in lowered for marker in DISAMBIGUATORS):
            problems.append(f"{tool.name}: description never says when not to use it")

        properties: dict[str, Any] = tool.parameters.get("properties", {})
        if tool.name.split("_")[0].lower() in GENERIC_VERBS:
            problems.append(f"{tool.name}: named after a generic verb")
        elif len(properties) == 1:
            only_name, only_schema = next(iter(properties.items()))
            if (
                only_schema.get("type") == "string"
                and not (only_schema.keys() & {"enum", "pattern", "format"})
                and only_name.lower() in GENERIC_PARAMS
            ):
                problems.append(f"{tool.name}: one unconstrained string named {only_name!r}")

        for name, schema in properties.items():
            if "type" not in schema and "enum" not in schema:
                problems.append(f"{tool.name}.{name}: no type and no enum")
            if not schema.get("description"):
                problems.append(f"{tool.name}.{name}: no description")

        closed = tool.to_anthropic()["input_schema"]
        if properties and not closed.get("required"):
            problems.append(f"{tool.name}: no required list")
    return problems


def review_tools(tools: list[ToolSpec]) -> None:
    """Refuse to start with a tool spec that would not pass review.

    Raises:
        UnreviewedTool: Any tool failed the lint.
    """
    problems = lint_tools(tools)
    if problems:
        raise UnreviewedTool(
            "these tools would not pass review:\n"
            + "\n".join(f"  - {problem}" for problem in problems)
            + "\n  fix the spec, or drop the tool. A schema the model reads is"
            "\n  as load-bearing as the prompt, and less visible."
        )


# --- the session ------------------------------------------------------------


@dataclass
class ChatSession:
    """A conversation with a budget, a ledger, dials and tools."""

    system: str = SYSTEM_PROMPT
    tools: list[ToolSpec] = field(default_factory=lambda: list(TOOLS))
    max_tokens: int = 300
    sampling: Sampling = field(default_factory=Sampling)
    meter: CostMeter = field(default_factory=_default_meter)
    history: list[Message] = field(default_factory=list)
    last_tools: list[str] = field(default_factory=list)

    # v0.5 (Part 05): history stops growing without bound, and the tool list
    # becomes a cache prefix instead of tokens paid for on every turn.

    def ask(self, prompt: str) -> Completion:
        """One question, up to :data:`MAX_TOOL_HOPS` tool calls, one answer."""
        self.history.append(Message("user", prompt))
        self.last_tools = []

        for hop in range(MAX_TOOL_HOPS + 1):
            completion = llm_call(
                self.history,
                system=self.system,
                tools=self.tools,
                max_tokens=self.max_tokens,
                temperature=self.sampling.temperature,
                seed=self.sampling.seed,
                meter=self.meter,
                tag=f"capstone/v0.4/{'tool' if hop else 'ask'}",
            )
            if not completion.tool_calls:
                self.history.append(Message("assistant", completion.text))
                return completion

            # The assistant turn carrying the calls has to be replayed, or the
            # results below answer calls the provider has no record of.
            self.history.append(
                Message("assistant", completion.text, tool_calls=completion.tool_calls)
            )
            for call in completion.tool_calls:
                self.last_tools.append(call.name)
                self.history.append(tool_result(call, run_tool(call)))

        # Out of hops with the model still asking. Say so rather than looping:
        # an unbounded tool conversation is the doom loop Part 13 bounds.
        note = f"(stopped after {MAX_TOOL_HOPS} tool calls without an answer)"
        self.history.append(Message("assistant", note))
        return replace(completion, text=note)

    @property
    def turns(self) -> int:
        return sum(1 for m in self.history if m.role == "user")


def _apply_command(session: ChatSession, line: str) -> str | None:
    """Handle a slash command. Returns a message, or None if the line is not one."""
    if not line.startswith("/"):
        return None
    parts = line.split(maxsplit=1)
    name, raw = parts[0], (parts[1].strip() if len(parts) > 1 else None)

    if name == "/tools":
        return "tools offered:\n" + "\n".join(
            f"    {t.name:22} {t.description[:56]}..." for t in session.tools
        )
    if name == "/lint":
        problems = lint_tools(session.tools)
        return (
            "lint: clean" if not problems else "lint:\n" + "\n".join(f"    {p}" for p in problems)
        )
    if name == "/schema":
        if raw is None:
            return "usage: /schema <tool>"
        spec = next((t for t in session.tools if t.name == raw), None)
        if spec is None:
            return f"no tool named {raw!r}"
        return json.dumps(spec.to_anthropic()["input_schema"], indent=2)

    if raw is None:
        return f"usage: {name} <value>"
    try:
        if name == "/temp":
            session.sampling = replace(session.sampling, temperature=float(raw))
        elif name == "/topp":
            session.sampling = replace(session.sampling, top_p=float(raw))
        elif name == "/seed":
            session.sampling = replace(session.sampling, seed=int(raw))
        else:
            return f"unknown command {name}"
    except ValueError:
        return f"{name}: {raw!r} is not a number"
    return f"dials: {session.sampling.describe()}"


def run(session: ChatSession) -> int:
    settings = get_settings()

    try:
        check_dials(session.sampling, path=Path(settings.path), model=settings.model)
        review_tools(session.tools)
    except (UnsupportedDial, UnreviewedTool) as exc:
        print(f"{exc}", file=sys.stderr)
        return 1

    print(f"path={settings.path.value}  model={settings.model}")
    limit = session.meter.limit_usd
    print(f"budget=${limit:.2f}" if limit else "budget=unlimited")
    print(f"tools={', '.join(t.name for t in session.tools)}  (lint clean)")
    print(f"dials={session.sampling.describe()}")
    print("/tools  /lint  /schema <tool>  /temp 0.7   ctrl-d to stop\n")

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
        used = f"   tools: {', '.join(session.last_tools)}" if session.last_tools else ""
        print(f"   {completion.summary()}{used}")
        print(f"   session: {session.meter.summary()}\n")

    print(f"\n{session.turns} turns | {session.meter.summary()}")
    return code


def demo_lint() -> None:
    """Show the startup review accepting and refusing. Run with ``--lint``."""
    print("the shipped spec:")
    problems = lint_tools(TOOLS)
    print("  " + ("clean" if not problems else "\n  ".join(problems)))

    bad = [
        ToolSpec(
            name="process_data",
            description="Process data.",
            parameters={"type": "object", "properties": {"data": {"type": "string"}}},
            strict=False,
        )
    ]
    print("\na spec somebody added in a hurry:")
    try:
        review_tools(bad)
    except UnreviewedTool as exc:
        print(f"  REFUSED at startup\n{exc}")


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if "--lint" in args:
        demo_lint()
        return 0
    return run(ChatSession())


if __name__ == "__main__":
    raise SystemExit(main())
