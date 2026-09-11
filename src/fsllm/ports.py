"""One agent, five runtimes -- and the probe that asks each of them the same thing.

:mod:`fsllm.contract` is the arithmetic. This is the part that goes and gets the
numbers: it hands **the identical three Python functions** to every runtime in
turn and records the contract each one derives, what each one does when the
docstring is incomplete, what each one does when the model sends an argument
the schema forbids, and what is reachable on the object each one hands back.

Three rules carried forward from :mod:`fsllm.lg`, which is the shape this
module copies:

* **The stimulus is the source, not any runtime.** :data:`PROBE_TOOLS` are
  fixed, declared and shared, so a difference between two rows is a difference
  between two runtimes rather than between two people's tool-writing habits.
* **Disagreements are published, not a rate.** :func:`compare` returns the
  losses. A fidelity number on its own is four different findings wearing one
  hat.
* **The recording is not the product.** None of these five runtimes is a
  dependency or an extra of this repository -- see the note below -- so
  :func:`available` gates every live entry point and the committed
  ``data/contracts.json`` stands in offline, in CI, and in the grader.

**Why none of them is installed.** Part 16 admitted ``langgraph`` as an extra
after measuring it, because only one of ``CLAUDE.md``'s three exclusion reasons
applied. Measured the same way, this part's five resolve to 352 wheels and 907 MB,
and one of them -- ``crewai``, at 134 wheels and 654 MB -- brings an ONNX
inference runtime and a vector database along with its roles and tasks. Two of the three reasons apply, so the answer is no. What runs in CI is
the arithmetic over the recordings, plus one live row: ``langchain_core`` is
already installed by the Part 16 extra, so its derivation is re-taken on every
push and a change in it fails the build.

Authored here. :data:`PROBE_TOOLS` adapt the board tools from
``ed-donner/agents`` (MIT); see the part's ``REFERENCES.md``.
"""

from __future__ import annotations

import json
import pathlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from fsllm.contract import (
    ArgumentCheck,
    Bound,
    Contract,
    Fidelity,
    Param,
    Surface,
    fidelity,
)
from fsllm.errors import ConfigError

__all__ = [
    "BOUNDS",
    "IMPORTS",
    "PROBE_TOOLS",
    "RUNTIMES",
    "Observation",
    "Report",
    "authored",
    "available",
    "compare",
    "derive",
    "load_observations",
    "probe",
    "probe_argument",
    "save_observations",
    "surface_of",
    "verify_bound",
    "version",
]


# --------------------------------------------------------------------------
# The stimulus
# --------------------------------------------------------------------------


def show_todos() -> list[dict[str, Any]]:
    """List every todo on the board, goals and steps, oldest first.

    Returns:
        One dict per todo.
    """
    return []


def plan_steps(goal_id: int, steps: list[str]) -> dict[str, Any]:
    """Break a goal into an ordered checklist of steps on the board.

    Args:
        goal_id: The id of the goal to break down.
        steps: Short descriptions of the steps to take, in order.

    Returns:
        The goal id and the ids of the steps created.
    """
    return {"goal_id": goal_id, "step_ids": list(range(len(steps)))}


def complete_task(task_id: int, result: str) -> dict[str, Any]:
    """Mark a todo done and record a short summary of what was accomplished.

    Args:
        task_id: The id of the todo to mark done.
        result: A short summary of what was accomplished.

    Returns:
        The task id and its new status.
    """
    return {"task_id": task_id, "status": "done"}


def plan_steps_bare(goal_id: int, steps: list[str]) -> dict[str, Any]:
    """Break a goal into an ordered checklist of steps on the board."""
    return {"goal_id": goal_id, "step_ids": list(range(len(steps)))}


def explode(task_id: int) -> dict[str, Any]:
    """Mark a todo done on a board that is locked.

    Args:
        task_id: The id of the todo to mark done.
    """
    raise RuntimeError("board is locked")


PROBE_TOOLS: tuple[Callable[..., Any], ...] = (show_todos, plan_steps, complete_task)
"""The three functions every runtime is handed, unchanged.

Adapted from ``ed-donner/agents`` ``5_agent_frameworks/2_strands_pydantic/``,
where the same three board tools appear twice -- once for Strands with a
Google-style ``Args:`` block, and once for Pydantic AI with the argument
descriptions folded into a single summary line. That the same author wrote the
same tool two ways for two runtimes is the observation this part starts from.

They carry the **most informative docstring the convention allows**, because
the measurement is what each runtime keeps from its best case. A worse docstring
would make every runtime look equally lossy, which is the mistake of measuring
your own input.

:func:`plan_steps_bare` is the same function with the ``Args:`` block removed,
and :func:`explode` is a tool that always fails. Both are stimuli too.
"""

AUTHORED_DESCRIPTIONS: Mapping[str, Mapping[str, str]] = {
    "show_todos": {},
    "plan_steps_bare": {},
    "explode": {"task_id": "The id of the todo to mark done."},
    "plan_steps": {
        "goal_id": "The id of the goal to break down.",
        "steps": "Short descriptions of the steps to take, in order.",
    },
    "complete_task": {
        "task_id": "The id of the todo to mark done.",
        "result": "A short summary of what was accomplished.",
    },
}
"""What the docstrings say, written out so :func:`authored` needs no parser.

Writing it twice would be a drift waiting to happen, so
``make_fixtures.py`` checks this against the docstrings themselves and refuses
to write if they disagree.
"""

AUTHORED_TYPES: Mapping[str, Mapping[str, tuple[str, str | None]]] = {
    "show_todos": {},
    "plan_steps": {"goal_id": ("integer", None), "steps": ("array", "string")},
    "complete_task": {"task_id": ("integer", None), "result": ("string", None)},
    "plan_steps_bare": {"goal_id": ("integer", None), "steps": ("array", "string")},
    "explode": {"task_id": ("integer", None)},
}
"""The argument models a person writes for the baseline row.

``plan_steps_bare`` is in here with **no** entry in
:data:`AUTHORED_DESCRIPTIONS`, and that is what "an incomplete docstring" means
for a runtime that does not read docstrings: you left the ``Field(description=)``
off. Nothing complains, and the schema goes out without it -- so the baseline's
answer to the incomplete case is ``drops``, the same as three of the frameworks.
Writing the schema by hand removes the parser, not the mistake.
"""


def authored(name: str) -> Contract:
    """The contract as written: everything the three functions actually claim.

    The reference the derivations are scored against, and deliberately *not*
    produced by any runtime. If one of them were the reference, this part would
    only be measuring how far the other six are from that one.

    It is what :func:`fsllm.tools.ToolSpec.from_model` produces from a Pydantic
    model of the same arguments -- closed, strict, every description present --
    which is also the baseline row in every table: write the schema yourself and
    nothing is lost, at the cost of writing it.
    """
    summaries = {
        "show_todos": "List every todo on the board, goals and steps, oldest first.",
        "plan_steps": "Break a goal into an ordered checklist of steps on the board.",
        "complete_task": "Mark a todo done and record a short summary of what was accomplished.",
        "plan_steps_bare": "Break a goal into an ordered checklist of steps on the board.",
        "explode": "Mark a todo done on a board that is locked.",
    }
    if name not in summaries:
        raise ConfigError(f"no authored contract for {name!r}")
    types = AUTHORED_TYPES[name]
    described = AUTHORED_DESCRIPTIONS[name]
    return Contract(
        name=name,
        description=summaries[name],
        params=tuple(
            Param(
                name=key,
                type=types[key][0],
                items=types[key][1],
                description=described.get(key, ""),
                required=True,
            )
            for key in types
        ),
        closed=True,
        strict=True,
        runtime="authored",
    )


# --------------------------------------------------------------------------
# The runtimes
# --------------------------------------------------------------------------

RUNTIMES: tuple[str, ...] = (
    "none",
    "langchain",
    "langchain-default",
    "smolagents",
    "openai-agents",
    "pydantic-ai",
    "strands",
    "crewai",
)
"""Seven rows: the five ported runtimes, the baseline, and Part 16's.

``none`` is :mod:`fsllm.agent` -- no framework, a hand-written loop, and the
schema written out as a Pydantic model. ``langchain`` is the tool layer
LangGraph builds on, so Part 16's runtime appears here without being re-taught;
it is also the only row CI re-derives live, because the Part 16 extra installs
it. The other five are the part's subject.

**Eight rows for seven runtimes**, because LangChain appears twice. ``@tool``
takes a ``parse_docstring`` argument that changes the derived contract
completely, and it defaults to ``False``. One library, two settings, and the
default is the lossy one -- which is the strongest single argument in this part
for measuring a runtime instead of reading about it.
"""

IMPORTS: Mapping[str, str] = {
    "none": "fsllm.tools",
    "langchain": "langchain_core.tools",
    "langchain-default": "langchain_core.tools",
    "smolagents": "smolagents",
    "openai-agents": "agents",
    "pydantic-ai": "pydantic_ai",
    "strands": "strands",
    "crewai": "crewai.tools",
}

DISTRIBUTIONS: Mapping[str, str] = {
    "none": "fsllm",
    "langchain": "langchain-core",
    "langchain-default": "langchain-core",
    "smolagents": "smolagents",
    "openai-agents": "openai-agents",
    "pydantic-ai": "pydantic-ai-slim",
    "strands": "strands-agents",
    "crewai": "crewai",
}

BOUNDS: Mapping[str, Bound] = {
    "none": Bound(
        "none",
        "Limits(max_steps=, max_tokens=, max_usd=, max_tool_errors=)",
        ("steps", "tokens", "cost", "faults"),
        gate="before",
        partial=True,
    ),
    "langchain": Bound(
        "langchain",
        "compiled.invoke(..., {'recursion_limit': n})",
        ("supersteps",),
        gate="after",
        partial=False,
    ),
    "langchain-default": Bound(
        "langchain-default",
        "compiled.invoke(..., {'recursion_limit': n})",
        ("supersteps",),
        gate="after",
        partial=False,
    ),
    "smolagents": Bound("smolagents", "agent.run(..., max_steps=n)", ("steps",), "after", False),
    "openai-agents": Bound(
        "openai-agents", "Runner.run(..., max_turns=n)", ("turns",), "after", False
    ),
    "pydantic-ai": Bound(
        "pydantic-ai",
        "UsageLimits(request_limit=, total_tokens_limit=, cost_limit=, tool_calls_limit=)",
        ("requests", "tokens", "cost", "steps"),
        gate="before",
        partial=False,
    ),
    "strands": Bound(
        "strands",
        "agent(..., limits=Limits(turns=, total_tokens=, output_tokens=))",
        ("turns", "tokens"),
        gate="after",
        partial=True,
    ),
    "crewai": Bound(
        "crewai",
        "Agent(max_iter=, max_execution_time=, max_rpm=)",
        ("steps", "time"),
        gate="after",
        partial=False,
    ),
}
"""What each runtime's bound counts. **Authored, and verified before it is used.**

The classification is a reading of each runtime's own documentation for the
knob; the *existence* of the knob is checked against the installed signature by
:func:`verify_bound`, which ``make_fixtures.py`` runs for every row and refuses
to write if one fails. Same two declared layers as everywhere else in this
repository: derived where it can be derived, authored where it cannot.

``gate`` is the column that repays reading. Part 13's first invariant is that
the gate precedes the call -- ``meter.reserve()`` prices the worst case and
raises before any network traffic, because reserving afterwards makes it a
report. Exactly one third-party runtime here does that, and it does it with a
flag whose name says so (``UsageLimits.count_tokens_before_request``). Strands
documents the opposite in its own docstring: caps are checked at the top of each
loop iteration, so the request that breached the cap has already been paid for.
"""


def available(runtime: str) -> bool:
    """Is this runtime importable here?

    ``False`` for five of the seven in this repository's environment, by design.
    Every offline path -- CI, the grader, a plane -- has to keep working when
    the answer is no, so nothing outside :func:`probe` may depend on it.
    """
    if runtime not in IMPORTS:
        raise ConfigError(f"unknown runtime {runtime!r}; expected one of {RUNTIMES}")
    import importlib.util

    try:
        return importlib.util.find_spec(IMPORTS[runtime]) is not None
    except (ImportError, ValueError):
        return False


def version(runtime: str) -> str | None:
    """The installed version, or ``None``. Recorded with every observation."""
    if not available(runtime):
        return None
    from importlib.metadata import PackageNotFoundError, distribution

    try:
        return distribution(DISTRIBUTIONS[runtime]).version
    except PackageNotFoundError:  # pragma: no cover - importable but unregistered
        return None


def _require(runtime: str) -> None:
    if not available(runtime):
        raise ConfigError(
            f"{runtime} is not installed, and this repository does not install it. "
            "Load the committed recording in the part's data/contracts.json instead."
        )


# --------------------------------------------------------------------------
# Deriving a contract
# --------------------------------------------------------------------------


def derive(runtime: str, fn: Callable[..., Any]) -> Contract:
    """Ask ``runtime`` what it makes of ``fn``, and read the answer back.

    One adapter per runtime, each reaching for the place that runtime keeps the
    schema it is going to send:

    ============== ================================================
    ``none``        :meth:`fsllm.tools.ToolSpec.from_model` -- there is
                    nothing to derive, so the Pydantic model is written out
    ``langchain``   ``@tool(parse_docstring=True)`` then
                    ``convert_to_openai_tool``
    ``smolagents``  ``Tool.inputs`` -- not JSON Schema, normalised here
    ``openai-agents`` ``FunctionTool.params_json_schema``
    ``pydantic-ai`` ``Tool.tool_def.parameters_json_schema``
    ``strands``     ``tool_spec['inputSchema']['json']``
    ``crewai``      ``args_schema.model_json_schema()``
    ============== ================================================

    Two of these have a second setting that changes the answer, and both
    defaults are the lossy one. ``langchain``'s ``parse_docstring`` defaults to
    ``False``, which pastes the raw docstring into the description and derives
    no parameter descriptions at all; this adapter passes ``True``, the good
    branch, so the recorded row is LangChain **at its best**. The default is
    measured separately and reported in the chapter, because a default is what
    most code ships with.
    """
    _require(runtime)
    return _ADAPTERS[runtime](fn)


def _derive_none(fn: Callable[..., Any]) -> Contract:
    """Ours. There is no derivation -- the schema is written, so nothing is lost.

    The cost is the writing, and it is a real cost: the argument model and the
    function signature are two statements of one shape and they can drift. That
    trade is the baseline row, not an argument that the baseline wins.
    """
    from pydantic import BaseModel, Field, create_model

    from fsllm.tools import ToolSpec

    name = fn.__name__
    described = AUTHORED_DESCRIPTIONS[name]
    types = AUTHORED_TYPES[name]
    annotations = {"integer": int, "string": str, "array": list[str]}
    # ``Field(description=None)`` emits no description at all, which is exactly
    # what leaving one out of the model looks like. That is this row's answer to
    # the incomplete case, and it is silent.
    fields: dict[str, Any] = {
        key: (annotations[types[key][0]], Field(description=described.get(key) or None))
        for key in types
    }
    model: type[BaseModel] = create_model(f"{name}_args", **fields)
    summary = (fn.__doc__ or "").strip().splitlines()[0]
    spec = ToolSpec.from_model(name, summary, model)
    contract = Contract.from_schema(
        spec.name,
        spec.description,
        spec.to_anthropic()["input_schema"],
        runtime="none",
        strict=True,
    )
    return contract


def _derive_langchain(fn: Callable[..., Any]) -> Contract:
    from langchain_core.tools import tool as lc_tool
    from langchain_core.utils.function_calling import convert_to_openai_tool

    built = lc_tool(fn, parse_docstring=True)
    encoded = convert_to_openai_tool(built)["function"]
    return Contract.from_schema(
        str(encoded["name"]),
        str(encoded.get("description", "")),
        encoded.get("parameters") or {},
        runtime="langchain",
    )


def _derive_langchain_default(fn: Callable[..., Any]) -> Contract:
    """The same decorator with its own default, which is the lossy branch.

    ``parse_docstring=False`` is what ``@tool`` does when you do not say
    otherwise, and it is what almost every snippet in the audited pool ships.
    It pastes the whole docstring -- summary, ``Args:`` block, indentation,
    ``Returns:`` -- into the description and derives no parameter descriptions
    at all. The information is not lost; it is moved out of the field the
    provider renders beside each argument.
    """
    from langchain_core.tools import tool as lc_tool
    from langchain_core.utils.function_calling import convert_to_openai_tool

    built = lc_tool(fn)
    encoded = convert_to_openai_tool(built)["function"]
    return Contract.from_schema(
        str(encoded["name"]),
        str(encoded.get("description", "")),
        encoded.get("parameters") or {},
        runtime="langchain-default",
    )


def _derive_smolagents(fn: Callable[..., Any]) -> Contract:
    """smolagents does not emit JSON Schema; it emits its own ``inputs`` dict.

    Normalised here so the row is comparable, and flagged
    ``schema_native=False`` so nobody reads the comparison as one between seven
    JSON Schemas. What reaches the model is whatever the agent's prompt template
    renders that dict into -- one more layer between your docstring and the
    contract, and one this part does not measure.
    """
    import smolagents

    built = smolagents.tool(fn)
    schema = {
        "type": "object",
        "properties": dict(built.inputs),
        "required": [k for k, v in built.inputs.items() if not v.get("nullable")],
    }
    return Contract.from_schema(
        built.name,
        built.description,
        schema,
        runtime="smolagents",
        schema_native=False,
    )


def _derive_openai_agents(fn: Callable[..., Any]) -> Contract:
    import agents

    built = agents.function_tool(fn)
    return Contract.from_schema(
        built.name,
        built.description or "",
        built.params_json_schema,
        runtime="openai-agents",
        strict=bool(built.strict_json_schema),
    )


def _derive_pydantic_ai(fn: Callable[..., Any]) -> Contract:
    from pydantic_ai.tools import Tool

    built = Tool(fn)
    definition = built.tool_def
    return Contract.from_schema(
        definition.name,
        definition.description or "",
        definition.parameters_json_schema,
        runtime="pydantic-ai",
        strict=getattr(definition, "strict", None),
    )


def _derive_strands(fn: Callable[..., Any]) -> Contract:
    import strands

    spec = strands.tool(fn).tool_spec
    return Contract.from_schema(
        str(spec["name"]),
        str(spec.get("description", "")),
        spec["inputSchema"]["json"],
        runtime="strands",
    )


def _derive_crewai(fn: Callable[..., Any]) -> Contract:
    from crewai.tools import tool as crew_tool

    built = crew_tool(fn)
    schema = built.args_schema.model_json_schema() if built.args_schema else {"type": "object"}
    return Contract.from_schema(built.name, built.description or "", schema, runtime="crewai")


_ADAPTERS: Mapping[str, Callable[[Callable[..., Any]], Contract]] = {
    "none": _derive_none,
    "langchain": _derive_langchain,
    "langchain-default": _derive_langchain_default,
    "smolagents": _derive_smolagents,
    "openai-agents": _derive_openai_agents,
    "pydantic-ai": _derive_pydantic_ai,
    "strands": _derive_strands,
    "crewai": _derive_crewai,
}


# --------------------------------------------------------------------------
# Calling a tool with an argument its own schema forbids
# --------------------------------------------------------------------------


def probe_argument(
    runtime: str, fn: Callable[..., Any], arguments: Mapping[str, Any]
) -> ArgumentCheck:
    """Call ``fn`` through ``runtime``'s tool layer and record what happened.

    Executed, not read off a feature table. The function body counts its own
    entries, so ``body_ran`` distinguishes a runtime that validated from one
    that did not -- and the two can return the same string, which is how a
    reader of documentation ends up believing the wrong one.

    The counter is attached with :func:`functools.wraps` and not by copying
    ``__name__``/``__doc__``/``__annotations__`` by hand, and the difference is
    load-bearing. Every runtime here builds its argument model from
    :func:`inspect.signature`, which follows ``__wrapped__`` and does not look
    at ``__annotations__``; a hand-copied wrapper therefore presents
    ``(*args, **kwargs)``, every runtime derives an **empty** schema from it,
    and every one of them then accepts the forbidden argument. That version of
    this function reported that three runtimes do no validation. They all do.
    The generator's properties caught it.
    """
    _require(runtime)
    import functools

    counter = {"n": 0}

    @functools.wraps(fn)
    def counted(*args: Any, **kwargs: Any) -> Any:
        counter["n"] += 1
        return fn(*args, **kwargs)

    try:
        returned = _INVOKERS[runtime](counted, dict(arguments))
        text = returned if isinstance(returned, str) else json.dumps(returned, default=str)
        return ArgumentCheck(
            runtime=runtime, body_ran=counter["n"], returned=text[:400], message=text[:400]
        )
    except BaseException as exc:  # the exception class is the result
        detail = f"{type(exc).__name__}: {exc}".replace("\n", " ")[:400]
        return ArgumentCheck(runtime=runtime, body_ran=counter["n"], raised=detail, message="")


def _invoke_none(fn: Callable[..., Any], arguments: dict[str, Any]) -> Any:
    from pydantic import BaseModel, Field, create_model

    from fsllm.agent import ToolRegistry
    from fsllm.types import ToolCall

    name = fn.__name__
    types = AUTHORED_TYPES[name]
    described = AUTHORED_DESCRIPTIONS[name]
    annotations = {"integer": int, "string": str, "array": list[str]}
    fields: dict[str, Any] = {
        key: (annotations[types[key][0]], Field(description=described.get(key) or None))
        for key in types
    }
    model: type[BaseModel] = create_model(f"{name}_args", **fields)
    registry = ToolRegistry()
    registry.add(
        name, (fn.__doc__ or "").strip().splitlines()[0], model, lambda a: str(fn(**a.model_dump()))
    )
    result = registry.run(ToolCall(id="probe", name=name, arguments=arguments))
    return result.content


def _invoke_langchain(fn: Callable[..., Any], arguments: dict[str, Any]) -> Any:
    from langchain_core.tools import tool as lc_tool

    return lc_tool(fn, parse_docstring=True).invoke(arguments)


def _invoke_langchain_default(fn: Callable[..., Any], arguments: dict[str, Any]) -> Any:
    from langchain_core.tools import tool as lc_tool

    return lc_tool(fn).invoke(arguments)


def _invoke_smolagents(fn: Callable[..., Any], arguments: dict[str, Any]) -> Any:
    import smolagents

    return smolagents.tool(fn)(**arguments)


def _invoke_openai_agents(fn: Callable[..., Any], arguments: dict[str, Any]) -> Any:
    import asyncio

    import agents
    from agents.tool_context import ToolContext

    built = agents.function_tool(fn)
    context: Any = ToolContext(
        context=None, tool_name=built.name, tool_call_id="probe", tool_arguments="{}"
    )
    return asyncio.run(built.on_invoke_tool(context, json.dumps(arguments)))


def _invoke_pydantic_ai(fn: Callable[..., Any], arguments: dict[str, Any]) -> Any:
    import asyncio

    from pydantic_ai.tools import Tool

    schema = Tool(fn).function_schema

    async def go() -> Any:
        validated = schema.validator.validate_json(json.dumps(arguments))
        return await schema.call(validated, None)

    return asyncio.run(go())


def _invoke_strands(fn: Callable[..., Any], arguments: dict[str, Any]) -> Any:
    import asyncio

    import strands

    built = strands.tool(fn)

    async def go() -> Any:
        last: Any = None
        use = {"toolUseId": "probe", "name": built.tool_name, "input": arguments}
        async for event in built.stream(use, {}):
            last = event
        return last

    return asyncio.run(go())


def _invoke_crewai(fn: Callable[..., Any], arguments: dict[str, Any]) -> Any:
    from crewai.tools import tool as crew_tool

    return crew_tool(fn).run(**arguments)


_INVOKERS: Mapping[str, Callable[[Callable[..., Any], dict[str, Any]], Any]] = {
    "none": _invoke_none,
    "langchain": _invoke_langchain,
    "langchain-default": _invoke_langchain_default,
    "smolagents": _invoke_smolagents,
    "openai-agents": _invoke_openai_agents,
    "pydantic-ai": _invoke_pydantic_ai,
    "strands": _invoke_strands,
    "crewai": _invoke_crewai,
}


# --------------------------------------------------------------------------
# The surface of the object a run hands back
# --------------------------------------------------------------------------

RESULT_TYPES: Mapping[str, tuple[str, str]] = {
    "none": ("fsllm.agent", "AgentRun"),
    "langchain": ("", ""),
    "langchain-default": ("", ""),
    "smolagents": ("smolagents", "RunResult"),
    "openai-agents": ("agents", "RunResult"),
    "pydantic-ai": ("pydantic_ai.agent", "AgentRunResult"),
    "strands": ("strands.agent.agent_result", "AgentResult"),
    "crewai": ("crewai.crews.crew_output", "CrewOutput"),
}

USAGE_TYPES: Mapping[str, tuple[str, str]] = {
    "none": ("fsllm.types", "Usage"),
    "langchain": ("", ""),
    "langchain-default": ("", ""),
    "smolagents": ("smolagents.monitoring", "TokenUsage"),
    "openai-agents": ("agents.usage", "Usage"),
    "pydantic-ai": ("pydantic_ai.usage", "RunUsage"),
    "strands": ("strands.telemetry.metrics", "EventLoopMetrics"),
    "crewai": ("crewai.types.usage_metrics", "UsageMetrics"),
}


def _public(obj: Any) -> tuple[str, ...]:
    """Every public name on a type, whether it is a field, a property or a method.

    Reading ``__dataclass_fields__`` alone is what the first version did, and it
    was wrong in a way worth keeping written down: Part 13's ``AgentRun`` carries
    ``tool_errors``, ``parse_errors`` and ``repeats`` as computed properties, and
    Pydantic AI hands you usage through ``result.usage()`` and the transcript
    through ``result.all_messages()``. A field list said all five were missing.
    *How* a value is reached is not the question :func:`fsllm.contract.accounting`
    is asking; whether it is reachable is.
    """
    names = {a for a in dir(obj) if not a.startswith("_")}
    names |= set(getattr(obj, "model_fields", ()) or ())
    names |= set(getattr(obj, "__dataclass_fields__", ()) or ())
    return tuple(sorted(names))


def surface_of(runtime: str) -> Surface:
    """Introspect what a finished run hands back. Names only, no run required.

    Deliberately shallow. Running each of seven runtimes to completion would
    need seven keys, would measure whichever model answered, and would produce a
    table that moves when a vendor ships a checkpoint. Attribute names do not
    move, and they are enough to answer the question
    :func:`fsllm.contract.accounting` asks.

    ``langchain`` has no result type of its own -- a compiled graph returns the
    state dict you declared -- which is Part 16's finding restated: a checkpoint
    holds channels, so seven of Part 13's nine fields have no source there.
    """
    _require(runtime)
    import importlib

    def names(table: Mapping[str, tuple[str, str]]) -> tuple[str, ...]:
        module, attribute = table[runtime]
        if not module:
            return ()
        return _public(getattr(importlib.import_module(module), attribute))

    return Surface(
        runtime=runtime,
        version=version(runtime) or "",
        result=names(RESULT_TYPES),
        usage=names(USAGE_TYPES),
        bound=BOUNDS[runtime],
    )


def verify_bound(runtime: str) -> str | None:
    """Check the authored bound names a knob the installed runtime really has.

    Returns a complaint, or ``None`` when it checks out. The classification in
    :data:`BOUNDS` is authored; this is what stops it becoming folklore. A knob
    that is renamed, moved or removed fails the generator rather than quietly
    making a table wrong.
    """
    _require(runtime)
    import importlib
    import inspect

    knob = BOUNDS[runtime].knob
    checks: Mapping[str, tuple[str, str, str]] = {
        "none": ("fsllm.agent", "Limits", "max_usd"),
        "langchain": ("", "", ""),
        "langchain-default": ("", "", ""),
        "smolagents": ("smolagents", "ToolCallingAgent.run", "max_steps"),
        "openai-agents": ("agents", "Runner.run", "max_turns"),
        "pydantic-ai": ("pydantic_ai.usage", "UsageLimits", "cost_limit"),
        "strands": ("strands.types.agent", "Limits", "total_tokens"),
        "crewai": ("crewai", "Agent", "max_iter"),
    }
    module_name, target, parameter = checks[runtime]
    if not module_name:
        return None
    obj: Any = importlib.import_module(module_name)
    for piece in target.split("."):
        obj = getattr(obj, piece)
    if hasattr(obj, "model_fields"):
        found = parameter in obj.model_fields
    elif hasattr(obj, "__dataclass_fields__"):
        found = parameter in obj.__dataclass_fields__
    elif isinstance(obj, type):
        # A ``TypedDict`` of caps -- Strands spells its bound that way.
        found = parameter in getattr(obj, "__annotations__", {})
    else:
        found = parameter in inspect.signature(obj).parameters
    if not found:
        return f"{runtime}: BOUNDS says {knob!r} but {target} has no {parameter!r}"
    return None


# --------------------------------------------------------------------------
# Recording
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Observation:
    """Everything one runtime did with the shared stimulus, on one version.

    A recording, and honest about being one. It carries its version, because a
    claim about a library's treatment of your tools without a version is not a
    claim anybody can check.
    """

    runtime: str
    version: str
    contracts: tuple[Contract, ...] = ()
    incomplete: Contract | None = None
    incomplete_error: str | None = None
    bad_argument: ArgumentCheck | None = None
    failing_tool: ArgumentCheck | None = None
    surface: Surface | None = None

    def contract(self, name: str) -> Contract | None:
        for item in self.contracts:
            if item.name == name:
                return item
        return None

    def to_json(self) -> dict[str, Any]:
        return {
            "runtime": self.runtime,
            "version": self.version,
            "contracts": [c.to_json() for c in self.contracts],
            "incomplete": None if self.incomplete is None else self.incomplete.to_json(),
            "incomplete_error": self.incomplete_error,
            "bad_argument": None if self.bad_argument is None else self.bad_argument.to_json(),
            "failing_tool": None if self.failing_tool is None else self.failing_tool.to_json(),
            "surface": None if self.surface is None else self.surface.to_json(),
        }

    @classmethod
    def from_json(cls, raw: Mapping[str, Any]) -> Observation:
        return cls(
            runtime=str(raw["runtime"]),
            version=str(raw.get("version", "")),
            contracts=tuple(Contract.from_json(c) for c in raw.get("contracts", ())),
            incomplete=(
                None if raw.get("incomplete") is None else Contract.from_json(raw["incomplete"])
            ),
            incomplete_error=(
                None if raw.get("incomplete_error") is None else str(raw["incomplete_error"])
            ),
            bad_argument=(
                None
                if raw.get("bad_argument") is None
                else ArgumentCheck.from_json(raw["bad_argument"])
            ),
            failing_tool=(
                None
                if raw.get("failing_tool") is None
                else ArgumentCheck.from_json(raw["failing_tool"])
            ),
            surface=None if raw.get("surface") is None else Surface.from_json(raw["surface"]),
        )


def probe(runtime: str) -> Observation:
    """Run every measurement against one installed runtime.

    This is what ``data/make_fixtures.py`` executes -- once per runtime, inside
    a throwaway environment that has that runtime and this package and nothing
    else. The adapters that ran are the adapters in this module, not a copy of
    them in a script, which is the only arrangement in which the recording and
    the library cannot drift apart.
    """
    _require(runtime)
    contracts = tuple(derive(runtime, fn) for fn in PROBE_TOOLS)
    bare: Contract | None = None
    bare_error: str | None = None
    try:
        bare = derive(runtime, plan_steps_bare)
    except BaseException as exc:  # refusing to build is the result
        bare_error = f"{type(exc).__name__}: {exc}".replace("\n", " ")[:300]
    return Observation(
        runtime=runtime,
        version=version(runtime) or "",
        contracts=contracts,
        incomplete=bare,
        incomplete_error=bare_error,
        bad_argument=probe_argument(runtime, plan_steps, {"goal_id": "one", "steps": ["a"]}),
        failing_tool=probe_argument(runtime, explode, {"task_id": 1}),
        surface=surface_of(runtime),
    )


def save_observations(
    path: str | pathlib.Path, observations: Sequence[Observation], *, note: str = ""
) -> None:
    """Write the recordings, declaring their source. See :func:`load_observations`."""
    payload = {
        "source": "recorded",
        "note": note,
        "observations": [o.to_json() for o in observations],
    }
    pathlib.Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", "utf-8")


def load_observations(path: str | pathlib.Path) -> dict[str, Observation]:
    """Read the recordings, refusing a file that does not declare where it came from.

    The same refusal :func:`fsllm.rewrite.load_rewrites`,
    :func:`fsllm.judge.load_judgments` and :func:`fsllm.lg.load_observations`
    make, and here for the sharpest version of the reason: a file *recorded*
    from seven frameworks and a file somebody *wrote* to make a table look tidy
    are the same bytes, and only one of them is evidence.
    """
    raw = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if "source" not in raw:
        raise ConfigError(f"{path} declares no 'source'; refusing to load it")
    if raw["source"] != "recorded":
        raise ConfigError(f"{path} declares source={raw['source']!r}; these must be recorded")
    return {o["runtime"]: Observation.from_json(o) for o in raw["observations"]}


# --------------------------------------------------------------------------
# The comparison
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Report:
    """Every runtime against every tool, and what each one lost.

    The second list is the output. A table of rates would rank seven runtimes on
    one number and hide that two of them lose the same amount in entirely
    different places -- one drops the descriptions, one relocates them into a
    blob of prose -- which are not the same defect and do not have the same fix.
    """

    rows: tuple[Fidelity, ...]

    @property
    def runtimes(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(row.runtime for row in self.rows))

    def for_runtime(self, runtime: str) -> tuple[Fidelity, ...]:
        return tuple(row for row in self.rows if row.runtime == runtime)

    def clean(self) -> tuple[str, ...]:
        """Runtimes that lost nothing, on any tool. Sorted."""
        return tuple(
            sorted(
                name
                for name in self.runtimes
                if not any(row.losses for row in self.for_runtime(name))
            )
        )

    def render(self) -> str:
        lines: list[str] = []
        for name in self.runtimes:
            rows = self.for_runtime(name)
            kept = sum(r.kept for r in rows)
            total = sum(r.total for r in rows)
            lines.append(f"{name}: {kept}/{total} claims kept")
            for row in rows:
                for item in row.losses:
                    lines.append(f"    {row.tool}: {item.describe()}")
        return "\n".join(lines)


def compare(observations: Mapping[str, Observation]) -> Report:
    """Score every recorded derivation against the contract that was authored."""
    rows: list[Fidelity] = []
    for name in RUNTIMES:
        observed = observations.get(name)
        if observed is None:
            continue
        for fn in PROBE_TOOLS:
            derived = observed.contract(fn.__name__)
            if derived is not None:
                rows.append(fidelity(authored(fn.__name__), derived))
    return Report(tuple(rows))
