"""One task, eight ways -- and the four measurements that tell them apart.

Seven labs. The first runs the task; the other six measure what each runtime did
to it. Everything here is offline: the recordings under ``data/`` are what the
five uninstalled runtimes actually produced, and the two that *are* installed
are re-derived as this runs.

    FSLLM_PATH=fake uv run python parts/part-17-framework-landscape/worked_example.py

Run it and read what it prints. Two of this part's findings were found that way
rather than by reading code -- the ``functools.wraps`` bug that made three
runtimes look like they skip validation, and the fact that leaking a docstring
costs more prefix than dropping the descriptions saves.
"""

from __future__ import annotations

import json
import pathlib

import board
from pydantic import BaseModel, Field

from fsllm.agent import Limits, ToolLoop, ToolRegistry, replay
from fsllm.contract import (
    Contract,
    absent,
    accounting,
    actionable,
    bounds_a_resource,
    dropped,
    handling,
    invented,
    leaks,
    on_failure,
    on_incomplete,
    portable,
    prefix_chars,
)
from fsllm.ports import (
    BOUNDS,
    PROBE_TOOLS,
    RUNTIMES,
    Observation,
    authored,
    available,
    compare,
    derive,
    load_observations,
)
from fsllm.react import Action

DATA = pathlib.Path(__file__).resolve().parent / "data"
GOAL = "Plan this goal on the board, then carry the steps out and close it."
INSTRUCTIONS = (
    "You are a careful worker with a shared todo board.\n\n"
    "Take the pending goal and see it through. Begin by laying out a short plan: "
    "the handful of concrete steps the work itself breaks down into, added to the "
    "board under the goal. Then carry them out, marking each step done as you "
    "finish it. Once the steps are all done, close the goal."
)


def rule(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


# --------------------------------------------------------------------------
# Lab 1 -- the task, on the runtime that is not a framework
# --------------------------------------------------------------------------


class PlanArgs(BaseModel):
    goal_id: int = Field(description="The id of the goal to break down.")
    steps: list[str] = Field(description="Short descriptions of the steps to take, in order.")


class CompleteArgs(BaseModel):
    task_id: int = Field(description="The id of the todo to mark done.")
    result: str = Field(description="A short summary of what was accomplished.")


class ShowArgs(BaseModel):
    pass


def lab_one(path: pathlib.Path) -> None:
    """The same worker every framework in this part is asked to reproduce.

    Written against :class:`fsllm.agent.ToolLoop`, which is Part 13's loop and no
    framework at all. The model is **scripted**, so what this measures is the
    loop rather than whichever model answered -- Part 09's rule about holding the
    reader fixed, applied one layer up and for the third part running.

    Note what the registry costs: three Pydantic models, written out, because our
    tools take a schema rather than deriving one from a docstring. That is the
    baseline's real price and Lab 2 is the reason it is worth paying.
    """
    rule("Lab 1 -- one task, on no framework at all")
    board.reset_board(path)
    goal = board.add_goal(GOAL, path)
    board.claim_todo(goal, path)

    registry = ToolRegistry()
    registry.add(
        "show_todos",
        "List every todo on the board, goals and steps, oldest first.",
        ShowArgs,
        lambda _: json.dumps(board.list_todos(path)),
    )
    registry.add(
        "plan_steps",
        "Break a goal into an ordered checklist of steps on the board.",
        PlanArgs,
        lambda a: json.dumps(
            {"step_ids": [board.add_step(a.goal_id, step, path) for step in a.steps]}
        ),
    )
    registry.add(
        "complete_task",
        "Mark a todo done and record a short summary of what was accomplished.",
        CompleteArgs,
        lambda a: (
            json.dumps({"task_id": a.task_id, "status": "done"})
            if board.complete_todo(a.task_id, a.result, path) is None
            else ""
        ),
    )

    loop = ToolLoop(system=INSTRUCTIONS, registry=registry, limits=Limits(max_steps=8))
    run = replay(
        loop,
        GOAL,
        [
            Action(kind="call", tool="show_todos", arguments={}),
            Action(
                kind="call",
                tool="plan_steps",
                arguments={"goal_id": goal, "steps": ["read the board", "write the plan"]},
            ),
            Action(
                kind="call",
                tool="complete_task",
                arguments={"task_id": goal + 1, "result": "read"},
            ),
            Action(
                kind="call",
                tool="complete_task",
                arguments={"task_id": goal + 2, "result": "written"},
            ),
            Action(
                kind="call", tool="complete_task", arguments={"task_id": goal, "result": "done"}
            ),
            Action(kind="answer", answer="The goal is closed."),
        ],
    )
    print(board.show_board(path))
    print(f"\n{run.summary()}")
    print(
        "\nNine numbers, and every one of them came off the run: steps, stop, usage, "
        "cost, tool calls, tool errors, parse errors, repeats, answer.\n"
        "Lab 5 asks how many of those survive each port."
    )


# --------------------------------------------------------------------------
# Lab 2 -- the same three functions, eight contracts
# --------------------------------------------------------------------------


def lab_two(observations: dict[str, Observation]) -> None:
    rule("Lab 2 -- the same three functions, eight contracts")
    report = compare(observations)
    print(f"{'runtime':<18} {'kept':>7}  {'rate':>5}  losses")
    for name in report.runtimes:
        rows = report.for_runtime(name)
        kept, total = sum(r.kept for r in rows), sum(r.total for r in rows)
        kinds = sorted({item.kind for row in rows for item in row.losses})
        print(f"{name:<18} {kept:>3}/{total:<3}  {kept / total:.3f}  {', '.join(kinds) or '--'}")

    print("\nTwo rows score identically and lose different things:")
    for name in ("smolagents", "strands"):
        for row in report.for_runtime(name):
            if row.tool == "plan_steps":
                print("  " + row.describe().replace("\n", "\n  "))

    print("\nWhat each one made of the tool description for plan_steps:")
    for name in RUNTIMES:
        contract = observations[name].contract("plan_steps")
        assert contract is not None
        shown = contract.description.replace("\n", "\\n")
        print(f"  {name:<18} {shown[:66]}")
    print(
        "\n  keep  -- none, langchain, smolagents, openai-agents\n"
        "  rewrap-- pydantic-ai (XML), strands (appends the Returns block)\n"
        "  paste -- crewai, langchain-default (the whole docstring, indentation and all)"
    )

    print("\nAnd what that did to the parameter descriptions:")
    for name in RUNTIMES:
        contract = observations[name].contract("plan_steps")
        assert contract is not None
        lost = dropped(authored("plan_steps"), contract)
        print(f"  {name:<18} leaks={leaks(contract)!s:<5} dropped={lost or '()'}")
    print(
        "\nLeaking and dropping are independent. One runtime does both -- the\n"
        "information is not lost, it is relocated out of the field the provider\n"
        "renders beside each argument and into one blob of prose. Another leaks a\n"
        "section and keeps every description, which is untidiness, not a defect."
    )


# --------------------------------------------------------------------------
# Lab 3 -- the docstring you did not finish writing
# --------------------------------------------------------------------------


def lab_three(observations: dict[str, Observation]) -> None:
    rule("Lab 3 -- the same function with its Args: block removed")
    for name in RUNTIMES:
        observed = observations[name]
        behaviour = on_incomplete(observed.incomplete, observed.incomplete_error)
        detail = observed.incomplete_error or ""
        if behaviour == "invents" and observed.incomplete is not None:
            detail = "; ".join(f"{p.name}={p.description!r}" for p in observed.incomplete.params)
        print(f"  {name:<18} {behaviour:<8} {detail[:56]}")
    print(
        "\nThe one to watch is not the one that raises. A runtime that refuses to\n"
        "build the tool fails at import, on your machine, with your name on it.\n"
        "A runtime that writes 'Parameter goal_id' hands the model a field that is\n"
        "present, useless, and passes every check for presence -- the same shape as\n"
        "Part 11's positive control that could never fire and Part 15's cap that\n"
        "never bound a run."
    )
    bare = observations["strands"].incomplete
    assert bare is not None
    print(f"\n  invented: {invented(authored('plan_steps_bare'), bare)}")
    print(
        "\n  And the baseline is not exempt. Leave a Field(description=) off the\n"
        "  Pydantic model and nothing complains either: writing the schema by hand\n"
        "  removes the parser, not the mistake."
    )


# --------------------------------------------------------------------------
# Lab 4 -- when the model breaks the contract
# --------------------------------------------------------------------------


def lab_four(observations: dict[str, Observation]) -> None:
    rule("Lab 4 -- plan_steps(goal_id='one'), against a schema that says integer")
    print(f"{'runtime':<18} {'handling':<9} {'body ran':>8}  names the argument?")
    for name in RUNTIMES:
        check = observations[name].bad_argument
        assert check is not None
        print(
            f"{name:<18} {handling(check):<9} {check.body_ran:>8}  {actionable(check, 'goal_id')}"
        )
    print(
        "\nOne runtime runs the body with the string. Its own derived schema says\n"
        "`integer`; nothing checks it. A schema constrains an argument's shape only\n"
        "where something enforces the shape.\n\n"
        "Three return the failure as data the model can read -- Part 13's rule --\n"
        "and one of those three does not say which argument was wrong, which is the\n"
        "difference between a model that fixes the call and a model that repeats it.\n"
        "Five raise out through the caller, which makes the loop responsible for\n"
        "deciding whether the model ever hears about it."
    )

    rule("Lab 4b -- a tool that runs and then fails")
    for name in RUNTIMES:
        check = observations[name].failing_tool
        assert check is not None
        print(f"  {name:<18} {on_failure(check)}")
    print(
        "\nDifferent question, different classifier. The body running is what a\n"
        "failing tool does, so `handling` says 'executed' for all eight and means\n"
        "nothing. The first version of this part's fixture reported exactly that."
    )


# --------------------------------------------------------------------------
# Lab 5 -- the record, and the bound
# --------------------------------------------------------------------------


def lab_five(observations: dict[str, Observation]) -> None:
    rule("Lab 5 -- which of Part 13's nine numbers survive the port")
    for name in RUNTIMES:
        surface = observations[name].surface
        assert surface is not None
        missing = absent(surface)
        print(f"  {name:<18} {9 - len(missing)}/9   missing: {', '.join(missing) or '--'}")

    gaps = [
        set(absent(o.surface))
        for name, o in observations.items()
        if o.surface is not None and name != "none"
    ]
    print(f"\n  absent from every third-party runtime: {sorted(set.intersection(*gaps))}")
    print(
        "\nThose three are what Parts 13 to 15 are built on. `tool_errors` is the\n"
        "boolean that makes fault classification possible; `repeats` is the ring\n"
        "buffer every doom-loop detector reads. Pick any of these seven runtimes and\n"
        "the framework cannot tell you that it is stuck -- not because the answer is\n"
        "hidden, because it is absent."
    )
    print("\n  Where the numbers come from, on the best of the ports:")
    surface = observations["pydantic-ai"].surface
    assert surface is not None
    for item in accounting(surface):
        print(f"    {item.field:<13} {item.kind:<8} {item.path}")

    rule("Lab 5b -- what the bound counts")
    print(f"{'runtime':<18} {'counts':<28} {'gate':<7} {'partial':<8} budget?")
    for name in RUNTIMES:
        bound = BOUNDS[name]
        print(
            f"{name:<18} {','.join(bound.counts):<28} {bound.gate:<7} "
            f"{bound.partial!s:<8} {bounds_a_resource(bound)}"
        )
    print(
        "\nPart 13: `max_steps` is not a budget, because a step that searches\n"
        "returns three passages and a step of arithmetic returns nine characters.\n"
        "Exactly one third-party runtime here checks a bound *before* the request is\n"
        "sent, which is this repository's first invariant. One more bounds wall\n"
        "clock, which bounds how long you wait rather than what you spend."
    )


# --------------------------------------------------------------------------
# Lab 6 -- what the port costs before it runs
# --------------------------------------------------------------------------


def lab_six(observations: dict[str, Observation]) -> None:
    rule("Lab 6 -- the price of the port, paid before the first token")
    footprints = json.loads((DATA / "footprint.json").read_text(encoding="utf-8"))["footprints"]
    print(f"{'runtime':<18} {'wheels':>7} {'MB':>6}  inference runtime")
    for row in sorted(footprints, key=lambda r: int(r["size_mb"])):
        print(
            f"{row['runtime']:<18} {row['wheels']:>7} {row['size_mb']:>6}  "
            f"{', '.join(row['inference_runtime']) or '--'}"
        )
    total = sum(int(r["size_mb"]) for r in footprints)
    print(
        f"\n  five runtimes together: {sum(int(r['wheels']) for r in footprints)} wheels, {total} MB"
    )
    print(
        "  Part 16's langgraph, for comparison: 36 wheels, 53 MB, no inference runtime.\n"
        "  That is why it is an extra CI installs and these five are recordings."
    )

    print("\nAnd the prefix these three tools cost, per runtime, on every single step:")
    costs = {name: prefix_chars(list(observations[name].contracts)) for name in RUNTIMES}
    for name, chars in sorted(costs.items(), key=lambda kv: kv[1]):
        print(f"  {name:<18} {chars:>6} chars")
    cheapest, dearest = min(costs.values()), max(costs.values())
    print(
        f"\n  x{dearest / cheapest:.2f} between the cheapest and the dearest, for the identical\n"
        "  three functions. A loop re-sends its whole conversation every step, so\n"
        "  Part 13 measured that total as quadratic in the step count. A description\n"
        "  field carrying an indented Args: block is not a tidiness problem."
    )


# --------------------------------------------------------------------------
# Lab 7 -- the lint
# --------------------------------------------------------------------------


def lab_seven(observations: dict[str, Observation]) -> None:
    rule("Lab 7 -- the question a lint can answer at startup")
    for fn in PROBE_TOOLS:
        want = authored(fn.__name__)
        derived = [c for name in RUNTIMES if (c := observations[name].contract(fn.__name__))]
        ok = portable(want, derived)
        print(f"  {want.name:<15} ships unchanged on: {', '.join(ok)}")
    print(
        "\nPart 04's capstone already lints tools at startup. This is the same lint\n"
        "with the deployment target in it: not 'is this tool well formed' but 'does\n"
        "what I wrote survive the runtime I am about to ship it on'."
    )

    live = sorted(name for name in RUNTIMES if available(name))
    print(f"\n  re-derived live in this process: {', '.join(live)}")
    for name in live:
        fresh = derive(name, PROBE_TOOLS[1])
        recorded = observations[name].contract("plan_steps")
        assert isinstance(recorded, Contract)
        print(f"    {name:<18} matches the recording: {fresh == recorded}")
    print(
        "  The other five are not installed and are not going to be. The recording\n"
        "  makes the measurement reproducible; it does not make a product."
    )


def main() -> None:
    observations = load_observations(DATA / "contracts.json")
    lab_one(pathlib.Path(board.DEFAULT_BOARD))
    lab_two(observations)
    lab_three(observations)
    lab_four(observations)
    lab_five(observations)
    lab_six(observations)
    lab_seven(observations)
    print()


if __name__ == "__main__":
    main()
